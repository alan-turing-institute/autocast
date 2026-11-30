import os
import re
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from einops import rearrange
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from autocast import _RUNTIME_TYPECHECKING_ENABLED
from autocast.data.datamodule import SpatioTemporalDataModule
from autocast.data.dataset import SpatioTemporalDataset
from autocast.processors.base import Processor
from autocast.scripts.setup import setup_epd_model
from autocast.types import Batch, EncodedBatch, EncodedSphericalBatch
from autocast.utils import get_optimizer_config


@pytest.fixture
def REPO_ROOT() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture
def validation_error():
    """Expect input rejection with or without runtime type checking.

    Beartype may reject an argument before the function's own validator runs.
    Accept that parameter violation only when runtime checking is enabled;
    otherwise require the requested exception. Apply ``match`` only to the
    function's validation error, whose message it describes.
    """
    typechecking = (
        os.getenv("RUNTIME_TYPECHECKING", "False").strip().lower()
        in _RUNTIME_TYPECHECKING_ENABLED
    )

    @contextmanager
    def raises(error: type[Exception], match: str | None = None):
        errors = (error, BeartypeCallHintParamViolation) if typechecking else error
        with pytest.raises(errors) as caught:
            yield caught
        if match is not None and not isinstance(
            caught.value, BeartypeCallHintParamViolation
        ):
            assert re.search(match, str(caught.value)), str(caught.value)

    return raises


@pytest.fixture
def epd_config():
    """Small real model configuration shared by residual setup tests."""
    return OmegaConf.create(
        {
            "model": {
                "encoder": {
                    "_target_": "autocast.encoders.identity.IdentityEncoder",
                    "in_channels": "auto",
                },
                "decoder": {
                    "_target_": "autocast.decoders.identity.IdentityDecoder",
                    "in_channels": "auto",
                },
                "processor": {"_target_": "conftest.CondCaptureProcessor"},
                "train_in_latent_space": False,
                "loss_func": {"_target_": "torch.nn.MSELoss"},
            },
            "optimizer": get_optimizer_config(),
        }
    )


@pytest.fixture
def setup_epd(epd_config):
    """Build the configured EPD from a batch, using its real setup path."""

    def setup(datamodule, batch):
        stats = {
            "channel_count": batch.input_fields.shape[-1],
            "n_steps_input": batch.input_fields.shape[1],
            "n_steps_output": batch.output_fields.shape[1],
            "example_batch": batch,
        }
        return setup_epd_model(epd_config, stats, datamodule)

    return setup


def _make_batch(
    batch_size: int = 1,
    t: int = 1,
    w: int = 2,
    h: int = 3,
    c: int = 2,
    const_c: int = 1,
    scalar_c: int = 1,
) -> Batch:
    input_fields = torch.arange(batch_size * t * w * h * c, dtype=torch.float32)
    input_fields = input_fields.view(batch_size, t, w, h, c)
    output_fields = torch.zeros(batch_size, t, w, h, c)
    constant_fields = torch.ones(batch_size, w, h, const_c)
    constant_scalars = torch.full((batch_size, scalar_c), 5.0)
    return Batch(
        input_fields=input_fields,
        output_fields=output_fields,
        constant_scalars=constant_scalars,
        constant_fields=constant_fields,
    )


def assert_output_valid(output: Tensor, expected_shape: tuple, name: str = "Output"):
    """Assert output has expected shape and contains no NaN values."""
    assert output.shape == expected_shape, (
        f"Expected {expected_shape}, got {output.shape}"
    )
    assert not output.isnan().any(), f"{name} contains NaN values"


def assert_module_initialized(module: nn.Module, module_name: str):
    """Assert module is properly initialized with valid parameters."""
    assert isinstance(module, nn.Module), f"{module_name} is not a Module"
    params = list(module.parameters())
    assert len(params) > 0, f"{module_name} has no parameters"
    for param in params:
        assert not param.isnan().any(), "Parameters contain NaN values"


def assert_gradients_flow(
    module: nn.Module, module_method: Callable, input: Tensor, module_name: str
):
    """Assert gradients flow through module to input and all parameters."""
    output = module_method(input)
    loss = output.sum()
    loss.backward()

    # Check input gradients
    assert input.grad is not None, f"{module_name}: No gradients on input"
    assert not input.grad.isnan().any(), f"{module_name}: Input gradients contain NaN"

    # Check parameter gradients
    for name, param in module.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, (
                f"{module_name}: No gradients on parameter {name}"
            )
            assert not param.grad.isnan().any(), (
                f"{module_name}: Parameter {name} gradients contain NaN"
            )


def _single_item_collate(items):
    return items[0]


@pytest.fixture
def make_toy_batch() -> Callable[..., Batch]:
    """Factory that builds lightweight `Batch` instances for tests."""

    def _factory(
        batch_size: int = 2,
        t_in: int = 2,
        t_out: int | None = None,
        w: int = 32,
        h: int = 32,
        c: int = 1,
    ) -> Batch:
        t_out = t_out or t_in
        input_fields = torch.randn(batch_size, t_in, w, h, c)
        output_fields = torch.randn(batch_size, t_out, w, h, c)
        return Batch(
            input_fields=input_fields,
            output_fields=output_fields,
            constant_scalars=None,
            constant_fields=None,
        )

    return _factory


@pytest.fixture
def toy_batch(make_toy_batch: Callable[..., Batch]) -> Batch:
    """Concrete batch instance for tests that don't need custom sizes."""

    return make_toy_batch()


class _BatchDataset(Dataset):
    def __init__(self, make_batch: Callable[..., Batch]) -> None:
        super().__init__()
        self._make_batch = make_batch

    def __len__(self) -> int:  # pragma: no cover - deterministic size
        return 2

    def __getitem__(self, idx: int) -> Batch:  # pragma: no cover - simple access
        return self._make_batch(batch_size=1)


@pytest.fixture
def batch_dataset(make_toy_batch: Callable[..., Batch]) -> Dataset:
    return _BatchDataset(make_toy_batch)


@pytest.fixture
def dummy_loader(batch_dataset: Dataset) -> DataLoader:
    """Dataloader that yields toy `Batch` samples."""

    return DataLoader(
        batch_dataset,
        batch_size=1,
        collate_fn=_single_item_collate,
        num_workers=0,
    )


@pytest.fixture
def dummy_datamodule():
    """Create a minimal mock datamodule for testing."""
    datamodule = Mock(spec=SpatioTemporalDataModule)
    train_dataset = Mock(spec=SpatioTemporalDataset)
    train_dataset.norm = None  # No normalization by default
    datamodule.train_dataset = train_dataset
    return datamodule


@pytest.fixture
def encoded_batch(make_toy_batch: Callable[..., Batch]) -> EncodedBatch:
    """Create an `EncodedBatch` by flattening time into channels."""

    batch = make_toy_batch()
    encoded_inputs = rearrange(batch.input_fields, "b t w h c -> b (t c) w h")
    encoded_outputs = rearrange(batch.output_fields, "b t w h c -> b (t c) w h")
    return EncodedBatch(
        encoded_inputs=encoded_inputs,
        encoded_output_fields=encoded_outputs,
        global_cond=None,
        encoded_info={},
    )


class _EncodedBatchDataset(Dataset):
    def __init__(self, make_batch: Callable[..., Batch]) -> None:
        super().__init__()
        self._make_batch = make_batch

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> EncodedBatch:
        batch = self._make_batch(batch_size=1)
        encoded_inputs = rearrange(batch.input_fields, "b t w h c -> b (t c) w h")
        encoded_outputs = rearrange(batch.output_fields, "b t w h c -> b (t c) w h")
        return EncodedBatch(
            encoded_inputs=encoded_inputs,
            encoded_output_fields=encoded_outputs,
            global_cond=None,
            encoded_info={},
        )


@pytest.fixture
def encoded_dummy_loader(make_toy_batch: Callable[..., Batch]) -> DataLoader:
    dataset = _EncodedBatchDataset(make_toy_batch)
    return DataLoader(
        dataset,
        batch_size=1,
        collate_fn=_single_item_collate,
        num_workers=0,
    )


class CondCaptureProcessor(Processor[EncodedBatch]):
    """Test helper processor that captures global_cond for assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.last_global_cond: Tensor | None = None

    def map(self, x: Tensor, global_cond: Tensor | None = None) -> Tensor:
        self.last_global_cond = global_cond
        return x

    def loss(self, batch: EncodedBatch) -> Tensor:
        return torch.zeros((), device=batch.encoded_inputs.device)


class SphericalLinearProcessor(Processor[EncodedSphericalBatch]):
    """Test helper processor: one linear layer over the channels of (B, T, G, C).

    It keeps the grid given in its config, as the spherical processors do.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        grid_type: str = "unset",
        grid_shape: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.grid_type = grid_type
        self.grid_shape = tuple(grid_shape)
        self.linear = nn.Linear(in_channels, out_channels)

    def map(self, x: Tensor, global_cond: Tensor | None = None) -> Tensor:  # noqa: ARG002
        return self.linear(x)

    def loss(self, batch: EncodedSphericalBatch) -> Tensor:
        return nn.functional.mse_loss(
            self.map(batch.encoded_inputs), batch.encoded_output_fields
        )


if __name__ == "__main__":
    print(Path(__file__).parent.parent)
    print("banana")
