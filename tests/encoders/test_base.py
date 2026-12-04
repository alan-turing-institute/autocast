import pytest
import torch
from beartype import beartype
from beartype.roar import BeartypeCallHintReturnViolation
from conftest import _make_batch
from torch import Tensor, nn

from autocast.encoders import SphericalEncoder, UNetEncoder
from autocast.encoders.base import Encoder, GenericEncoder
from autocast.types import (
    Batch,
    EncodedSphericalBatch,
    GridType,
    SphericalBatch,
    TensorBTGC,
)


def test_generic_encoder_accepts_batches_without_named_fields():
    class ModalitiesEncoder(GenericEncoder[list[Tensor], dict[str, Tensor]]):
        def encode(self, batch: list[Tensor]) -> Tensor:
            return torch.cat(batch, dim=-1)

        def encode_batch(
            self, batch: list[Tensor], encoded_info: dict[str, Tensor] | None = None
        ) -> dict[str, Tensor]:
            return {**(encoded_info or {}), "latents": self.encode(batch)}

    encoder = ModalitiesEncoder()
    batch = [torch.ones(2, 1), torch.full((2, 2), 2.0)]
    expected = torch.tensor([[1.0, 2.0, 2.0], [1.0, 2.0, 2.0]])

    torch.testing.assert_close(encoder.encode_with_cond(batch), (expected, None))
    torch.testing.assert_close(encoder.encode_batch(batch), {"latents": expected})


def test_generic_encoder_rejects_a_scalar_under_runtime_checking():
    class ScalarLatent(GenericEncoder[Tensor, Tensor]):
        def encode(self, batch: Tensor) -> Tensor:
            return batch.sum()

        def encode_batch(
            self, batch: Tensor, encoded_info: dict | None = None
        ) -> Tensor:
            raise NotImplementedError

    encoder = ScalarLatent()
    for method in (encoder.forward, encoder.encode_with_cond):
        with pytest.raises(BeartypeCallHintReturnViolation):
            beartype(method)(torch.ones(2, 3))


def test_spherical_encoder_encodes_inputs_and_targets_on_the_same_grid():
    class ProjectChannels(SphericalEncoder):
        def encode(self, batch: SphericalBatch) -> TensorBTGC:
            assert batch.grid_shape == (2, 4)
            return batch.input_fields.sum(dim=-1, keepdim=True)

    scalars = torch.randn(2, 1)
    boundary = torch.randn(2, 2, 2)
    batch = SphericalBatch(
        input_fields=torch.randn(2, 1, 8, 3),
        output_fields=torch.randn(2, 2, 8, 3),
        constant_scalars=scalars,
        constant_fields=None,
        boundary_conditions=boundary,
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(2, 4),
    )
    encoder = ProjectChannels()
    encoded_info = {"sample_ids": torch.arange(2)}
    encoded = encoder.encode_batch(batch, encoded_info=encoded_info)
    expected_inputs = batch.input_fields.sum(dim=-1, keepdim=True)
    expected_targets = batch.output_fields.sum(dim=-1, keepdim=True)
    expected_cond = torch.cat([scalars, boundary.flatten(start_dim=1)], dim=1)

    assert isinstance(encoded, EncodedSphericalBatch)
    assert encoded.grid_type is batch.grid_type
    assert encoded.grid_shape == batch.grid_shape
    torch.testing.assert_close(encoded.encoded_inputs, expected_inputs)
    torch.testing.assert_close(encoded.encoded_output_fields, expected_targets)
    torch.testing.assert_close(encoded.global_cond, expected_cond)
    torch.testing.assert_close(encoded.encoded_info, encoded_info)
    torch.testing.assert_close(
        encoder.encode_with_cond(batch), (expected_inputs, expected_cond)
    )
    torch.testing.assert_close(encoder(batch), expected_inputs)


def test_unet_encoder_keeps_tensor_forward_and_no_conditioning(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("autocast.encoders.unet.UNet", lambda **_: nn.Identity())
    batch = _make_batch()
    encoder = UNetEncoder(in_channels=2, out_channels=2)

    torch.testing.assert_close(encoder(batch), batch.input_fields)
    torch.testing.assert_close(
        encoder.encode_with_cond(batch), (batch.input_fields, None)
    )
    assert encoder.encode_batch(batch).global_cond is None


@pytest.mark.parametrize("method", [Encoder.encode_with_cond, Encoder.forward])
def test_cartesian_encoder_rejects_a_scalar_under_runtime_checking(method):
    class ScalarLatent(Encoder):
        def encode(self, batch: Batch) -> Tensor:
            return batch.input_fields.sum()

    checked = beartype(method)
    with pytest.raises(BeartypeCallHintReturnViolation):
        checked(ScalarLatent(), _make_batch())


@pytest.mark.parametrize(
    ("bad_window", "drop_axis", "field"),
    [(1, False, "inputs"), (2, False, "targets"), (2, True, "targets")],
)
def test_spherical_encode_batch_rejects_bad_grid(
    bad_window: int, drop_axis: bool, field: str
):
    class ChangeGrid(SphericalEncoder):
        def encode(self, batch: SphericalBatch) -> Tensor:
            x = batch.input_fields
            if x.shape[1] == bad_window:
                return x[:, :, 0, :] if drop_axis else x[:, :, ::2, :]
            return x

    batch = SphericalBatch(
        input_fields=torch.ones(1, 1, 8, 3),
        output_fields=torch.ones(1, 2, 8, 3),
        constant_scalars=None,
        constant_fields=None,
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(2, 4),
    )
    with pytest.raises(ValueError, match=f"Encoded {field} must have shape"):
        ChangeGrid().encode_batch(batch)


@pytest.mark.parametrize("return_conditioning", [True, False])
def test_spherical_pair_uses_the_conditioning_returned_by_encode(return_conditioning):
    class PairedEncoder(SphericalEncoder):
        def encode(self, batch: SphericalBatch) -> tuple[TensorBTGC, Tensor | None]:
            fields = batch.input_fields
            return fields, fields[:, 0, 0, :] if return_conditioning else None

    batch = SphericalBatch(
        input_fields=torch.ones(1, 1, 8, 3),
        output_fields=torch.full((1, 2, 8, 3), 2.0),
        constant_scalars=torch.zeros(1, 3),
        constant_fields=None,
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(2, 4),
    )
    encoder = PairedEncoder()
    expected_cond = torch.ones(1, 3) if return_conditioning else None
    torch.testing.assert_close(encoder(batch), (batch.input_fields, expected_cond))
    torch.testing.assert_close(
        encoder.encode_with_cond(batch), (batch.input_fields, expected_cond)
    )
    encoded = encoder.encode_batch(batch)
    torch.testing.assert_close(encoded.encoded_output_fields, batch.output_fields)
    torch.testing.assert_close(encoded.global_cond, expected_cond)
