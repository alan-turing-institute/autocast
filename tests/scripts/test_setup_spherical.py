"""The setup builds models for spherical shards and fills their grid from the data."""

import torch
from conftest import SphericalLinearProcessor
from omegaconf import OmegaConf

from autocast.scripts.setup import set_grid_if_auto, setup_datamodule, setup_epd_model
from autocast.types import SphericalBatch
from autocast.utils import get_optimizer_config

N_RUNS, N_FRAMES, N_LAT, N_LON, N_FIELDS, N_CONSTANT_FIELDS = 2, 4, 4, 8, 3, 2


def test_set_grid_if_auto_fills_auto_at_any_depth():
    config = OmegaConf.create(
        {
            "processor": {"grid_type": "auto", "grid_shape": "auto"},
            "loss_func": {
                "losses": [
                    {
                        "alpha": "???",
                        "decomposition": {"grid_type": "auto", "grid_shape": "auto"},
                    },
                    {"grid_type": "equiangular", "grid_shape": [2, 4]},
                ]
            },
            "alias": "${processor.grid_type}",
        }
    )

    set_grid_if_auto(config, "legendre-gauss", [N_LAT, N_LON])

    assert config.processor.grid_type == "legendre-gauss"
    assert list(config.processor.grid_shape) == [N_LAT, N_LON]
    first, second = config.loss_func.losses
    assert first.decomposition.grid_type == "legendre-gauss"
    assert list(first.decomposition.grid_shape) == [N_LAT, N_LON]
    assert OmegaConf.is_missing(first, "alpha")
    assert second.grid_type == "equiangular"
    assert list(second.grid_shape) == [2, 4]
    assert config.alias == "legendre-gauss"


def test_setup_builds_an_epd_for_spherical_shards(tmp_path):
    payload = {
        "data": torch.randn(N_RUNS, N_FRAMES, N_LAT, N_LON, N_FIELDS),
        "constant_scalars": torch.randn(N_RUNS, 4),
        "constant_fields": torch.randn(N_RUNS, N_LAT, N_LON, N_CONSTANT_FIELDS),
        "grid_type": "legendre-gauss",
    }
    for split in ("train", "valid", "test"):
        (tmp_path / split).mkdir()
        torch.save(payload, tmp_path / split / "data.pt")
    config = OmegaConf.create(
        {
            "datamodule": {
                "_target_": "autocast.data.datamodule.SpatioTemporalDataModule",
                "data_path": str(tmp_path),
                "n_steps_input": 1,
                "n_steps_output": 1,
                "batch_size": 2,
                "num_workers": 0,
            },
            "model": {
                "encoder": {
                    "_target_": "autocast.encoders.identity.SphericalIdentityEncoder",
                    "in_channels": "auto",
                    "with_constant_fields": True,
                },
                "decoder": {
                    "_target_": "autocast.decoders.identity.SphericalIdentityDecoder",
                    "out_channels": "auto",
                },
                "processor": {
                    "_target_": "conftest.SphericalLinearProcessor",
                    "in_channels": "auto",
                    "out_channels": "auto",
                    "grid_type": "auto",
                    "grid_shape": "auto",
                },
                "train_in_latent_space": False,
                "loss_func": {"_target_": "torch.nn.MSELoss"},
                # No metrics, so the setup needs no quadrature weights from
                # torch-harmonics, which the default environment lacks.
                "train_metrics": [],
                "val_metrics": [],
                "test_metrics": [],
            },
            "optimizer": get_optimizer_config(),
        }
    )

    datamodule, config, stats = setup_datamodule(config)
    model = setup_epd_model(config, stats, datamodule)
    batch = stats["example_batch"]
    processor = model.processor

    assert type(batch) is SphericalBatch
    assert isinstance(processor, SphericalLinearProcessor)
    assert processor.grid_type == "legendre-gauss"
    assert processor.grid_shape == (N_LAT, N_LON)
    assert processor.linear.in_features == N_FIELDS + N_CONSTANT_FIELDS
    assert processor.linear.out_features == N_FIELDS
    assert model(batch).shape == batch.output_fields.shape
    loss = model.training_step(batch, 0)  # pyright: ignore[reportArgumentType]
    assert loss.ndim == 0
