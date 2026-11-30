"""SFNO and LSNO processors map fields on a Gauss-Legendre grid of the sphere."""

import lightning as L
import pytest
import torch
from conftest import _single_item_collate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

torch_harmonics = pytest.importorskip("torch_harmonics")

from autocast.models.processor import ProcessorModel  # noqa: E402
from autocast.processors.spherical import (  # noqa: E402
    LSNOProcessor,
    SFNOProcessor,
    SphericalTransformerProcessor,
    SphericalUNetProcessor,
    SpinDISCOProcessor,
    SpinSFNOProcessor,
)
from autocast.scripts.setup import setup_datamodule, setup_epd_model  # noqa: E402
from autocast.types import EncodedSphericalBatch, GridType  # noqa: E402
from autocast.utils import get_optimizer_config  # noqa: E402

N_LAT, N_LON, N_FIELDS, N_APPENDED = 8, 16, 3, 2


@pytest.fixture(params=["sfno", "lsno"])
def processor(request):
    if request.param == "sfno":
        return SFNOProcessor(
            in_channels=N_FIELDS + N_APPENDED,
            out_channels=N_FIELDS,
            n_steps_input=1,
            n_steps_output=2,
            grid_type="legendre-gauss",
            grid_shape=(N_LAT, N_LON),
            scale_factor=2,
            embed_dim=8,
            num_layers=2,
        )
    return LSNOProcessor(
        in_channels=N_FIELDS + N_APPENDED,
        out_channels=N_FIELDS,
        n_steps_input=1,
        n_steps_output=2,
        grid_type="legendre-gauss",
        grid_shape=(N_LAT, N_LON),
        scale_factor=2,
        embed_dim=8,
        num_layers=2,
        sfno_block_frequency=2,
        filter_basis_type="morlet",
    )


def make_encoded_batch() -> EncodedSphericalBatch:
    return EncodedSphericalBatch(
        encoded_inputs=torch.randn(2, 1, N_LAT * N_LON, N_FIELDS + N_APPENDED),
        encoded_output_fields=torch.randn(2, 2, N_LAT * N_LON, N_FIELDS),
        global_cond=None,
        encoded_info={},
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(N_LAT, N_LON),
    )


def test_map_gives_the_output_steps_on_the_grid(processor):
    batch = make_encoded_batch()

    output = processor.map(batch.encoded_inputs, None)
    output.sum().backward()

    assert output.shape == (2, 2, N_LAT * N_LON, N_FIELDS)
    assert any(parameter.grad is not None for parameter in processor.parameters())


def test_one_batch_fit(processor):
    model = ProcessorModel(processor=processor, optimizer_config=get_optimizer_config())
    loader = DataLoader(
        [make_encoded_batch(), make_encoded_batch()],  # pyright: ignore[reportArgumentType]
        batch_size=1,
        collate_fn=_single_item_collate,
    )
    trainer = L.Trainer(
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_model_summary=False,
        accelerator="cpu",
    )

    trainer.fit(model, loader, loader)

    assert trainer.state.finished


def test_healpix_grid_is_refused():
    with pytest.raises(ValueError, match="HEALPix"):
        SFNOProcessor(
            in_channels=3,
            out_channels=3,
            n_steps_input=1,
            n_steps_output=1,
            grid_type="healpix",
            grid_shape=(192,),
            scale_factor=2,
            embed_dim=8,
            num_layers=2,
        )


@pytest.mark.parametrize("name", ["sfno", "lsno"])
def test_setup_builds_the_processor_from_its_config(tmp_path, name, REPO_ROOT):
    payload = {
        "data": torch.randn(2, 4, N_LAT, N_LON, N_FIELDS),
        "constant_fields": torch.randn(2, N_LAT, N_LON, 2),
        "grid_type": "legendre-gauss",
    }
    for split in ("train", "valid", "test"):
        (tmp_path / split).mkdir()
        torch.save(payload, tmp_path / split / "data.pt")
    processor_config = OmegaConf.load(
        REPO_ROOT / "src/autocast/configs/processor" / f"{name}.yaml"
    )
    processor_config.scale_factor = 2
    processor_config.embed_dim = 8
    processor_config.num_layers = 2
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
                "processor": processor_config,
                "train_in_latent_space": False,
                "loss_func": {"_target_": "torch.nn.MSELoss"},
            },
            "optimizer": get_optimizer_config(),
        }
    )

    datamodule, config, stats = setup_datamodule(config)
    model = setup_epd_model(config, stats, datamodule)
    batch = stats["example_batch"]

    assert isinstance(model.processor, SFNOProcessor | LSNOProcessor)
    assert model(batch).shape == batch.output_fields.shape
    weights = torch_harmonics.as_grid(
        "legendre-gauss", nlat=N_LAT, nlon=N_LON
    ).quad_weights.float()
    assert model.val_metrics is not None
    for metric in model.val_metrics.values():
        torch.testing.assert_close(metric.quadrature_weights, weights / weights.sum())


def test_spherical_unet_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        SphericalUNetProcessor(
            in_channels=3,
            out_channels=3,
            n_steps_input=1,
            n_steps_output=1,
            grid_type="legendre-gauss",
            grid_shape=(N_LAT, N_LON),
            embed_dims=(8, 16),
            depths=(1, 1),
        )


def test_spherical_transformer_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        SphericalTransformerProcessor(
            in_channels=3,
            out_channels=3,
            n_steps_input=1,
            n_steps_output=1,
            grid_type="legendre-gauss",
            grid_shape=(N_LAT, N_LON),
            scale_factor=2,
            embed_dim=8,
            num_layers=2,
            num_heads=2,
            attention_mode="neighborhood",
        )


def test_spin_sfno_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        SpinSFNOProcessor(
            in_channels=3,
            out_channels=3,
            n_steps_input=1,
            n_steps_output=1,
            grid_type="legendre-gauss",
            grid_shape=(N_LAT, N_LON),
            spins=(0, 1),
            embed_dim=8,
            num_layers=2,
        )


def test_spin_disco_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        SpinDISCOProcessor(
            in_channels=3,
            out_channels=3,
            n_steps_input=1,
            n_steps_output=1,
            grid_type="legendre-gauss",
            grid_shape=(N_LAT, N_LON),
            spins=(0, 1),
            embed_dim=8,
            num_layers=2,
            kernel_shape=(3, 3),
        )
