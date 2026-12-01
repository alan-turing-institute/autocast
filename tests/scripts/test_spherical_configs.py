"""The spherical experiments compose into the spherical path of the setup."""

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from autocast.scripts.eval.encoder_processor_decoder import SPHERICAL_METRICS


@pytest.mark.parametrize(
    ("experiment", "processor", "sizes"),
    [
        (
            "epd_sfno_spherical_crps",
            "SFNOProcessor",
            [
                "model.processor.scale_factor=2",
                "model.processor.embed_dim=16",
                "model.processor.num_layers=2",
            ],
        ),
        ("epd_lsno_spherical_crps", "LSNOProcessor", ["model.processor.embed_dim=16"]),
        (
            "epd_unet_spherical_crps",
            "SphericalUNetProcessor",
            ["model.processor.embed_dims=[8,16]", "model.processor.depths=[1,1]"],
        ),
        (
            "epd_transformer_spherical_crps",
            "SphericalTransformerProcessor",
            [
                "model.processor.scale_factor=2",
                "model.processor.embed_dim=16",
                "model.processor.num_layers=2",
                "model.processor.num_heads=2",
                "model.processor.attention_mode=neighborhood",
            ],
        ),
    ],
)
def test_spherical_experiment_composes(REPO_ROOT, experiment, processor, sizes):
    with initialize_config_dir(
        version_base=None, config_dir=str(REPO_ROOT / "src/autocast/configs")
    ):
        cfg = compose(
            config_name="encoder_processor_decoder",
            overrides=[
                f"experiment={experiment}",
                "loss@model.loss_func=spherical_fcn3_crps",
                "model.loss_func.losses.0.loss.alpha=0.95",
                "model.n_members=4",
                *sizes,
            ],
        )
    model = cfg.model
    noise_source = model.input_noise_injector.noise_source

    assert model.encoder._target_.endswith("SphericalIdentityEncoder")
    assert model.encoder.with_constant_fields
    assert model.decoder._target_.endswith("SphericalIdentityDecoder")
    assert model.processor._target_ == f"autocast.processors.spherical.{processor}"
    assert model.input_noise_injector.n_channels == 8
    assert noise_source._target_.endswith("SphericalDiffusionSource")
    assert len(noise_source.kT) == 8
    assert model.loss_func.losses[1].score.loss.alpha == 0.95
    assert set(cfg.eval.metrics) <= SPHERICAL_METRICS
    assert not cfg.eval.batch_indices
    assert not OmegaConf.missing_keys(cfg)


def test_spherical_flow_matching_placeholder_composes(REPO_ROOT):
    with initialize_config_dir(
        version_base=None, config_dir=str(REPO_ROOT / "src/autocast/configs")
    ):
        cfg = compose(
            config_name="encoder_processor_decoder",
            overrides=["processor@model.processor=spherical_flow_matching"],
        )
    processor = cfg.model.processor

    assert processor._target_ == (
        "autocast.processors.spherical.SphericalFlowMatchingProcessor"
    )
    assert processor.backbone._target_.endswith("SphericalTemporalBackbone")
    assert processor.source._target_.endswith("SphericalDiffusionSource")
