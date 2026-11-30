"""The spherical experiments compose into the spherical path of the setup."""

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from autocast.scripts.eval.encoder_processor_decoder import SPHERICAL_METRICS


@pytest.mark.parametrize("name", ["sfno", "lsno"])
def test_spherical_experiment_composes(REPO_ROOT, name):
    sizes = ["model.processor.embed_dim=16"]
    if name == "sfno":
        sizes += ["model.processor.scale_factor=2", "model.processor.num_layers=2"]
    with initialize_config_dir(
        version_base=None, config_dir=str(REPO_ROOT / "src/autocast/configs")
    ):
        cfg = compose(
            config_name="encoder_processor_decoder",
            overrides=[
                f"experiment=epd_{name}_spherical_crps",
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
    assert model.processor._target_ == (
        f"autocast.processors.spherical.{name.upper()}Processor"
    )
    assert model.input_noise_injector.n_channels == 8
    assert noise_source._target_.endswith("SphericalDiffusionSource")
    assert len(noise_source.kT) == 8
    assert model.loss_func.losses[1].score.loss.alpha == 0.95
    assert set(cfg.eval.metrics) <= SPHERICAL_METRICS
    assert not cfg.eval.batch_indices
    assert not OmegaConf.missing_keys(cfg)
