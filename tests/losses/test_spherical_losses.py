"""Losses on the sphere: quadrature, Parseval weights and the FourCastNet 3 preset."""

import pytest
import torch
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import nn

torch_harmonics = pytest.importorskip("torch_harmonics")

from autocast.losses import CoefficientLpLoss, TransformedLoss  # noqa: E402
from autocast.losses.spherical import (  # noqa: E402
    AdjustedMSELoss,
    DirectionalWaveletDecomposition,
    MultiScaleCRPSLoss,
    ParsevalWeightedLoss,
    QuadratureWeightedLoss,
    ScatteringCovarianceLoss,
    SphericalDTCWTDecomposition,
    SphericalHarmonicDecomposition,
)
from autocast.scripts.setup import set_grid_if_auto  # noqa: E402

N_LAT, N_LON = 8, 16
GRID_SHAPE = (N_LAT, N_LON)


def band_limited_fields(generator: torch.Generator) -> torch.Tensor:
    """Fields (B, T, G, C) synthesised from random spherical harmonic coefficients.

    The fields are band-limited to the default truncation of the grid, so the
    quadrature and the forward transform are exact for them and their squares.
    """
    grid = torch_harmonics.as_grid("legendre-gauss", nlat=N_LAT, nlon=N_LON)
    n_degrees, n_orders = torch_harmonics.RealSHT(grid)(torch.zeros(N_LAT, N_LON)).shape
    coefficients = torch.complex(
        torch.randn(2, 3, 4, n_degrees, n_orders, generator=generator),
        torch.randn(2, 3, 4, n_degrees, n_orders, generator=generator),
    )
    fields = torch_harmonics.InverseRealSHT(grid)(coefficients)
    return rearrange(fields, "b t c lat lon -> b t (lat lon) c")


def test_parseval_weights_give_the_quadrature_mean_squared_error():
    generator = torch.Generator().manual_seed(0)
    preds = band_limited_fields(generator)
    targets = band_limited_fields(generator)
    quadrature_mse = QuadratureWeightedLoss(
        nn.MSELoss(reduction="none"), "legendre-gauss", GRID_SHAPE
    )
    spectral_mse = TransformedLoss(
        SphericalHarmonicDecomposition("legendre-gauss", GRID_SHAPE),
        ParsevalWeightedLoss(CoefficientLpLoss(p=2, reduction="none")),
    )

    torch.testing.assert_close(
        spectral_mse(preds, targets), quadrature_mse(preds, targets), rtol=1e-4, atol=0
    )


def test_a_constant_pointwise_score_averages_to_itself():
    loss = QuadratureWeightedLoss(
        nn.L1Loss(reduction="none"), "legendre-gauss", GRID_SHAPE
    )
    targets = torch.zeros(2, 1, N_LAT * N_LON, 3)

    torch.testing.assert_close(loss(targets + 0.7, targets), torch.tensor(0.7))


def test_decomposition_transforms_each_member_and_keeps_its_axis_last():
    decomposition = SphericalHarmonicDecomposition("legendre-gauss", GRID_SHAPE)
    members = torch.randn(2, 3, N_LAT * N_LON, 4, 5)

    coefficients = decomposition(members, n_spatial_dims=1)["spherical_harmonics"]
    first = decomposition(members[..., 0], n_spatial_dims=1)["spherical_harmonics"]

    assert coefficients.is_complex()
    assert coefficients.shape[:2] == (2, 3)
    assert coefficients.shape[-2:] == (4, 5)
    torch.testing.assert_close(coefficients[..., 0], first)


def test_fcn3_preset_gives_a_finite_loss_and_gradients(REPO_ROOT):
    config = OmegaConf.load(
        REPO_ROOT / "src/autocast/configs/loss/spherical_fcn3_crps.yaml"
    )
    assert isinstance(config, DictConfig)
    config.pop("defaults")
    set_grid_if_auto(config, "legendre-gauss", list(GRID_SHAPE))
    config.losses[0].loss.alpha = 0.95
    loss = instantiate(config)
    preds = torch.randn(2, 1, N_LAT * N_LON, 3, 4, requires_grad=True)
    targets = torch.randn(2, 1, N_LAT * N_LON, 3)

    value = loss(preds, targets)
    value.backward()

    assert config.losses[1].score.loss.alpha == 0.95
    assert loss.requires_ambient_predictions
    assert value.ndim == 0
    assert torch.isfinite(value)
    assert preds.grad is not None
    assert torch.isfinite(preds.grad).all()


def test_amse_of_identical_fields_is_zero():
    fields = band_limited_fields(torch.Generator().manual_seed(2))
    amse = TransformedLoss(
        SphericalHarmonicDecomposition("legendre-gauss", GRID_SHAPE), AdjustedMSELoss()
    )

    torch.testing.assert_close(
        amse(fields, fields), torch.tensor(0.0), rtol=0, atol=1e-6
    )


def test_amse_of_a_scaled_field_is_its_mean_squared_error():
    # Scaling keeps the coherence of every degree at one, so the adjusted MSE is the
    # MSE, (1 - c)^2 times the mean squared field (Subich et al. 2025, eqs. 4, 6).
    targets = band_limited_fields(torch.Generator().manual_seed(3))
    preds = 0.6 * targets
    amse = TransformedLoss(
        SphericalHarmonicDecomposition("legendre-gauss", GRID_SHAPE), AdjustedMSELoss()
    )
    mse = QuadratureWeightedLoss(
        nn.MSELoss(reduction="none"), "legendre-gauss", GRID_SHAPE
    )

    torch.testing.assert_close(
        amse(preds, targets), mse(preds, targets), rtol=1e-4, atol=0
    )


def test_deterministic_presets_evaluate_and_amse_bounds_the_mse(REPO_ROOT):
    generator = torch.Generator().manual_seed(4)
    preds, targets = band_limited_fields(generator), band_limited_fields(generator)
    values = {}
    for name in ("spherical_amse", "spherical_quadrature_mse"):
        config = OmegaConf.load(
            REPO_ROOT / "src/autocast/configs/loss" / f"{name}.yaml"
        )
        assert isinstance(config, DictConfig)
        config.pop("defaults")
        set_grid_if_auto(config, "legendre-gauss", list(GRID_SHAPE))
        values[name] = instantiate(config)(preds, targets)
    mse = QuadratureWeightedLoss(
        nn.MSELoss(reduction="none"), "legendre-gauss", GRID_SHAPE
    )(preds, targets)

    torch.testing.assert_close(values["spherical_quadrature_mse"], mse)
    # With max(P_pred, P_target) >= sqrt(P_pred P_target), AMSE >= MSE (eqs. 4, 6).
    assert values["spherical_amse"] >= mse


def test_multiscale_crps_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        MultiScaleCRPSLoss(
            "legendre-gauss",
            GRID_SHAPE,
            smoothing_scales=(1e-2,),
            band_weights=(1.0, 1.0),
            alpha=0.95,
        )


def test_spherical_dtcwt_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        SphericalDTCWTDecomposition("legendre-gauss", GRID_SHAPE, n_levels=3)


def test_directional_wavelets_are_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        DirectionalWaveletDecomposition(
            "legendre-gauss", GRID_SHAPE, n_directions=3, lam=2.0, j_min=0
        )


def test_scattering_covariances_are_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        ScatteringCovarianceLoss("legendre-gauss", GRID_SHAPE, n_directions=3, j_min=0)
