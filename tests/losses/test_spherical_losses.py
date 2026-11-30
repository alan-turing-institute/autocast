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
    ParsevalWeightedLoss,
    QuadratureWeightedLoss,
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
