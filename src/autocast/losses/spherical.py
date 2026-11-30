"""Losses on a regular grid on the sphere, built on torch-harmonics.

torch-harmonics ships in the optional "spherical" extra, so the losses package does
not import this module; Hydra imports it when a config selects one of these losses.
Fields are ``(B, T, G, C)`` with an optional final ensemble axis and the grid
flattened to ``G = nlat * nlon``, longitude fastest.
"""

import math
from collections.abc import Sequence

import torch
import torch_harmonics  # pyright: ignore[reportMissingImports]
from einops import rearrange
from torch import nn

from autocast.losses.decomposition import FieldComponents, FieldDecomposition
from autocast.types import FieldTensor, Tensor, TensorInexactBTSC


class QuadratureWeightedLoss(nn.Module):
    """Average a pointwise score over the sphere with the quadrature of the grid.

    ``loss`` returns one score per grid point, ``(B, T, G, C)``, as a loss built with
    ``reduction="none"``. The result is the sum over the grid of
    ``q_g / (4 pi) * score_g``, with the quadrature weights ``q_g`` of the grid, which
    sum to ``4 pi``: the mean over the sphere of the spatial term of FourCastNet 3
    (Bonev et al. 2025, App. E.1, eq. 50). It is then averaged over the batch, the
    time steps and the channels.

    Args:
        loss: Pointwise score of predictions and targets, unreduced.
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
    """

    # The score is defined on the grid of the fields, not on a latent space.
    requires_ambient_predictions = True

    weights: Tensor

    def __init__(
        self, loss: nn.Module, grid_type: str, grid_shape: Sequence[int]
    ) -> None:
        super().__init__()
        if len(grid_shape) != 2:
            msg = (
                f"Need a regular (nlat, nlon) grid, got grid_shape={tuple(grid_shape)}."
            )
            raise ValueError(msg)
        nlat, nlon = (int(size) for size in grid_shape)
        grid = torch_harmonics.as_grid(grid_type, nlat=nlat, nlon=nlon)
        self.loss = loss
        self.register_buffer(
            "weights",
            grid.quad_weights.float().reshape(-1, 1) / (4 * math.pi),
            persistent=False,
        )

    def forward(self, preds: FieldTensor, targets: TensorInexactBTSC) -> Tensor:
        score = self.loss(preds, targets)
        return torch.sum(score * self.weights, dim=2).mean()


class SphericalHarmonicDecomposition(FieldDecomposition):
    """Spherical harmonic coefficients of fields on a regular grid on the sphere.

    The component ``spherical_harmonics`` holds the complex coefficients of the real
    orthonormal SHT of torch-harmonics, ``(B, T, L, M, C)`` with the optional
    ensemble axis kept last: degrees ``l < lmax``, orders ``0 <= m < mmax``. For a
    real field, an order ``m > 0`` stands for the pair ``(m, -m)``. The transform
    runs in float32 with autocast disabled, since cuFFT needs a longitude count that
    is a power of two in half precision.

    The output has two spectral axes ``(L, M)`` where the field had one grid axis,
    so transforms that read ``n_spatial_dims`` do not apply to it.

    Args:
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        lmax: Number of degrees and orders kept, or None for the default
            truncation of torch-harmonics for the grid.
    """

    def __init__(
        self, grid_type: str, grid_shape: Sequence[int], lmax: int | None = None
    ) -> None:
        super().__init__()
        if len(grid_shape) != 2:
            msg = (
                f"Need a regular (nlat, nlon) grid, got grid_shape={tuple(grid_shape)}."
            )
            raise ValueError(msg)
        self.nlat, self.nlon = (int(size) for size in grid_shape)
        grid = torch_harmonics.as_grid(grid_type, nlat=self.nlat, nlon=self.nlon)
        # as_grid is annotated to return PointSetS2. The regular grids it builds
        # are GridS2, the type of the transform.
        self.sht = torch_harmonics.RealSHT(
            grid,  # pyright: ignore[reportArgumentType]
            lmax=lmax,
            mmax=lmax,
            norm="ortho",
        )

    def forward(self, tensor: FieldTensor, *, n_spatial_dims: int) -> FieldComponents:
        if n_spatial_dims != 1:
            msg = (
                "SphericalHarmonicDecomposition needs fields with one flattened grid "
                f"axis, got n_spatial_dims={n_spatial_dims}."
            )
            raise ValueError(msg)
        with torch.autocast(device_type=tensor.device.type, enabled=False):
            fields = rearrange(
                tensor.float(),
                "b t (lat lon) c ... -> b t c ... lat lon",
                lat=self.nlat,
            )
            coefficients = self.sht(fields)
        return {
            "spherical_harmonics": rearrange(
                coefficients, "b t c ... l m -> b t l m c ..."
            )
        }


class ParsevalWeightedLoss(nn.Module):
    """Sum a per-coefficient score over the spherical harmonic coefficients.

    ``loss`` returns one score per coefficient of ``SphericalHarmonicDecomposition``,
    ``(B, T, L, M, C)``, as a loss built with ``reduction="none"``. The orders
    ``m > 0`` of a real field stand for ``m`` and ``-m``, so they count twice, and
    every weight is divided by ``4 pi``, so that for the squared error the sum is
    the mean squared error over the sphere (Parseval). The sum runs over ``(l, m)``
    and the mean over the batch, the time steps and the channels, as in the
    spectral term of FourCastNet 3 (Bonev et al. 2025, App. E.1, eq. 51; NVIDIA/makani
    ``makani/losses/base_loss.py``, d239c91, L450-455).

    Args:
        loss: Per-coefficient score of predicted and target coefficients, unreduced.
    """

    def __init__(self, loss: nn.Module) -> None:
        super().__init__()
        self.loss = loss

    def forward(self, preds: Tensor, targets: Tensor) -> Tensor:
        score = self.loss(preds, targets)
        order_weights = torch.full(
            (score.shape[3], 1),
            2 / (4 * math.pi),
            dtype=score.dtype,
            device=score.device,
        )
        order_weights[0] = 1 / (4 * math.pi)
        return torch.sum(score * order_weights, dim=(2, 3)).mean()
