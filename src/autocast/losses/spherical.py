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


def parseval_order_weights(
    n_orders: int, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Weights of the orders of the real SHT for sums over the sphere, shape (M, 1).

    An order ``m > 0`` of a real field stands for ``m`` and ``-m``, so it counts
    twice, and every weight is divided by ``4 pi``: with them, the sum of the squared
    coefficients is the mean of the squared field over the sphere (Parseval).
    """
    weights = torch.full((n_orders, 1), 2 / (4 * math.pi), dtype=dtype, device=device)
    weights[0] = 1 / (4 * math.pi)
    return weights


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
        order_weights = parseval_order_weights(
            score.shape[3], score.dtype, score.device
        )
        return torch.sum(score * order_weights, dim=(2, 3)).mean()


class AdjustedMSELoss(nn.Module):
    """Adjusted mean squared error of spherical harmonic coefficients.

    The mean squared error over the sphere splits, degree by degree, into the powers
    ``P`` of the two fields and their coherence (Subich et al. 2025, eq. 4). The
    adjusted MSE replaces the geometric mean of the powers by their maximum in the
    coherence term (eq. 6), so that a forecast keeps the power of the scales whose
    position it misses instead of smoothing them:

        (sqrt(P_pred) - sqrt(P_target))^2 + 2 max(P_pred, P_target) (1 - coherence).

    The powers and the cross power sum over the orders with the Parseval weights of
    ``parseval_order_weights``, the powers are clamped at the smallest positive
    number before their square roots, so that the coherence of a degree without
    power is zero, and the loss sums over the degrees and averages over the batch,
    the time steps and the channels, as NVIDIA/makani ``SpectralAMSELoss``
    (``makani/losses/amse_loss.py``, d239c91). The inputs are deterministic
    coefficients ``(B, T, L, M, C)`` of ``SphericalHarmonicDecomposition``.
    """

    def forward(self, preds: Tensor, targets: Tensor) -> Tensor:
        order_weights = parseval_order_weights(
            preds.shape[3], preds.real.dtype, preds.device
        )
        pred_power = torch.sum(order_weights * preds.abs().square(), dim=3)
        target_power = torch.sum(order_weights * targets.abs().square(), dim=3)
        cross_power = torch.sum(
            order_weights * torch.real(preds * targets.conj()), dim=3
        )
        tiny = torch.finfo(pred_power.dtype).tiny
        pred_norm = torch.sqrt(torch.clamp(pred_power, min=tiny))
        target_norm = torch.sqrt(torch.clamp(target_power, min=tiny))
        coherence = cross_power / (pred_norm * target_norm)
        loss = (pred_norm - target_norm) ** 2 + 2 * torch.maximum(
            pred_power, target_power
        ) * (1 - coherence)
        return torch.sum(loss, dim=2).mean()


class MultiScaleCRPSLoss(nn.Module):
    """CRPS summed over scale bands of the field on the sphere (placeholder).

    Planned: the multi-scale CRPS of Lang et al. (2025, arXiv 2506.10868, eq. 2),
    the sum over bands ``i`` of ``zeta_i`` times the CRPS of band ``i``, with bands
    from ordered smoothing operators, here diffusions applied through the
    spherical harmonic transform. The operational AIFS ensemble trains with it
    (Lang et al. 2026, arXiv 2607.19161). Backend: PyTorch, torch-harmonics.

    Args:
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        smoothing_scales: Scale of each smoothing operator.
        band_weights: Weight ``zeta_i`` of each band.
        alpha: Fairness of the CRPS.
    """

    def __init__(
        self,
        grid_type: str,
        grid_shape: Sequence[int],
        smoothing_scales: Sequence[float],
        band_weights: Sequence[float],
        alpha: float,
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def forward(self, preds: Tensor, targets: Tensor) -> Tensor:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)


class SphericalDTCWTDecomposition(FieldDecomposition):
    """Dual-tree complex wavelet bands of a field on the sphere (placeholder).

    Planned: the decomposition of the wavelet loss of Chappell et al. (2026, arXiv
    2610.37325, eqs. 1-5), which compares the power and the coherence of the
    fields in each band and direction of a dual-tree complex wavelet transform,
    built for the sphere instead of a latitude-longitude plane. Backend: to be
    decided.

    Args:
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        n_levels: Number of wavelet levels.
    """

    def __init__(
        self, grid_type: str, grid_shape: Sequence[int], n_levels: int
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def forward(self, tensor: FieldTensor, *, n_spatial_dims: int) -> FieldComponents:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)


class DirectionalWaveletDecomposition(FieldDecomposition):
    """Directional scale-discretised wavelets of s2wav on the sphere (placeholder).

    Planned: the directional wavelet transform of s2wav (Price et al. 2024, arXiv
    2402.01282), one component per scale and direction, to score the power and
    the coherence of each band on the sphere. Backend: JAX, s2wav, which also has
    a PyTorch precomputed transform.

    Args:
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        n_directions: Number of wavelet directions.
        lam: Ratio of the degrees of adjacent wavelet scales.
        j_min: First wavelet scale.
    """

    def __init__(
        self,
        grid_type: str,
        grid_shape: Sequence[int],
        n_directions: int,
        lam: float,
        j_min: int,
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def forward(self, tensor: FieldTensor, *, n_spatial_dims: int) -> FieldComponents:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)


class ScatteringCovarianceLoss(nn.Module):
    """Scattering covariances of each member against the truth (placeholder).

    Planned: the scattering covariances ``S_1`` to ``S_4`` of s2scat (Mousset et al.
    2024, arXiv 2407.07007, eqs. 12-15), built from the s2wav wavelets, which
    describe the structure of vortices and filaments independently of their
    positions. Backend: JAX, s2scat.

    Args:
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        n_directions: Number of wavelet directions.
        j_min: First wavelet scale.
    """

    def __init__(
        self,
        grid_type: str,
        grid_shape: Sequence[int],
        n_directions: int,
        j_min: int,
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def forward(self, preds: Tensor, targets: Tensor) -> Tensor:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)
