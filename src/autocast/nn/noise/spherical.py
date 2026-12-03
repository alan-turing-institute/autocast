"""Noise sources on a regular grid on the sphere, built on torch-harmonics.

torch-harmonics ships in the optional "spherical" extra, so the noise package does
not import this module; Hydra imports it when a config selects the source.
"""

import math
from collections.abc import Sequence

import torch
import torch_harmonics  # pyright: ignore[reportMissingImports]
from einops import rearrange

from autocast.nn.noise.source import SourceDistribution
from autocast.types import Tensor


class SphericalDiffusionSource(SourceDistribution):
    """Gaussian random fields on the sphere from a diffusion process, as in FCN3.

    Each channel is an isotropic Gaussian random field with the angular power
    spectrum ``exp(-kT l (l + 1))``, the stationary state of a diffusion process on
    the sphere, and pointwise standard deviation ``sigma`` at every latitude. The
    spherical harmonic coefficients follow an Ornstein-Uhlenbeck process over the
    frames of a sample, ``eta_t = phi eta_(t-1) + sqrt(1 - phi^2) xi_t`` with
    ``phi = exp(-lambd)``, drawn from the stationary distribution at the first
    frame. FourCastNet 3 (Bonev et al. 2025, App. B.7) feeds 8 such channels to
    its network, after NVIDIA/makani ``DiffusionNoiseS2``
    (``makani/models/noise/processes.py``, d239c91, L719-1061): the amplitude of
    degree ``l`` is ``sigma sqrt(4 pi exp(-kT l(l+1)) / sum_l (2l+1) exp(-kT
    l(l+1)))``, and the orders ``m > 0``, which stand for ``m`` and ``-m``, take
    ``1 / sqrt(2)`` of it.

    The reference is ``(B, T, G, C)`` with the grid flattened to ``G = nlat * nlon``
    and one channel per value of ``kT``. Samples use the global random generator.

    In evaluation mode the process continues across calls, as across the steps of
    an autoregressive rollout in FCN3: the first frame of a call follows the last
    frame of the previous call when the batch matches. ``reset_rollout_state``,
    which the rollout calls at its start, restarts it from the stationary
    distribution. In training mode every call starts from the stationary
    distribution.

    Args:
        grid_type: torch-harmonics name of the grid.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        kT: Correlation scale of each channel, in the units of ``l (l + 1)``.
        sigma: Pointwise standard deviation.
        lambd: Decorrelation per frame, ``phi = exp(-lambd)``.
        lmax: Number of degrees and orders, or None for the default truncation
            of torch-harmonics for the grid.
    """

    amplitudes: Tensor
    state: Tensor | None

    def __init__(
        self,
        *,
        grid_type: str,
        grid_shape: Sequence[int],
        kT: Sequence[float],
        sigma: float = 1.0,
        lambd: float = 1.0,
        lmax: int | None = None,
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
        self.isht = torch_harmonics.InverseRealSHT(
            grid,  # pyright: ignore[reportArgumentType]
            lmax=lmax,
            mmax=lmax,
            norm="ortho",
        )
        self.lambd = lambd
        # Coefficients of the last frame, kept between calls in evaluation mode.
        self.state = None

        degrees = torch.arange(self.isht.lmax, dtype=torch.float64)
        scales = torch.tensor([float(value) for value in kT], dtype=torch.float64)
        spectra = torch.exp(-scales[:, None] * degrees * (degrees + 1))  # (C, L)
        spectra_norm = torch.sum((2 * degrees + 1) * spectra, dim=-1, keepdim=True)
        degree_amplitudes = sigma * torch.sqrt(4 * math.pi * spectra / spectra_norm)
        order_weights = torch.full((self.isht.mmax,), 1 / math.sqrt(2.0))
        order_weights[0] = 1.0
        self.register_buffer(
            "amplitudes",
            (degree_amplitudes[:, :, None] * order_weights).float(),  # (C, L, M)
            persistent=False,
        )

    def reset_rollout_state(self) -> None:
        """Restart the process from the stationary distribution at the next call."""
        self.state = None

    @property
    def correlation(self) -> float:
        """Return the correlation between the coefficients of adjacent frames."""
        return math.exp(-self.lambd)

    def sample_like(self, reference: Tensor) -> Tensor:
        """Draw fields (B, T, G, C) on the grid, correlated over the T frames."""
        batch, steps, n_points, n_channels = reference.shape
        if n_points != self.nlat * self.nlon or n_channels != self.amplitudes.shape[0]:
            msg = (
                f"reference (B, T, G, C) = {tuple(reference.shape)} must have "
                f"G = {self.nlat * self.nlon} and C = {self.amplitudes.shape[0]}, "
                "one channel per kT."
            )
            raise ValueError(msg)
        shape = (batch, steps, *self.amplitudes.shape)
        device = self.amplitudes.device
        innovations = self.amplitudes * torch.complex(
            torch.randn(shape, device=device), torch.randn(shape, device=device)
        )
        innovation_scale = math.sqrt(max(0.0, 1.0 - self.correlation**2))
        first = innovations[:, 0]
        if (
            not self.training
            and self.state is not None
            and self.state.shape == first.shape
        ):
            first = self.correlation * self.state + innovation_scale * first
        coefficients = [first]
        for innovation in innovations[:, 1:].unbind(dim=1):
            coefficients.append(
                self.correlation * coefficients[-1] + innovation_scale * innovation
            )
        self.state = None if self.training else coefficients[-1].detach()
        with torch.autocast(device_type=device.type, enabled=False):
            fields = self.isht(torch.stack(coefficients, dim=1))
        return rearrange(fields, "b t c lat lon -> b t (lat lon) c").to(
            dtype=reference.dtype, device=reference.device
        )
