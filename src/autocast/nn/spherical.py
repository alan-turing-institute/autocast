"""Backbones on a regular grid on the sphere for the generative processors."""

from collections.abc import Sequence

from torch import nn

from autocast.types import Tensor


class SphericalTemporalBackbone(nn.Module):
    """Spherical backbone conditioned on the diffusion or flow time (placeholder).

    Planned: a spherical network (SFNO or DISCO blocks of torch-harmonics) that
    takes the noisy state ``x_t`` on the grid, the time ``t`` of the diffusion or
    the flow, and the conditioning states, for the flow-matching and diffusion
    processors of AutoCast, as GenCast does on its mesh (Price et al. 2025).
    Backend: PyTorch, torch-harmonics, with the spherical noise of
    ``SphericalDiffusionSource``.

    Args:
        in_channels: Channels per time step of the noisy state.
        out_channels: Channels per time step of the output.
        cond_channels: Channels per time step of the conditioning states.
        n_steps_input: Number of conditioning time steps.
        n_steps_output: Number of output time steps.
        global_cond_channels: Number of global conditioning features.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        cond_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        global_cond_channels: int,
        grid_type: str,
        grid_shape: Sequence[int],
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        cond: Tensor,
        global_cond: Tensor | None = None,
    ) -> Tensor:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)
