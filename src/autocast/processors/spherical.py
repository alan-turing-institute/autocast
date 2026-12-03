"""Processors built on the spherical networks of torch-harmonics.

torch-harmonics ships in the optional "spherical" extra, so it is absent from the
default environment. The processors package does not import this module; Hydra
imports it when a config selects one of these processors.
"""

from collections.abc import Sequence

import torch_harmonics  # pyright: ignore[reportMissingImports]
from einops import rearrange
from torch import nn
from torch_harmonics.examples.models import (  # pyright: ignore[reportMissingImports]
    LocalSphericalNeuralOperator,
    SphericalFourierNeuralOperator,
    SphericalTransformer,
    SphericalUNet,
)

from autocast.nn.noise.source import SourceDistribution
from autocast.processors.base import Processor
from autocast.types import EncodedSphericalBatch, Tensor


class SphericalProcessor(Processor[EncodedSphericalBatch]):
    """Processor that applies a network of torch-harmonics on a regular spherical grid.

    The encoded fields are (B, T, G, C) with the grid flattened to G = nlat * nlon,
    longitude fastest. ``map`` folds time into channels, ``(B, T * C, nlat, nlon)``,
    applies ``self.model`` and unfolds the output time steps. Subclasses build
    ``self.model``. HEALPix grids, with ``grid_shape = (npix,)``, are refused.

    Args:
        n_steps_output: Number of output time steps.
        grid_shape: Shape of the grid, ``(nlat, nlon)``.
        loss_func: Loss of ``loss``. Defaults to MSELoss.
    """

    model: nn.Module

    def __init__(
        self,
        *,
        n_steps_output: int,
        grid_shape: Sequence[int],
        loss_func: nn.Module | None = None,
    ) -> None:
        super().__init__(loss_func=loss_func)
        if len(grid_shape) != 2:
            msg = (
                "Spherical processors need a regular (nlat, nlon) grid, got "
                f"grid_shape={tuple(grid_shape)}; HEALPix is not supported."
            )
            raise ValueError(msg)
        self.n_steps_output = n_steps_output
        self.nlat, self.nlon = (int(size) for size in grid_shape)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)

    def map(self, x: Tensor, global_cond: Tensor | None) -> Tensor:
        _ = global_cond  # The networks of torch-harmonics take no global conditioning
        y = self(rearrange(x, "b t (lat lon) c -> b (t c) lat lon", lat=self.nlat))
        return rearrange(y, "b (t c) lat lon -> b t (lat lon) c", t=self.n_steps_output)

    def loss(self, batch: EncodedSphericalBatch) -> Tensor:
        output = self.map(batch.encoded_inputs, batch.global_cond)
        return self.loss_func(output, batch.encoded_output_fields)


class SFNOProcessor(SphericalProcessor):
    """Spherical Fourier neural operator (Bonev et al. 2023) of torch-harmonics.

    The network lifts the input channels, applies ``num_layers`` spectral blocks on
    an internal grid of ``internal_grid_type`` coarsened by ``scale_factor``, and
    projects back to the grid of the data.

    Args:
        in_channels: Input channels per time step, including appended noise and
            constant fields.
        out_channels: Output channels per time step.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        internal_grid_type: torch-harmonics name of the internal grid.
        scale_factor: Coarsening of the internal grid in latitude and longitude.
        embed_dim: Number of channels inside the network.
        num_layers: Number of spectral blocks.
        activation_function: Activation, "gelu" or "relu".
        encoder_layers: Number of encoder layers of torch-harmonics.
        use_mlp: Whether each block has a pointwise MLP.
        mlp_ratio: Hidden width of the MLPs relative to ``embed_dim``.
        drop_rate: Dropout rate.
        drop_path_rate: Stochastic depth rate.
        normalization_layer: "none", "layer_norm" or "instance_norm".
        hard_thresholding_fraction: Fraction of the degrees kept in the blocks.
        residual_prediction: Whether to add the input to the output.
        pos_embed: Positional embedding of torch-harmonics, or "none".
        bias: Whether the layers have biases.
        loss_func: Loss of ``loss``. Defaults to MSELoss.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        grid_type: str,
        grid_shape: Sequence[int],
        internal_grid_type: str = "legendre-gauss",
        scale_factor: int,
        embed_dim: int,
        num_layers: int,
        activation_function: str = "gelu",
        encoder_layers: int = 1,
        use_mlp: bool = True,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        normalization_layer: str = "none",
        hard_thresholding_fraction: float = 1.0,
        residual_prediction: bool = False,
        pos_embed: str = "none",
        bias: bool = False,
        loss_func: nn.Module | None = None,
    ) -> None:
        super().__init__(
            n_steps_output=n_steps_output, grid_shape=grid_shape, loss_func=loss_func
        )
        self.model = SphericalFourierNeuralOperator(
            grid=torch_harmonics.as_grid(grid_type, nlat=self.nlat, nlon=self.nlon),
            grid_internal=torch_harmonics.as_grid(
                internal_grid_type,
                nlat=self.nlat // scale_factor,
                nlon=self.nlon // scale_factor,
            ),
            in_chans=in_channels * n_steps_input,
            out_chans=out_channels * n_steps_output,
            embed_dim=embed_dim,
            num_layers=num_layers,
            activation_function=activation_function,
            encoder_layers=encoder_layers,
            use_mlp=use_mlp,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            normalization_layer=normalization_layer,
            hard_thresholding_fraction=hard_thresholding_fraction,
            residual_prediction=residual_prediction,
            pos_embed=pos_embed,
            bias=bias,
        )


class LSNOProcessor(SphericalProcessor):
    """Local spherical neural operator of torch-harmonics, in the layout of FCN3.

    A DISCO encoder (Ocampo et al. 2023) maps the grid of the data onto an internal
    grid, ``num_layers`` blocks alternate local DISCO convolutions with a global
    spectral convolution every ``sfno_block_frequency`` blocks (Liu-Schiaffini et
    al. 2024), and a DISCO decoder maps back. FourCastNet 3 (Bonev et al. 2025)
    uses this layout.

    Args:
        in_channels: Input channels per time step, including appended noise and
            constant fields.
        out_channels: Output channels per time step.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        internal_grid_type: torch-harmonics name of the internal grid.
        scale_factor: Coarsening of the internal grid in latitude and longitude.
        embed_dim: Number of channels inside the network.
        num_layers: Number of blocks.
        activation_function: Activation, "gelu" or "relu".
        kernel_shape: Shape of the DISCO filters of the blocks.
        encoder_kernel_shape: Shape of the DISCO filters of the encoder and decoder.
        filter_basis_type: Basis of the DISCO filters.
        use_mlp: Whether each block has a pointwise MLP.
        mlp_ratio: Hidden width of the MLPs relative to ``embed_dim``.
        drop_rate: Dropout rate.
        drop_path_rate: Stochastic depth rate.
        normalization_layer: "none", "layer_norm" or "instance_norm".
        sfno_block_frequency: Every this many blocks, the block is spectral.
        hard_thresholding_fraction: Fraction of the degrees kept in spectral blocks.
        residual_prediction: Whether to add the input to the output; needs equal
            input and output channels.
        pos_embed: Positional embedding of torch-harmonics, or "none".
        upsample_sht: Whether the decoder upsamples with the SHT rather than by
            interpolation.
        bias: Whether the layers have biases.
        loss_func: Loss of ``loss``. Defaults to MSELoss.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        grid_type: str,
        grid_shape: Sequence[int],
        internal_grid_type: str = "legendre-gauss",
        scale_factor: int,
        embed_dim: int,
        num_layers: int,
        activation_function: str = "gelu",
        kernel_shape: Sequence[int] = (3, 3),
        encoder_kernel_shape: Sequence[int] = (3, 3),
        filter_basis_type: str = "harmonic",
        use_mlp: bool = True,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        normalization_layer: str = "none",
        sfno_block_frequency: int = 2,
        hard_thresholding_fraction: float = 1.0,
        residual_prediction: bool = False,
        pos_embed: str = "none",
        upsample_sht: bool = False,
        bias: bool = False,
        loss_func: nn.Module | None = None,
    ) -> None:
        super().__init__(
            n_steps_output=n_steps_output, grid_shape=grid_shape, loss_func=loss_func
        )
        self.model = LocalSphericalNeuralOperator(
            grid=torch_harmonics.as_grid(grid_type, nlat=self.nlat, nlon=self.nlon),
            grid_internal=torch_harmonics.as_grid(
                internal_grid_type,
                nlat=self.nlat // scale_factor,
                nlon=self.nlon // scale_factor,
            ),
            in_chans=in_channels * n_steps_input,
            out_chans=out_channels * n_steps_output,
            embed_dim=embed_dim,
            num_layers=num_layers,
            activation_function=activation_function,
            # torch-harmonics caches the filter basis per kernel shape, so it must be
            # hashable: a tuple, not the list of a Hydra config.
            kernel_shape=tuple(kernel_shape),
            encoder_kernel_shape=tuple(encoder_kernel_shape),
            filter_basis_type=filter_basis_type,
            use_mlp=use_mlp,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            normalization_layer=normalization_layer,
            sfno_block_frequency=sfno_block_frequency,
            hard_thresholding_fraction=hard_thresholding_fraction,
            residual_prediction=residual_prediction,
            pos_embed=pos_embed,
            upsample_sht=upsample_sht,
            bias=bias,
        )


class SphericalUNetProcessor(SphericalProcessor):
    """Spherical U-Net of torch-harmonics, with DISCO convolutions.

    Stage ``i`` applies ``depths[i]`` DISCO convolution blocks (Ocampo et al. 2023)
    with ``embed_dims[i]`` channels and resamples onto a grid coarsened by
    ``2 ** (i + 1)``, the pyramid of the example of torch-harmonics. The upsampling
    stages return to the grid of the data and concatenate the skip connections.
    Liu-Schiaffini et al. (2024, Tab. 4) report this U-Net as a spherical baseline.

    Args:
        in_channels: Input channels per time step, including appended noise and
            constant fields.
        out_channels: Output channels per time step.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        internal_grid_type: torch-harmonics name of the grids of the stages.
        embed_dims: Number of channels of each stage.
        depths: Number of DISCO convolution blocks of each stage.
        activation_function: Activation, "relu" or "gelu".
        kernel_shape: Shape of the DISCO filters.
        filter_basis_type: Basis of the DISCO filters.
        transform_skip: Whether each block applies a pointwise convolution to its
            residual connection when the channels match.
        drop_conv_rate: Dropout rate after each DISCO convolution.
        drop_path_rate: Stochastic depth rate of the last stage, which increases
            linearly from zero at the first stage.
        drop_dense_rate: Dropout rate after the pointwise convolution of the
            residual connections.
        downsampling_mode: "bilinear" or "conv".
        upsampling_mode: "bilinear" or "conv".
        loss_func: Loss of ``loss``. Defaults to MSELoss.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        grid_type: str,
        grid_shape: Sequence[int],
        internal_grid_type: str = "legendre-gauss",
        embed_dims: Sequence[int],
        depths: Sequence[int],
        activation_function: str = "relu",
        kernel_shape: Sequence[int] = (3, 3),
        filter_basis_type: str = "harmonic",
        transform_skip: bool = False,
        drop_conv_rate: float = 0.1,
        drop_path_rate: float = 0.1,
        drop_dense_rate: float = 0.5,
        downsampling_mode: str = "bilinear",
        upsampling_mode: str = "bilinear",
        loss_func: nn.Module | None = None,
    ) -> None:
        super().__init__(
            n_steps_output=n_steps_output, grid_shape=grid_shape, loss_func=loss_func
        )
        self.model = SphericalUNet(
            grid=torch_harmonics.as_grid(grid_type, nlat=self.nlat, nlon=self.nlon),
            grids_internal=[
                torch_harmonics.as_grid(
                    internal_grid_type,
                    nlat=self.nlat // 2 ** (stage + 1),
                    nlon=self.nlon // 2 ** (stage + 1),
                )
                for stage in range(len(embed_dims))
            ],
            in_chans=in_channels * n_steps_input,
            out_chans=out_channels * n_steps_output,
            embed_dims=list(embed_dims),
            depths=list(depths),
            activation_function=activation_function,
            # torch-harmonics caches the filter basis per kernel shape, so it must be
            # hashable: a tuple, not the list of a Hydra config.
            kernel_shape=tuple(kernel_shape),
            filter_basis_type=filter_basis_type,
            transform_skip=transform_skip,
            drop_conv_rate=drop_conv_rate,
            drop_path_rate=drop_path_rate,
            drop_dense_rate=drop_dense_rate,
            downsampling_mode=downsampling_mode,
            upsampling_mode=upsampling_mode,
        )


class SphericalTransformerProcessor(SphericalProcessor):
    """Transformer with attention on the sphere, from torch-harmonics.

    A DISCO encoder maps the grid of the data onto an internal grid coarsened by
    ``scale_factor``, ``num_layers`` blocks apply global or neighbourhood attention
    weighted by the quadrature of the sphere, which is approximately rotationally
    equivariant (Bonev et al. 2025b, arXiv 2505.11157), and a DISCO decoder maps
    back to the grid of the data.

    Args:
        in_channels: Input channels per time step, including appended noise and
            constant fields.
        out_channels: Output channels per time step.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        internal_grid_type: torch-harmonics name of the internal grid.
        scale_factor: Coarsening of the internal grid in latitude and longitude.
        embed_dim: Number of channels inside the network.
        num_layers: Number of attention blocks.
        num_heads: Number of attention heads.
        attention_mode: "global" or "neighborhood".
        activation_function: Activation, "gelu" or "relu".
        encoder_kernel_shape: Shape of the DISCO filters of the encoder and decoder.
        filter_basis_type: Basis of the DISCO filters.
        use_mlp: Whether each block has a pointwise MLP.
        mlp_ratio: Hidden width of the MLPs relative to ``embed_dim``.
        drop_rate: Dropout rate.
        drop_path_rate: Stochastic depth rate.
        normalization_layer: "none", "layer_norm" or "instance_norm".
        residual_prediction: Whether to add the input to the output. Needs equal
            input and output channels.
        pos_embed: Positional embedding of torch-harmonics, "spectral",
            "sequence", "learnable lat", "learnable latlon" or "none".
        upsample_sht: Whether the decoder upsamples with the SHT rather than by
            interpolation.
        bias: Whether the layers have biases.
        theta_cutoff: Radius of the neighbourhood attention, or None for the
            default of torch-harmonics.
        loss_func: Loss of ``loss``. Defaults to MSELoss.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        grid_type: str,
        grid_shape: Sequence[int],
        internal_grid_type: str = "legendre-gauss",
        scale_factor: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        attention_mode: str,
        activation_function: str = "gelu",
        encoder_kernel_shape: Sequence[int] = (3, 3),
        filter_basis_type: str = "harmonic",
        use_mlp: bool = True,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        normalization_layer: str = "none",
        residual_prediction: bool = False,
        pos_embed: str = "spectral",
        upsample_sht: bool = False,
        bias: bool = False,
        theta_cutoff: float | None = None,
        loss_func: nn.Module | None = None,
    ) -> None:
        super().__init__(
            n_steps_output=n_steps_output, grid_shape=grid_shape, loss_func=loss_func
        )
        self.model = SphericalTransformer(
            grid=torch_harmonics.as_grid(grid_type, nlat=self.nlat, nlon=self.nlon),
            grid_internal=torch_harmonics.as_grid(
                internal_grid_type,
                nlat=self.nlat // scale_factor,
                nlon=self.nlon // scale_factor,
            ),
            in_chans=in_channels * n_steps_input,
            out_chans=out_channels * n_steps_output,
            embed_dim=embed_dim,
            num_layers=num_layers,
            activation_function=activation_function,
            encoder_kernel_shape=tuple(encoder_kernel_shape),
            filter_basis_type=filter_basis_type,
            num_heads=num_heads,
            use_mlp=use_mlp,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            normalization_layer=normalization_layer,
            residual_prediction=residual_prediction,
            pos_embed=pos_embed,
            upsample_sht=upsample_sht,
            attention_mode=attention_mode,
            bias=bias,
            theta_cutoff=theta_cutoff,
        )


class SpinSFNOProcessor(SphericalProcessor):
    """Spherical Fourier neural operator for spin fields (placeholder).

    Planned: the spin SFNO of Mulder et al. (2026, arXiv 2611.04389), which maps
    spin-weighted fields with one multiplier per degree and couples the spins on
    the rotation group, so that its convolutions are equivariant to rotations. The
    wind enters as one spin-1 field and the height as a spin-0 field. Backend: JAX,
    s2fft and s2ai (WIP; s2ai is private).

    Args:
        in_channels: Input channels per time step.
        out_channels: Output channels per time step.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        spins: Spin of each input field.
        embed_dim: Number of channels inside the network.
        num_layers: Number of spectral blocks.
        loss_func: Loss of ``loss``.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        grid_type: str,
        grid_shape: Sequence[int],
        spins: Sequence[int],
        embed_dim: int,
        num_layers: int,
        loss_func: nn.Module | None = None,
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)


class SpinDISCOProcessor(SphericalProcessor):
    """Local spherical neural operator with DISCO convolutions of spin fields.

    Placeholder. Planned: DISCO convolutions (Ocampo et al. 2023) of spin-weighted
    fields, in the layout of FourCastNet 3, with the wind as one spin-1 field.
    Backend: JAX, s2fft and s2ai (WIP).

    Args:
        in_channels: Input channels per time step.
        out_channels: Output channels per time step.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        spins: Spin of each input field.
        embed_dim: Number of channels inside the network.
        num_layers: Number of blocks.
        kernel_shape: Shape of the DISCO filters.
        loss_func: Loss of ``loss``.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_steps_input: int,
        n_steps_output: int,
        grid_type: str,
        grid_shape: Sequence[int],
        spins: Sequence[int],
        embed_dim: int,
        num_layers: int,
        kernel_shape: Sequence[int],
        loss_func: nn.Module | None = None,
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)


class SphericalFlowMatchingProcessor(Processor[EncodedSphericalBatch]):
    """Flow matching on a regular grid on the sphere (placeholder).

    Planned: the flow-matching processor of AutoCast for spherical batches, with a
    ``SphericalTemporalBackbone`` as the vector field conditioned on the flow time
    and the spherical noise of ``SphericalDiffusionSource`` as the source
    distribution, the probabilistic baseline of the scoping table of aiphys #251
    (Price et al. 2025). ``FlowMatchingProcessor`` takes Cartesian batches and
    averages the squared velocity error uniformly over the grid points, so the
    spherical processor weights that error by the quadrature of the grid.
    Backend: PyTorch, torch-harmonics.

    Args:
        backbone: Vector field conditioned on the flow time.
        grid_type: torch-harmonics name of the grid of the data.
        grid_shape: Shape of the grid of the data, ``(nlat, nlon)``.
        flow_ode_steps: Number of steps of the integrator of the flow.
        n_steps_output: Number of output time steps.
        n_channels_out: Output channels per time step.
        integrator: "euler", "heun" or "ab3", as in ``FlowMatchingProcessor``.
        source: Source distribution of the flow.
    """

    def __init__(
        self,
        *,
        backbone: nn.Module,
        grid_type: str,
        grid_shape: Sequence[int],
        flow_ode_steps: int = 1,
        n_steps_output: int = 4,
        n_channels_out: int = 1,
        integrator: str = "euler",
        source: SourceDistribution | None = None,
    ) -> None:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def map(self, x: Tensor, global_cond: Tensor | None) -> Tensor:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)

    def loss(self, batch: EncodedSphericalBatch) -> Tensor:
        msg = f"{type(self).__name__} is planned in aiphys #251, not implemented yet."
        raise NotImplementedError(msg)
