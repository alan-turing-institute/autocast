"""Spatial ViT with optional temporal preprocessing before channel bundling."""

from collections.abc import Sequence
from functools import partial

from azula.nn.vit import ViT
from einops.layers.torch import Rearrange
from torch import nn

from autocast.nn.base import TemporalBackboneBase
from autocast.nn.graph_vit import (
    GraphAttentionBackend,
    PeriodicGraphViT,
    validate_graph_attention_backend,
)


class SpatialViTBackbone(TemporalBackboneBase):
    """Azula ViT with spatial tokens and optional temporal preprocessing.

    Accepts (B, T, W, H, C) fields. ``temporal_method`` optionally processes
    the field and context timelines separately before bundling frames into
    channels. Transformer blocks then attend over spatial patches; temporal
    attention is preprocessing, not interleaved with the transformer blocks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_channels: int,
        n_steps_output: int,
        n_steps_input: int,
        global_cond_channels: int | None,
        include_global_cond: bool,
        mod_features: int = 256,
        hid_channels: int = 768,
        hid_blocks: int = 12,
        attention_heads: int = 12,
        patch_size: int | Sequence[int] = 4,
        spatial: int = 2,
        temporal_method: str = "none",
        temporal_attention_heads: int = 8,
        temporal_attention_hidden_dim: int = 64,
        # TCN parameters
        tcn_kernel_size: int = 3,
        tcn_num_layers: int = 2,
        # ViT parameters
        dropout: float = 0.0,
        ffn_factor: int = 4,
        checkpointing: bool = False,
        use_precomputed_modulation: bool = False,
        unpatch_size: int | Sequence[int] | None = None,
        qk_norm: bool = True,
        rope: bool = False,
        rpb: bool = True,
        window_size: int | Sequence[int] | None = None,
        include_time_embedding: bool = True,
        spatial_modulation: bool = False,
        graph_hops: int | None = None,
        graph_attention_backend: GraphAttentionBackend = "masked",
        compile_vit: bool = False,
    ):
        """Initialize the spatial ViT backbone.

        Args:
            in_channels: Number of input channels per timestep
            out_channels: Number of output channels per timestep
            cond_channels: Number of conditioning channels per timestep
            n_steps_output: Number of output timesteps to predict
            n_steps_input: Number of input timesteps for conditioning
            mod_features: Dimension for time embedding (diffusion timestep)
            global_cond_channels: Dimension for optional conditioning/modulation
            include_global_cond: Whether to include global conditioning
            hid_channels: Hidden dimension for ViT transformer
            hid_blocks: Number of transformer blocks
            attention_heads: Number of attention heads in ViT
            patch_size: Size of patches for ViT
            unpatch_size: Optional output unpatch size for ViT
            spatial: Spatial dimensionality (2 for 2D)
            temporal_method: Method for temporal processing. Options:
                - "attention": Multi-head self-attention over time
                - "tcn": Temporal convolutional network
                - "none": No temporal processing (identity)
            temporal_attention_heads: Number of heads for attention methods
            temporal_attention_hidden_dim: Hidden dimension for attention methods
            tcn_kernel_size: Kernel size for TCN
            tcn_num_layers: Number of TCN layers
            dropout: Dropout rate in ViT blocks
            ffn_factor: Feedforward network expansion factor in ViT blocks
            qk_norm: Whether to normalize attention queries and keys
            rope: Whether to use rotary positional embeddings in attention
            rpb: Whether to use relative positional bias in attention
            window_size: Local attention window size. Only None is supported by
                the installed Azula ViT used here.
            checkpointing: Whether to use gradient checkpointing in ViT
            use_precomputed_modulation: Forwarded to the base; when True the
                caller supplies precomputed modulation vectors as ``t``.
            include_time_embedding: Forwarded to the base; when False the
                time-embedding module is not registered and ``t=None`` is
                accepted at forward time (one-step processors).
            spatial_modulation: Whether AdaLN receives one vector per patch token.
            graph_hops: Optional maximum attention distance in periodic 2D grid hops.
            graph_attention_backend: How to evaluate attention over the graph.
            compile_vit: Compile the inner ViT after a real eager training forward.
                Validation/inference remain eager.
        """
        if window_size is not None:
            msg = (
                "SpatialViTBackbone does not support non-null window_size with "
                "the installed Azula ViT. Use window_size=null for global attention."
            )
            raise ValueError(msg)

        # Initialize base class with common parameters
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            cond_channels=cond_channels,
            n_steps_output=n_steps_output,
            n_steps_input=n_steps_input,
            mod_features=mod_features,
            include_global_cond=include_global_cond,
            global_cond_channels=global_cond_channels,
            temporal_method=temporal_method,
            temporal_attention_heads=temporal_attention_heads,
            temporal_attention_hidden_dim=temporal_attention_hidden_dim,
            tcn_kernel_size=tcn_kernel_size,
            tcn_num_layers=tcn_num_layers,
            use_precomputed_modulation=use_precomputed_modulation,
            include_time_embedding=include_time_embedding,
            spatial_modulation=spatial_modulation,
        )

        self.patch_size = patch_size
        self.compile_vit = compile_vit
        if compile_vit and graph_hops is not None:
            msg = "compile_vit currently supports dense spatial or spatiotemporal ViTs."
            raise ValueError(msg)

        # Build ViT backbone
        self.vit = self._build_backbone(
            hid_channels=hid_channels,
            hid_blocks=hid_blocks,
            attention_heads=attention_heads,
            patch_size=patch_size,
            unpatch_size=unpatch_size,
            spatial=spatial,
            ffn_factor=ffn_factor,
            dropout=dropout,
            qk_norm=qk_norm,
            rope=rope,
            rpb=rpb,
            checkpointing=checkpointing,
            graph_hops=graph_hops,
            graph_attention_backend=graph_attention_backend,
        )
        if spatial_modulation:
            for block in self.vit.get_submodule("blocks").children():
                # Azula 0.7 inserts a singleton token axis for global AdaLN.
                # Replace only that parameter-free reshape: local vectors keep
                # their token axis, with identical weights and checkpoint keys.
                ada_zero = block.get_submodule("ada_zero")
                if not isinstance(ada_zero, nn.Sequential) or not isinstance(
                    ada_zero[-1], Rearrange
                ):
                    msg = "Installed Azula has an unsupported AdaLN module layout."
                    raise RuntimeError(msg)
                ada_zero[-1] = Rearrange("b tokens (n c) -> n b tokens c", n=3)

    @property
    def backbone(self) -> nn.Module:
        """Return the ViT backbone."""
        return self.vit

    def _build_backbone(
        self,
        *,
        graph_hops: int | None = None,
        graph_attention_backend: GraphAttentionBackend = "masked",
        **kwargs,
    ) -> nn.Module:
        """Build the ViT backbone.

        Args:
            graph_hops: When set, restrict attention to this many periodic grid hops.
            graph_attention_backend: How to evaluate attention over the graph.
            **kwargs: Keyword arguments including:
                - hid_channels: Hidden dimension for ViT transformer
                - hid_blocks: Number of transformer blocks
                - attention_heads: Number of attention heads in ViT
                - patch_size: Size of patches for ViT
                - unpatch_size: Optional output unpatch size for ViT
                - spatial: Spatial dimensionality (2 for 2D)
                - ffn_factor: The channel factor in the FFN.
                - dropout: The dropout rate in :math:`[0, 1]`.
                - qk_norm: Whether to normalize attention queries and keys.
                - rope: Whether to use rotary positional embeddings.
                - rpb: Whether to use relative positional bias.
                - checkpointing: Whether to use gradient checkpointing or not.

        Returns:
            ViT module
        """
        if graph_hops is None and graph_attention_backend != "masked":
            validate_graph_attention_backend(graph_attention_backend)
            msg = "Selecting a graph attention backend requires graph_hops."
            raise ValueError(msg)
        build_vit = (
            ViT
            if graph_hops is None
            else partial(
                PeriodicGraphViT,
                graph_hops=graph_hops,
                graph_attention_backend=graph_attention_backend,
            )
        )
        return build_vit(
            in_channels=self.in_channels * self.n_steps_output,
            out_channels=self.out_channels * self.n_steps_output,
            cond_channels=self.cond_channels * self.n_steps_input,
            mod_features=self.mod_features,
            hid_channels=kwargs["hid_channels"],
            hid_blocks=kwargs["hid_blocks"],
            attention_heads=kwargs["attention_heads"],
            patch_size=kwargs["patch_size"],
            unpatch_size=kwargs.get("unpatch_size"),
            spatial=kwargs["spatial"],
            ffn_factor=kwargs.get("ffn_factor", 4),
            dropout=kwargs.get("dropout", 0.0),
            qk_norm=kwargs.get("qk_norm", True),
            rope=kwargs.get("rope", False),
            rpb=kwargs.get("rpb", True),
            checkpointing=kwargs.get("checkpointing", False),
        )


# Preserve existing Hydra targets, imports and serialized class references.
TemporalViTBackbone = SpatialViTBackbone
