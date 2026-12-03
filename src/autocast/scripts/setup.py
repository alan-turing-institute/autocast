"""Setup utilities for AutoCast experiments."""

import inspect
import logging
from pathlib import Path
from typing import Any

import torch
import yaml
from hydra.utils import get_class, instantiate
from lightning import LightningDataModule
from omegaconf import DictConfig, ListConfig, OmegaConf
from the_well.data.normalization import RMSNormalization, ZScoreNormalization
from torch import nn
from torch.utils.data import Dataset

from autocast.data.dataset import TheWell
from autocast.decoders.base import Decoder
from autocast.encoders.base import Encoder, EncoderWithCond
from autocast.encoders.identity import SphericalIdentityEncoder
from autocast.metrics.base import weight_metrics_on_grid
from autocast.models.autoencoder import AE, AELoss
from autocast.models.encoder_decoder import EncoderDecoder
from autocast.models.encoder_processor_decoder import EncoderProcessorDecoder
from autocast.models.encoder_processor_decoder_ensemble import (
    EncoderProcessorDecoderEnsemble,
)
from autocast.models.processor import ProcessorModel
from autocast.models.processor_ensemble import ProcessorModelEnsemble
from autocast.scripts.data import build_datamodule
from autocast.types.batch import (
    AbstractBatch,
    AbstractEncodedBatch,
    EncodedSphericalBatch,
    SphericalBatch,
)

log = logging.getLogger(__name__)


def resolve_auto_params(
    config: DictConfig, input_shape: tuple, output_shape: tuple
) -> DictConfig:
    """Resolve 'auto' values in the configuration using inferred data shapes."""
    data_config = config.get("datamodule")
    if data_config is None:
        return config
    if data_config.get("n_steps_input") == "auto":
        data_config["n_steps_input"] = input_shape[1]
    if data_config.get("n_steps_output") == "auto":
        data_config["n_steps_output"] = output_shape[1]
    if data_config.get("stride") == "auto":
        data_config["stride"] = data_config.get("n_steps_output", output_shape[1])
    if data_config.get("rollout_stride") == "auto":
        data_config["rollout_stride"] = data_config.get("stride")
    return config


def _get_optimizer_config(config: DictConfig) -> DictConfig:
    """Return optimizer config."""
    optimizer_config = config.get("optimizer")
    if optimizer_config is None:
        msg = "Optimizer config is required for training."
        raise ValueError(msg)
    return optimizer_config


def _filter_kwargs_for_target(
    target: str | None, kwargs: dict[str, Any]
) -> dict[str, Any]:
    if target is None:
        return kwargs
    try:
        cls = get_class(target)
    except Exception:
        return kwargs
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return kwargs
    if any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    ):
        return kwargs
    allowed = set(sig.parameters.keys())
    allowed.discard("self")
    return {k: v for k, v in kwargs.items() if k in allowed}


def _set_if_auto(cfg: DictConfig, key: str, value: Any) -> None:
    """Set config key to value if current value is None or 'auto'."""
    if key in cfg and cfg.get(key) in (None, "auto"):
        cfg[key] = value


def set_grid_if_auto(
    config: DictConfig | ListConfig, grid_type: str, grid_shape: list[int]
) -> None:
    """Set every ``grid_type`` and ``grid_shape`` left as auto in a config tree.

    Spherical processors, losses and noise sources take the grid of the data. Their
    configs write it as ``auto``, at any depth (a loss inside a ``WeightedSumLoss``,
    a noise source inside a noise injector), and this function sets it to the grid
    of the example batch. Missing values (``???``) and interpolations are skipped.
    """
    if isinstance(config, DictConfig):
        _set_if_auto(config, "grid_type", grid_type)
        _set_if_auto(config, "grid_shape", grid_shape)
        children = [
            config[key]
            for key in config
            if isinstance(key, str)
            and not OmegaConf.is_missing(config, key)
            and not OmegaConf.is_interpolation(config, key)
        ]
    else:
        children = [
            config[index]
            for index in range(len(config))
            if not OmegaConf.is_missing(config, index)
            and not OmegaConf.is_interpolation(config, index)
        ]
    for child in children:
        if isinstance(child, DictConfig | ListConfig):
            set_grid_if_auto(child, grid_type, grid_shape)


def _get_module_device(module: nn.Module) -> torch.device | None:
    """Return a module's device from its first parameter or buffer.

    Returns None if the module has neither parameters nor buffers.
    """
    first_param = next(module.parameters(), None)
    if first_param is not None:
        return first_param.device

    first_buffer = next(module.buffers(), None)
    if first_buffer is not None:
        return first_buffer.device

    return None


def _resolve_module_device(*modules: nn.Module) -> torch.device:
    """Resolve a device from modules, defaulting to CPU when all are parameterless."""
    for module in modules:
        module_device = _get_module_device(module)
        if module_device is not None:
            return module_device
    return torch.device("cpu")


def _infer_latent_spatial_resolution(
    encoded_example: torch.Tensor,
    encoder: EncoderWithCond | SphericalIdentityEncoder,
) -> tuple[int, ...]:
    """Infer latent spatial resolution from encoder output layout.

    Encoders can output either channels-last latents (e.g. DC: B,T,...,C)
    or channels-first/time-concatenated latents (e.g. PermuteConcat: B,C,...).
    """
    channel_axis = int(getattr(encoder, "channel_axis", -1))
    n_dims = encoded_example.ndim
    if channel_axis < 0:
        channel_axis += n_dims
    if channel_axis < 0 or channel_axis >= n_dims:
        msg = (
            f"Invalid channel_axis={channel_axis} for encoded tensor "
            f"shape={tuple(encoded_example.shape)}"
        )
        raise ValueError(msg)

    has_time_concat = bool(getattr(encoder, "outputs_time_channel_concat", False))
    excluded_axes = {0, channel_axis}  # batch and channels
    if not has_time_concat:
        time_axis = 2 if channel_axis == 1 else 1
        if time_axis < n_dims and time_axis != channel_axis:
            excluded_axes.add(time_axis)

    spatial = tuple(
        int(size)
        for axis, size in enumerate(encoded_example.shape)
        if axis not in excluded_axes
    )
    if not spatial:
        msg = (
            "Could not infer spatial resolution from encoded tensor "
            f"shape={tuple(encoded_example.shape)} and channel_axis={channel_axis}."
        )
        raise ValueError(msg)
    return spatial


def _resolve_processor_temporal_steps(
    encoder: EncoderWithCond | SphericalIdentityEncoder,
    *,
    n_steps_input: int,
    n_steps_output: int,
) -> tuple[int, int]:
    """Resolve processor temporal-step defaults for the given encoder.

    Encoders like PermuteConcat expose ``outputs_time_channel_concat=True``
    and already fold time into channels. For these, processors should run with
    a single effective time token and let decoders handle unfolding.
    """
    if bool(getattr(encoder, "outputs_time_channel_concat", False)):
        return 1, 1
    return n_steps_input, n_steps_output


def _uses_masked_window(processor_config: DictConfig) -> bool:
    target = str(processor_config.get("_target_", ""))
    return target.endswith(
        (
            "FlowMatchingMaskedWindowProcessor",
            "SpatiotemporalViTMaskedWindowProcessor",
        )
    )


def _apply_processor_channel_defaults(
    processor_config: DictConfig | None,
    *,
    in_channels: int,
    out_channels: int,
    n_steps_input: int,
    n_steps_output: int,
    n_channels_out: int,
    global_cond_channels: int | None = None,
    spatial_resolution: tuple[int, ...] | None = None,
) -> None:
    """Apply inferred channel/step defaults to processor and backbone configs."""
    if processor_config is None:
        return

    _set_if_auto(processor_config, "in_channels", in_channels)
    _set_if_auto(processor_config, "out_channels", out_channels)
    _set_if_auto(processor_config, "n_steps_input", n_steps_input)
    _set_if_auto(processor_config, "n_steps_output", n_steps_output)
    _set_if_auto(processor_config, "n_channels_out", n_channels_out)
    _set_if_auto(processor_config, "global_cond_channels", global_cond_channels)
    _set_if_auto(
        processor_config,
        "spatial_resolution",
        list(spatial_resolution) if spatial_resolution is not None else None,
    )

    reference_config = processor_config.get("reference")
    if isinstance(reference_config, DictConfig):
        _set_if_auto(reference_config, "n_steps_output", n_steps_output)

    residual_normalizer_config = processor_config.get("residual_normalizer")
    if residual_normalizer_config is None:
        residual_normalizer_config = processor_config.get("standardizer")
    if isinstance(residual_normalizer_config, DictConfig):
        _set_if_auto(residual_normalizer_config, "n_steps_output", n_steps_output)
        _set_if_auto(residual_normalizer_config, "n_channels", n_channels_out)

    backbone_config = processor_config.get("backbone")
    if backbone_config is None:
        return

    use_masked_window = _uses_masked_window(processor_config)
    backbone_n_steps = (
        n_steps_input + n_steps_output if use_masked_window else n_steps_output
    )
    backbone_cond_steps = backbone_n_steps if use_masked_window else n_steps_input
    backbone_cond_channels = n_channels_out if use_masked_window else in_channels

    # Backbone applies steps multiplier internally, so we pass per-step channels
    _set_if_auto(backbone_config, "in_channels", n_channels_out)  # z has n_channels_out
    _set_if_auto(backbone_config, "out_channels", n_channels_out)
    _set_if_auto(backbone_config, "cond_channels", backbone_cond_channels)
    _set_if_auto(backbone_config, "n_steps_input", backbone_cond_steps)
    _set_if_auto(backbone_config, "n_steps_output", backbone_n_steps)
    if global_cond_channels is not None:
        _set_if_auto(backbone_config, "global_cond_channels", global_cond_channels)
    else:
        _set_if_auto(backbone_config, "global_cond_channels", 0)
        if "include_global_cond" in backbone_config:
            backbone_config.include_global_cond = False


def setup_datamodule(
    config: DictConfig,
) -> tuple[LightningDataModule, DictConfig, dict]:
    """Create the datamodule and infer data shapes."""
    datamodule = build_datamodule(config)

    # Prefer inferring shapes from train split, but gracefully fall back to
    # val/test when train is unavailable (e.g. eval-only datasets).
    batch = None
    split_name = None
    split_attempts: list[tuple[str, str]] = []

    for candidate_split, setup_stage, loader_name in [
        ("train", "fit", "train_dataloader"),
        ("val", "fit", "val_dataloader"),
        ("test", "test", "test_dataloader"),
    ]:
        try:
            datamodule.setup(stage=setup_stage)
            loader_fn = getattr(datamodule, loader_name)
            batch = next(iter(loader_fn()))
            split_name = candidate_split
            break
        except Exception as exc:
            split_attempts.append((candidate_split, str(exc)))

    if batch is None:
        data_path = None
        datamodule_cfg = config.get("datamodule")
        if datamodule_cfg is not None:
            data_path = datamodule_cfg.get("data_path")

        attempts_text = "; ".join(f"{name}={error}" for name, error in split_attempts)
        msg = (
            "Unable to infer data shapes: no readable train/val/test split was "
            f"found for datamodule.data_path={data_path}. "
            "Check that the path exists and contains data for at least one split. "
            f"Attempts: {attempts_text}"
        )
        raise RuntimeError(msg)

    log.info("Inferred data shapes from %s split", split_name)

    if isinstance(batch, AbstractBatch):
        train_inputs = batch.input_fields
        train_outputs = batch.output_fields
        n_constant_scalars = (
            batch.constant_scalars.shape[-1]
            if batch.constant_scalars is not None
            else 0
        )
        n_constant_field_channels = (
            batch.constant_fields.shape[-1] if batch.constant_fields is not None else 0
        )
    elif isinstance(batch, AbstractEncodedBatch):
        train_inputs = batch.encoded_inputs
        train_outputs = batch.encoded_output_fields
        n_constant_scalars = None
        n_constant_field_channels = None
    else:
        raise TypeError(f"Unsupported batch type: {type(batch)}")

    input_shape = train_inputs.shape
    output_shape = train_outputs.shape

    config = resolve_auto_params(config, input_shape, output_shape)
    logic_stats = {
        "channel_count": input_shape[-1],
        "n_steps_input": input_shape[1],
        "n_steps_output": output_shape[1],
        "n_constant_scalars": n_constant_scalars,
        "n_constant_field_channels": n_constant_field_channels,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "example_batch": batch,
    }

    return datamodule, config, logic_stats


def _read_eval_chunk_size(config: DictConfig) -> int | None:
    """Read the optional ``eval.chunk_size`` knob, returning ``None`` if absent.

    Encoders/decoders that opt into chunking via ``_chunked_apply`` honor this
    attribute to cap activation memory on large-resolution + ensemble batches.
    """
    eval_cfg = config.get("eval") if isinstance(config, DictConfig) else None
    if not isinstance(eval_cfg, DictConfig):
        return None
    value = eval_cfg.get("chunk_size")
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _apply_eval_chunk_size(module: nn.Module, config: DictConfig) -> None:
    """Set ``chunk_size`` on an encoder/decoder module if eval.chunk_size is set."""
    chunk_size = _read_eval_chunk_size(config)
    if chunk_size is not None:
        object.__setattr__(module, "chunk_size", chunk_size)


def setup_autoencoder_components(
    config: DictConfig, stats: dict, extra_input_channels: int = 0
) -> tuple[EncoderWithCond | SphericalIdentityEncoder, Decoder]:
    """Build or load the autoencoder (Encoder and Decoder)."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder")
    decoder_config = model_config.get("decoder")

    log.info(
        "Model config before resolving auto channels:\nEncoder: %s\nDecoder: %s",
        encoder_config,
        decoder_config,
    )
    base_channels = stats.get("channel_count")
    input_channels = (
        (base_channels + extra_input_channels)
        if isinstance(base_channels, int) and extra_input_channels
        else base_channels
    )

    # Update auto channel values directly in DictConfig
    if (
        encoder_config
        and isinstance(input_channels, int)
        and "in_channels" in encoder_config
        and encoder_config.get("in_channels") in (None, "auto")
    ):
        # TODO: add more robust approach to inlcuding extra constant channels
        # handling here is specifically for the case when the encoder_config
        # includes `with_constants` - this is currently `PermuteConcat`
        if encoder_config.get("with_constants") and input_channels is not None:
            input_channels += stats.get("n_constant_scalars", 0)
            input_channels += stats.get("n_constant_field_channels", 0)
        # SphericalIdentityEncoder appends the constant fields only.
        if encoder_config.get("with_constant_fields") and input_channels is not None:
            input_channels += stats.get("n_constant_field_channels", 0)
        encoder_config["in_channels"] = input_channels

    # Update n_steps_input for encoders that need it (e.g., PermuteConcat)
    if (
        encoder_config
        and "n_steps_input" in encoder_config
        and encoder_config.get("n_steps_input") in (None, "auto")
    ):
        encoder_config["n_steps_input"] = stats.get("n_steps_input")

    if decoder_config:
        if (
            "out_channels" in decoder_config
            and isinstance(base_channels, int)
            and decoder_config.get("out_channels") in (None, "auto")
        ):
            decoder_config["out_channels"] = base_channels
        if (
            "output_channels" in decoder_config
            and isinstance(base_channels, int)
            and decoder_config.get("output_channels") in (None, "auto")
        ):
            decoder_config["output_channels"] = base_channels

    log.info(
        "Model config after resolving auto channels:\nEncoder: %s\nDecoder: %s",
        encoder_config,
        decoder_config,
    )
    encoder = instantiate(encoder_config)
    _apply_eval_chunk_size(encoder, config)

    if (
        decoder_config
        and "in_channels" in decoder_config
        and decoder_config.get("in_channels") in (None, "auto")
    ):
        if hasattr(encoder, "latent_channels") and isinstance(
            encoder.latent_channels, int
        ):
            decoder_config["in_channels"] = encoder.latent_channels
        else:
            msg = (
                "decoder.in_channels is auto, but encoder latent_channels is not "
                "available."
            )
            raise ValueError(msg)

    decoder = instantiate(decoder_config)
    _apply_eval_chunk_size(decoder, config)
    checkpoint = config.get("autoencoder_checkpoint")

    if checkpoint is None:
        log.info("No autoencoder checkpoint supplied.")
        return encoder, decoder

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    log.info("Loading autoencoder weights from %s", checkpoint_path)
    AE.load_from_checkpoint(
        checkpoint_path=checkpoint_path,
        encoder=encoder,
        decoder=decoder,
        loss_func=AELoss(),
        strict=False,
    )
    return encoder, decoder


def _get_available_dataset(
    datamodule: LightningDataModule,
) -> Any:
    """Reuse the available split's metadata, including eval-only datasets."""
    for name in ("train_dataset", "val_dataset", "test_dataset"):
        dataset = getattr(datamodule, name, None)
        if dataset is not None:
            return dataset
    return None


def setup_autoencoder_model(
    config: DictConfig,
    stats: dict,
    datamodule: LightningDataModule,
) -> AE:
    """Build the full autoencoder model (encoder, decoder, loss)."""
    encoder, decoder = setup_autoencoder_components(config, stats)
    model_config = config.get("model", {})
    loss_config = model_config.get("loss")
    loss = instantiate(loss_config) if loss_config is not None else None
    optimizer_config = _get_optimizer_config(config)
    norm = getattr(_get_available_dataset(datamodule), "norm", None)
    model = AE(
        # AE is typed for EncoderWithCond. The spherical identity encoder has the
        # same encode_with_cond interface.
        encoder=encoder,  # pyright: ignore[reportArgumentType]
        decoder=decoder,
        loss_func=loss,
        optimizer_config=optimizer_config,
        norm=norm,
    )
    return model


def _get_latent_channels(encoder: Encoder | SphericalIdentityEncoder) -> int:
    """Get latent channel count from encoder.

    All encoders must set latent_channels in their __init__.
    """
    if not hasattr(encoder, "latent_channels") or not isinstance(
        encoder.latent_channels, int
    ):
        raise ValueError(
            f"Encoder {type(encoder).__name__} must set latent_channels as an integer "
            "in its __init__ method."
        )
    return encoder.latent_channels


def _get_latent_channels_out(decoder: Decoder) -> int:
    """Get latent channel count from decoder.

    All decoders must set latent_channels in their __init__.
    """
    if not hasattr(decoder, "latent_channels") or not isinstance(
        decoder.latent_channels, int
    ):
        raise ValueError(
            f"Decoder {type(decoder).__name__} must set latent_channels as an integer "
            "in its __init__ method."
        )
    return decoder.latent_channels


def _get_normalized_processor_config(model_config: DictConfig) -> DictConfig | None:
    """Return processor config or None."""
    return model_config.get("processor")


def _build_processor(
    model_config: DictConfig,
    proc_kwargs: dict[str, Any],
    global_cond_channels: int | None = None,
) -> nn.Module:
    """Build processor from config with channel defaults applied."""
    processor_config = _get_normalized_processor_config(model_config)
    _apply_processor_channel_defaults(
        processor_config,
        in_channels=proc_kwargs["in_channels"],
        out_channels=proc_kwargs["out_channels"],
        n_steps_input=proc_kwargs["n_steps_input"],
        n_steps_output=proc_kwargs["n_steps_output"],
        n_channels_out=proc_kwargs["n_channels_out"],
        global_cond_channels=global_cond_channels,
        spatial_resolution=proc_kwargs.get("spatial_resolution"),
    )

    # Keep explicit processor temporal-step settings canonical.
    instantiation_kwargs = dict(proc_kwargs)
    if processor_config is not None:
        for key in ("n_steps_input", "n_steps_output"):
            if key in processor_config and processor_config.get(key) not in (
                None,
                "auto",
            ):
                instantiation_kwargs.pop(key, None)

    target = processor_config.get("_target_") if processor_config else None
    filtered_kwargs = _filter_kwargs_for_target(target, instantiation_kwargs)
    return instantiate(processor_config, **filtered_kwargs)


def _build_loss_func(
    model_config: DictConfig,
    processor: nn.Module | None = None,
) -> nn.Module | None:
    """Build a loss and satisfy explicit processor-binding requirements.

    Returns ``None`` when the config does not name a loss, rather than
    falling back to ``MSELoss``. Processors that own their objective in
    ``processor.loss()`` (flow matching, drifting) are configured with
    ``loss_func: null``; a default here masks that intent and sends them
    down the cross-cutting loss path instead of their own.
    """
    loss_func_config = model_config.get("loss_func")
    if loss_func_config is None:
        return None

    target = loss_func_config.get("_target_")
    loss_kwargs: dict[str, Any] = {}
    loss_cls = get_class(target) if target is not None else None
    if getattr(loss_cls, "requires_processor", False):
        if processor is None:
            msg = f"{target} requires a processor-bound EPD setup."
            raise ValueError(msg)
        loss_kwargs["processor"] = processor

    return instantiate(loss_func_config, **loss_kwargs)


def _resolve_metric_overrides(metric_cfg: Any) -> Any:
    """Instantiate metric config overrides into a metric list.

    Hydra metric configs are often provided as keyed mappings, e.g.
    train_metrics:
      crps:
        _target_: ...CRPS
    The model expects a sequence of metric objects, so we normalise both
    mapping and sequence styles here.
    """
    if metric_cfg is None:
        return None

    if isinstance(metric_cfg, DictConfig):
        if "_target_" in metric_cfg:
            return [instantiate(metric_cfg)]
        return [
            instantiate(metric) if isinstance(metric, DictConfig) else metric
            for metric in metric_cfg.values()
        ]

    if isinstance(metric_cfg, list | tuple):
        return [
            instantiate(metric)
            if isinstance(metric, DictConfig) and "_target_" in metric
            else metric
            for metric in metric_cfg
        ]

    return metric_cfg


def _maybe_add_metric_overrides(
    kwargs: dict[str, Any], model_config: DictConfig
) -> None:
    """Forward explicit metric overrides from model config when present."""
    for key in ("train_metrics", "val_metrics", "test_metrics"):
        if key in model_config:
            kwargs[key] = _resolve_metric_overrides(model_config.get(key))


def setup_processor_model(
    config: DictConfig,
    stats: dict,
    datamodule: LightningDataModule,
) -> ProcessorModel:
    """Set up just the processor model for training on latents."""
    model_config = config.get("model", {})
    if model_config.get("residual_prediction", False):
        msg = (
            "model.residual_prediction requires a full EncoderProcessorDecoder "
            "with decoded state predictions; processor-only latent training and "
            "evaluation do not have a physical persistence baseline."
        )
        raise ValueError(msg)
    example_batch = stats["example_batch"]
    if isinstance(example_batch, EncodedSphericalBatch):
        set_grid_if_auto(
            model_config, example_batch.grid_type.value, list(example_batch.grid_shape)
        )
    noise_injector, extra_input_channels = _resolve_input_noise_injector(model_config)

    global_cond_channels = None
    if hasattr(example_batch, "global_cond") and example_batch.global_cond is not None:
        global_cond_channels = example_batch.global_cond.shape[-1]

    proc_kwargs = {
        "in_channels": stats["channel_count"] + extra_input_channels,
        "out_channels": stats["channel_count"],
        "n_steps_input": stats["n_steps_input"],
        "n_steps_output": stats["n_steps_output"],
        "n_channels_out": stats["channel_count"],
        "spatial_resolution": tuple(stats["input_shape"][2:-1]),
    }
    processor = _build_processor(model_config, proc_kwargs, global_cond_channels)
    loss_func = _build_loss_func(model_config)

    is_ensemble = model_config.get("n_members", 1) > 1
    cls = ProcessorModelEnsemble if is_ensemble else ProcessorModel

    data_config = config.get("datamodule", {})
    optimizer_config = _get_optimizer_config(config)
    norm = getattr(_get_available_dataset(datamodule), "norm", None)
    kwargs = {
        "processor": processor,
        "stride": data_config.get("stride", stats["n_steps_output"]),
        "loss_func": loss_func,
        "optimizer_config": optimizer_config,
        "noise_injector": noise_injector,
        "norm": norm,
        "train_loss_log_every_n_steps": model_config.get(
            "train_loss_log_every_n_steps", 1
        ),
    }
    _maybe_add_metric_overrides(kwargs, model_config)
    if is_ensemble:
        kwargs["n_members"] = model_config.get("n_members")

    model = cls(**kwargs)
    if isinstance(example_batch, EncodedSphericalBatch):
        weight_metrics_on_grid(
            model, example_batch.grid_type.value, example_batch.grid_shape
        )
    return model


def _load_residual_delta_normalizer(
    stats_path: str | Path, dataset: Dataset
) -> ZScoreNormalization | RMSNormalization:
    """Load delta statistics using the dataset's format and field order."""
    well = dataset.well_dataset if isinstance(dataset, TheWell) else None
    # Keep local-file overrides working, and reuse The Well's configured
    # filesystem for remote statistics instead of opening a second connection.
    with (
        well.fs.open(str(stats_path), mode="r")
        if well is not None and not Path(stats_path).is_file()
        else Path(stats_path).open()
    ) as stats_file:
        delta_stats = yaml.safe_load(stats_file)
    if "stats" not in delta_stats and well is not None:
        normalization_type = well.normalization_type or ZScoreNormalization
        return normalization_type(
            delta_stats, well.core_field_names, well.core_constant_field_names
        )
    field_names = delta_stats["core_field_names"]
    channel_idxs = getattr(dataset, "channel_idxs", None)
    if channel_idxs is not None:
        field_names = [field_names[i] for i in channel_idxs]
    return ZScoreNormalization(delta_stats["stats"], field_names, [])


def setup_epd_model(  # noqa: PLR0915
    config: DictConfig,
    stats: dict,
    datamodule: LightningDataModule,
) -> EncoderProcessorDecoder | EncoderProcessorDecoderEnsemble:
    """Orchestrate the creation of the full Encoder-Processor-Decoder model."""
    model_config = config.get("model", {})
    example_batch = stats["example_batch"]
    if isinstance(example_batch, SphericalBatch):
        set_grid_if_auto(
            model_config, example_batch.grid_type.value, list(example_batch.grid_shape)
        )
    noise_injector, extra_input_channels = _resolve_input_noise_injector(model_config)

    encoder, decoder = setup_autoencoder_components(
        config, stats, extra_input_channels=extra_input_channels
    )

    data_config = config.get("datamodule", {})
    freeze_encoder_decoder = bool(
        model_config.get("freeze_encoder_decoder", False)
        or data_config.get("freeze_autoencoder", False)
    )
    if freeze_encoder_decoder:
        for p in encoder.parameters():
            p.requires_grad = False
        for p in decoder.parameters():
            p.requires_grad = False

    latent_channels = _get_latent_channels(encoder)
    latent_channels_out = _get_latent_channels_out(decoder)
    stats["latent_channels"] = latent_channels
    stats["latent_channels_out"] = latent_channels_out
    log.info("Latent channel in count: %s", latent_channels)
    log.info("Latent channel out count: %s", latent_channels_out)

    if isinstance(example_batch, AbstractBatch):
        module_device = _resolve_module_device(encoder, decoder)
        example_batch = example_batch.to(module_device)

    global_cond_channels = None
    if hasattr(encoder, "encode_cond"):
        # The encoder and the example batch come from the same grid.
        cond = encoder.encode_cond(example_batch)  # pyright: ignore[reportArgumentType]
        if cond is not None:
            global_cond_channels = cond.shape[-1]
    log.info(
        (
            "Global cond inference: constant_scalars=%s, "
            "boundary_conditions=%s, "
            "inferred_global_cond_channels=%s",
        ),
        (
            None
            if stats["example_batch"].constant_scalars is None
            else tuple(stats["example_batch"].constant_scalars.shape)
        ),
        (
            None
            if stats["example_batch"].boundary_conditions is None
            else tuple(stats["example_batch"].boundary_conditions.shape)
        ),
        global_cond_channels,
    )

    steps_in = stats["n_steps_input"]
    steps_out = stats["n_steps_output"]
    with torch.no_grad():
        encoded_example, _ = encoder.encode_with_cond(
            example_batch  # pyright: ignore[reportArgumentType]
        )
    latent_spatial_resolution = _infer_latent_spatial_resolution(
        encoded_example, encoder
    )

    proc_n_steps_input, proc_n_steps_output = _resolve_processor_temporal_steps(
        encoder,
        n_steps_input=steps_in,
        n_steps_output=steps_out,
    )

    # TODO: currently "out_channels" and "in_channels" are only used in the config for
    # ViT and FNO, while "n_channels_out" is used in flow_matching and diffusions
    proc_kwargs = {
        "in_channels": latent_channels,
        "out_channels": latent_channels_out,
        "n_channels_out": latent_channels_out,
        "n_steps_input": proc_n_steps_input,
        "n_steps_output": proc_n_steps_output,
        "spatial_resolution": latent_spatial_resolution,
    }
    processor = _build_processor(model_config, proc_kwargs, global_cond_channels)
    loss_func = _build_loss_func(model_config, processor)
    if model_config.get("train_in_latent_space", False) and getattr(
        loss_func,
        "requires_ambient_predictions",
        False,
    ):
        msg = (
            f"{type(loss_func).__name__} requires ambient predictions; "
            "set model.train_in_latent_space=false."
        )
        raise ValueError(msg)

    is_ensemble = model_config.get("n_members", 1) > 1
    cls = EncoderProcessorDecoderEnsemble if is_ensemble else EncoderProcessorDecoder

    optimizer_config = _get_optimizer_config(config)
    dataset = _get_available_dataset(datamodule)
    norm = getattr(dataset, "norm", None)
    delta_norm = None
    delta_stats_path = model_config.get("residual_delta_stats_path")
    if (
        delta_stats_path
        and model_config.get("residual_prediction", False)
        and model_config.get("residual_use_delta_stats", True)
    ):
        delta_norm = _load_residual_delta_normalizer(delta_stats_path, dataset)
    kwargs = {
        # EncoderDecoder is typed for EncoderWithCond. It also holds the spherical
        # identity encoder, which has the same encode_with_cond interface.
        "encoder_decoder": EncoderDecoder(
            encoder,  # pyright: ignore[reportArgumentType]
            decoder,
            optimizer_config=optimizer_config,
        ),
        "processor": processor,
        "train_in_latent_space": model_config.get("train_in_latent_space", False),
        "freeze_encoder_decoder": freeze_encoder_decoder,
        "stride": data_config.get("stride", stats["n_steps_output"]),
        "optimizer_config": optimizer_config,
        "loss_func": loss_func,
        "input_noise_injector": noise_injector,
        "norm": norm,
        "residual_prediction": model_config.get("residual_prediction", False),
        "residual_use_delta_stats": model_config.get("residual_use_delta_stats", True),
        "delta_norm": delta_norm,
    }
    _maybe_add_metric_overrides(kwargs, model_config)
    if is_ensemble:
        kwargs["n_members"] = model_config.get("n_members")

    model = cls(**kwargs)
    if isinstance(example_batch, SphericalBatch):
        weight_metrics_on_grid(
            model, example_batch.grid_type.value, example_batch.grid_shape
        )
    return model


def _resolve_input_noise_injector(model_config: DictConfig) -> tuple[Any | None, int]:
    noise_config = model_config.get("input_noise_injector", None)
    if not noise_config or "_target_" not in noise_config:
        return None, 0

    extra_channels = 0
    if "ConcatenatedNoiseInjector" in str(noise_config.get("_target_")):
        n_channels = noise_config.get("n_channels")
        if n_channels in (None, "auto"):
            msg = (
                "ConcatenatedNoiseInjector requires explicit n_channels in config. "
                "Set input_noise_injector.n_channels to an integer value."
            )
            raise ValueError(msg)
        extra_channels = int(n_channels)

    return instantiate(noise_config), extra_channels
