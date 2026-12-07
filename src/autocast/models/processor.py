from abc import ABC
from collections.abc import Sequence
from typing import Any

import lightning as L
import torch
from omegaconf import DictConfig
from the_well.data.normalization import ZScoreNormalization
from torch import nn
from torchmetrics import Metric

from autocast.metrics.utils import MetricsMixin
from autocast.models.denorm_mixin import DenormMixin
from autocast.models.optimizer_mixin import OptimizerMixin
from autocast.nn.noise.noise_injector import NoiseInjector
from autocast.processors.base import Processor
from autocast.processors.rollout import RolloutMixin
from autocast.types import EncodedBatch, Tensor, TensorBNC


class ProcessorModel(
    DenormMixin,
    OptimizerMixin,
    RolloutMixin[EncodedBatch],
    ABC,
    L.LightningModule,
    MetricsMixin,
):
    """Processor Base Class.

    ``train_loss_log_every_n_steps`` controls loss synchronization frequency;
    set it to the trainer's logging interval to avoid unused reductions. Its
    default of one preserves every-batch logging. The cadence follows optimizer
    updates across epochs/resumes; accumulated microbatches share an update.

    ``train_metrics_every_n_steps`` subsamples training metrics only. Skipping
    stochastic metric predictions can change the RNG sequence and the training
    trajectory at a fixed seed; the objective and validation remain unchanged.
    """

    processor: Processor
    optimizer_config: DictConfig | dict[str, Any] | None

    def __init__(
        self,
        processor: Processor,
        stride: int = 1,
        loss_func: nn.Module | None = None,
        optimizer_config: DictConfig | dict[str, Any] | None = None,
        train_metrics: Sequence[Metric] | None = [],
        val_metrics: Sequence[Metric] | None = None,
        test_metrics: Sequence[Metric] | None = None,
        noise_injector: NoiseInjector | None = None,
        norm: ZScoreNormalization | None = None,
        train_loss_log_every_n_steps: int = 1,
        train_metrics_every_n_steps: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if (
            not isinstance(train_loss_log_every_n_steps, int)
            or isinstance(train_loss_log_every_n_steps, bool)
            or train_loss_log_every_n_steps < 1
        ):
            msg = "train_loss_log_every_n_steps must be a positive integer."
            raise ValueError(msg)
        self.train_loss_log_every_n_steps = train_loss_log_every_n_steps
        if (
            type(train_metrics_every_n_steps) is not int
            or train_metrics_every_n_steps < 1
        ):
            msg = "train_metrics_every_n_steps must be a positive integer."
            raise ValueError(msg)
        self.train_metrics_every_n_steps = train_metrics_every_n_steps
        self.processor = processor  # Register nn.Module parameters
        self.stride = stride
        # Honor an explicit None so processors that own their loss in
        # processor.loss() (FM, drifting, MSE-cohort) reach the
        # ensemble-loss `is None` fallback. Masking with MSELoss() here
        # defeats the loss_func=null intent set in setup._build_loss_func.
        self.loss_func = loss_func
        self.optimizer_config = optimizer_config
        self.train_metrics = self._build_metrics(train_metrics, "train_")
        self.val_metrics = self._build_metrics(val_metrics, "val_")
        self.test_metrics = self._build_metrics(test_metrics, "test_")
        self.noise_injector = noise_injector
        self.norm = norm
        for key, value in kwargs.items():
            setattr(self, key, value)

    def _apply_input_noise(self, batch: EncodedBatch) -> EncodedBatch:
        """Apply input noise if self.noise_injector is set."""
        if self.noise_injector is not None:
            noisy_input = self.noise_injector(batch.encoded_inputs)
            batch = EncodedBatch(
                encoded_inputs=noisy_input,
                encoded_output_fields=batch.encoded_output_fields,
                global_cond=batch.global_cond,
                encoded_info=batch.encoded_info,
            )
        return batch

    def forward(self, x: TensorBNC, global_cond: Tensor | None) -> TensorBNC:
        return self.processor.map(x, global_cond)

    def loss(self, batch: EncodedBatch) -> Tensor:
        batch = self._apply_input_noise(batch)
        loss = self.processor.loss(batch)
        return loss

    def _log_processor_diagnostics(self, prefix: str, batch_size: int) -> None:
        """Forward processor-internal diagnostics to the logger.

        Mirrors ``EncoderProcessorDecoder._log_processor_diagnostics`` so
        processor-only training (cached-latent path) gets the same
        cohort_spread / force_rms_* visibility as full-stack EPD training.
        """
        diagnostics = getattr(self.processor, "_latest_diagnostics", None)
        if diagnostics:
            # sync_dist=False: per-rank batch-mean diagnostics are fine
            # estimates and avoid a separate all-reduce per key.
            self.log_dict(
                {f"{prefix}/{name}": value for name, value in diagnostics.items()},
                sync_dist=False,
                batch_size=batch_size,
            )

    def training_step(
        self,
        batch: EncodedBatch,
        batch_idx: int,  # noqa: ARG002
    ) -> Tensor:
        loss = self.loss(batch)
        # global_step counts completed updates; this loss belongs to the next.
        # The fallback supports full-model checkpoints saved before this option.
        interval = getattr(self, "train_loss_log_every_n_steps", 1)
        if interval == 1 or (self.global_step + 1) % interval == 0:
            self.log(
                "train_loss",
                loss,
                prog_bar=True,
                sync_dist=True,
                batch_size=batch.encoded_inputs.shape[0],
            )
        self._log_processor_diagnostics("train", batch.encoded_inputs.shape[0])
        metrics_interval = getattr(self, "train_metrics_every_n_steps", 1)
        if (
            self.train_metrics is not None
            and (self.global_step + 1) % metrics_interval == 0
        ):
            y_pred = self._predict_for_metrics(batch)
            y_true = batch.encoded_output_fields
            self._update_and_log_metrics(
                self, self.train_metrics, y_pred, y_true, batch.encoded_inputs.shape[0]
            )
        return loss

    def validation_step(
        self,
        batch: EncodedBatch,
        batch_idx: int,  # noqa: ARG002
    ) -> Tensor:
        loss = self.loss(batch)
        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch.encoded_inputs.shape[0],
        )
        self._log_processor_diagnostics("val", batch.encoded_inputs.shape[0])
        if self.val_metrics is not None:
            y_pred = self._predict_for_metrics(batch)
            y_true = batch.encoded_output_fields
            y_pred = self.denormalize_tensor(y_pred)
            y_true = self.denormalize_tensor(y_true)
            self._update_and_log_metrics(
                self, self.val_metrics, y_pred, y_true, batch.encoded_inputs.shape[0]
            )
        return loss

    def test_step(self, batch: EncodedBatch, batch_idx: int) -> Tensor:  # noqa: ARG002
        loss = self.loss(batch)
        self.log(
            "test_loss",
            loss,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch.encoded_inputs.shape[0],
        )
        self._log_processor_diagnostics("test", batch.encoded_inputs.shape[0])
        if self.test_metrics is not None:
            y_pred = self._predict_for_metrics(batch)
            y_true = batch.encoded_output_fields
            y_pred = self.denormalize_tensor(y_pred)
            y_true = self.denormalize_tensor(y_true)
            self._update_and_log_metrics(
                self, self.test_metrics, y_pred, y_true, batch.encoded_inputs.shape[0]
            )
        return loss

    def _clone_batch(self, batch: EncodedBatch) -> EncodedBatch:
        return EncodedBatch(
            encoded_inputs=batch.encoded_inputs.clone(),
            encoded_output_fields=batch.encoded_output_fields.clone(),
            global_cond=(
                batch.global_cond.clone() if batch.global_cond is not None else None
            ),
            encoded_info={
                key: value.clone() if hasattr(value, "clone") else value
                for key, value in batch.encoded_info.items()
            },
        )

    def _predict(self, batch: EncodedBatch) -> Tensor:
        return self.processor.map(batch.encoded_inputs, batch.global_cond)

    def _predict_for_metrics(self, batch: EncodedBatch) -> Tensor:
        """Prediction path used by training/validation/test metric updates."""
        return self._predict(batch)

    def map(self, x: Tensor, global_cond: Tensor | None) -> Tensor:
        """Map input tensor through the processor."""
        return self.processor.map(x, global_cond)

    def _true_slice(self, batch: EncodedBatch, stride: int) -> tuple[Tensor, bool]:
        if batch.encoded_output_fields.shape[1] >= stride:
            return batch.encoded_output_fields[:, :stride, ...], True
        return batch.encoded_output_fields, False

    def _advance_batch(
        self, batch: EncodedBatch, next_inputs: Tensor, stride: int
    ) -> EncodedBatch:
        # Get the original number of input time steps to maintain consistency
        n_steps_input = batch.encoded_inputs.shape[1]

        # Concatenate remaining inputs with new predictions
        remaining_inputs = batch.encoded_inputs[:, stride:, ...]
        new_predictions = next_inputs[:, :stride, ...]

        if remaining_inputs.shape[1] == 0:
            # No remaining inputs, use most recent n_steps_input from predictions
            combined = new_predictions[:, -n_steps_input:, ...]
        else:
            combined = torch.cat([remaining_inputs, new_predictions], dim=1)
            # Keep only the most recent n_steps_input time steps
            combined = combined[:, -n_steps_input:, ...]

        next_outputs = (
            batch.encoded_output_fields[:, stride:, ...]
            if batch.encoded_output_fields.shape[1] > stride
            else batch.encoded_output_fields[:, 0:0, ...]
        )
        return EncodedBatch(
            encoded_inputs=combined,
            encoded_output_fields=next_outputs,
            global_cond=batch.global_cond,
            encoded_info=batch.encoded_info,
        )


class DiscreteProcessor(Processor, ABC):
    """DiscreteProcessor."""


class FlowBasedGenerativeProcessor(DiscreteProcessor):
    """Flow-based generative processor."""
