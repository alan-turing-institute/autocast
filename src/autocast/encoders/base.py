from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import replace
from math import prod
from typing import Generic, TypeVar

import torch
from torch import nn

from autocast.types import Batch, EncodedBatch, EncodedSphericalBatch, SphericalBatch
from autocast.types.batch import AbstractBatch
from autocast.types.types import Tensor, TensorBC, TensorBNC, TensorBTGC

BatchT = TypeVar("BatchT")
BatchTEncoded = TypeVar("BatchTEncoded")
AbstractBatchT = TypeVar("AbstractBatchT", bound=AbstractBatch)


class GenericEncoder(nn.Module, ABC, Generic[BatchT, BatchTEncoded]):
    """Base encoder interface with no assumptions about the batch layout."""

    # Optional batch-chunking knob for the heavy forward pass. Concrete
    # encoders opt in by calling ``self._chunked_apply(fn, x)`` around the
    # flattened-batch compute. Eval pipelines may set this attribute on an
    # instantiated encoder via ``eval.chunk_size``; default ``None`` means
    # no chunking (full batch in one shot).
    chunk_size: int | None = None

    def _chunked_apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``fn`` to ``x`` in chunks along the leading batch dim.

        Numerically identical to ``fn(x)`` when ``chunk_size`` is unset or the
        input already fits. Used to cap activation memory on large-resolution
        + ensemble batches without changing the math (per-sample-independent
        ops only).
        """
        chunk_size = self.chunk_size
        if chunk_size is None or chunk_size <= 0 or x.shape[0] <= chunk_size:
            return fn(x)
        return torch.cat(
            [fn(x[i : i + chunk_size]) for i in range(0, x.shape[0], chunk_size)],
            dim=0,
        )

    def preprocess(self, batch: BatchT) -> BatchT:
        """Optionally transform a batch before encoding.

        Subclasses can override to implement pre-encoding steps that still
        return a fully populated batch of the same type. Default is identity.
        """
        return batch

    @abstractmethod
    def encode(self, batch: BatchT) -> TensorBNC | tuple[TensorBNC, Tensor | None]:
        """Return the batched latent tensor or a (latent, conditioning) pair."""

    def encode_cond(self, batch: BatchT) -> Tensor | None:  # noqa: ARG002
        """Return optional global conditioning. The default is no conditioning."""
        return None

    def encode_with_cond(self, batch: BatchT) -> tuple[TensorBNC, Tensor | None]:
        """Use conditioning supplied by `encode`, including an explicit `None`.

        If `encode` returns just the latent, obtain conditioning from `encode_cond`.
        """
        encoded = self.encode(batch)
        if isinstance(encoded, tuple):
            return encoded
        return encoded, self.encode_cond(batch)

    @abstractmethod
    def encode_batch(
        self, batch: BatchT, encoded_info: dict | None = None
    ) -> BatchTEncoded:
        """Encode a batch with any metadata supported by the subclass."""

    def forward(self, batch: BatchT) -> TensorBNC | tuple[TensorBNC, Tensor | None]:
        return self.encode(batch)


def _encode_field_conditioning(batch: AbstractBatch) -> TensorBC | None:
    scalars = batch.constant_scalars
    if batch.boundary_conditions is None:
        return scalars
    boundary = batch.boundary_conditions.flatten(start_dim=1)
    return boundary if scalars is None else torch.cat([scalars, boundary], dim=1)


def _encode_batch_fields(
    encoder: GenericEncoder[AbstractBatchT, BatchTEncoded], batch: AbstractBatchT
) -> tuple[Tensor, Tensor, Tensor | None]:
    encoded_inputs, global_cond = encoder.encode_with_cond(batch)
    # Apply the same encoder to the targets without aliasing the raw targets.
    output_batch = replace(batch, input_fields=batch.output_fields.clone())
    encoded_outputs = encoder.encode(output_batch)
    if isinstance(encoded_outputs, tuple):
        encoded_outputs = encoded_outputs[0]
    return encoded_inputs, encoded_outputs, global_cond


class Encoder(GenericEncoder[Batch, EncodedBatch]):
    """Base encoder for Cartesian batches."""

    encoder_model: nn.Module
    channel_axis: int
    latent_channels: int
    outputs_time_channel_concat: bool = False

    @abstractmethod
    def encode(self, batch: Batch) -> TensorBNC:
        """Encode the input fields into the latent space."""

    def encode_with_cond(self, batch: Batch) -> tuple[TensorBNC, Tensor | None]:
        return super().encode_with_cond(batch)

    def encode_batch(
        self, batch: Batch, encoded_info: dict[str, Tensor] | None = None
    ) -> EncodedBatch:
        encoded_inputs, encoded_outputs, global_cond = _encode_batch_fields(self, batch)
        return EncodedBatch(
            encoded_inputs=encoded_inputs,
            encoded_output_fields=encoded_outputs,
            global_cond=global_cond,
            encoded_info=encoded_info or {},
        )


class EncoderWithCond(Encoder):
    """Cartesian encoder with default field conditioning and a tuple `forward`."""

    def encode_cond(self, batch: Batch) -> Tensor | None:
        return _encode_field_conditioning(batch)

    def forward(self, batch: Batch) -> TensorBNC | tuple[TensorBNC, Tensor | None]:
        return self.encode_with_cond(batch)


class SphericalEncoder(GenericEncoder[SphericalBatch, EncodedSphericalBatch]):
    """Base encoder for spherical batches with channels-last latents.

    By default, encoded fields stay on the input grid and have shape (B, T, G, C).
    Encoders that change the grid must override `encode_batch` to provide the
    new grid metadata.
    """

    channel_axis: int = -1

    @abstractmethod
    def encode(
        self, batch: SphericalBatch
    ) -> TensorBTGC | tuple[TensorBTGC, Tensor | None]:
        """Encode the spherical fields into channels-last latents."""

    def encode_with_cond(
        self, batch: SphericalBatch
    ) -> tuple[TensorBTGC, Tensor | None]:
        return super().encode_with_cond(batch)

    def forward(
        self, batch: SphericalBatch
    ) -> TensorBTGC | tuple[TensorBTGC, Tensor | None]:
        return self.encode(batch)

    def encode_cond(self, batch: SphericalBatch) -> Tensor | None:
        return _encode_field_conditioning(batch)

    def encode_batch(
        self, batch: SphericalBatch, encoded_info: dict[str, Tensor] | None = None
    ) -> EncodedSphericalBatch:
        encoded_inputs, encoded_outputs, global_cond = _encode_batch_fields(self, batch)
        grid_size = prod(batch.grid_shape)
        for name, latent in (("inputs", encoded_inputs), ("targets", encoded_outputs)):
            if latent.ndim != 4 or latent.shape[-2] != grid_size:
                msg = (
                    f"Encoded {name} must have shape (B, T, {grid_size}, C) on grid "
                    f"{batch.grid_shape}, got {tuple(latent.shape)}. Encoders that "
                    "change the grid must override encode_batch."
                )
                raise ValueError(msg)
        return EncodedSphericalBatch(
            encoded_inputs=encoded_inputs,
            encoded_output_fields=encoded_outputs,
            global_cond=global_cond,
            encoded_info=encoded_info or {},
            grid_type=batch.grid_type,
            grid_shape=batch.grid_shape,
        )
