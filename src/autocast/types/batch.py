from collections.abc import Hashable
from dataclasses import dataclass, field, replace
from typing import Self, TypeVar

import torch

from autocast.types.grid import GridType
from autocast.types.types import (
    Tensor,
    TensorBC,
    TensorBGC,
    TensorBNC,
    TensorBSC,
    TensorBTGC,
    TensorBTSC,
    TensorC,
    TensorGC,
    TensorNC,
    TensorS,
    TensorSC,
    TensorTGC,
    TensorTSC,
)

# Generic batch type variable
BatchT = TypeVar("BatchT")


def _pin_memory_if_available(tensor: Tensor) -> Tensor:
    if not torch.cuda.is_available():
        return tensor
    return tensor.pin_memory()


def _check_spherical(grid_type: GridType) -> None:
    if grid_type == GridType.CARTESIAN:
        msg = (
            "Spherical samples and batches need a grid on the sphere, "
            f"got {GridType.CARTESIAN!r}."
        )
        raise ValueError(msg)


@dataclass
class AbstractSample:
    """Fields shared by the samples of every grid."""

    input_fields: Tensor
    output_fields: Tensor
    constant_scalars: TensorC | None
    constant_fields: Tensor | None
    boundary_conditions: TensorS | None

    def collation_key(self) -> Hashable:
        """Identify the batch type and any metadata that must match across samples."""
        return (Batch,)

    def make_batch(
        self,
        *,
        input_fields: Tensor,
        output_fields: Tensor,
        constant_scalars: TensorBC | None,
        constant_fields: Tensor | None,
        boundary_conditions: TensorS | None,
    ) -> "AbstractBatch":
        """Construct a batch from already-stacked sample fields."""
        return Batch(
            input_fields=input_fields,
            output_fields=output_fields,
            constant_scalars=constant_scalars,
            constant_fields=constant_fields,
            boundary_conditions=boundary_conditions,
        )


@dataclass
class Sample(AbstractSample):
    """A batch in input data space."""

    input_fields: TensorTSC
    output_fields: TensorTSC
    constant_fields: TensorSC | None


@dataclass
class SphericalSample(AbstractSample):
    """A sample whose fields lie on the grid on the sphere named by ``grid_type``.

    The grid is flattened to one dimension G, of shape ``grid_shape``: ``(nlat,
    nlon)`` on regular grids and ``(npix,)`` on HEALPix.
    """

    input_fields: TensorTGC
    output_fields: TensorTGC
    constant_fields: TensorGC | None
    grid_type: GridType = field(kw_only=True)
    grid_shape: tuple[int, ...] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Refuse the Cartesian grid."""
        _check_spherical(self.grid_type)

    def collation_key(self) -> Hashable:
        return (SphericalBatch, self.grid_type, self.grid_shape)

    def make_batch(
        self,
        *,
        input_fields: Tensor,
        output_fields: Tensor,
        constant_scalars: TensorBC | None,
        constant_fields: Tensor | None,
        boundary_conditions: TensorS | None,
    ) -> "SphericalBatch":
        return SphericalBatch(
            input_fields=input_fields,
            output_fields=output_fields,
            constant_scalars=constant_scalars,
            constant_fields=constant_fields,
            boundary_conditions=boundary_conditions,
            grid_type=self.grid_type,
            grid_shape=self.grid_shape,
        )


@dataclass
class EncodedSample:
    """A batch after being processed by an Encoder."""

    encoded_inputs: TensorBNC
    encoded_output_fields: TensorBNC
    global_cond: TensorNC | None
    encoded_info: dict[str, Tensor]


@dataclass
class AbstractBatch:
    """Fields and operations shared by the batches of every grid."""

    input_fields: Tensor
    output_fields: Tensor
    constant_scalars: TensorBC | None
    constant_fields: Tensor | None
    boundary_conditions: TensorS | None = None

    def repeat(self, m: int) -> Self:
        """Repeat batch members.

        This interleaves the batch dimension by repeating each sample m times.

        For example, for m=3, a batch with samples
        0, 1, 2, ...
        becomes
        0, 0, 0, 1, 1, 1, 2, 2, 2, ...
        """
        return replace(
            self,
            input_fields=self.input_fields.repeat_interleave(m, dim=0),
            output_fields=self.output_fields.repeat_interleave(m, dim=0),
            constant_scalars=(
                self.constant_scalars.repeat_interleave(m, dim=0)
                if self.constant_scalars is not None
                else None
            ),
            constant_fields=(
                self.constant_fields.repeat_interleave(m, dim=0)
                if self.constant_fields is not None
                else None
            ),
            boundary_conditions=(
                self.boundary_conditions.repeat_interleave(m, dim=0)
                if self.boundary_conditions is not None
                else None
            ),
        )

    def to(self, device: torch.device | str) -> Self:
        """Move batch to device."""
        return replace(
            self,
            input_fields=self.input_fields.to(device),
            output_fields=self.output_fields.to(device),
            constant_scalars=(
                self.constant_scalars.to(device)
                if self.constant_scalars is not None
                else None
            ),
            constant_fields=(
                self.constant_fields.to(device)
                if self.constant_fields is not None
                else None
            ),
            boundary_conditions=(
                self.boundary_conditions.to(device)
                if self.boundary_conditions is not None
                else None
            ),
        )

    def pin_memory(self) -> Self:
        """Pin CPU tensors for faster host-to-device transfer."""
        return replace(
            self,
            input_fields=_pin_memory_if_available(self.input_fields),
            output_fields=_pin_memory_if_available(self.output_fields),
            constant_scalars=(
                _pin_memory_if_available(self.constant_scalars)
                if self.constant_scalars is not None
                else None
            ),
            constant_fields=(
                _pin_memory_if_available(self.constant_fields)
                if self.constant_fields is not None
                else None
            ),
            boundary_conditions=(
                _pin_memory_if_available(self.boundary_conditions)
                if self.boundary_conditions is not None
                else None
            ),
        )


@dataclass
class Batch(AbstractBatch):
    """A batch in input data space."""

    input_fields: TensorBTSC
    output_fields: TensorBTSC
    constant_fields: TensorBSC | None


@dataclass
class SphericalBatch(AbstractBatch):
    """A batch whose fields lie on the grid on the sphere named by ``grid_type``.

    The grid is flattened to one dimension G, of shape ``grid_shape``. ``repeat``,
    ``to`` and ``pin_memory`` return a SphericalBatch on the same grid.
    """

    input_fields: TensorBTGC
    output_fields: TensorBTGC
    constant_fields: TensorBGC | None
    grid_type: GridType = field(kw_only=True)
    grid_shape: tuple[int, ...] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Refuse the Cartesian grid."""
        _check_spherical(self.grid_type)


@dataclass
class AbstractEncodedBatch:
    """Fields and operations shared by the encoded batches of every grid."""

    encoded_inputs: Tensor
    encoded_output_fields: Tensor
    global_cond: TensorBNC | None
    encoded_info: dict[str, Tensor]

    def repeat(self, m: int) -> Self:
        """Repeat batch members.

        This interleaves the batch dimension by repeating each sample m times.

        For example, for m=3, a batch with samples
        0, 1, 2, ...
        becomes
        0, 0, 0, 1, 1, 1, 2, 2, 2, ...

        """
        return replace(
            self,
            encoded_inputs=self.encoded_inputs.repeat_interleave(m, dim=0),
            encoded_output_fields=self.encoded_output_fields.repeat_interleave(
                m, dim=0
            ),
            global_cond=(
                self.global_cond.repeat_interleave(m, dim=0)
                if self.global_cond is not None
                else None
            ),
            encoded_info={
                k: v.repeat_interleave(m, dim=0) for k, v in self.encoded_info.items()
            },
        )

    def to(self, device: torch.device | str) -> Self:
        """Move batch to device."""
        return replace(
            self,
            encoded_inputs=self.encoded_inputs.to(device),
            encoded_output_fields=self.encoded_output_fields.to(device),
            global_cond=(
                self.global_cond.to(device) if self.global_cond is not None else None
            ),
            encoded_info={k: v.to(device) for k, v in self.encoded_info.items()},
        )

    def pin_memory(self) -> Self:
        """Pin CPU tensors for faster host-to-device transfer."""
        return replace(
            self,
            encoded_inputs=_pin_memory_if_available(self.encoded_inputs),
            encoded_output_fields=_pin_memory_if_available(self.encoded_output_fields),
            global_cond=(
                _pin_memory_if_available(self.global_cond)
                if self.global_cond is not None
                else None
            ),
            encoded_info={
                k: _pin_memory_if_available(v) for k, v in self.encoded_info.items()
            },
        )


@dataclass
class EncodedBatch(AbstractEncodedBatch):
    """A batch after being processed by an Encoder."""

    encoded_inputs: TensorBNC
    encoded_output_fields: TensorBNC


# TODO: a shared encode_with_cond API for the Cartesian and spherical encoders
# could simplify the encoders generally (follow-up PR).
@dataclass
class EncodedSphericalBatch(AbstractEncodedBatch):
    """An encoded batch whose fields still lie on the grid named by ``grid_type``.

    Encoders that keep the grid, such as the spherical identity encoder, return it.
    """

    encoded_inputs: TensorBTGC
    encoded_output_fields: TensorBTGC
    grid_type: GridType = field(kw_only=True)
    grid_shape: tuple[int, ...] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Refuse the Cartesian grid."""
        _check_spherical(self.grid_type)
