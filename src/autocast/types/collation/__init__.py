from collections.abc import Sequence

import torch

from autocast.types.batch import (
    AbstractBatch,
    AbstractSample,
    Batch,
    EncodedBatch,
    EncodedSample,
    SphericalBatch,
    SphericalSample,
)
from autocast.types.types import Tensor


def collate_batches(samples: Sequence[AbstractSample]) -> AbstractBatch:
    """Stack a sequence of `Batch` instances along the batch dimension.

    Samples on a grid on the sphere give a `SphericalBatch` on that grid. Samples on
    grids that differ in name or shape, or spherical samples mixed with plain ones,
    raise `ValueError`.
    """
    # TODO: each sample type could define how it builds a batch, so that the
    # collator only needs to know about AbstractSample (follow-up PR).
    if len(samples) == 0:
        msg = "collate_batches expects at least one sample"
        raise ValueError(msg)

    # The grid of each sample: its name and shape on the sphere, None for plain ones.
    grids = {
        (sample.grid_type, sample.grid_shape)
        if isinstance(sample, SphericalSample)
        else None
        for sample in samples
    }
    if len(grids) > 1:
        names = sorted(str(grid) for grid in grids)
        msg = f"collate_batches got samples on different grids: {names}"
        raise ValueError(msg)
    (grid,) = grids

    def _stack_optional(getter: str) -> Tensor | None:
        values = [getattr(sample, getter) for sample in samples]
        if all(v is None for v in values):
            return None
        if any(v is None for v in values):
            msg = f"Field '{getter}' is inconsistently None across samples"
            raise ValueError(msg)
        return torch.stack(values, dim=0)  # type: ignore[arg-type]

    input_fields = torch.stack([sample.input_fields for sample in samples], dim=0)
    output_fields = torch.stack([sample.output_fields for sample in samples], dim=0)
    constant_scalars = _stack_optional("constant_scalars")
    constant_fields = _stack_optional("constant_fields")
    boundary_conditions = _stack_optional("boundary_conditions")

    if grid is not None:
        return SphericalBatch(
            input_fields=input_fields,
            output_fields=output_fields,
            constant_scalars=constant_scalars,
            constant_fields=constant_fields,
            boundary_conditions=boundary_conditions,
            grid_type=grid[0],
            grid_shape=grid[1],
        )
    return Batch(
        input_fields=input_fields,
        output_fields=output_fields,
        constant_scalars=constant_scalars,
        constant_fields=constant_fields,
        boundary_conditions=boundary_conditions,
    )


def collate_encoded_samples(samples: Sequence[EncodedSample]) -> EncodedBatch:
    """Stack a sequence of `EncodedSample` instances along the batch dimension."""
    if len(samples) == 0:
        msg = "collate_encoded_samples expects at least one sample"
        raise ValueError(msg)

    def _stack_optional(getter: str) -> Tensor | None:
        values = [getattr(sample, getter) for sample in samples]
        if all(v is None for v in values):
            return None
        if any(v is None for v in values):
            msg = f"Field '{getter}' is inconsistently None across samples"
            raise ValueError(msg)
        return torch.stack(values, dim=0)  # type: ignore[arg-type]

    encoded_inputs = torch.stack([sample.encoded_inputs for sample in samples], dim=0)
    encoded_output_fields = torch.stack(
        [sample.encoded_output_fields for sample in samples], dim=0
    )
    global_cond = _stack_optional("global_cond")

    # Merge encoded_info dicts
    encoded_info: dict[str, Tensor] = {}
    first_info = samples[0].encoded_info
    for key in first_info:
        values = [sample.encoded_info.get(key) for sample in samples]
        if all(v is not None for v in values):
            encoded_info[key] = torch.stack(values, dim=0)  # type: ignore[arg-type]

    return EncodedBatch(
        encoded_inputs=encoded_inputs,
        encoded_output_fields=encoded_output_fields,
        global_cond=global_cond,
        encoded_info=encoded_info,
    )
