"""Spherical batch types keep their grid through every batch operation."""

import pytest
import torch

from autocast.types import (
    Batch,
    EncodedBatch,
    EncodedSphericalBatch,
    GridType,
    Sample,
    SphericalBatch,
    SphericalSample,
    collate_batches,
)

SPHERE_GRIDS = [grid for grid in GridType if grid is not GridType.CARTESIAN]
GRID_SHAPE = (4, 8)


def _fields(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "input_fields": torch.randn(batch_size, 1, 4, 8, 3),
        "output_fields": torch.randn(batch_size, 2, 4, 8, 3),
        "constant_scalars": torch.randn(batch_size, 2),
        "constant_fields": torch.randn(batch_size, 4, 8, 2),
    }


def _sphere_fields(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Fields with the 4 x 8 grid flattened into one dimension G of 32 points."""
    return {
        "input_fields": torch.randn(batch_size, 1, 32, 3),
        "output_fields": torch.randn(batch_size, 2, 32, 3),
        "constant_scalars": torch.randn(batch_size, 2),
        "constant_fields": torch.randn(batch_size, 32, 2),
    }


def test_grid_names_are_the_torch_harmonics_names():
    torch_harmonics = pytest.importorskip("torch_harmonics")

    assert {grid.value for grid in SPHERE_GRIDS} == set(torch_harmonics.grid_types())


def test_grid_type_is_its_string():
    assert GridType.LEGENDRE_GAUSS == "legendre-gauss"
    assert str(GridType.LEGENDRE_GAUSS) == "legendre-gauss"
    assert GridType("equiangular") is GridType.EQUIANGULAR


@pytest.mark.parametrize("grid", SPHERE_GRIDS)
def test_batch_operations_keep_the_grid(grid, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    batch = SphericalBatch(**_sphere_fields(), grid_type=grid, grid_shape=GRID_SHAPE)

    for result in (batch.to("cpu"), batch.pin_memory(), batch.repeat(3)):
        assert type(result) is SphericalBatch
        assert result.grid_type is grid
        assert result.grid_shape == GRID_SHAPE
    assert batch.repeat(3).input_fields.shape[0] == 6


def test_encoded_batch_operations_keep_the_grid(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    encoded = EncodedSphericalBatch(
        encoded_inputs=torch.randn(2, 1, 32, 3),
        encoded_output_fields=torch.randn(2, 2, 32, 3),
        global_cond=torch.randn(2, 2),
        encoded_info={},
        grid_type=GridType.HEALPIX,
        grid_shape=(32,),
    )

    for result in (encoded.to("cpu"), encoded.pin_memory(), encoded.repeat(2)):
        assert type(result) is EncodedSphericalBatch
        assert result.grid_type is GridType.HEALPIX
        assert result.grid_shape == (32,)


def test_plain_batches_stay_plain(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    batch = Batch(**_fields())
    encoded = EncodedBatch(
        encoded_inputs=torch.randn(2, 1, 4, 8, 3),
        encoded_output_fields=torch.randn(2, 2, 4, 8, 3),
        global_cond=None,
        encoded_info={},
    )

    for result in (batch.to("cpu"), batch.pin_memory(), batch.repeat(2)):
        assert type(result) is Batch
    for result in (encoded.to("cpu"), encoded.pin_memory(), encoded.repeat(2)):
        assert type(result) is EncodedBatch


def test_collate_batches_uses_the_sample_hooks():
    class CustomBatch(Batch):
        pass

    class CustomSample(Sample):
        def collation_key(self):
            return (CustomBatch,)

        def make_batch(self, **fields):
            return CustomBatch(**fields)

    fields = {name: tensor[0] for name, tensor in _fields().items()}
    sample = CustomSample(**fields, boundary_conditions=None)
    batch = collate_batches([sample, sample])

    assert type(batch) is CustomBatch
    torch.testing.assert_close(
        batch.input_fields, torch.stack([sample.input_fields, sample.input_fields])
    )

    with pytest.raises(ValueError, match="different grids or batch types"):
        collate_batches([sample, Sample(**fields, boundary_conditions=None)])


def test_spherical_types_are_not_the_cartesian_types():
    assert not issubclass(SphericalSample, Sample)
    assert not issubclass(SphericalBatch, Batch)
    assert not issubclass(EncodedSphericalBatch, EncodedBatch)


def test_spherical_types_refuse_the_cartesian_grid():
    sample_fields = {
        "input_fields": torch.randn(1, 32, 3),
        "output_fields": torch.randn(1, 32, 3),
        "constant_scalars": None,
        "constant_fields": None,
        "boundary_conditions": None,
    }

    with pytest.raises(ValueError, match="grid on the sphere"):
        SphericalSample(
            **sample_fields, grid_type=GridType.CARTESIAN, grid_shape=GRID_SHAPE
        )
    with pytest.raises(ValueError, match="grid on the sphere"):
        SphericalBatch(
            **_sphere_fields(), grid_type=GridType.CARTESIAN, grid_shape=GRID_SHAPE
        )
