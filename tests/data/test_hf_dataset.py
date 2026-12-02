"""SpatioTemporalHFDataset reads parquet trajectories as SpatioTemporalDataset reads
the same tensors.

The trajectories are written to two parquet files of three and two rows, one row per
trajectory: fields (T, G, C) with the grid flattened, constant fields (G, C_const),
constant scalars, grid type and grid shape.
"""

from types import SimpleNamespace

import datasets
import pytest
import torch
from torch.utils.data import DataLoader

from autocast.data.dataset import SpatioTemporalDataset
from autocast.data.hf_dataset import SpatioTemporalHFDataset
from autocast.types import GridType, SphericalBatch, SphericalSample, collate_batches

GRID_SHAPE = (4, 8)
N_POINTS = GRID_SHAPE[0] * GRID_SHAPE[1]
N_FRAMES, N_CHANNELS, N_CONSTANT_CHANNELS, N_SCALARS = 7, 3, 2, 4
ROWS_PER_FILE = (3, 2)
N_TRAJECTORIES = sum(ROWS_PER_FILE)
FEATURES = datasets.Features(
    {
        "fields": datasets.Array3D(shape=(None, N_POINTS, N_CHANNELS), dtype="float32"),
        "constant_fields": datasets.Array2D(
            shape=(N_POINTS, N_CONSTANT_CHANNELS), dtype="float32"
        ),
        "constant_scalars": datasets.List(datasets.Value("float32")),
        "grid_type": datasets.Value("string"),
        "grid_shape": datasets.List(datasets.Value("int32"), length=2),
    }
)


@pytest.fixture
def trajectories() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "data": torch.randn(
            N_TRAJECTORIES, N_FRAMES, *GRID_SHAPE, N_CHANNELS, generator=generator
        ),
        "constant_fields": torch.randn(
            N_TRAJECTORIES, *GRID_SHAPE, N_CONSTANT_CHANNELS, generator=generator
        ),
        "constant_scalars": torch.randn(N_TRAJECTORIES, N_SCALARS, generator=generator),
    }


@pytest.fixture
def parquet_files(tmp_path, trajectories) -> list[str]:
    paths = []
    first = 0
    for index, n_rows in enumerate(ROWS_PER_FILE):
        rows = range(first, first + n_rows)
        path = str(tmp_path / f"shard_{index}.parquet")
        datasets.Dataset.from_dict(
            {
                "fields": [
                    trajectories["data"][row].reshape(N_FRAMES, N_POINTS, -1).numpy()
                    for row in rows
                ],
                "constant_fields": [
                    trajectories["constant_fields"][row].reshape(N_POINTS, -1).numpy()
                    for row in rows
                ],
                "constant_scalars": [
                    trajectories["constant_scalars"][row].numpy() for row in rows
                ],
                "grid_type": ["legendre-gauss"] * n_rows,
                "grid_shape": [list(GRID_SHAPE)] * n_rows,
            },
            features=FEATURES,
        ).to_parquet(path, batch_size=1)
        paths.append(path)
        first += n_rows
    return paths


def assert_same_items(dataset, reference):
    assert len(dataset) == len(reference)
    for index in range(len(reference)):
        item, expected = dataset[index], reference[index]
        assert type(item) is SphericalSample
        assert item.grid_type == expected.grid_type
        assert item.grid_shape == expected.grid_shape
        for name in (
            "input_fields",
            "output_fields",
            "constant_fields",
            "constant_scalars",
        ):
            torch.testing.assert_close(
                getattr(item, name), getattr(expected, name), rtol=0, atol=0
            )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"n_steps_input": 2, "n_steps_output": 3, "stride": 2},
        {"trajectories": 2},
        {"trajectories": [3, 0]},
        {"start_frame": 2},
        {"channel_idxs": (2, 0)},
        {"full_trajectory_mode": True},
        {"autoencoder_mode": True},
    ],
)
def test_items_equal_those_of_the_tensors(parquet_files, trajectories, options):
    reference = SpatioTemporalDataset(
        data_path=None, data={**trajectories, "grid_type": "legendre-gauss"}, **options
    )
    dataset = SpatioTemporalHFDataset(parquet_path=parquet_files, **options)

    assert dataset.grid_type == GridType.LEGENDRE_GAUSS
    assert_same_items(dataset, reference)


@pytest.fixture
def repo_with_validation_files(monkeypatch, parquet_files):
    """Stand in for the card of a repo whose config lists the files as validation."""

    def load_dataset_builder(repo_id, config):
        assert (repo_id, config) == ("org/repo", "sample")
        return SimpleNamespace(
            config=SimpleNamespace(
                name=config, data_files={"validation": parquet_files}
            )
        )

    monkeypatch.setattr(datasets, "load_dataset_builder", load_dataset_builder)


@pytest.mark.usefixtures("repo_with_validation_files")
def test_a_repo_config_reads_the_parquet_files_of_its_split(trajectories):
    reference = SpatioTemporalDataset(
        data_path=None, data={**trajectories, "grid_type": "legendre-gauss"}
    )
    dataset = SpatioTemporalHFDataset(
        repo_id="org/repo", config="sample", split="validation"
    )

    assert_same_items(dataset, reference)


@pytest.mark.usefixtures("repo_with_validation_files")
def test_a_split_missing_from_the_config_raises():
    with pytest.raises(ValueError, match="has no split 'test'"):
        SpatioTemporalHFDataset(repo_id="org/repo", config="sample", split="test")


@pytest.mark.usefixtures("parquet_files")
def test_a_glob_reads_the_files_in_order(trajectories, tmp_path):
    reference = SpatioTemporalDataset(
        data_path=None, data={**trajectories, "grid_type": "legendre-gauss"}
    )
    dataset = SpatioTemporalHFDataset(parquet_path=str(tmp_path / "*.parquet"))

    assert_same_items(dataset, reference)


def test_rollouts_reuse_the_loaded_rows(parquet_files, trajectories):
    reference = SpatioTemporalDataset(
        data_path=None,
        data={**trajectories, "grid_type": "legendre-gauss"},
        start_frame=1,
        channel_idxs=(1,),
        trajectories=[4, 1],
    )
    dataset = SpatioTemporalHFDataset(
        parquet_path=parquet_files,
        start_frame=1,
        channel_idxs=(1,),
        trajectories=[4, 1],
    )

    rollouts = SpatioTemporalHFDataset(
        data_path=None,
        data=dataset.to_preloaded_data(),
        start_frame=1,
        channel_idxs=(1,),
        full_trajectory_mode=True,
    )
    reference_rollouts = SpatioTemporalDataset(
        data_path=None,
        data=reference.to_preloaded_data(),
        start_frame=1,
        channel_idxs=(1,),
        full_trajectory_mode=True,
    )

    assert rollouts.trajectory_indices == [4, 1]
    assert_same_items(rollouts, reference_rollouts)


def test_batches_are_spherical(parquet_files):
    dataset = SpatioTemporalHFDataset(parquet_path=parquet_files, n_steps_output=2)
    batch = next(iter(DataLoader(dataset, batch_size=3, collate_fn=collate_batches)))

    assert type(batch) is SphericalBatch
    assert batch.input_fields.shape == (3, 1, N_POINTS, N_CHANNELS)
    assert batch.output_fields.shape == (3, 2, N_POINTS, N_CHANNELS)
    assert batch.constant_fields is not None
    assert batch.constant_fields.shape == (3, N_POINTS, N_CONSTANT_CHANNELS)
    assert batch.grid_shape == GRID_SHAPE


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ({}, "exactly one"),
        ({"repo_id": "org/repo", "parquet_path": "a.parquet"}, "exactly one"),
        ({"data_path": "train/data.pt"}, "exactly one"),
        ({"parquet_path": "a.parquet", "config": "ds1"}, "config selects"),
    ],
)
def test_sources_are_exclusive(sources, message):
    with pytest.raises(ValueError, match=message):
        SpatioTemporalHFDataset(**sources)
