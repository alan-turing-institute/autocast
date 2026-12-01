"""The shards of datasets 1 to 5 of aiphys #221 load as spherical batches.

Each case reads the first training shard of one dataset of
alan-turing-aiphys/aiphys-datasets from the local Hugging Face cache, without
network access, and skips when that shard is not cached. Download a shard first:

    hf download alan-turing-aiphys/aiphys-datasets --repo-type dataset \\
        --include "ds1_galewsky/train/batch_0000.*"

Dataset 6 is left out: its shards also hold the periodic forcing, which the loader
does not read.
"""

import json
from pathlib import Path

import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from torch.utils.data import DataLoader

from autocast.data.dataset import SpatioTemporalDataset
from autocast.types import GridType, SphericalBatch, SphericalSample, collate_batches

REPO = "alan-turing-aiphys/aiphys-datasets"
N_STEPS_INPUT, N_STEPS_OUTPUT, BATCH_SIZE = 1, 4, 4


@pytest.mark.parametrize(
    "dataset_name",
    [
        "ds1_galewsky",
        "ds2_galewsky_large",
        "ds3_galewsky_small",
        "ds4_mountain",
        "ds5_era5_weather",
    ],
)
def test_first_training_shard_loads_as_spherical_batches(dataset_name):
    shard = try_to_load_from_cache(
        REPO, f"{dataset_name}/train/batch_0000.pt", repo_type="dataset"
    )
    sidecar = try_to_load_from_cache(
        REPO, f"{dataset_name}/train/batch_0000.json", repo_type="dataset"
    )
    if not (isinstance(shard, str) and isinstance(sidecar, str)):
        pytest.skip(f"{dataset_name}/train/batch_0000 is not in the Hugging Face cache")
    metadata = json.loads(Path(sidecar).read_text())
    n_runs, n_frames, n_lat, n_lon, n_channels = metadata["shapes"]["data"]
    n_points = n_lat * n_lon

    payload = torch.load(shard, mmap=True)
    dataset = SpatioTemporalDataset(
        data_path=shard, n_steps_input=N_STEPS_INPUT, n_steps_output=N_STEPS_OUTPUT
    )
    sample = dataset[0]
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, num_workers=2, collate_fn=collate_batches
    )
    batch = next(iter(loader))

    assert metadata["grid_type"] == "legendre-gauss"
    assert dataset.grid_type is GridType.LEGENDRE_GAUSS
    windows_per_run = n_frames - N_STEPS_INPUT - N_STEPS_OUTPUT + 1
    assert len(dataset) == n_runs * windows_per_run
    assert type(sample) is SphericalSample
    assert sample.grid_shape == (n_lat, n_lon)
    assert sample.input_fields.shape == (N_STEPS_INPUT, n_points, n_channels)
    assert sample.output_fields.shape == (N_STEPS_OUTPUT, n_points, n_channels)
    assert sample.constant_fields is not None
    assert sample.constant_fields.shape == (
        n_points,
        metadata["shapes"]["constant_fields"][-1],
    )
    assert sample.constant_scalars is not None
    assert sample.constant_scalars.shape == (len(metadata["param_names"]),)
    # The first window of the first run, with the grid flattened longitude fastest.
    assert torch.equal(sample.input_fields[0], payload["data"][0, 0].flatten(0, 1))
    assert type(batch) is SphericalBatch
    assert batch.grid_type is GridType.LEGENDRE_GAUSS
    assert batch.grid_shape == (n_lat, n_lon)
    assert batch.input_fields.shape == (
        BATCH_SIZE,
        N_STEPS_INPUT,
        n_points,
        n_channels,
    )
    assert batch.output_fields.shape == (
        BATCH_SIZE,
        N_STEPS_OUTPUT,
        n_points,
        n_channels,
    )
