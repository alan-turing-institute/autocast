"""The first run of a shard of datasets 1 to 5 of aiphys #221 loads as batches.

A shard of alan-turing-aiphys/aiphys-datasets is a torch.save archive: a zip file
whose entries hold the storages, uncompressed, and a pickle that places each tensor
in its storage. The test reads the index and the pickle of the first training shard
through HfFileSystem, with HTTP range requests, and downloads the first frames of
the first run with its constant fields and scalars, about 31 MB of a shard of 1.2
to 6.8 GB. It saves them as a shard of one run and loads that shard with
SpatioTemporalDataset. Dataset 6 is left out: its shards also hold the periodic
forcing, which the loader does not read.
"""

import io
import json
import math
import pickle
import struct
import zipfile
from typing import BinaryIO, cast

import pytest
import torch
from huggingface_hub import HfFileSystem
from torch.utils.data import DataLoader

from autocast.data.dataset import SpatioTemporalDataset
from autocast.types import GridType, SphericalBatch, SphericalSample, collate_batches

# The .pt shards of ds1 are replaced by parquet on main; this revision still holds them.
REPO = (
    "datasets/alan-turing-aiphys/aiphys-datasets"
    "@ac6a2399cadafad2a454bed779b7b1aa1959f343"
)
N_STEPS_INPUT, N_STEPS_OUTPUT, BATCH_SIZE = 1, 4, 4
# The frames of the first BATCH_SIZE windows of a run.
N_FRAMES = N_STEPS_INPUT + N_STEPS_OUTPUT + BATCH_SIZE - 1
# A zip local file header: 30 fixed bytes, the name and extra field lengths at 26.
LOCAL_HEADER_SIGNATURE, LOCAL_HEADER_SIZE, NAME_LENGTHS_AT = b"PK\x03\x04", 30, 26


def tensor_record(storage, storage_offset, size, stride, *_):
    """Stand in for torch._utils._rebuild_tensor_v2: keep where the tensor lies."""
    return storage, storage_offset, tuple(size), tuple(stride)


class TensorRecords(pickle.Unpickler):
    """Unpickle a torch.save payload with records in place of its tensors.

    A tensor becomes ((storage type, storage key), storage offset, size, stride), so
    its bytes can be read from the archive without loading its storage.
    """

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return tensor_record
        return super().find_class(module, name)

    def persistent_load(self, pid):
        _, storage_type, key, _location, _numel = pid
        return storage_type, key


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
def test_first_run_of_a_shard_loads_as_spherical_batches(dataset_name, tmp_path):
    fs = HfFileSystem()
    metadata = json.loads(fs.read_text(f"{REPO}/{dataset_name}/train/batch_0000.json"))
    # HfFileSystem types its files as text or bytes. This one is opened in binary.
    with cast(
        "BinaryIO", fs.open(f"{REPO}/{dataset_name}/train/batch_0000.pt", "rb")
    ) as remote:
        archive = zipfile.ZipFile(remote)
        pickle_name = next(
            name for name in archive.namelist() if name.endswith("/data.pkl")
        )
        records = TensorRecords(io.BytesIO(archive.read(pickle_name))).load()
        first_run = {"grid_type": records["grid_type"]}
        for field in ("data", "constant_fields", "constant_scalars"):
            (storage_type, key), offset, size, stride = records[field]
            assert storage_type is torch.FloatStorage
            assert list(size) == metadata["shapes"][field]
            # Within a run the field is contiguous, so its first frames are one range.
            assert stride[1:] == torch.empty(size[1:], device="meta").stride()
            shape = (1, N_FRAMES, *size[2:]) if field == "data" else (1, *size[1:])
            entry = archive.getinfo(
                pickle_name.removesuffix("data.pkl") + f"data/{key}"
            )
            remote.seek(entry.header_offset)
            header = remote.read(LOCAL_HEADER_SIZE)
            assert header[: len(LOCAL_HEADER_SIGNATURE)] == LOCAL_HEADER_SIGNATURE
            name_length, extra_length = struct.unpack("<HH", header[NAME_LENGTHS_AT:])
            remote.seek(
                entry.header_offset
                + LOCAL_HEADER_SIZE
                + name_length
                + extra_length
                + offset * torch.float32.itemsize
            )
            values = remote.read(math.prod(shape) * torch.float32.itemsize)
            first_run[field] = torch.frombuffer(
                bytearray(values), dtype=torch.float32
            ).reshape(shape)
    shard = tmp_path / "first_run.pt"
    torch.save(first_run, shard)
    _, _, n_lat, n_lon, n_channels = metadata["shapes"]["data"]
    n_points = n_lat * n_lon

    dataset = SpatioTemporalDataset(
        data_path=str(shard), n_steps_input=N_STEPS_INPUT, n_steps_output=N_STEPS_OUTPUT
    )
    sample = dataset[0]
    batch = next(
        iter(DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_batches))
    )

    assert metadata["grid_type"] == records["grid_type"] == "legendre-gauss"
    assert dataset.grid_type is GridType.LEGENDRE_GAUSS
    assert len(dataset) == BATCH_SIZE
    assert type(sample) is SphericalSample
    assert sample.grid_shape == (n_lat, n_lon)
    assert sample.input_fields.shape == (N_STEPS_INPUT, n_points, n_channels)
    assert sample.output_fields.shape == (N_STEPS_OUTPUT, n_points, n_channels)
    assert torch.isfinite(sample.input_fields).all()
    assert sample.input_fields.std() > 0
    # The first frame of the run, with the grid flattened longitude fastest.
    assert torch.equal(sample.input_fields[0], first_run["data"][0, 0].flatten(0, 1))
    assert sample.constant_fields is not None
    assert sample.constant_fields.shape == (
        n_points,
        metadata["shapes"]["constant_fields"][-1],
    )
    assert sample.constant_scalars is not None
    assert sample.constant_scalars.shape == (len(metadata["param_names"]),)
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
