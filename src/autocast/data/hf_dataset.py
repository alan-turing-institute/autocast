"""Parquet trajectories, one row per trajectory, read with Hugging Face datasets.

A row holds one trajectory: ``fields`` (T, G, C) with the grid flattened to G,
``grid_type``, ``grid_shape``, which restores G to the grid, and optionally
``constant_fields`` (G, C_const) and ``constant_scalars`` (S,). The rows load with
``datasets.load_dataset`` into a memory-mapped Arrow table, and an item reads only the
frames of its window from that table. ``SpatioTemporalHFDataModule`` builds the splits
and loaders of such trajectories, as TheWellDataModule does for The Well.
"""

import math
import os
from collections.abc import Callable, Sequence

import datasets
import pyarrow as pa
import torch
from lightning.pytorch import LightningDataModule
from omegaconf import DictConfig
from the_well.data.normalization import RMSNormalization, ZScoreNormalization
from torch.utils.data import DataLoader

from autocast.data.dataset import SpatioTemporalDataset, _parse_grid_type
from autocast.types import collate_batches


def row_items(dataset: datasets.Dataset, column: str, row: int) -> pa.Array:
    """Return the items along the first axis of one row of an array column.

    The items are an Arrow array over the memory-mapped table, so nothing is copied.
    """
    scalar = dataset.data.column(column)[row]
    if isinstance(scalar, pa.ExtensionScalar):
        scalar = scalar.value
    if not isinstance(scalar, pa.ListScalar) or scalar.values is None:
        msg = f"Row {row} of column {column!r} is not an array."
        raise TypeError(msg)
    return scalar.values


class TrajectoryFrames:
    """The fields of the trajectories of a parquet dataset, read on demand.

    Indexing follows the tensor (N, T, *grid_shape, C) that SpatioTemporalDataset
    slices: trajectories (a slice or a list), a time crop ``[:, start:]``, channels
    ``[..., channels]``, and ``[trajectory, start:stop]``, which reads those frames
    and returns them as a tensor. The first three return new readers and read nothing.

    Args:
        dataset: Rows of the trajectories, one per trajectory.
        rows: Row of each trajectory, in order.
        start: First frame of every trajectory.
        channels: Stored channels kept, in order.
        n_stored_channels: Number of channels of a stored frame.
        shape: Shape (N, T, *grid_shape, C) after the selections above.
    """

    def __init__(
        self,
        dataset: datasets.Dataset,
        rows: list[int],
        start: int,
        channels: list[int],
        n_stored_channels: int,
        shape: tuple[int, ...],
    ) -> None:
        self.dataset = dataset
        self.rows = rows
        self.start = start
        self.channels = channels
        self.n_stored_channels = n_stored_channels
        self.shape = shape

    def __getitem__(self, key):
        """Select trajectories, frames or channels, or read the frames of a window."""
        if isinstance(key, slice | list):
            positions = (
                range(*key.indices(self.shape[0])) if isinstance(key, slice) else key
            )
            rows = [self.rows[position] for position in positions]
            return TrajectoryFrames(
                self.dataset,
                rows,
                self.start,
                self.channels,
                self.n_stored_channels,
                (len(rows), *self.shape[1:]),
            )
        first, second = key
        if first is Ellipsis:
            positions = (
                range(*second.indices(self.shape[-1]))
                if isinstance(second, slice)
                else second
            )
            channels = [self.channels[position] for position in positions]
            return TrajectoryFrames(
                self.dataset,
                self.rows,
                self.start,
                channels,
                self.n_stored_channels,
                (*self.shape[:-1], len(channels)),
            )
        if isinstance(first, slice):
            if first != slice(None) or second.stop is not None or second.step:
                msg = f"Only a time crop [:, start:] is supported, got {key!r}."
                raise IndexError(msg)
            return TrajectoryFrames(
                self.dataset,
                self.rows,
                self.start + second.start,
                self.channels,
                self.n_stored_channels,
                (self.shape[0], self.shape[1] - second.start, *self.shape[2:]),
            )
        start, stop, _ = second.indices(self.shape[1])
        frames = row_items(self.dataset, "fields", self.rows[first]).slice(
            self.start + start, stop - start
        )
        values = frames.flatten().flatten().to_numpy()
        window = values.reshape(stop - start, *self.shape[2:-1], self.n_stored_channels)
        # Selecting the channels copies the window out of the read-only table.
        return torch.from_numpy(window[..., self.channels])


class TrajectoryConstantFields:
    """The constant fields of the trajectories of a parquet dataset, read on demand.

    ``[trajectories]`` (a slice or a list) returns a new reader and reads nothing;
    ``[trajectory]`` reads the constant fields of one trajectory as a tensor.

    Args:
        dataset: Rows of the trajectories, one per trajectory.
        rows: Row of each trajectory, in order.
        shape: Shape (N, *grid_shape, C_const).
    """

    def __init__(
        self, dataset: datasets.Dataset, rows: list[int], shape: tuple[int, ...]
    ) -> None:
        self.dataset = dataset
        self.rows = rows
        self.shape = shape

    def __getitem__(self, key):
        """Select trajectories, or read the constant fields of one trajectory."""
        if isinstance(key, slice | list):
            positions = (
                range(*key.indices(self.shape[0])) if isinstance(key, slice) else key
            )
            rows = [self.rows[position] for position in positions]
            return TrajectoryConstantFields(
                self.dataset, rows, (len(rows), *self.shape[1:])
            )
        values = row_items(self.dataset, "constant_fields", self.rows[key])
        return torch.from_numpy(
            values.flatten().to_numpy().reshape(self.shape[1:]).copy()
        )


class SpatioTemporalHFDataset(SpatioTemporalDataset):
    """SpatioTemporalDataset over parquet trajectories, one row per trajectory.

    The rows come from the parquet files that ``config`` of the dataset repo
    ``repo_id`` lists for ``split``, or from ``parquet_path``, a path, a glob or a list
    of them, local or ``hf://``. ``parquet_path`` excludes ``repo_id`` and ``config``.
    The files of a repo are read with the parquet builder whatever the format of the
    repo's other configurations: ``datasets`` infers one builder per repo from its first
    configuration, the video previews of aiphys-datasets. ``data`` takes the payload of
    ``to_preloaded_data`` instead, so rollout datasets reuse the loaded rows. Windows,
    trajectory selection, ``start_frame``, channels and normalisation work as in
    SpatioTemporalDataset, whose arguments are documented there.

    Args:
        repo_id: Dataset repo on the Hugging Face Hub.
        config: Configuration of the repo.
        split: Split of the configuration.
        parquet_path: Parquet files, as a path, a glob or a list of them.
        data: Payload of ``to_preloaded_data``.
        n_steps_input: Number of input time steps.
        n_steps_output: Number of output time steps.
        stride: Stride between windows.
        channel_idxs: Channels kept, for inputs and outputs.
        full_trajectory_mode: Whether an item is a whole trajectory.
        autoencoder_mode: Whether items are (input, input) pairs.
        dtype: Data type of the tensors.
        verbose: Whether to print the dataset sizes.
        use_normalization: Whether to normalise the fields.
        normalization_type: Normalisation class.
        normalization_path: Statistics file (YAML).
        normalization_stats: Preloaded statistics.
        start_frame: Leading frames removed from every trajectory.
        trajectories: Trajectories kept: a count or source indices.
        data_path: Accepted for the calls of SpatioTemporalDataModule; must be None.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        config: str | None = None,
        split: str = "train",
        parquet_path: str | Sequence[str] | None = None,
        data: dict | None = None,
        n_steps_input: int = 1,
        n_steps_output: int = 1,
        stride: int = 1,
        channel_idxs: tuple[int, ...] | None = None,
        full_trajectory_mode: bool = False,
        autoencoder_mode: bool = False,
        dtype: torch.dtype = torch.float32,
        verbose: bool = False,
        use_normalization: bool = False,
        normalization_type: Callable[..., ZScoreNormalization | RMSNormalization]
        | None = ZScoreNormalization,
        normalization_path: str | None = None,
        normalization_stats: dict | DictConfig | None = None,
        start_frame: int = 0,
        trajectories: int | Sequence[int] | None = None,
        data_path: str | None = None,
    ):
        n_sources = sum(
            source is not None for source in (repo_id, parquet_path, data, data_path)
        )
        if n_sources != 1 or data_path is not None:
            msg = "Pass exactly one of repo_id, parquet_path and data."
            raise ValueError(msg)
        if config is not None and repo_id is None:
            msg = "config selects a configuration of repo_id; parquet_path takes none."
            raise ValueError(msg)
        if data is None:
            if repo_id is not None:
                builder = datasets.load_dataset_builder(repo_id, config)
                data_files = builder.config.data_files
                if data_files is None or split not in data_files:
                    msg = (
                        f"Configuration {builder.config.name!r} of {repo_id} has no "
                        f"split {split!r}."
                    )
                    raise ValueError(msg)
                parquet_path = list(data_files[split])
            hf_dataset = datasets.load_dataset(
                "parquet", data_files=parquet_path, split="train", writer_batch_size=1
            )
            if not isinstance(hf_dataset, datasets.Dataset):
                msg = f"Expected a datasets.Dataset, got {type(hf_dataset).__name__}."
                raise TypeError(msg)
            data = self.read_trajectory_rows(hf_dataset)

        super().__init__(
            data_path=None,
            data=data,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            channel_idxs=channel_idxs,
            full_trajectory_mode=full_trajectory_mode,
            autoencoder_mode=autoencoder_mode,
            dtype=dtype,
            verbose=verbose,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
            normalization_stats=normalization_stats,
            start_frame=start_frame,
            trajectories=trajectories,
        )

    @staticmethod
    def read_trajectory_rows(hf_dataset: datasets.Dataset) -> dict:
        """Build the payload of the rows: frame and constant readers, scalars, grid.

        The rows must share one grid and one number of frames.
        """
        metadata = hf_dataset.select_columns(["grid_type", "grid_shape"])[:]
        grid_types = set(metadata["grid_type"])
        grid_shapes = {tuple(shape) for shape in metadata["grid_shape"]}
        if len(grid_types) != 1 or len(grid_shapes) != 1:
            msg = (
                "The trajectories must share one grid, got grid types "
                f"{sorted(grid_types)} and grid shapes {sorted(grid_shapes)}."
            )
            raise ValueError(msg)
        (grid_type,) = grid_types
        (grid_shape,) = grid_shapes

        n_trajectories = len(hf_dataset)
        n_frames = {
            len(row_items(hf_dataset, "fields", row)) for row in range(n_trajectories)
        }
        if len(n_frames) != 1:
            msg = (
                "The trajectories must have one number of frames, "
                f"got {sorted(n_frames)}."
            )
            raise ValueError(msg)
        (n_timesteps,) = n_frames
        fields_feature = hf_dataset.features["fields"]
        if not isinstance(fields_feature, datasets.Array3D):
            msg = f"fields must be an Array3D (T, G, C), got {fields_feature!r}."
            raise TypeError(msg)
        _, n_points, n_channels = fields_feature.shape
        if n_points != math.prod(grid_shape):
            msg = f"{n_points} grid points do not fill the grid {grid_shape}."
            raise ValueError(msg)

        rows = list(range(n_trajectories))
        constant_fields = None
        if "constant_fields" in hf_dataset.column_names:
            constant_feature = hf_dataset.features["constant_fields"]
            if not isinstance(constant_feature, datasets.Array2D):
                msg = (
                    "constant_fields must be an Array2D (G, C_const), "
                    f"got {constant_feature!r}."
                )
                raise TypeError(msg)
            _, n_constant_channels = constant_feature.shape
            constant_fields = TrajectoryConstantFields(
                hf_dataset, rows, (n_trajectories, *grid_shape, n_constant_channels)
            )
        constant_scalars = None
        if "constant_scalars" in hf_dataset.column_names:
            constant_scalars = (
                hf_dataset.select_columns(["constant_scalars"])
                .with_format("torch")[:]["constant_scalars"]
                .float()
            )
        return {
            "data": TrajectoryFrames(
                hf_dataset,
                rows,
                0,
                list(range(n_channels)),
                n_channels,
                (n_trajectories, n_timesteps, *grid_shape, n_channels),
            ),
            "constant_fields": constant_fields,
            "constant_scalars": constant_scalars,
            "grid_type": grid_type,
        }

    def parse_data(self, data: dict | None):
        """Keep the readers of the payload, which SpatioTemporalDataset converts."""
        if data is None:
            msg = "No data provided to parse."
            raise ValueError(msg)
        self.data = data["data"]
        self.constant_scalars = data.get("constant_scalars")
        self.constant_fields = data.get("constant_fields")
        self._channel_idxs_applied = bool(data.get("_channel_idxs_applied", False))
        self._applied_start_frame = data.get("_applied_start_frame", 0)
        self._preloaded_trajectory_indices = data.get("_trajectory_indices")
        self.grid_type = _parse_grid_type(data.get("grid_type"))


class SpatioTemporalHFDataModule(LightningDataModule):
    """DataModule over parquet trajectories, from a dataset repo or a local folder.

    The splits are ``train``, ``validation`` and ``test`` of ``config`` of the dataset
    repo ``repo_id``, or the parquet files in the ``train``, ``valid`` and ``test``
    folders of ``data_path``. ``data_path`` excludes ``repo_id`` and ``config``. As in
    TheWellDataModule, the rollout datasets hold whole trajectories: those of the
    training split for validation and those of the test split for testing.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        config: str | None = None,
        data_path: str | None = None,
        n_steps_input: int = 1,
        n_steps_output: int = 1,
        stride: int = 1,
        batch_size: int = 4,
        use_normalization: bool = False,
        normalization_type: Callable[..., ZScoreNormalization | RMSNormalization]
        | None = ZScoreNormalization,
        autoencoder_mode: bool = False,
        num_workers: int | None = None,  # Auto-detect if None
        normalization_path: str | None = None,
    ):
        super().__init__()
        if (repo_id is None) == (data_path is None):
            msg = "Pass exactly one of repo_id and data_path."
            raise ValueError(msg)
        if config is not None and repo_id is None:
            msg = "config selects a configuration of repo_id; data_path takes none."
            raise ValueError(msg)
        self.batch_size = batch_size
        self.autoencoder_mode = autoencoder_mode
        # Auto-detect num_workers based on available CPUs, capped at 8
        self.num_workers = (
            num_workers if num_workers is not None else min(os.cpu_count() or 1, 8)
        )
        train_files = None if data_path is None else f"{data_path}/train/*.parquet"
        valid_files = None if data_path is None else f"{data_path}/valid/*.parquet"
        test_files = None if data_path is None else f"{data_path}/test/*.parquet"

        self.train_dataset = SpatioTemporalHFDataset(
            repo_id=repo_id,
            config=config,
            split="train",
            parquet_path=train_files,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
            autoencoder_mode=autoencoder_mode,
        )
        self.val_dataset = SpatioTemporalHFDataset(
            repo_id=repo_id,
            config=config,
            split="validation",
            parquet_path=valid_files,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
            autoencoder_mode=autoencoder_mode,
        )
        self.test_dataset = SpatioTemporalHFDataset(
            repo_id=repo_id,
            config=config,
            split="test",
            parquet_path=test_files,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
            autoencoder_mode=autoencoder_mode,
        )

        if not autoencoder_mode:
            self.rollout_val_dataset = SpatioTemporalHFDataset(
                repo_id=repo_id,
                config=config,
                split="train",
                parquet_path=train_files,
                n_steps_input=n_steps_input,
                n_steps_output=n_steps_output,
                stride=stride,
                use_normalization=use_normalization,
                normalization_type=normalization_type,
                normalization_path=normalization_path,
                full_trajectory_mode=True,
            )
            self.rollout_test_dataset = SpatioTemporalHFDataset(
                repo_id=repo_id,
                config=config,
                split="test",
                parquet_path=test_files,
                n_steps_input=n_steps_input,
                n_steps_output=n_steps_output,
                stride=stride,
                use_normalization=use_normalization,
                normalization_type=normalization_type,
                normalization_path=normalization_path,
                full_trajectory_mode=True,
            )

    def train_dataloader(self) -> DataLoader:
        """DataLoader for training."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_batches,
        )

    def val_dataloader(self) -> DataLoader:
        """DataLoader for validation."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_batches,
        )

    def test_dataloader(self) -> DataLoader:
        """DataLoader for testing."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_batches,
        )

    def rollout_val_dataloader(self, batch_size: int | None = None) -> DataLoader:
        """DataLoader for full trajectory rollouts on validation data."""
        if self.autoencoder_mode:
            msg = (
                "Rollout dataloaders not available when autoencoder_mode="
                f"{self.autoencoder_mode}"
            )
            raise RuntimeError(msg)
        return DataLoader(
            self.rollout_val_dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_batches,
        )

    def rollout_test_dataloader(self, batch_size: int | None = None) -> DataLoader:
        """DataLoader for full trajectory rollouts on test data."""
        if self.autoencoder_mode:
            msg = (
                "Rollout dataloaders not available when autoencoder_mode="
                f"{self.autoencoder_mode}"
            )
            raise RuntimeError(msg)
        return DataLoader(
            self.rollout_test_dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_batches,
        )
