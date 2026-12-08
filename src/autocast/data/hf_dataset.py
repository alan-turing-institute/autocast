"""Parquet trajectories, one row per trajectory, read with Hugging Face datasets.

A row holds one trajectory: ``fields`` (T, G, C) with the grid flattened to G,
``grid_type``, ``grid_shape``, which restores G to the grid, and optionally
``constant_fields`` (G, C_const) and ``constant_scalars`` (S,). The feature of
``fields`` is ``Array3D(shape=(T, G, C))``, so the number of frames is known from the
schema. ``HFTrajectoryDataset`` indexes the windows of the trajectories of a split in
the Arrow copy written by ``download``, as ``SpatioTemporalDataset`` does for a
``.pt`` file, and ``SpatioTemporalHFDataModule`` builds the splits and loaders, as
``SpatioTemporalDataModule`` does.
"""

import os
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import datasets
import huggingface_hub
import torch
from lightning.pytorch import LightningDataModule
from omegaconf import DictConfig
from the_well.data.normalization import RMSNormalization, ZScoreNormalization
from torch.utils.data import DataLoader, Dataset

from autocast.data.dataset import BatchMixin, _parse_grid_type
from autocast.types import collate_batches
from autocast.types.batch import Sample, SphericalSample


class HFTrajectoryDataset(Dataset, BatchMixin):
    """The windows of the trajectories of a split, read from the Arrow copy.

    The rows come from ``config`` of the dataset repo ``repo_id`` for ``split``, or from
    ``parquet_path``, a path, a glob or a list of them. ``load_dataset`` reads the Arrow
    copy of the files, written by ``download`` or on first use, as a memory map. Item
    ``i`` is window ``i % windows_per_trajectory`` of trajectory
    ``i // windows_per_trajectory``, and reads only the frames of that window. The
    options follow ``SpatioTemporalDataset``.

    Args:
        repo_id: Dataset repo on the Hugging Face Hub.
        config: Configuration of the repo.
        split: Split of the configuration.
        parquet_path: Parquet files, as a path, a glob or a list of them.
        n_steps_input: Number of input frames.
        n_steps_output: Number of output frames.
        stride: Frames between the starts of two windows.
        start_frame: Leading frames removed from every trajectory.
        channel_idxs: Channels kept.
        trajectories: Trajectories kept: a count (the first N) or row indices.
        full_trajectory_mode: Whether each item is a whole trajectory, with the first
            ``n_steps_input`` frames as input and the other frames as output.
        autoencoder_mode: Whether each item is one frame, as input and output.
        dtype: Data type of the tensors.
        use_normalization: Whether to normalize the fields.
        normalization_type: Normalization class.
        normalization_path: Statistics file (yaml).
        normalization_stats: Statistics, in place of ``normalization_path``.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        config: str | None = None,
        split: str = "train",
        parquet_path: str | Sequence[str] | None = None,
        n_steps_input: int = 1,
        n_steps_output: int = 1,
        stride: int = 1,
        start_frame: int = 0,
        channel_idxs: Sequence[int] | None = None,
        trajectories: int | Sequence[int] | None = None,
        full_trajectory_mode: bool = False,
        autoencoder_mode: bool = False,
        dtype: torch.dtype = torch.float32,
        use_normalization: bool = False,
        normalization_type: Callable[..., ZScoreNormalization | RMSNormalization]
        | None = ZScoreNormalization,
        normalization_path: str | None = None,
        normalization_stats: dict | DictConfig | None = None,
    ):
        if (repo_id is None) == (parquet_path is None):
            msg = "Pass exactly one of repo_id and parquet_path."
            raise ValueError(msg)
        if autoencoder_mode and full_trajectory_mode:
            msg = "autoencoder_mode and full_trajectory_mode cannot both be True."
            raise ValueError(msg)
        rows = (
            datasets.load_dataset(repo_id, config, split=split)
            if repo_id is not None
            else datasets.load_dataset(
                "parquet", data_files=parquet_path, split="train"
            )
        )
        if trajectories is None:
            self.trajectory_indices = list(range(len(rows)))
        elif isinstance(trajectories, int):
            self.trajectory_indices = list(range(trajectories))
        else:
            self.trajectory_indices = list(trajectories)
        rows = rows.select(self.trajectory_indices).with_format("numpy")
        # The numpy format copies a whole row; the arrow format slices the memory map
        self.fields = rows.select_columns("fields").with_format("arrow")
        self.constant_fields = (
            rows["constant_fields"] if "constant_fields" in rows.column_names else None
        )
        self.constant_scalars = (
            rows["constant_scalars"]
            if "constant_scalars" in rows.column_names
            else None
        )
        self.grid_shape = tuple(int(size) for size in rows["grid_shape"][0])
        grid_type = _parse_grid_type(str(rows["grid_type"][0]))
        self.make_sample = (
            self.to_sample
            if grid_type is None
            else partial(self.to_spherical_sample, grid_type=grid_type)
        )

        self.dtype = dtype
        self.use_normalization = use_normalization
        self.normalization_type = normalization_type
        self.normalization_path = normalization_path
        self.normalization_stats = normalization_stats
        self.set_up_normalization(channel_idxs)

        n_frames = rows.features["fields"].shape[0] - start_frame
        if autoencoder_mode:
            # As SpatioTemporalDataset: every frame is one sample
            n_steps_input, n_steps_output = 1, 0
        if full_trajectory_mode:
            n_steps_output = n_frames - n_steps_input
        self.n_steps_input = n_steps_input
        self.n_steps_output = n_steps_output
        self.stride = stride
        self.start_frame = start_frame
        self.channel_idxs = channel_idxs
        self.channels = slice(None) if channel_idxs is None else list(channel_idxs)
        self.autoencoder_mode = autoencoder_mode
        self.full_trajectory_mode = full_trajectory_mode
        self.window_size = n_steps_input + n_steps_output
        self.windows_per_trajectory = (n_frames - self.window_size) // stride + 1
        self.sample_trajectory_indices = [
            index
            for index in self.trajectory_indices
            for _ in range(self.windows_per_trajectory)
        ]
        self.sample_window_indices = list(range(self.windows_per_trajectory)) * len(
            self.trajectory_indices
        )

    def __len__(self) -> int:
        """Number of windows: trajectories times windows per trajectory."""
        return len(self.trajectory_indices) * self.windows_per_trajectory

    def __getitem__(self, index: int) -> Sample | SphericalSample:
        """Read the frames of window ``index`` and return them as one sample."""
        trajectory, window = divmod(index, self.windows_per_trajectory)
        start = self.start_frame + window * self.stride
        trajectory_fields = (
            self.fields[trajectory]["fields"].chunk(0).to_numpy(zero_copy_only=True)[0]
        )
        fields = torch.tensor(
            trajectory_fields[start : start + self.window_size, :, self.channels],
            dtype=self.dtype,
        ).unflatten(1, self.grid_shape)
        input_fields = fields[: self.n_steps_input]
        output_fields = (
            input_fields if self.autoencoder_mode else fields[self.n_steps_input :]
        )
        if self.norm is not None:
            input_fields = self.normalize_channels(input_fields)
            output_fields = self.normalize_channels(output_fields)
        item = {
            "input_fields": input_fields,
            "output_fields": output_fields,
            "constant_fields": (
                None
                if self.constant_fields is None
                else torch.tensor(
                    self.constant_fields[trajectory], dtype=self.dtype
                ).unflatten(0, self.grid_shape)
            ),
            "constant_scalars": (
                None
                if self.constant_scalars is None
                else torch.tensor(self.constant_scalars[trajectory], dtype=self.dtype)
            ),
        }
        return self.make_sample(item)


def download(
    repo_id: str,
    config: str,
    path: str | None = None,
    num_proc: int | None = None,
    writer_batch_size: int = 5,
) -> str | None:
    """Download a configuration and write its Arrow copy, for fast later loads.

    Without ``path``, the files go to the Hugging Face cache and later runs load
    ``repo_id`` and ``config``. With ``path``, the files of the configuration go under
    ``path`` with their repo layout, and the returned folder is the ``data_path`` of
    later runs: its ``train``, ``valid`` and ``test`` folders are loaded once here.
    One ``path`` holds the files of one configuration. ``writer_batch_size`` rows are
    held in memory before they are written to the Arrow copy; without it, ``datasets``
    holds 1000 rows, more than the memory of a 12 GB machine for ds1.
    """
    if path is None:
        datasets.load_dataset(
            repo_id,
            config,
            num_proc=num_proc,
            writer_batch_size=writer_batch_size,
        )
        return None
    card = huggingface_hub.DatasetCard.load(repo_id, repo_type="dataset")
    (entry,) = [
        entry for entry in card.data.get("configs") if entry["config_name"] == config
    ]
    patterns = [split["path"] for split in entry["data_files"]]
    huggingface_hub.snapshot_download(
        repo_id, repo_type="dataset", local_dir=path, allow_patterns=patterns
    )
    data_path = Path(path) / Path(patterns[0]).parts[0]
    for folder in ("train", "valid", "test"):
        datasets.load_dataset(
            "parquet",
            data_files=f"{data_path}/{folder}/*.parquet",
            split="train",
            num_proc=num_proc,
            writer_batch_size=writer_batch_size,
        )
    return str(data_path)


class SpatioTemporalHFDataModule(LightningDataModule):
    """DataModule over parquet trajectories, from a dataset repo or a local folder.

    The splits are ``train``, ``validation`` and ``test`` of ``config`` of the dataset
    repo ``repo_id``, or the parquet files in the ``train``, ``valid`` and ``test``
    folders of ``data_path``. ``data_path`` excludes ``repo_id`` and ``config``. As in
    ``SpatioTemporalDataModule``, the training, validation and test datasets are the
    windows of their split, and the rollout datasets are the whole trajectories of the
    training split for validation and of the test split for testing. With
    ``full_trajectory_mode``, the training, validation and test datasets give whole
    trajectories too, as for ``cache-latents``. The training
    loader shuffles its windows, and Lightning replaces its sampler by a
    ``DistributedSampler`` under DDP.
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
        full_trajectory_mode: bool = False,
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

        self.train_dataset = HFTrajectoryDataset(
            repo_id=repo_id,
            config=config,
            split="train",
            parquet_path=train_files,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            autoencoder_mode=autoencoder_mode,
            full_trajectory_mode=full_trajectory_mode,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
        )
        self.val_dataset = HFTrajectoryDataset(
            repo_id=repo_id,
            config=config,
            split="validation",
            parquet_path=valid_files,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            autoencoder_mode=autoencoder_mode,
            full_trajectory_mode=full_trajectory_mode,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
        )
        self.test_dataset = HFTrajectoryDataset(
            repo_id=repo_id,
            config=config,
            split="test",
            parquet_path=test_files,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            stride=stride,
            autoencoder_mode=autoencoder_mode,
            full_trajectory_mode=full_trajectory_mode,
            use_normalization=use_normalization,
            normalization_type=normalization_type,
            normalization_path=normalization_path,
        )
        if not autoencoder_mode:
            self.rollout_val_dataset = HFTrajectoryDataset(
                repo_id=repo_id,
                config=config,
                split="train",
                parquet_path=train_files,
                n_steps_input=n_steps_input,
                full_trajectory_mode=True,
                use_normalization=use_normalization,
                normalization_type=normalization_type,
                normalization_path=normalization_path,
            )
            self.rollout_test_dataset = HFTrajectoryDataset(
                repo_id=repo_id,
                config=config,
                split="test",
                parquet_path=test_files,
                n_steps_input=n_steps_input,
                full_trajectory_mode=True,
                use_normalization=use_normalization,
                normalization_type=normalization_type,
                normalization_path=normalization_path,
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
        """DataLoader for full trajectory rollouts on the training split."""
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
