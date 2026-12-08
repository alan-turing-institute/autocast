import warnings
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any, Literal

import h5py
import torch
import yaml
from omegaconf import DictConfig
from the_well.data import Augmentation, WellDataset
from the_well.data.normalization import RMSNormalization, ZScoreNormalization
from torch.utils.data import Dataset

from autocast.data.metadata import Metadata
from autocast.types import GridType, Sample, SphericalSample


def _parse_grid_type(value: object) -> GridType | None:
    """Grid on the sphere named by a payload, or None for a Cartesian payload.

    A payload without ``grid_type``, or with ``"cartesian"``, gives plain samples.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"grid_type must be a string, got {type(value).__name__}."
        raise TypeError(msg)
    try:
        grid_type = GridType(value)
    except ValueError as error:
        names = ", ".join(member.value for member in GridType)
        msg = f"Unknown grid_type {value!r}; expected one of: {names}."
        raise ValueError(msg) from error
    return None if grid_type == GridType.CARTESIAN else grid_type


def _as_index(indices: Sequence[int], size: int) -> slice | list[int]:
    """Return indices along an axis of length ``size`` as a slice when possible.

    Indices that form an ascending run with a constant step become a slice, which
    selects a view: a memory-mapped tensor is then not read. Other indices stay a
    list, and indexing with it copies the selected entries.
    """
    positions = []
    for index in indices:
        if not -size <= index < size:
            msg = f"Index {index} is out of range for an axis of length {size}."
            raise IndexError(msg)
        positions.append(index + size if index < 0 else index)
    if len(positions) == 1:
        return slice(positions[0], positions[0] + 1)
    if len(positions) > 1:
        step = positions[1] - positions[0]
        if step > 0 and all(
            later - earlier == step for earlier, later in pairwise(positions)
        ):
            return slice(positions[0], positions[-1] + 1, step)
    return positions


class BatchMixin:
    """A mixin class to provide normalisation and Batch conversion functionality."""

    use_normalization: bool
    normalization_type: Callable[..., ZScoreNormalization | RMSNormalization] | None
    normalization_path: str | None
    norm: ZScoreNormalization | RMSNormalization | None

    def set_up_normalization(self, channel_idxs: Sequence[int] | None = None):
        """Set up normalizer (`None` if `self.use_normalization = False`).

        With ``channel_idxs``, the core field names of the normalizer keep the selected
        channels only, in the order of the selection.
        """
        if self.use_normalization and self.normalization_type:
            # TODO: consider checking if only stats dict or path is provided
            if self.normalization_stats is None:
                if self.normalization_path is None:
                    msg = (
                        "Normalization data path must be provided when "
                        "`use_normalization` is True and `normalization_stats` "
                        "are not provided."
                    )
                    raise ValueError(msg)

                with open(self.normalization_path) as f:
                    self.normalization_stats = yaml.safe_load(f)

            self.norm = self.normalization_type(
                self.normalization_stats.get("stats", {}),
                self.normalization_stats.get("core_field_names", []),
                self.normalization_stats.get("constant_field_names", []),
            )
        else:
            self.norm = None

        if channel_idxs is not None and self.norm is not None:
            self.norm.core_field_names = [
                self.norm.core_field_names[i] for i in channel_idxs
            ]
            self.norm._precompute_flattened_stats()

    def normalize_channels(self, fields: torch.Tensor) -> torch.Tensor:
        """Normalize each channel of ``fields`` (..., C) by ``self.norm``.

        The channels follow the field names of the normalizer: core fields, then
        constant fields. Without field names, ``fields`` is returned unchanged.
        """
        assert self.norm is not None
        # TODO: assumes that channels are in same order as field names
        field_names = self.norm.core_field_names + self.norm.core_constant_field_names
        if not field_names:
            return fields
        return torch.stack(
            [
                self.norm.normalize(fields[..., i], field_name)
                for i, field_name in enumerate(field_names)
            ],
            dim=-1,
        )

    @staticmethod
    def to_sample(data: dict) -> Sample:
        """Convert a dictionary of tensors to a Sample object."""
        return Sample(
            input_fields=data["input_fields"],
            output_fields=data["output_fields"],
            constant_scalars=data.get("constant_scalars"),
            constant_fields=data.get("constant_fields"),
            boundary_conditions=data.get("boundary_conditions"),
        )

    @staticmethod
    def to_spherical_sample(data: dict, grid_type: GridType) -> SphericalSample:
        """Convert a dictionary of tensors on a grid on the sphere to a SphericalSample.

        The fields arrive as (T, *grid_shape, C) and leave as (T, G, C), with the grid
        dimensions flattened into G and their shape kept in ``grid_shape``.
        """
        input_fields = data["input_fields"]
        constant_fields = data.get("constant_fields")
        return SphericalSample(
            input_fields=input_fields.flatten(1, -2),
            output_fields=data["output_fields"].flatten(1, -2),
            constant_scalars=data.get("constant_scalars"),
            constant_fields=(
                None if constant_fields is None else constant_fields.flatten(0, -2)
            ),
            boundary_conditions=data.get("boundary_conditions"),
            grid_type=grid_type,
            grid_shape=tuple(input_fields.shape[1:-1]),
        )


class SpatioTemporalDataset(Dataset, BatchMixin):
    """A class for spatio-temporal datasets."""

    def __init__(  # noqa: PLR0912, PLR0915
        self,
        data_path: str | None,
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
    ):
        """Initialize the dataset.

        Args:
            data_path: Path to the HDF5 file containing the dataset.
            data: Preloaded data. Defaults to None.
            n_steps_input: Number of input time steps.
            n_steps_output: Number of output time steps.
            stride: Stride for sampling the data.
            data: Preloaded data. Defaults to None.
            channel_idxs: Indices of channels to select from the raw data
                (applied to both input and output). If None, all channels are
                used. Defaults to None.
            full_trajectory_mode: If True, use full trajectories without
                creating subtrajectories.
            autoencoder_mode: If True, return (input, input) pairs for
                autoencoder training. Defaults to False.
            dtype: Data type for tensors. Defaults to torch.float32.
            verbose: If True, print dataset information.
            use_normalization: Whether to apply Z-score normalization.
                Defaults to False.
            normalization_type: Normalization object (computed from training
                data). Defaults to ZScoreNormalization.
            normalization_path: Path to normalization statistics file (yaml).
                Defaults to None.
            normalization_stats: Preloaded normalization statistics. Defaults to None.
            start_frame: Number of leading frames to remove from every trajectory
                before constructing input/output windows. This is an absolute
                offset in the original data, including when reusing preloaded
                tensors. Already removed frames cannot be restored. Defaults to 0.
            trajectories: Whole trajectories to use before windowing. None keeps
                all available trajectories; a positive integer keeps the first N;
                a sequence selects unique source indices in the supplied order.
                Source indices survive preloaded reuse and trajectory statistics.
        """
        self.dtype = dtype
        self.verbose = verbose
        self.use_normalization = use_normalization
        self.normalization_type = normalization_type
        self.normalization_path = normalization_path
        self.normalization_stats = normalization_stats
        self.autoencoder_mode = autoencoder_mode
        self._channel_idxs_applied = False
        self._applied_start_frame = 0
        # Set by readers whose payload names a grid on the sphere.
        self.grid_type: GridType | None = None

        if data_path is not None:
            self.read_data(data_path)
        # TODO: consider ensuring only one passed and not overridden
        if data is not None:
            self.parse_data(data)

        self._select_trajectories(trajectories)

        if isinstance(start_frame, bool) or not isinstance(start_frame, int):
            msg = f"start_frame must be an integer, got {start_frame!r}."
            raise TypeError(msg)
        if (
            isinstance(self._applied_start_frame, bool)
            or not isinstance(self._applied_start_frame, int)
            or self._applied_start_frame < 0
        ):
            msg = "The preloaded frame offset must be a non-negative integer."
            raise ValueError(msg)
        if start_frame < self._applied_start_frame:
            msg = (
                f"start_frame={start_frame} is unavailable: the data already starts "
                f"at frame {self._applied_start_frame}; "
                "earlier frames cannot be restored."
            )
            raise ValueError(msg)
        relative_start = start_frame - self._applied_start_frame
        if relative_start >= self.data.shape[1]:
            msg = (
                "start_frame must be in the range "
                f"[{self._applied_start_frame}, "
                f"{self._applied_start_frame + self.data.shape[1] - 1}], "
                f"got {start_frame}."
            )
            raise ValueError(msg)
        if relative_start:
            self.data = self.data[:, relative_start:]
        self._applied_start_frame = start_frame

        if channel_idxs is not None and not self._channel_idxs_applied:
            self.data = self.data[..., _as_index(channel_idxs, self.data.shape[-1])]
            self._channel_idxs_applied = True

        self.set_up_normalization(channel_idxs)

        if autoencoder_mode and full_trajectory_mode:
            msg = "autoencoder_mode and full_trajectory_mode cannot both be True."
            raise ValueError(msg)
        if autoencoder_mode:
            # In autoencoder mode, input and output steps are overridde
            n_steps_input = 1
            n_steps_output = 0
        if full_trajectory_mode:
            # In full trajectory mode, we want:
            # - input: first n_steps_input timesteps
            # - output: all remaining timesteps for rollout comparison
            n_steps_output = self.data.shape[1] - n_steps_input
            if n_steps_output < 1:
                msg = (
                    f"start_frame={start_frame} leaves no output frames after "
                    f"the {n_steps_input} input frame(s)."
                )
                raise ValueError(msg)

        if stride < 1:
            msg = f"stride must be a positive integer, got {stride!r}."
            raise ValueError(msg)

        window_size = n_steps_input + n_steps_output
        if self.data.shape[1] < window_size:
            msg = (
                f"start_frame={start_frame} leaves {self.data.shape[1]} frames, "
                f"but {window_size} are required for one sample."
            )
            raise ValueError(msg)

        self.full_trajectory_mode = full_trajectory_mode
        self.autoencoder_mode = autoencoder_mode
        self.start_frame = start_frame
        self.n_steps_input = n_steps_input
        self.n_steps_output = n_steps_output
        self.stride = stride
        self.channel_idxs = channel_idxs

        # Destructured here: (N, T, *grid, C), with grid (W, H) on a Cartesian grid,
        # (nlat, nlon) on a regular grid on the sphere and (npix,) on HEALPix
        self.n_trajectories, self.n_timesteps, *grid, self.n_channels = self.data.shape
        if len(grid) == 2:
            self.width, self.height = grid

        # Windows are indexed, not stored. Window w of a trajectory holds frames
        # w * stride to w * stride + window_size - 1, the windows of
        # data[t].unfold(0, window_size, stride); __getitem__ reads only its own.
        self._window_size = window_size
        self._windows_per_trajectory = (self.n_timesteps - window_size) // stride + 1
        self.sample_trajectory_indices: list[int] = [
            index
            for index in self.trajectory_indices
            for _ in range(self._windows_per_trajectory)
        ]
        self.sample_window_indices: list[int] = (
            list(range(self._windows_per_trajectory)) * self.n_trajectories
        )

        if self.verbose:
            frame_shape = tuple(self.data.shape[2:])
            n_output_steps = (
                self.n_steps_input if self.autoencoder_mode else self.n_steps_output
            )
            print(f"Created {len(self)} subtrajectory samples")
            print(f"Each input sample shape: {(self.n_steps_input, *frame_shape)}")
            print(f"Each output sample shape: {(n_output_steps, *frame_shape)}")
            print(f"Data type: {self.dtype}")

    def _from_f(self, f):
        assert "data" in f, "HDF5 file must contain 'data' dataset"
        data = f["data"]
        # A tensor from a torch payload stays as loaded (memory-mapped by read_data),
        # and each item converts its own window to self.dtype. HDF5 is read whole.
        self.data = (
            data if torch.is_tensor(data) else torch.Tensor(data[:]).to(self.dtype)  # type: ignore # [N, T, W, H, C]  # noqa: PGH003
        )
        if isinstance(f, dict):
            self.grid_type = _parse_grid_type(f.get("grid_type"))
        if self.verbose:
            print(f"Loaded data shape: {self.data.shape}")
        # TODO: add the constant scalars
        self.constant_scalars = (
            torch.Tensor(f["constant_scalars"][:]).to(self.dtype)  # type: ignore  # noqa: PGH003
            if "constant_scalars" in f
            and f["constant_scalars"] is not None
            and f["constant_scalars"] != {}
            else None
        )  # [N, C]

        # Constant fields
        self.constant_fields = (
            torch.Tensor(f["constant_fields"][:]).to(  # type: ignore # noqa: PGH003
                self.dtype
            )  # [N, W, H, C]
            if "constant_fields" in f
            and f["constant_fields"] is not None
            and f["constant_fields"] != {}
            else None
        )
        self._channel_idxs_applied = bool(f.get("_channel_idxs_applied", False))
        applied_start_frame = f.get("_applied_start_frame", 0)
        self._applied_start_frame = (
            applied_start_frame[()].item()
            if isinstance(applied_start_frame, h5py.Dataset)
            else applied_start_frame
        )
        trajectory_indices = f.get("_trajectory_indices")
        self._preloaded_trajectory_indices = (
            trajectory_indices[()]
            if isinstance(trajectory_indices, h5py.Dataset)
            else trajectory_indices
        )

    def _set_trajectory_indices(self) -> None:
        """Read optional source IDs, defaulting to row indices for custom readers."""
        # Custom readers written before trajectory selection only populate tensors.
        trajectory_indices = getattr(self, "_preloaded_trajectory_indices", None)
        if trajectory_indices is None:
            trajectory_indices = getattr(self, "trajectory_indices", None)
        if trajectory_indices is None:
            trajectory_indices = range(self.data.shape[0])
        elif hasattr(trajectory_indices, "tolist"):
            trajectory_indices = trajectory_indices.tolist()
        self.trajectory_indices = list(trajectory_indices)

    def _select_trajectories(self, trajectories: int | Sequence[int] | None) -> None:
        """Select complete rows while retaining their original split indices."""
        self._set_trajectory_indices()
        available = self.trajectory_indices
        n_available = self.data.shape[0]
        if (
            len(available) != n_available
            or any(type(index) is not int or index < 0 for index in available)
            or len(set(available)) != n_available
        ):
            msg = "Preloaded trajectory indices must be unique and match the data rows."
            raise ValueError(msg)
        if trajectories is None:
            return

        selection: slice | list[int]
        if type(trajectories) is int:
            if not 1 <= trajectories <= n_available:
                msg = (
                    f"trajectories must be between 1 and {n_available}, "
                    f"got {trajectories}."
                )
                raise ValueError(msg)
            selection = slice(0, trajectories)
            selected_indices = available[:trajectories]
        elif isinstance(trajectories, Sequence) and not isinstance(
            trajectories, str | bytes
        ):
            selected_indices = list(trajectories)
            if any(type(index) is not int for index in selected_indices):
                msg = "Explicit trajectory indices must be integers."
                raise TypeError(msg)
            if not selected_indices or len(set(selected_indices)) != len(
                selected_indices
            ):
                msg = "Explicit trajectory indices must be non-empty and unique."
                raise ValueError(msg)
            positions = {index: position for position, index in enumerate(available)}
            missing = [index for index in selected_indices if index not in positions]
            if missing:
                msg = f"Unavailable trajectory indices: {missing}."
                raise ValueError(msg)
            selection = _as_index(
                [positions[index] for index in selected_indices], n_available
            )
        else:
            msg = (
                "trajectories must be None, a positive count or a sequence of indices."
            )
            raise TypeError(msg)

        self.data = self.data[selection]
        if self.constant_scalars is not None:
            self.constant_scalars = self.constant_scalars[selection]
        if self.constant_fields is not None:
            self.constant_fields = self.constant_fields[selection]
        self.trajectory_indices = selected_indices

    def read_data(self, data_path: str):
        """Read data.

        By default assumes HDF5 format in `data_path` with correct shape and fields.
        HDF5 files are read whole. A `.pt` file is memory-mapped
        (`torch.load(mmap=True)`), so each item reads only its own window; a file
        that cannot be mapped, such as one saved without the zip format, is
        loaded whole, with a warning.
        """
        self.data_path = data_path
        if self.data_path.endswith(".h5") or self.data_path.endswith(".hdf5"):
            with h5py.File(self.data_path, "r") as f:
                self._from_f(f)
        if self.data_path.endswith(".pt"):
            try:
                payload = torch.load(self.data_path, mmap=True)
            except RuntimeError as error:
                warnings.warn(
                    f"Cannot memory-map {self.data_path} ({error}); "
                    "loading it whole into memory.",
                    stacklevel=2,
                )
                payload = torch.load(self.data_path)
            self._from_f(payload)

    def parse_data(self, data: dict | None):
        """Parse data from a dictionary."""
        if data is not None:
            # A tensor is kept as given (no copy); items convert their windows.
            self.data = (
                data["data"]
                if torch.is_tensor(data["data"])
                else torch.tensor(data["data"], dtype=self.dtype)
            )
            self.constant_scalars = data.get("constant_scalars", None)
            self.constant_fields = data.get("constant_fields", None)
            self._channel_idxs_applied = bool(data.get("_channel_idxs_applied", False))
            self._applied_start_frame = data.get("_applied_start_frame", 0)
            self._preloaded_trajectory_indices = data.get("_trajectory_indices")
            self.grid_type = _parse_grid_type(data.get("grid_type"))
            return
        msg = "No data provided to parse."
        raise ValueError(msg)

    def to_preloaded_data(self) -> dict[str, Any]:
        """Return the in-memory payload accepted by ``data=`` without copying.

        The grid is stored as its string, so the payload saves and loads with
        `torch.load(weights_only=True)`.
        """
        return {
            "data": self.data,
            "constant_scalars": self.constant_scalars,
            "constant_fields": self.constant_fields,
            "_channel_idxs_applied": self._channel_idxs_applied,
            "_applied_start_frame": self._applied_start_frame,
            "_trajectory_indices": self.trajectory_indices,
            "grid_type": None if self.grid_type is None else self.grid_type.value,
        }

    def __len__(self):  # noqa: D105
        return self.n_trajectories * self._windows_per_trajectory

    def __getitem__(self, idx):
        """Get item at index, reading only the frames of its window."""
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        trajectory, window = divmod(idx, self._windows_per_trajectory)
        start = window * self.stride
        # The frames of this window, a view of the data when the dtype matches.
        # collate_batches stacks the items into new tensors, so no copy is needed.
        fields = self.data[trajectory, start : start + self._window_size].to(self.dtype)
        input_fields = fields[: self.n_steps_input]
        output_fields = (
            input_fields if self.autoencoder_mode else fields[self.n_steps_input :]
        )
        if self.use_normalization and self.norm is not None:
            input_fields = self.normalize_channels(input_fields)
            output_fields = self.normalize_channels(output_fields)

        item = {
            "input_fields": input_fields,
            "output_fields": output_fields,
        }
        if self.constant_scalars is not None:
            item["constant_scalars"] = self.constant_scalars[trajectory].to(self.dtype)
        if self.constant_fields is not None:
            item["constant_fields"] = self.constant_fields[trajectory].to(self.dtype)

        if self.grid_type is None:
            return self.to_sample(item)
        return self.to_spherical_sample(item, self.grid_type)


class ReactionDiffusionDataset(SpatioTemporalDataset):
    """Reaction-Diffusion dataset."""

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.metadata = Metadata(
            dataset_name="ReactionDiffusion",
            n_spatial_dims=2,
            spatial_resolution=self.data.shape[-3:-1],
            scalar_names=[],
            constant_scalar_names=["beta", "d"],
            field_names={0: ["U", "V"]},
            constant_field_names={},
            boundary_condition_types=["periodic", "periodic"],
            n_files=0,
            n_trajectories_per_file=[],
            n_steps_per_trajectory=[self.data.shape[1]] * self.data.shape[0],
            grid_type=GridType.CARTESIAN,
        )


class AdvectionDiffusionDataset(SpatioTemporalDataset):
    """Advection-Diffusion dataset."""

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.metadata = Metadata(
            dataset_name="AdvectionDiffusion",
            n_spatial_dims=2,
            spatial_resolution=self.data.shape[-3:-1],
            scalar_names=[],
            constant_scalar_names=["nu", "mu"],
            field_names={0: ["vorticity"]},
            constant_field_names={},
            boundary_condition_types=["periodic", "periodic"],
            n_files=0,
            n_trajectories_per_file=[],
            n_steps_per_trajectory=[self.data.shape[1]] * self.data.shape[0],
            grid_type=GridType.CARTESIAN,
        )


class BOUTDataset(SpatioTemporalDataset):
    """BOUT++ dataset."""

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.metadata = Metadata(
            dataset_name="BOUT++",
            n_spatial_dims=2,
            spatial_resolution=self.data.shape[-3:-1],
            scalar_names=[],
            constant_scalar_names=[
                f"const{i}"
                for i in range(self.constant_scalars.shape[-1])  # type: ignore  # noqa: PGH003
            ],
            field_names={0: ["vorticity"]},
            constant_field_names={},
            boundary_condition_types=["periodic", "periodic"],
            n_files=0,
            n_trajectories_per_file=[],
            n_steps_per_trajectory=[self.data.shape[1]] * self.data.shape[0],
            grid_type=GridType.CARTESIAN,
        )


class TheWell(SpatioTemporalDataset):
    """A wrapper around The Well's WellDataset to provide Batch objects."""

    well_dataset: WellDataset

    def __init__(
        self,
        path: None | str = None,
        normalization_path: str = "../stats.yaml",
        well_base_path: None | str = None,
        well_dataset_name: None | str = None,
        well_split_name: Literal["train", "valid", "test", None] = None,
        include_filters: list[str] | None = None,
        exclude_filters: list[str] | None = None,
        use_normalization: bool = False,
        normalization_type: (
            None | Callable[..., Any] | ZScoreNormalization
        ) = ZScoreNormalization,
        max_rollout_steps=100,
        n_steps_input: int = 1,
        n_steps_output: int = 1,
        min_dt_stride: int = 1,
        max_dt_stride: int = 1,
        flatten_tensors: bool = True,
        cache_small: bool = True,
        max_cache_size: float = 1e9,
        return_grid: bool = True,
        boundary_return_type: str = "padding",
        full_trajectory_mode: bool = False,
        autoencoder_mode: bool = False,
        name_override: None | str = None,
        transform: None | Augmentation = None,
        min_std: float = 1e-4,
        storage_options: None | dict = None,
    ):
        # Not calling super().__init__() - TheWell uses WellDataset, not self.data
        Dataset.__init__(self)
        exclude_filters = exclude_filters or []
        include_filters = include_filters or []
        self.autoencoder_mode = autoencoder_mode
        self.n_steps_input = n_steps_input
        self.n_steps_output = n_steps_output
        self.full_trajectory_mode = full_trajectory_mode
        self.use_normalization = use_normalization

        self.well_dataset = WellDataset(
            path=path,
            normalization_path=normalization_path,
            well_base_path=well_base_path,
            well_dataset_name=well_dataset_name,
            well_split_name=well_split_name,
            include_filters=include_filters,
            exclude_filters=exclude_filters,
            use_normalization=use_normalization,
            normalization_type=normalization_type,  # type: ignore ZScoreNormalization can be used here
            max_rollout_steps=max_rollout_steps,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output if not autoencoder_mode else 0,
            min_dt_stride=min_dt_stride,
            max_dt_stride=max_dt_stride,
            flatten_tensors=flatten_tensors,
            cache_small=cache_small,
            max_cache_size=max_cache_size,
            return_grid=return_grid,
            boundary_return_type=boundary_return_type,
            full_trajectory_mode=full_trajectory_mode,
            name_override=name_override,
            transform=transform,
            min_std=min_std,
            storage_options=storage_options,
        )
        # Model setup needs the same normalizer used by the loader to restore
        # physical units in evaluation; unnormalized loaders expose None.
        self.norm = self.well_dataset.norm
        if use_normalization and normalization_type and self.norm is None:
            msg = (
                "The Well normalization was requested, but statistics could not "
                f"be loaded from {self.well_dataset.normalization_path!r}."
            )
            raise ValueError(msg)
        self.well_metadata = self.well_dataset.metadata

    def __len__(self) -> int:  # noqa: D105
        return len(self.well_dataset)

    def __getitem__(self, index) -> Sample:  # noqa: D105
        data = self.well_dataset.__getitem__(index)
        if self.autoencoder_mode:
            # Replace output_fields with input_fields for autoencoder training
            data["output_fields"] = data["input_fields"]
        return self.to_sample(data)
