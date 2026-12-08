# Hugging Face parquet datasets

`autocast.data.hf_dataset` loads trajectories stored as parquet files, one row
per trajectory, with Hugging Face `datasets`. `HFTrajectoryDataset` indexes the
windows of the trajectories of a split, as `SpatioTemporalDataset` does for a
`.pt` file, and `SpatioTemporalHFDataModule` builds the training, validation,
test and rollout loaders, as `SpatioTemporalDataModule` does. The windows, the
trajectory selection, `start_frame`, the channel selection and the
normalisation follow `SpatioTemporalDataset`, and the two datasets share the
normalisation and the construction of the samples through `BatchMixin`.

## Expected format

Each row holds one trajectory, with the grid flattened to $G$ points.

| Column | `datasets` feature | Required | Content |
| :-- | :-- | :-- | :-- |
| `fields` | `Array3D(shape=(T, G, C), dtype="float32")` | yes | the trajectory: $T$ frames of $C$ channels |
| `grid_type` | `Value("string")` | yes | torch-harmonics name of the grid, for example `"legendre-gauss"`, or `"cartesian"` |
| `grid_shape` | `List(Value("int32"))` | yes | shape of the grid before flattening, for example `[nlat, nlon]`; its product is $G$ |
| `constant_fields` | `Array2D(shape=(G, C_c), dtype="float32")` | no | fields constant in time, on the same grid |
| `constant_scalars` | `List(Value("float32"))` | no | scalar parameters of the trajectory |

The feature of `fields` records the number of frames $T$, so the loader computes
the number of windows of a row from the schema, without reading any row. The
loader ignores the other columns, such as the channel names or the source of a
run.

`ds1_galewsky` of
[`alan-turing-aiphys/aiphys-datasets`](https://huggingface.co/datasets/alan-turing-aiphys/aiphys-datasets)
follows this layout. Its `fields` have the shape $(241, 294912, 3)$, the height
$h$ and the two wind components on the $384 \times 768$ Gauss-Legendre grid, and
its `constant_fields` have the shape $(294912, 2)$, the Coriolis parameter $f$
and the orography $h_s$. Each row also holds the scalar parameters of the run,
and each trajectory forms one row group.

The following code writes a file in this format with `datasets` and `pyarrow`.

```python
import datasets
import pyarrow.parquet as pq

n_frames, n_points, n_channels, n_constant_channels = 241, 384 * 768, 3, 2
features = datasets.Features(
    {
        "fields": datasets.Array3D(
            shape=(n_frames, n_points, n_channels), dtype="float32"
        ),
        "constant_fields": datasets.Array2D(
            shape=(n_points, n_constant_channels), dtype="float32"
        ),
        "constant_scalars": datasets.List(datasets.Value("float32")),
        "grid_type": datasets.Value("string"),
        "grid_shape": datasets.List(datasets.Value("int32"), length=2),
    }
)
# rows: one list entry per trajectory, with fields as numpy arrays (T, G, C)
table = datasets.Dataset.from_dict(rows, features=features).data.table
pq.write_table(
    table,
    "train/shard_0000.parquet",
    row_group_size=1,
    compression="zstd",
    compression_level=1,
    use_dictionary=False,
)
```

The table keeps the features in its schema metadata, and `load_dataset` reads
them back. With `row_group_size=1`, each trajectory forms its own row group. Dictionary encoding is off, since it made the ds1
files 32% larger and four times slower to write. `Dataset.to_parquet` sets its
own compression and dictionary encoding for every column, so the files are
written with `pq.write_table`.

## Downloading and preparing a dataset once

The first `load_dataset` of a configuration converts the parquet files of all its splits into an uncompressed Arrow copy under
`$HF_HOME/datasets`, about 1.5 times the size of the parquet files, and later
loads reuse that copy. `autocast download` writes this copy once, on a login
node or in a CPU job, with the datamodule overrides of the later runs.

```bash
autocast download datamodule=ds1_galewsky datamodule.config=ds1_galewsky_sample --num-proc 8
```

The files then lie in the Hugging Face cache (`$HF_HOME/hub`), and a run with
the same overrides and the same `HF_HOME` starts without any conversion. With
`--path`, the command puts the parquet files of the configuration in a chosen
folder, with their repo layout, and prepares the copy of each split folder.

```bash
autocast download datamodule=ds1_galewsky datamodule.config=ds1_galewsky_sample --path /scratch/aiphys
```

The command prints the `datamodule.data_path` of the later runs, here
`/scratch/aiphys/ds1_galewsky`. One `--path` holds the files of one
configuration, since the datamodule reads every parquet file of its split
folders.

Before writing rows to the Arrow copy, `datasets` holds `--writer-batch-size`
rows in memory, 5 by default. With this default, the preparation of
`ds1_galewsky_sample` reached a peak memory of 23.7 GB, so `autocast download`
on ds1 needs a machine with about 24 GB. A run that starts before
`autocast download` writes the copy with the `datasets` default of 1000
rows, 853 MB each on ds1, and runs out of memory, so run `autocast download`
first. `hf download` fetches the files without the conversion.

```bash
hf download alan-turing-aiphys/aiphys-datasets --repo-type dataset --include "ds1_galewsky/test/*" --local-dir /scratch/aiphys
```

## Loading a split

From a dataset repo, `config` and `split` select the parquet files listed on the
dataset card for that split. From parquet files, `parquet_path` takes a path, a
glob or a list of them.

```python
from autocast.data.hf_dataset import HFTrajectoryDataset

windows = HFTrajectoryDataset(
    repo_id="alan-turing-aiphys/aiphys-datasets",
    config="ds1_galewsky_sample",
    split="test",
    n_steps_input=1,
    n_steps_output=4,
)
rollouts = HFTrajectoryDataset(
    parquet_path="/scratch/aiphys/ds1_galewsky/test/*.parquet",
    n_steps_input=1,
    full_trajectory_mode=True,
)
```

`load_dataset` opens the Arrow copy as a memory map, and item $i$ of the dataset
is window $i \bmod W$ of trajectory $\lfloor i / W \rfloor$, with $W$ windows
per trajectory. An item reads the $n_\text{in} + n_\text{out}$ frames of its
window only, 17.7 MB on ds1 for $n_\text{in} = 1$ and $n_\text{out} = 4$, out of
the 853 MB of the trajectory. On a grid on the sphere the items are
`SphericalSample`s, with `input_fields` of shape $(n_\text{in}, G, C)$,
`output_fields` of shape $(n_\text{out}, G, C)$ and the grid in `grid_type` and
`grid_shape`. On a Cartesian grid the items are `Sample`s on the grid of
`grid_shape`. With `full_trajectory_mode=True`, each item is a whole trajectory,
with the first $n_\text{in}$ frames as input and the other frames as output. The
dataset exposes the `sample_trajectory_indices` and `sample_window_indices` used
by the evaluation.

## Datamodule and CLI

```python
from autocast.data.hf_dataset import SpatioTemporalHFDataModule

datamodule = SpatioTemporalHFDataModule(
    repo_id="alan-turing-aiphys/aiphys-datasets",
    config="ds1_galewsky_sample",
    n_steps_input=1,
    n_steps_output=4,
    batch_size=4,
)
batch = next(iter(datamodule.train_dataloader()))
```

The splits are `train`, `validation` and `test` of the configuration or, with
`data_path` in place of `repo_id` and `config`, the parquet files in the
`train`, `valid` and `test` folders of a local directory. As in
`SpatioTemporalDataModule`, the training loader shuffles its windows,
`rollout_val_dataloader` gives whole trajectories of the training split and
`rollout_test_dataloader` whole trajectories of the test split. The datasets are
map-style, so under DDP Lightning replaces the sampler of the training loader by
a `DistributedSampler`, and each process reads its own share of the windows,
shuffled again at every epoch.

The CLI builds the same datamodule from `configs/datamodule/ds1_galewsky.yaml`.
`datamodule=ds1_galewsky` selects this configuration,
`datamodule.config=ds1_galewsky_sample` the sample, and
`datamodule.repo_id=null datamodule.config=null datamodule.data_path=/scratch/aiphys/ds1_galewsky`
a local folder.

```{eval-rst}
.. automodule:: autocast.data.hf_dataset
   :members:
```
