# Hugging Face parquet datasets

`SpatioTemporalHFDataset` reads trajectories stored as parquet, one row per
trajectory, with Hugging Face `datasets`, and returns the items of
`SpatioTemporalDataset`: windows, trajectory selection, `start_frame`, channel
selection and normalisation work in the same way. `SpatioTemporalHFDataModule`
builds the training, validation and test splits of such a dataset, as
`TheWellDataModule` does for The Well. Both live in `autocast.data.hf_dataset`.

## Expected format

Each row holds one trajectory, with the grid flattened to $G$ points:

| Column | `datasets` feature | Required | Content |
| :-- | :-- | :-- | :-- |
| `fields` | `Array3D(shape=(None, G, C), dtype="float32")` | yes | the trajectory, $(T, G, C)$: $T$ frames of $C$ channels |
| `grid_type` | `Value("string")` | yes | torch-harmonics name of the grid, for example `"legendre-gauss"` |
| `grid_shape` | `List(Value("int32"))` | yes | shape of the grid before flattening, for example `[nlat, nlon]`; its product is $G$ |
| `constant_fields` | `Array2D(shape=(G, C_c), dtype="float32")` | no | fields constant in time, on the same grid |
| `constant_scalars` | `List(Value("float32"))` | no | scalar parameters of the trajectory |

All the rows of a dataset must share one grid type, one grid shape and one
number of frames $T$; the loader checks both and raises otherwise. The `None` in
the shape of `fields` leaves $T$ out of the feature type. Other columns, such as
the channel names or the source of a run, are ignored by the loader.

`ds1_galewsky` of
[`alan-turing-aiphys/aiphys-datasets`](https://huggingface.co/datasets/alan-turing-aiphys/aiphys-datasets)
follows this layout: `fields` of shape $(241, 294912, 3)$ (the height $h$ and
the two wind components on the $384 \times 768$ Gauss-Legendre grid),
`constant_fields` of shape $(294912, 2)$ (the Coriolis parameter $f$ and the
topography $h_s$), the scalar parameters of the run, and one row group per
trajectory.

A file in this format can be written with `datasets`:

```python
import datasets

n_points, n_channels, n_constant_channels = 384 * 768, 3, 2
features = datasets.Features(
    {
        "fields": datasets.Array3D(shape=(None, n_points, n_channels), dtype="float32"),
        "constant_fields": datasets.Array2D(
            shape=(n_points, n_constant_channels), dtype="float32"
        ),
        "constant_scalars": datasets.List(datasets.Value("float32")),
        "grid_type": datasets.Value("string"),
        "grid_shape": datasets.List(datasets.Value("int32"), length=2),
    }
)
# rows: one list entry per trajectory, with fields as numpy arrays (T, G, C)
datasets.Dataset.from_dict(rows, features=features).to_parquet(
    "train/shard_0000.parquet", batch_size=1
)
```

`batch_size=1` writes one trajectory at a time, each in its own row group.

## Loading a dataset

From a dataset repo, `config` and `split` select the parquet files that the
dataset card lists for that split. Files already in the Hugging Face cache
(`$HF_HOME/hub`, for example from `hf download`) are not downloaded again:

```python
from autocast.data.hf_dataset import SpatioTemporalHFDataset

dataset = SpatioTemporalHFDataset(
    repo_id="alan-turing-aiphys/aiphys-datasets",
    config="ds1_galewsky_sample",
    split="test",
    n_steps_input=1,
    n_steps_output=4,
)
```

From parquet files, `parquet_path` takes a path, a glob or a list of them,
local or `hf://`, in place of `repo_id`, `config` and `split`:

```python
dataset = SpatioTemporalHFDataset(
    parquet_path="ds1_galewsky/test/*.parquet", n_steps_input=1, n_steps_output=4
)
```

On a grid on the sphere the items are `SphericalSample`s, with `input_fields`
of shape $(n_\text{in}, G, C)$, `output_fields` of shape $(n_\text{out}, G, C)$
and the grid in `grid_type` and `grid_shape`.

The first load converts the parquet files into a memory-mapped Arrow table
under `$HF_HOME/datasets`, and each item then reads only the frames of its
window from it. For ds1 the table is about 1.5 times the size of the parquet
files: 4.56 GB for the 3.13 GB test shard of 4 trajectories.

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

The splits are `train`, `validation` and `test` of the configuration, or, with
`data_path` in place of `repo_id` and `config`, the parquet files in the
`train`, `valid` and `test` folders of a local directory. As in
`TheWellDataModule`, `rollout_val_dataloader` gives whole trajectories of the
training split and `rollout_test_dataloader` whole trajectories of the test
split.

The CLI builds the same datamodule from `configs/datamodule/ds1_galewsky.yaml`.
Select it with `datamodule=ds1_galewsky`, the sample with
`datamodule.config=ds1_galewsky_sample`, and a local folder with
`datamodule.repo_id=null datamodule.config=null datamodule.data_path=/path/to/ds1_galewsky`.

```{eval-rst}
.. automodule:: autocast.data.hf_dataset
   :members:
```
