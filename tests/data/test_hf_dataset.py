"""Loading and iterating parquet trajectories with the HF datamodule.

A local folder in the layout of aiphys-datasets (train, valid and test folders of
parquet files, one row per trajectory) is loaded through the Arrow copy, every split
is iterated to the end, and a DDP run on two CPU processes reads each training window
exactly once.
"""

import os

import datasets
import datasets.config
import lightning as L
import pyarrow.parquet as pq
import pytest
import torch
from hydra import compose, initialize_config_dir

from autocast.data.hf_dataset import SpatioTemporalHFDataModule
from autocast.scripts.setup import setup_datamodule
from autocast.types import SphericalBatch

GRID_SHAPE = (4, 8)
N_POINTS = GRID_SHAPE[0] * GRID_SHAPE[1]
N_FRAMES, N_CHANNELS, N_CONSTANT_CHANNELS, N_SCALARS = 7, 3, 2, 4
N_STEPS_INPUT, N_STEPS_OUTPUT, BATCH_SIZE = 1, 4, 2
WINDOWS_PER_ROW = N_FRAMES - N_STEPS_INPUT - N_STEPS_OUTPUT + 1
ROWS_PER_SPLIT = {"train": 4, "valid": 2, "test": 2}
FEATURES = datasets.Features(
    {
        "fields": datasets.Array3D(
            shape=(N_FRAMES, N_POINTS, N_CHANNELS), dtype="float32"
        ),
        "constant_fields": datasets.Array2D(
            shape=(N_POINTS, N_CONSTANT_CHANNELS), dtype="float32"
        ),
        "constant_scalars": datasets.List(datasets.Value("float32")),
        "grid_type": datasets.Value("string"),
        "grid_shape": datasets.List(datasets.Value("int32"), length=2),
    }
)


@pytest.fixture
def dataset_folder(tmp_path, monkeypatch):
    """Split folders of random trajectories, and the fields of each split."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    generator = torch.Generator().manual_seed(0)
    fields = {}
    for split, n_rows in ROWS_PER_SPLIT.items():
        fields[split] = torch.randn(
            n_rows, N_FRAMES, N_POINTS, N_CHANNELS, generator=generator
        )
        table = datasets.Dataset.from_dict(
            {
                "fields": list(fields[split].numpy()),
                "constant_fields": list(
                    torch.randn(
                        n_rows, N_POINTS, N_CONSTANT_CHANNELS, generator=generator
                    ).numpy()
                ),
                "constant_scalars": list(
                    torch.randn(n_rows, N_SCALARS, generator=generator).numpy()
                ),
                "grid_type": ["legendre-gauss"] * n_rows,
                "grid_shape": [list(GRID_SHAPE)] * n_rows,
            },
            features=FEATURES,
        ).data.table
        (tmp_path / "ds" / split).mkdir(parents=True)
        pq.write_table(
            table,
            tmp_path / "ds" / split / "shard_0000.parquet",
            row_group_size=1,
            compression="zstd",
            compression_level=1,
            use_dictionary=False,
        )
    return tmp_path / "ds", fields


def windows_of(fields: torch.Tensor) -> torch.Tensor:
    """Every window of every trajectory, trajectory by trajectory: (N, w, G, C)."""
    windows = fields.unfold(1, N_STEPS_INPUT + N_STEPS_OUTPUT, 1)
    return windows.permute(0, 1, 4, 2, 3).flatten(0, 1)


def test_the_datamodule_iterates_every_window_of_each_split(dataset_folder):
    folder, fields = dataset_folder
    datamodule = SpatioTemporalHFDataModule(
        data_path=str(folder),
        n_steps_input=N_STEPS_INPUT,
        n_steps_output=N_STEPS_OUTPUT,
        batch_size=BATCH_SIZE,
    )
    loaders = {
        "train": datamodule.train_dataloader(),
        "valid": datamodule.val_dataloader(),
        "test": datamodule.test_dataloader(),
    }

    for split, loader in loaders.items():
        batches = list(loader)
        assert all(type(batch) is SphericalBatch for batch in batches), split
        assert all(batch.grid_shape == GRID_SHAPE for batch in batches), split
        windows = torch.cat(
            [
                torch.cat([batch.input_fields, batch.output_fields], dim=1)
                for batch in batches
            ]
        )
        expected = windows_of(fields[split])
        if split == "train":
            # Shuffled: the same windows, in another order
            assert not torch.equal(windows, expected)
            assert torch.equal(
                torch.unique(windows.flatten(1), dim=0),
                torch.unique(expected.flatten(1), dim=0),
            )
        else:
            # Not shuffled: window by window, trajectory by trajectory
            assert torch.equal(windows, expected), split

    rollouts = list(datamodule.rollout_test_dataloader())
    assert torch.equal(
        torch.cat([batch.input_fields for batch in rollouts]),
        fields["test"][:, :N_STEPS_INPUT],
    )
    assert torch.equal(
        torch.cat([batch.output_fields for batch in rollouts]),
        fields["test"][:, N_STEPS_INPUT:],
    )


def test_full_trajectory_mode_gives_whole_trajectories(dataset_folder):
    folder, fields = dataset_folder
    datamodule = SpatioTemporalHFDataModule(
        data_path=str(folder),
        n_steps_input=N_STEPS_INPUT,
        batch_size=BATCH_SIZE,
        full_trajectory_mode=True,
    )

    batches = list(datamodule.test_dataloader())

    assert torch.equal(
        torch.cat([batch.output_fields for batch in batches]),
        fields["test"][:, N_STEPS_INPUT:],
    )


def test_the_cli_config_loads_a_local_folder(REPO_ROOT, dataset_folder):
    folder, fields = dataset_folder
    with initialize_config_dir(
        version_base=None, config_dir=str(REPO_ROOT / "src" / "autocast" / "configs")
    ):
        cfg = compose(
            config_name="encoder_processor_decoder",
            overrides=[
                "datamodule=ds1_galewsky",
                "datamodule.repo_id=null",
                "datamodule.config=null",
                f"datamodule.data_path={folder}",
            ],
        )

    datamodule, _, stats = setup_datamodule(cfg)
    batch = next(iter(datamodule.test_dataloader()))

    assert type(stats["example_batch"]) is SphericalBatch
    assert stats["n_steps_output"] == 4
    assert stats["n_constant_field_channels"] == N_CONSTANT_CHANNELS
    assert torch.equal(batch.input_fields[0, 0], fields["test"][0, 0])


class RecordWindows(L.LightningModule):
    """Saves the input fields of every training batch of its rank."""

    def __init__(self, out_dir):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.out_dir = out_dir
        self.inputs = []

    def training_step(self, batch, batch_idx):  # noqa: ARG002
        self.inputs.append(batch.input_fields)
        return self.weight * batch.input_fields.mean()

    def on_train_epoch_end(self):
        torch.save(torch.cat(self.inputs), self.out_dir / f"rank_{self.global_rank}.pt")

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


@pytest.mark.skipif(
    os.name != "posix",
    reason="The torch 2.10 Windows wheels have no gloo transport (libuv)",
)
def test_ddp_ranks_read_disjoint_windows(dataset_folder, tmp_path):
    folder, fields = dataset_folder
    datamodule = SpatioTemporalHFDataModule(
        data_path=str(folder),
        n_steps_input=N_STEPS_INPUT,
        n_steps_output=N_STEPS_OUTPUT,
        batch_size=BATCH_SIZE,
        num_workers=0,
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
        max_epochs=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )

    trainer.fit(RecordWindows(tmp_path), datamodule=datamodule)

    rank_inputs = [torch.load(tmp_path / f"rank_{rank}.pt") for rank in (0, 1)]
    n_windows = ROWS_PER_SPLIT["train"] * WINDOWS_PER_ROW
    assert [len(inputs) for inputs in rank_inputs] == [n_windows // 2] * 2
    assert torch.equal(
        torch.unique(torch.cat(rank_inputs).flatten(1), dim=0),
        torch.unique(windows_of(fields["train"])[:, :N_STEPS_INPUT].flatten(1), dim=0),
    )
