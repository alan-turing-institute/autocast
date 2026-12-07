import pytest
import torch
from the_well.data.normalization import RMSNormalization, ZScoreNormalization

from autocast.data.datamodule import SpatioTemporalDataModule
from autocast.data.dataset import SpatioTemporalDataset


@pytest.mark.parametrize("autoencoder_mode", [False, True])
@pytest.mark.parametrize("channel_idxs", [None, (1, 0)])
@pytest.mark.parametrize("normalization_type", [ZScoreNormalization, RMSNormalization])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normalized_cache_preserves_samples_and_raw_payload(
    autoencoder_mode, channel_idxs, normalization_type, dtype
):
    data = {
        "data": torch.randn(3, 8, 2, 3, 2, generator=torch.Generator().manual_seed(1)),
        "constant_scalars": torch.arange(3.0)[:, None],
        "constant_fields": torch.randn(3, 2, 3, 1),
    }
    stats = {
        "stats": {
            "mean": {"a": 0.3, "b": -0.7},
            "std": {"a": 1.7, "b": 0.9},
            "mean_delta": {"a": 0.0, "b": 0.0},
            "std_delta": {"a": 1.0, "b": 1.0},
            "rms": {"a": 1.7, "b": 0.9},
            "rms_delta": {"a": 1.0, "b": 1.0},
        },
        "core_field_names": ["a", "b"],
        "constant_field_names": [],
    }
    kwargs = {
        "data_path": None,
        "data": data,
        "n_steps_input": 1,
        "n_steps_output": 2,
        "stride": 2,
        "channel_idxs": channel_idxs,
        "start_frame": 1,
        "trajectories": [2, 0],
        "autoencoder_mode": autoencoder_mode,
        "use_normalization": True,
        "normalization_stats": stats,
        "normalization_type": normalization_type,
        "dtype": dtype,
    }
    raw = SpatioTemporalDataset(**kwargs)
    cached = SpatioTemporalDataset(**kwargs, cache_normalized=True)

    assert cached.sample_trajectory_indices == raw.sample_trajectory_indices
    assert cached.sample_window_indices == raw.sample_window_indices
    assert cached.norm is not None
    torch.testing.assert_close(cached.data, raw.data, rtol=0, atol=0)
    for index in range(len(raw)):
        for field in (
            "input_fields",
            "output_fields",
            "constant_scalars",
            "constant_fields",
        ):
            torch.testing.assert_close(
                getattr(cached[index], field),
                getattr(raw[index], field),
                rtol=0,
                atol=0,
            )
    reused = SpatioTemporalDataset(
        **(kwargs | {"data": cached.to_preloaded_data(), "trajectories": None})
    )
    torch.testing.assert_close(
        reused[0].input_fields, raw[0].input_fields, rtol=0, atol=0
    )


def test_datamodule_caches_only_training_fields():
    data = {"data": torch.randn(2, 5, 2, 2, 1)}
    stats = {
        "stats": {
            "mean": {"a": 2.0},
            "std": {"a": 3.0},
            "mean_delta": {"a": 0.0},
            "std_delta": {"a": 1.0},
        },
        "core_field_names": ["a"],
        "constant_field_names": [],
    }
    kwargs = {
        "data_path": None,
        "data": dict.fromkeys(("train", "valid", "test"), data),
        "use_normalization": True,
        "normalization_stats": stats,
        "num_workers": 0,
    }
    reference = SpatioTemporalDataModule(**kwargs)
    cached = SpatioTemporalDataModule(**kwargs, cache_normalized_training_data=True)
    assert cached.train_dataset._normalization_cached
    assert not cached.val_dataset._normalization_cached
    assert not cached.rollout_val_dataset._normalization_cached
    torch.testing.assert_close(
        cached.rollout_val_dataset[0].output_fields,
        reference.rollout_val_dataset[0].output_fields,
        rtol=0,
        atol=0,
    )
