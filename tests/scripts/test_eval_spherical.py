"""The evaluation keeps spherical batches and their grid, with quadrature metrics."""

import torch

from autocast.benchmarking.inference import make_synthetic_batch
from autocast.metrics.deterministic import MSE
from autocast.scripts.eval.encoder_processor_decoder import (
    SPHERICAL_METRICS,
    _crop_rollout_batch_start,
    build_weighted_metric,
)
from autocast.types import GridType, SphericalBatch

N_LAT, N_LON = 4, 8


def make_spherical_batch() -> SphericalBatch:
    n_points = N_LAT * N_LON
    return SphericalBatch(
        input_fields=torch.randn(2, 2, n_points, 3),
        output_fields=torch.randn(2, 6, n_points, 3),
        constant_scalars=torch.randn(2, 4),
        constant_fields=torch.randn(2, n_points, 2),
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(N_LAT, N_LON),
    )


def test_rollout_start_crop_keeps_the_grid():
    batch = make_spherical_batch()

    cropped = _crop_rollout_batch_start(batch, rollout_start=3)

    assert type(cropped) is SphericalBatch
    assert cropped.grid_shape == (N_LAT, N_LON)
    assert cropped.input_fields.shape[1] == 2
    assert cropped.output_fields.shape[1] == 4
    trajectory = torch.cat([batch.input_fields, batch.output_fields], dim=1)
    assert torch.equal(cropped.input_fields, trajectory[:, 2:4])


def test_synthetic_benchmark_batch_keeps_the_grid():
    synthetic = make_synthetic_batch(make_spherical_batch(), batch_size=3)

    assert type(synthetic) is SphericalBatch
    assert synthetic.grid_type is GridType.LEGENDRE_GAUSS
    assert synthetic.input_fields.shape[0] == 3


def test_spherical_metrics_are_the_ones_with_quadrature_weights():
    assert {"mse", "vrmse_v2", "crps", "afcrps", "ssr_pooled", "winkler"} <= set(
        SPHERICAL_METRICS
    )
    assert not {"psrmse", "pscc", "energy", "scale_bands", "collection_coverage"} & (
        set(SPHERICAL_METRICS)
    )


def test_metrics_on_healpix_keep_plain_means():
    metric = build_weighted_metric(MSE, "healpix", (192,))

    assert metric.quadrature_weights is None
