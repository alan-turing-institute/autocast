"""Metrics reduce space with plain means, or with the quadrature of a spherical grid."""

import pytest
import torch
from torchmetrics import MetricCollection

from autocast.metrics.base import weight_metrics_by_quadrature
from autocast.metrics.coverage import MultiCoverage
from autocast.metrics.deterministic import (
    MAE,
    MSE,
    RMSE,
    VMSE2,
    VRMSE,
    PowerSpectrumRMSE,
)
from autocast.metrics.ensemble import (
    CRPS,
    EnergyScore,
    PooledSpreadSkillRatio,
    SpreadSkillRatio,
)

N_POINTS, N_MEMBERS = 12, 4


@pytest.fixture
def fields():
    generator = torch.Generator().manual_seed(0)
    y_pred = torch.randn(2, 3, N_POINTS, 2, generator=generator)
    y_true = torch.randn(2, 3, N_POINTS, 2, generator=generator)
    members = y_pred.unsqueeze(-1) + torch.randn(
        2, 3, N_POINTS, 2, N_MEMBERS, generator=generator
    )
    return y_pred, y_true, members


@pytest.fixture
def weights():
    return torch.rand(N_POINTS, generator=torch.Generator().manual_seed(1)) + 0.5


def test_unweighted_scores_are_the_plain_torch_reductions(fields):
    y_pred, y_true, _ = fields
    squared = (y_pred - y_true) ** 2

    assert torch.equal(MSE()._score(y_pred, y_true), torch.mean(squared, dim=(-2,)))
    assert torch.equal(
        MAE()._score(y_pred, y_true), torch.mean((y_pred - y_true).abs(), dim=(-2,))
    )
    assert torch.equal(
        VRMSE()._score(y_pred, y_true),
        torch.sqrt(torch.mean(squared, dim=(-2,)))
        / (torch.std(y_true, dim=(-2,)) + 1e-7),
    )
    assert torch.equal(
        VMSE2()._score(y_pred, y_true),
        torch.mean(squared, dim=(-2,)) / (torch.var(y_true, dim=(-2,)) + 1e-6),
    )


def test_weighted_mean_is_the_quadrature(fields, weights):
    y_pred, y_true, _ = fields
    metric = MSE()

    metric.weight_by_quadrature(weights)

    expected = torch.einsum(
        "btgc,g->btc", (y_pred - y_true) ** 2, weights / weights.sum()
    )
    torch.testing.assert_close(metric._score(y_pred, y_true), expected)


def test_uniform_weights_give_the_plain_mean(fields):
    y_pred, y_true, _ = fields
    weighted = RMSE()

    weighted.weight_by_quadrature(torch.ones(N_POINTS))

    torch.testing.assert_close(
        weighted._score(y_pred, y_true), RMSE()._score(y_pred, y_true)
    )


def test_weighted_variance_is_the_population_variance(fields, weights):
    y_pred, y_true, _ = fields
    metric = VMSE2()

    metric.weight_by_quadrature(weights)

    normalised = weights / weights.sum()
    mean = torch.einsum("btgc,g->btc", y_true, normalised)
    variance = torch.einsum(
        "btgc,g->btc", (y_true - mean.unsqueeze(-2)) ** 2, normalised
    )
    mse = torch.einsum("btgc,g->btc", (y_pred - y_true) ** 2, normalised)
    torch.testing.assert_close(
        metric._score(y_pred, y_true), mse / (variance + metric.eps)
    )


def test_ensemble_score_takes_the_weights(fields, weights):
    _, y_true, members = fields
    metric = CRPS()

    metric.weight_by_quadrature(weights)

    pointwise = CRPS(score_dims=None).score(members, y_true)
    expected = torch.einsum("btgc,g->btc", pointwise, weights / weights.sum())
    torch.testing.assert_close(metric.score(members, y_true), expected)


def test_pooled_spread_skill_ratio_with_uniform_weights_is_unchanged(fields):
    _, y_true, members = fields
    unweighted = PooledSpreadSkillRatio()
    weighted = PooledSpreadSkillRatio()
    weighted.weight_by_quadrature(torch.ones(N_POINTS))

    unweighted.update(members, y_true)
    weighted.update(members, y_true)

    torch.testing.assert_close(weighted.compute(), unweighted.compute())


def test_weights_leave_the_state_dict_unchanged(weights):
    metric = MSE()
    keys = set(metric.state_dict())

    metric.weight_by_quadrature(weights)

    assert set(metric.state_dict()) == keys


@pytest.mark.parametrize(
    "metric",
    [PowerSpectrumRMSE(), EnergyScore(), SpreadSkillRatio(score_dims="temporal")],
)
def test_metrics_without_a_spatial_mean_refuse_weights(metric, weights):
    with pytest.raises(ValueError, match="quadrature"):
        metric.weight_by_quadrature(weights)


def test_weighting_reaches_nested_metrics(weights):
    mse = MSE()
    coverage = MultiCoverage([0.5, 0.9])
    collection = MetricCollection({"mse": mse, "coverage": coverage})

    weight_metrics_by_quadrature(collection, weights)

    for metric in (mse, *coverage.metrics):
        assert metric.quadrature_weights is not None
        torch.testing.assert_close(metric.quadrature_weights, weights / weights.sum())
