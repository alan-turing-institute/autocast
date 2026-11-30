"""Gaussian random fields on the sphere from a diffusion process, as in FCN3."""

import math
from unittest import mock

import pytest
import torch
from conftest import SphericalLinearProcessor
from einops import rearrange

torch_harmonics = pytest.importorskip("torch_harmonics")

from autocast.decoders.identity import SphericalIdentityDecoder  # noqa: E402
from autocast.encoders.identity import SphericalIdentityEncoder  # noqa: E402
from autocast.models.encoder_decoder import EncoderDecoder  # noqa: E402
from autocast.models.encoder_processor_decoder import (  # noqa: E402
    EncoderProcessorDecoder,
)
from autocast.nn.noise.noise_injector import ConcatenatedNoiseInjector  # noqa: E402
from autocast.nn.noise.spherical import SphericalDiffusionSource  # noqa: E402
from autocast.types import GridType, SphericalBatch  # noqa: E402

N_LAT, N_LON = 16, 32
GRID_SHAPE = (N_LAT, N_LON)


def make_source(kT: list[float], lambd: float = 1.0) -> SphericalDiffusionSource:
    return SphericalDiffusionSource(
        grid_type="legendre-gauss", grid_shape=GRID_SHAPE, kT=kT, lambd=lambd
    )


def test_concatenated_injector_appends_the_noise_channels():
    injector = ConcatenatedNoiseInjector(
        n_channels=2, noise_source=make_source([1e-2, 1e-1])
    )
    x = torch.randn(3, 2, N_LAT * N_LON, 4)

    noisy = injector(x)

    assert noisy.shape == (3, 2, N_LAT * N_LON, 6)
    assert torch.equal(noisy[..., :4], x)


def test_pointwise_variance_is_sigma_squared_at_every_latitude():
    torch.manual_seed(0)
    source = make_source([1e-2])

    samples = source.sample_like(torch.empty(2048, 1, N_LAT * N_LON, 1))

    fields = rearrange(samples, "b t (lat lon) c -> (b t lon c) lat", lat=N_LAT)
    variance = fields.var(dim=0)
    torch.testing.assert_close(variance, torch.ones(N_LAT), rtol=0.1, atol=0)


def test_power_per_degree_follows_the_diffusion_spectrum():
    torch.manual_seed(1)
    kT = 2e-2
    source = make_source([kT])
    samples = source.sample_like(torch.empty(1024, 1, N_LAT * N_LON, 1))
    grid = torch_harmonics.as_grid("legendre-gauss", nlat=N_LAT, nlon=N_LON)
    fields = rearrange(samples, "b t (lat lon) c -> b t c lat lon", lat=N_LAT)

    coefficients = torch_harmonics.RealSHT(grid, norm="ortho")(fields)
    power = coefficients.abs().square().mean(dim=(0, 1, 2))  # (L, M)
    degrees = torch.arange(power.shape[0])
    per_degree = torch.stack(
        [power[degree, : degree + 1].mean() for degree in range(power.shape[0])]
    )
    ratio = per_degree / torch.exp(-kT * degrees * (degrees + 1))

    torch.testing.assert_close(ratio, ratio.mean().expand_as(ratio), rtol=0.2, atol=0)


def test_adjacent_frames_correlate_with_exp_minus_lambda():
    torch.manual_seed(2)
    source = make_source([1e-2], lambd=0.5)

    samples = source.sample_like(torch.empty(2048, 2, N_LAT * N_LON, 1))

    first, second = samples[:, 0].flatten(), samples[:, 1].flatten()
    correlation = torch.corrcoef(torch.stack([first, second]))[0, 1]
    torch.testing.assert_close(
        correlation, torch.tensor(math.exp(-0.5)), rtol=0, atol=0.03
    )


def test_one_channel_per_kt():
    source = make_source([1e-2, 1e-1])

    with pytest.raises(ValueError, match="one channel per kT"):
        source.sample_like(torch.empty(2, 1, N_LAT * N_LON, 3))


def correlation_of(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return torch.corrcoef(torch.stack([first.flatten(), second.flatten()]))[0, 1]


def test_evaluation_mode_continues_the_process_across_calls():
    torch.manual_seed(3)
    source = make_source([1e-2], lambd=0.5)
    source.eval()
    reference = torch.empty(2048, 1, N_LAT * N_LON, 1)

    first = source.sample_like(reference)
    second = source.sample_like(reference)

    torch.testing.assert_close(
        correlation_of(first, second), torch.tensor(math.exp(-0.5)), rtol=0, atol=0.03
    )


def test_reset_and_training_mode_start_from_the_stationary_distribution():
    torch.manual_seed(4)
    source = make_source([1e-2], lambd=0.5)
    reference = torch.empty(2048, 1, N_LAT * N_LON, 1)
    source.eval()

    first = source.sample_like(reference)
    source.reset_rollout_state()
    after_reset = source.sample_like(reference)
    source.train()
    in_training = source.sample_like(reference)

    assert abs(correlation_of(first, after_reset)) < 0.03
    assert abs(correlation_of(after_reset, in_training)) < 0.03
    assert source.state is None


def test_rollout_restarts_the_noise_and_keeps_it_across_steps():
    source = make_source([1e-2])
    model = EncoderProcessorDecoder(
        encoder_decoder=EncoderDecoder(
            SphericalIdentityEncoder(  # pyright: ignore[reportArgumentType]
                in_channels=4
            ),
            SphericalIdentityDecoder(out_channels=3),
        ),
        processor=SphericalLinearProcessor(4, 3),
        input_noise_injector=ConcatenatedNoiseInjector(
            n_channels=1, noise_source=source
        ),
    )
    batch = SphericalBatch(
        input_fields=torch.randn(2, 1, N_LAT * N_LON, 3),
        output_fields=torch.randn(2, 3, N_LAT * N_LON, 3),
        constant_scalars=None,
        constant_fields=None,
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=GRID_SHAPE,
    )
    model.eval()

    with mock.patch.object(
        source, "reset_rollout_state", wraps=source.reset_rollout_state
    ) as reset:
        model.rollout(
            batch,  # pyright: ignore[reportArgumentType]
            stride=1,
            max_rollout_steps=3,
            free_running_only=True,
        )

    reset.assert_called_once()
    assert source.state is not None
