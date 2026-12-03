"""Spherical batches keep their type and grid through the models."""

import torch
from conftest import SphericalLinearProcessor, get_optimizer_config
from torch import nn

from autocast.decoders.identity import SphericalIdentityDecoder
from autocast.encoders.identity import SphericalIdentityEncoder
from autocast.losses import CRPSLoss
from autocast.models.encoder_decoder import EncoderDecoder
from autocast.models.encoder_processor_decoder import EncoderProcessorDecoder
from autocast.models.encoder_processor_decoder_ensemble import (
    EncoderProcessorDecoderEnsemble,
)
from autocast.models.processor import ProcessorModel
from autocast.nn.noise.noise_injector import ConcatenatedNoiseInjector
from autocast.types import EncodedSphericalBatch, GridType, SphericalBatch

N_FIELDS, N_CONSTANT_FIELDS, N_NOISE, N_LAT, N_LON = 3, 2, 2, 4, 8


def make_spherical_batch(n_steps_output: int = 1) -> SphericalBatch:
    n_points = N_LAT * N_LON
    return SphericalBatch(
        input_fields=torch.randn(2, 1, n_points, N_FIELDS),
        output_fields=torch.randn(2, n_steps_output, n_points, N_FIELDS),
        constant_scalars=torch.randn(2, 4),
        constant_fields=torch.randn(2, n_points, N_CONSTANT_FIELDS),
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(N_LAT, N_LON),
    )


def make_encoder_decoder(in_channels: int) -> EncoderDecoder:
    return EncoderDecoder(
        SphericalIdentityEncoder(  # pyright: ignore[reportArgumentType]
            in_channels=in_channels, with_constant_fields=True
        ),
        SphericalIdentityDecoder(out_channels=N_FIELDS),
    )


def test_epd_training_step_on_a_spherical_batch():
    in_channels = N_FIELDS + N_CONSTANT_FIELDS
    model = EncoderProcessorDecoder(
        encoder_decoder=make_encoder_decoder(in_channels),
        processor=SphericalLinearProcessor(in_channels, N_FIELDS),
        loss_func=nn.MSELoss(),
        optimizer_config=get_optimizer_config(),
    )
    batch = make_spherical_batch()

    loss = model.training_step(batch, 0)  # pyright: ignore[reportArgumentType]

    prediction = model(batch)  # pyright: ignore[reportArgumentType]

    assert loss.ndim == 0
    loss.backward()
    assert prediction.shape == batch.output_fields.shape


def test_epd_ensemble_members_differ_with_concatenated_noise():
    in_channels = N_FIELDS + N_NOISE + N_CONSTANT_FIELDS
    model = EncoderProcessorDecoderEnsemble(
        encoder_decoder=make_encoder_decoder(in_channels),
        processor=SphericalLinearProcessor(in_channels, N_FIELDS),
        loss_func=CRPSLoss(),
        optimizer_config=get_optimizer_config(),
        input_noise_injector=ConcatenatedNoiseInjector(n_channels=N_NOISE),
        n_members=3,
    )
    batch = make_spherical_batch()

    loss = model.training_step(batch, 0)  # pyright: ignore[reportArgumentType]
    members = model(batch)  # pyright: ignore[reportArgumentType]

    assert loss.ndim == 0
    assert members.shape == (*batch.output_fields.shape, 3)
    assert not torch.allclose(members[..., 0], members[..., 1])


def test_input_noise_keeps_the_grid():
    in_channels = N_FIELDS + N_NOISE + N_CONSTANT_FIELDS
    model = EncoderProcessorDecoder(
        encoder_decoder=make_encoder_decoder(in_channels),
        processor=SphericalLinearProcessor(in_channels, N_FIELDS),
        loss_func=nn.MSELoss(),
        input_noise_injector=ConcatenatedNoiseInjector(n_channels=N_NOISE),
    )
    batch = make_spherical_batch()

    noisy = model._apply_input_noise(batch)  # pyright: ignore[reportArgumentType]

    assert type(noisy) is SphericalBatch
    assert noisy.grid_type is GridType.LEGENDRE_GAUSS
    assert noisy.grid_shape == (N_LAT, N_LON)
    assert noisy.input_fields.shape[-1] == N_FIELDS + N_NOISE


def test_rollout_keeps_the_grid():
    in_channels = N_FIELDS + N_CONSTANT_FIELDS
    model = EncoderProcessorDecoder(
        encoder_decoder=make_encoder_decoder(in_channels),
        processor=SphericalLinearProcessor(in_channels, N_FIELDS),
        loss_func=nn.MSELoss(),
    )
    batch = make_spherical_batch(n_steps_output=3)

    cloned = model._clone_batch(batch)  # pyright: ignore[reportArgumentType]
    advanced = model._advance_batch(
        batch,  # pyright: ignore[reportArgumentType]
        batch.output_fields[:, :1],
        stride=1,
    )
    preds, trues = model.rollout(
        batch,  # pyright: ignore[reportArgumentType]
        stride=1,
        max_rollout_steps=3,
        free_running_only=True,
    )

    for moved in (cloned, advanced):
        assert type(moved) is SphericalBatch
        assert moved.grid_type is GridType.LEGENDRE_GAUSS
        assert moved.grid_shape == (N_LAT, N_LON)
    assert advanced.output_fields.shape[1] == 2
    assert preds.shape == (2, 3, N_LAT * N_LON, N_FIELDS)
    assert trues is not None
    assert trues.shape == preds.shape


def test_processor_model_noise_keeps_the_grid():
    in_channels = N_FIELDS + N_NOISE
    model = ProcessorModel(
        processor=SphericalLinearProcessor(in_channels, N_FIELDS),
        noise_injector=ConcatenatedNoiseInjector(n_channels=N_NOISE),
    )
    batch = EncodedSphericalBatch(
        encoded_inputs=torch.randn(2, 1, N_LAT * N_LON, N_FIELDS),
        encoded_output_fields=torch.randn(2, 1, N_LAT * N_LON, N_FIELDS),
        global_cond=None,
        encoded_info={},
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(N_LAT, N_LON),
    )

    noisy = model._apply_input_noise(batch)  # pyright: ignore[reportArgumentType]

    assert type(noisy) is EncodedSphericalBatch
    assert noisy.grid_shape == (N_LAT, N_LON)
    assert noisy.encoded_inputs.shape[-1] == N_FIELDS + N_NOISE
