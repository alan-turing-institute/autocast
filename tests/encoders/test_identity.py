import torch
from conftest import _make_batch

from autocast.decoders.identity import IdentityDecoder, SphericalIdentityDecoder
from autocast.encoders.identity import IdentityEncoder, SphericalIdentityEncoder
from autocast.types import EncodedBatch, EncodedSphericalBatch, GridType, SphericalBatch


def test_identity():
    batch = _make_batch()
    in_channels = batch.input_fields.shape[-1]
    encoder = IdentityEncoder(in_channels=in_channels)
    encoded_batch = encoder.encode_batch(batch)
    assert torch.allclose(encoded_batch.encoded_inputs, batch.input_fields)
    assert torch.allclose(encoded_batch.encoded_output_fields, batch.output_fields)


def test_identity_on_a_plain_batch_gives_a_plain_encoded_batch():
    encoded = IdentityEncoder(in_channels=2).encode_batch(_make_batch())

    assert type(encoded) is EncodedBatch


def test_spherical_identity_keeps_the_grid_of_a_spherical_batch():
    batch = SphericalBatch(
        input_fields=torch.randn(2, 1, 32, 3),
        output_fields=torch.randn(2, 2, 32, 3),
        constant_scalars=torch.randn(2, 2),
        constant_fields=torch.randn(2, 32, 2),
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(4, 8),
    )
    encoded = SphericalIdentityEncoder(in_channels=3).encode_batch(batch)
    decoder = IdentityDecoder(in_channels=3)

    assert type(encoded) is EncodedSphericalBatch
    assert encoded.grid_type is GridType.LEGENDRE_GAUSS
    assert encoded.grid_shape == (4, 8)
    assert encoded.global_cond is batch.constant_scalars
    assert torch.equal(decoder.decode(encoded.encoded_inputs), batch.input_fields)
    assert torch.equal(
        decoder.decode(encoded.encoded_output_fields), batch.output_fields
    )


def test_spherical_identity_appends_the_constant_fields_to_every_input_step():
    constant_fields = torch.randn(2, 32, 2)
    batch = SphericalBatch(
        input_fields=torch.randn(2, 3, 32, 3),
        output_fields=torch.randn(2, 2, 32, 3),
        constant_scalars=None,
        constant_fields=constant_fields,
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(4, 8),
    )
    encoder = SphericalIdentityEncoder(in_channels=5, with_constant_fields=True)

    encoded = encoder.encode_batch(batch)

    assert encoded.encoded_inputs.shape == (2, 3, 32, 5)
    assert torch.equal(encoded.encoded_inputs[..., :3], batch.input_fields)
    for step in range(3):
        assert torch.equal(encoded.encoded_inputs[:, step, :, 3:], constant_fields)
    assert torch.equal(encoded.encoded_output_fields, batch.output_fields)


def test_spherical_identity_without_constant_fields_returns_the_input_fields():
    batch = SphericalBatch(
        input_fields=torch.randn(2, 1, 32, 3),
        output_fields=torch.randn(2, 1, 32, 3),
        constant_scalars=None,
        constant_fields=torch.randn(2, 32, 2),
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(4, 8),
    )

    encoded = SphericalIdentityEncoder(in_channels=3).encode(batch)

    assert encoded is batch.input_fields


def test_spherical_identity_encodes_the_global_conditioning():
    constant_scalars = torch.randn(2, 4)
    boundary_conditions = torch.randn(2, 2, 3)
    batch = SphericalBatch(
        input_fields=torch.randn(2, 1, 32, 3),
        output_fields=torch.randn(2, 1, 32, 3),
        constant_scalars=constant_scalars,
        constant_fields=None,
        boundary_conditions=boundary_conditions,
        grid_type=GridType.LEGENDRE_GAUSS,
        grid_shape=(4, 8),
    )
    encoder = SphericalIdentityEncoder(in_channels=3)

    encoded, global_cond = encoder.encode_with_cond(batch)

    assert encoded is batch.input_fields
    expected = torch.cat([constant_scalars, boundary_conditions.flatten(1)], dim=1)
    assert global_cond is not None
    assert torch.equal(global_cond, expected)
    cond = encoder.encode_cond(batch)
    assert cond is not None
    assert torch.equal(cond, expected)


def test_spherical_identity_decoder_reads_the_output_channels():
    decoder = SphericalIdentityDecoder(out_channels=3)
    z = torch.randn(2, 1, 32, 3)

    assert decoder.latent_channels == 3
    assert decoder.decode(z) is z
