from autocast.encoders.base import EncoderWithCond, SphericalEncoder
from autocast.types.batch import Batch, SphericalBatch
from autocast.types.types import TensorBNC, TensorBTGC


class IdentityEncoder(EncoderWithCond):
    """Identity encoder that passes through input unchanged."""

    channel_axis: int = -1

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.latent_channels = in_channels

    def encode(self, batch: Batch) -> TensorBNC:
        return batch.input_fields


class SphericalIdentityEncoder(SphericalEncoder):
    """Identity encoder that passes spherical fields through unchanged."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.latent_channels = in_channels

    def encode(self, batch: SphericalBatch) -> TensorBTGC:
        return batch.input_fields
