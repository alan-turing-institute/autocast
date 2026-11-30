from autocast.decoders.base import Decoder
from autocast.types.types import TensorBNC, TensorBTGC, TensorBTSC


class IdentityDecoder(Decoder):
    """Identity decoder that returns the input as output."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.latent_channels = in_channels

    def decode(self, z: TensorBNC) -> TensorBTSC:
        if self.latent_channels is None:
            self.latent_channels = z.shape[-1]
        return z


class SphericalIdentityDecoder(Decoder):
    """Identity decoder for output fields on a grid on the sphere (B, T, G, C).

    The processor predicts the output fields themselves, so ``latent_channels``
    is the number of output fields, ``out_channels``, and not the number of
    encoded channels, which also counts the noise channels and the constant
    fields appended by the encoder.
    """

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.latent_channels = out_channels

    def decode(self, z: TensorBTGC) -> TensorBTGC:
        return z
