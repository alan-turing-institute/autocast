import torch

from autocast.encoders.base import EncoderWithCond, GenericEncoder
from autocast.types.batch import Batch, EncodedSphericalBatch, SphericalBatch
from autocast.types.types import TensorBNC, TensorBTGC


class IdentityEncoder(EncoderWithCond):
    """Identity encoder that passes through input unchanged."""

    channel_axis: int = -1

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.latent_channels = in_channels

    def encode(self, batch: Batch) -> TensorBNC:
        return batch.input_fields


class SphericalIdentityEncoder(GenericEncoder[SphericalBatch, EncodedSphericalBatch]):
    """Identity encoder for a SphericalBatch: the encoded fields keep its grid."""

    channel_axis: int = -1

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.latent_channels = in_channels

    def encode(self, batch: SphericalBatch) -> TensorBTGC:
        return batch.input_fields

    def encode_batch(
        self, batch: SphericalBatch, encoded_info: dict | None = None
    ) -> EncodedSphericalBatch:
        """Encode a SphericalBatch, as `EncoderWithCond.encode_batch` does a Batch.

        Args:
            batch: Input batch to be encoded.
            encoded_info: Optional dictionary of additional encoded information.

        Returns:
            An EncodedSphericalBatch on the grid of the batch, with the constant
            scalars and the flattened boundary conditions as global conditioning.
        """
        global_cond = batch.constant_scalars
        if batch.boundary_conditions is not None:
            boundary = batch.boundary_conditions.flatten(start_dim=1)
            global_cond = (
                boundary
                if global_cond is None
                else torch.cat([global_cond, boundary], dim=1)
            )
        return EncodedSphericalBatch(
            encoded_inputs=batch.input_fields,
            encoded_output_fields=batch.output_fields.clone(),
            global_cond=global_cond,
            encoded_info=encoded_info or {},
            grid_type=batch.grid_type,
            grid_shape=batch.grid_shape,
        )
