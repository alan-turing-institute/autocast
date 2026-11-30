import torch
from einops import repeat

from autocast.encoders.base import EncoderWithCond, GenericEncoder
from autocast.types.batch import Batch, EncodedSphericalBatch, SphericalBatch
from autocast.types.types import Tensor, TensorBNC, TensorBTGC


class IdentityEncoder(EncoderWithCond):
    """Identity encoder that passes through input unchanged."""

    channel_axis: int = -1

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.latent_channels = in_channels

    def encode(self, batch: Batch) -> TensorBNC:
        return batch.input_fields


class SphericalIdentityEncoder(GenericEncoder[SphericalBatch, EncodedSphericalBatch]):
    """Identity encoder for a SphericalBatch: the encoded fields keep its grid.

    With ``with_constant_fields``, the constant fields of the batch (B, G, C_const),
    such as the Coriolis parameter and the orography, follow the input fields as
    channels in every input time step.
    """

    channel_axis: int = -1

    def __init__(self, in_channels: int, with_constant_fields: bool = False) -> None:
        super().__init__()
        self.latent_channels = in_channels
        self.with_constant_fields = with_constant_fields

    def encode(self, batch: SphericalBatch) -> TensorBTGC:
        if not self.with_constant_fields or batch.constant_fields is None:
            return batch.input_fields
        constant_fields = repeat(
            batch.constant_fields, "b g c -> b t g c", t=batch.input_fields.shape[1]
        )
        return torch.cat([batch.input_fields, constant_fields], dim=-1)

    def encode_cond(self, batch: SphericalBatch) -> Tensor | None:
        """Return the global conditioning, as `EncoderWithCond.encode_cond` does.

        The constant scalars come first, followed by the flattened boundary
        conditions.
        """
        global_cond = batch.constant_scalars
        if batch.boundary_conditions is not None:
            boundary = batch.boundary_conditions.flatten(start_dim=1)
            global_cond = (
                boundary
                if global_cond is None
                else torch.cat([global_cond, boundary], dim=1)
            )
        return global_cond

    def encode_with_cond(
        self, batch: SphericalBatch
    ) -> tuple[TensorBTGC, Tensor | None]:
        """Encode the input fields and the global conditioning of the batch."""
        return self.encode(batch), self.encode_cond(batch)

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
            The encoded output fields are the output fields, without the constant
            fields.
        """
        encoded_inputs, global_cond = self.encode_with_cond(batch)
        return EncodedSphericalBatch(
            encoded_inputs=encoded_inputs,
            encoded_output_fields=batch.output_fields.clone(),
            global_cond=global_cond,
            encoded_info=encoded_info or {},
            grid_type=batch.grid_type,
            grid_shape=batch.grid_shape,
        )
