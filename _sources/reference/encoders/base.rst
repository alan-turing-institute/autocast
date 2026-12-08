autocast.encoders.base
=======================================

Implement ``encode(batch)`` to return a batched floating-point latent with at
least two dimensions. The encoder determines the channel axis. The generic
interface also accepts a ``(latent, conditioning)`` pair.
``encode_with_cond`` uses that pair as supplied, including ``None`` for
conditioning. For a tensor result it calls ``encode_cond(batch)``.

``Encoder`` defaults to no conditioning. ``EncoderWithCond`` and
``SphericalEncoder`` use constant scalars and flattened boundary conditions.
``encode_batch`` also encodes the targets. ``SphericalEncoder`` preserves the
source grid by default.

For a different input or output batch type, subclass ``GenericEncoder`` and
implement ``encode`` and ``encode_batch``.

.. automodule:: autocast.encoders.base
   :members:
   :undoc-members:
   :show-inheritance:
