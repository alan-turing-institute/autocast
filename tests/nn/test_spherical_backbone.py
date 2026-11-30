"""The spherical backbone of the generative processors is planned (aiphys #251)."""

import pytest

from autocast.nn.spherical import SphericalTemporalBackbone


def test_spherical_temporal_backbone_is_a_placeholder():
    with pytest.raises(NotImplementedError, match="aiphys #251"):
        SphericalTemporalBackbone(
            in_channels=3,
            out_channels=3,
            cond_channels=5,
            n_steps_input=1,
            n_steps_output=1,
            global_cond_channels=4,
            grid_type="legendre-gauss",
            grid_shape=(8, 16),
        )
