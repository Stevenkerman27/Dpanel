"""Direct topology and station-mapping tests for panel/half_surface_mesh.py."""
from __future__ import annotations

import numpy as np
import pytest

from panel.half_surface_mesh import half_contact_station_map


def test_half_contact_station_map_root_free_tip_zero_and_contact_merged():
    stations = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0])
    # Without fuselage contact: every interior station (including root) is its own DOF, tip is -1
    plain = half_contact_station_map(stations, [], tolerance=1e-8)
    assert list(plain) == [0, 1, 2, 3, 4, -1]

    # With fuselage contact interval [0.0, 0.5]: stations 0.0, 0.25, 0.5 share DOF 0
    merged = half_contact_station_map(stations, [[0.0, 0.5]], tolerance=1e-8)
    assert merged[0] == merged[1] == merged[2] == 0
    assert merged[3] == 1 and merged[4] == 2 and merged[5] == -1


def test_half_contact_station_map_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="start at y=0"):
        half_contact_station_map([0.1, 0.5, 1.0], [], tolerance=1e-8)
    with pytest.raises(ValueError, match="start at y=0"):
        half_contact_station_map([0.0, 1.0, 0.5], [], tolerance=1e-8)
    with pytest.raises(ValueError, match="interior half stations"):
        half_contact_station_map([0.0, 0.5, 1.0], [[0.0, 1.0]], tolerance=1e-8)
