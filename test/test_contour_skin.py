"""The native contour mesh must meet the actual half-wall budget."""
import pytest

from panel import contour_skin
from panel.metric_skin import RemeshRejected


def test_rejects_excessive_requested_face_count_before_reading_geometry():
    with pytest.raises(ValueError, match="4000"):
        contour_skin.mesh_contour_skin(None, None, target_faces=4001)


def test_rejects_native_overrun_even_within_target_tolerance(monkeypatch):
    pytest.importorskip("gmsh")
    from tools.verify_metric_skin_controls import _surface

    x, f = _surface("swept-thin")
    build_sizes = contour_skin.build_contour_sizes

    def underestimate_count(x, f, goal, hinges, lengths):
        # Model native overshoot: feed a finer field without changing the
        # requested target. The former 1.45x tolerance would let this through.
        return build_sizes(x, f, 4500, hinges, lengths)

    monkeypatch.setattr(contour_skin, "build_contour_sizes", underestimate_count)
    with pytest.raises(RemeshRejected, match="hard limit 4000") as err:
        contour_skin.mesh_contour_skin(x, f, target_faces=4000)
    assert 4000 < err.value.diagnostics["trial_native_faces"] <= 5800
