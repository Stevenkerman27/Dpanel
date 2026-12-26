import numpy as np
import pytest

from tools.neural.audit_cocoanet import _clip_positive, _half_stl, _loads, _summarize


def test_plane_cut_conserves_linear_traction_and_moment_without_symmetry_cap():
    # One/two retained nodes, one on the cut, and a triangle in the symmetry plane.
    xyz = np.array([
        [[0., -2, 0], [1, -1, 0], [0, 1, 0]],
        [[0., -2, 0], [1, 1, 0], [0, 2, 0]],
        [[0., -1, 0], [1, 0, 0], [0, 2, 0]],
        [[0., 0, 0], [1, 0, 0], [0, 0, 1]],
    ])
    cp = 1 + xyz[:, :, 0:1] + 2 * xyz[:, :, 1:2]
    vertices = np.concatenate([xyz, cp, .01 * xyz], axis=2)
    pos = _clip_positive(vertices)
    reverse = vertices.copy()
    reverse[:, :, 1] *= -1
    neg = _clip_positive(reverse)
    neg[:, :, 1] *= -1
    assert pos[:, :, 1].min() >= 0 and (pos[:, :, 1].max(1) > 0).all()
    expected = _loads(vertices[:-1])
    for full, a, b in zip(expected, _loads(pos), _loads(neg)):
        np.testing.assert_allclose(a + b, full, atol=1.e-12)


def test_half_stl_welds_reversed_cut_edges_in_metres_and_rejects_truncation(tmp_path):
    import struct

    path = tmp_path / "design.stl"
    a, b, c, d = (0, -500, 0), (1000, 1000, 0), (0, 1000, 0), (1000, -500, 0)
    path.write_bytes(bytes(80) + struct.pack("<I", 2) + b"".join(
        struct.pack("<12fH", 0, 0, 1, *p, *q, *r, 0) for p, q, r in [(a, b, c), (b, a, d)]))
    xyz, faces = _half_stl(path)
    assert len(xyz) == 5 and len(faces) == 3
    assert (xyz[:, 1] == 0).sum() == 3 and xyz[:, 1].min() == 0
    p, q, r = xyz[faces].transpose(1, 0, 2)
    np.testing.assert_allclose(.5 * np.cross(q-p, r-p).sum(0), [0, 0, 1])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="triangle count"):
        _half_stl(path)


def test_summary_does_not_count_missing_or_mixed_flow_runs_as_pairs():
    rows = [dict(case_id="A", run_id=str(i), velocity_magnitude_ms=speed,
                 altitude_m=height, alpha_deg=angle, beta_deg=0)
            for i, (speed, height, angle) in enumerate([(30, 20, 1), (30, 20, 3), (40, 20, 5)])]
    surfaces = [dict(r, training_approved=False, error="unreadable") for r in rows]
    meshes = [dict(case_id="A", mesh_generated=False, source_faces=123, error="stacked")]
    summary = _summarize(rows, surfaces, meshes)
    assert summary["pairs"]["total"] == 3 and summary["pairs"]["angle_only"] == 1
    assert summary["incomplete_runs"] == 3 and not summary["absolute_diagnostics"]
    assert summary["mesh_failures"] == {"stacked": 1}
    with pytest.raises(ValueError, match="surface audit"):
        _summarize(rows, surfaces[:2] + [surfaces[0]], meshes)
    with pytest.raises(ValueError, match="mesh audit"):
        _summarize(rows, surfaces, [])
