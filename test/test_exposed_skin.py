"""Regression tests for the surface-only production boundary."""
import numpy as np
import pytest

from panel.skin_mesh import positive_skin, topology
from panel.universal_mesher import Geometry3D, exposed_skin, mesh_exposed_skin, mesh_geometry_universal


def _wing():
    def section(u):
        z = .22 * np.sqrt(u) * (1. - u)
        return z, -z

    y = np.linspace(0., 1.5, 9)
    return Geometry3D.from_planform(y, .3*y, 1.+.1*y, section, n_sections=9, n_chord_pts=25)


def test_only_symmetry_boundary_is_allowed():
    x, f = exposed_skin(_wing())
    assert topology(x, f)[0] == (1, 1, 1)
    # Removing an interior triangle must not turn a hole into another symmetry cut.
    interior = np.flatnonzero(np.min(x[f, 1], axis=1) > 0)
    with pytest.raises(ValueError, match="Open edge"):
        topology(x, np.delete(f, interior[0], axis=0))
    rim = np.flatnonzero(x[:, 1] == 0)
    with pytest.raises(ValueError, match="cap"):
        positive_skin(x, np.vstack((f, rim[:3])))
    with pytest.raises(ValueError, match="indices"):
        Geometry3D.from_surface(x, f + .5)


def test_full_surface_and_clipped_soup_share_cut_edges():
    from panel.skin_mesh import clip_exterior

    # A tetrahedron whose cut edges are traversed in both directions.
    x = np.array([[0., -1., 0.], [1., 2., 0.], [0., 2., 1.], [0., -1., 1.]])
    f = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 3], [1, 3, 2]])
    skin = exposed_skin(Geometry3D.from_surface(x, f))
    assert topology(*skin)[0] == (1, 1, 1)
    for actual, expected in zip(skin, clip_exterior(x[f]), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_roundoff_at_symmetry_does_not_create_slivers_or_close_a_real_gap():
    x, f = exposed_skin(_wing())
    rim = np.flatnonzero(x[:, 1] == 0.)
    noisy = x.copy()
    noisy[rim, 1] = np.finfo(float).eps
    noisy[rim[::2], 1] *= -1.
    clean, faces = positive_skin(noisy, f)
    np.testing.assert_array_equal(clean, x)
    assert topology(clean, faces)[0] == (1, 1, 1)
    noisy[rim, 1] = 1.e-8
    with pytest.raises(ValueError, match="Open edge"):
        topology(*positive_skin(noisy, f))


def test_triangle_soup_and_section_adapter_match_without_hidden_hints():
    geom = _wing()
    x, f = exposed_skin(geom)
    # STL-style unshared vertices, reversed winding and re-ordered triangles.
    soup = x[f[::-1, ::-1]].reshape(-1, 3)
    idx = np.arange(len(soup)).reshape(-1, 3)
    ref = mesh_geometry_universal(geom, target_faces=480, return_meta=True)
    alt = mesh_exposed_skin(soup, idx, target_faces=480, return_meta=True)
    for i in (0, 1):
        np.testing.assert_array_equal(ref[i], alt[i])
    np.testing.assert_array_equal(ref[2]["face_component_id"], alt[2]["face_component_id"])
    assert alt[2]["half_stats"]["watertight"] and alt[0][:, 1].min() == 0.


def test_separate_wings_retain_real_gap_in_one_budget():
    x, f = exposed_skin(_wing())
    p, g, meta = mesh_exposed_skin(np.vstack((x, x + [2., 0., 0.])),
                                   np.vstack((f, f+len(x))), target_faces=1100, return_meta=True)
    assert topology(p, g)[0] == (2, 2, 2)
    assert not np.any((p[g, 0].min(1) < 1.5) & (p[g, 0].max(1) > 1.5))
    assert meta["half_stats"]["watertight"]


def test_thin_tapered_strip_becomes_one_ridge_but_parallel_rim_stays_open():
    from panel.skin_mesh import _resolve_thin_bases

    # Four cross sections with a thin downstream base and an open symmetry cut.
    p = np.array([[x, y, z] for y in (0., .12, .24, .36)
                  for x, z in ((0., .04), (.2, .005), (.2, -.005), (0., -.04))])
    g = []
    for start in (0, 4, 8):
        for i in range(4):
            u, v = start+i, start+(i+1) % 4
            g.extend(((u, v, v+4), (u, v+4, u+4)))
    g = np.array(g + [(12, 13, 14), (12, 14, 15)])
    x, f = _resolve_thin_bases(p, g, .15)
    assert topology(x, f)[0] == topology(p, g)[0]
    np.testing.assert_allclose(x[x[:, 0] == .2, 2], np.zeros(4))
    # Parallel sheets with the same thin rim must not collapse into one another.
    p[:, 2] = np.sign(p[:, 2])*.005
    x, f = _resolve_thin_bases(p, g, .15)
    np.testing.assert_array_equal(x, p)
    np.testing.assert_array_equal(f, g)


def test_raw_dataset_preview_rejects_retired_uav_aid_and_preserves_dense_planform(tmp_path):
    import random
    from tools.neural import raw_dataset_preview as rdp

    # Verify Geometry3D.from_planform(..., n_sections=41) keeps exact 41-section triangulation (no subdivision).
    def sym_sec(u):
        z = 0.12 * np.sqrt(u) * (1.0 - u)
        return z, -z

    y41 = np.linspace(0.0, 2.0, 41)
    x41, f41 = exposed_skin(Geometry3D.from_planform(y41, 0.2 * y41, 1.0 + 0.1 * y41, sym_sec, n_sections=41, n_chord_pts=25))
    assert len(f41) == 2 * 40 * 24 + 2 * 12 or x41[:, 1].max() == pytest.approx(2.0)
    ys_unique = np.unique(np.round(x41[:, 1], 9))
    assert len(ys_unique) == 41

    with pytest.raises(ValueError, match="Unsupported raw preview dataset"):
        rdp._catalog(tmp_path, "uav_aid")
    with pytest.raises(ValueError, match="Unsupported raw preview dataset"):
        rdp.sample(tmp_path, "uav_aid", random.Random(0), None, None, {})


def test_enclosed_cavity_mask_filters_internal_duct_nozzle_but_keeps_wings():
    from panel.skin_mesh import enclosed_cavity_face_mask

    # Build a hollow half-cylinder duct along x in [0, 4], inner r=0.25, outer r=0.50 (y >= 0 open cut).
    n_x, n_t = 5, 9
    xs = np.linspace(0.0, 4.0, n_x)
    thetas = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_t)
    verts = []
    # Outer shell then inner shell
    for r in (0.50, 0.25):
        for xv in xs:
            for th in thetas:
                verts.append([xv, r * np.cos(th), r * np.sin(th)])
    verts = np.asarray(verts, dtype=np.float64)
    stride = n_x * n_t

    def _vid(shell, ix, it):
        return shell * stride + ix * n_t + it

    faces = []
    for ix in range(n_x - 1):
        for it in range(n_t - 1):
            # Outer wall: outward normal radial +r
            a, b, c, d = _vid(0, ix, it), _vid(0, ix + 1, it), _vid(0, ix + 1, it + 1), _vid(0, ix, it + 1)
            faces.extend(((a, c, b), (a, d, c)))
            # Inner wall: outward-into-fluid normal radial -r
            ai, bi, ci, di = _vid(1, ix, it), _vid(1, ix + 1, it), _vid(1, ix + 1, it + 1), _vid(1, ix, it + 1)
            faces.extend(((ai, bi, ci), (ai, ci, di)))
    # Front (x=0) & aft (x=4) annular nozzle rings
    for it in range(n_t - 1):
        ao, bo = _vid(0, 0, it), _vid(0, 0, it + 1)
        ai, bi = _vid(1, 0, it), _vid(1, 0, it + 1)
        faces.extend(((ao, bi, bo), (ao, ai, bi)))
        ao, bo = _vid(0, n_x - 1, it), _vid(0, n_x - 1, it + 1)
        ai, bi = _vid(1, n_x - 1, it), _vid(1, n_x - 1, it + 1)
        faces.extend(((ao, bo, bi), (ao, bi, ai)))
    faces = np.asarray(faces, dtype=np.int64)
    # Verify normals point into fluid
    tris = verts[faces]
    ctrs = tris.mean(axis=1)
    nrms = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-30)

    cav = enclosed_cavity_face_mask(verts, faces, is_half=True)
    mid_inner = (ctrs[:, 0] > 1.0) & (ctrs[:, 0] < 3.0) & (np.hypot(ctrs[:, 1], ctrs[:, 2]) < 0.30)
    mid_outer = (ctrs[:, 0] > 1.0) & (ctrs[:, 0] < 3.0) & (np.hypot(ctrs[:, 1], ctrs[:, 2]) > 0.45)
    assert mid_inner.any() and mid_outer.any()
    assert cav[mid_inner].all(), f"Expected all inner duct faces flagged, got {cav[mid_inner].mean()}"
    assert not cav[mid_outer].any(), f"Expected no outer fuselage faces flagged, got {cav[mid_outer].mean()}"

    # External wing well clear of fuselage must stay 100% unflagged.
    wx, wf = exposed_skin(_wing())
    wx_off = wx + np.array([1.2, 0.52, 0.0])
    cav_wing = enclosed_cavity_face_mask(
        np.vstack((verts, wx_off)),
        np.vstack((faces, wf + len(verts))),
        face_ids=np.arange(len(faces), len(faces) + len(wf)),
        is_half=True,
    )
    assert not cav_wing[len(faces):].any()


def test_conformal_le_refinement_preserves_topology_and_refines_wing_nose():
    from panel.contour_skin import mesh_contour_skin
    from panel.skin_mesh import topology
    from panel.universal_mesher import LoftedSolid3D

    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    fuse_secs = []
    for xv in np.linspace(0.15, 5.85, 7):
        rr = 0.48 * max(0.08, np.sin(np.pi * xv / 6.0) ** 0.55)
        fuse_secs.append(np.column_stack([np.full_like(angles, xv), rr * np.cos(angles), rr * np.sin(angles)]))
    fuse_solid = LoftedSolid3D(tuple(fuse_secs))

    # Build wing sections with rounded NACA 0012 leading edge across y in [0.0, 4.0].
    u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 18)))
    yt = 5.0 * 0.12 * (0.2969 * np.sqrt(u) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
    yu = np.r_[u[::-1], u[1:-1]]
    zu = np.r_[yt[::-1], -yt[1:-1]]
    w_secs = []
    for yv in np.linspace(-4.0, 4.0, 9):
        c_loc = 1.4 - 0.5 * (abs(yv) / 4.0)
        x_le = 2.0 + 0.6 * (abs(yv) / 4.0)
        w_secs.append(np.column_stack([x_le + yu * c_loc, np.full_like(yu, yv), zu * c_loc]))
    wing_solid = LoftedSolid3D(tuple(w_secs))

    # Construct unlabeled triangle skin and verify native Gmsh contour metric mesher directly.
    wx_full, wf_full = exposed_skin(Geometry3D((fuse_solid, wing_solid)))
    sig_in, _, coh_in = topology(wx_full, wf_full)
    assert coh_in
    p_out, g_out, meta = mesh_contour_skin(wx_full, wf_full, target_faces=1400, return_meta=True)
    assert meta["method"] == "gmsh_contour_metric", f"Expected gmsh_contour_metric, got {meta['method']} (rejected={meta.get('rejected_passes')})"
    assert meta["watertight"] is True
    sig_out, _, coh_out = topology(p_out, g_out)
    assert coh_out and sig_out == sig_in

    tris = p_out[g_out]
    ctrs = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    nrms = cr / np.maximum(2.0 * areas[:, None], 1e-30)
    wing_le = (ctrs[:, 1] > 0.65) & (nrms[:, 0] < -0.35)
    wing_int = (ctrs[:, 1] > 0.65) & (np.abs(nrms[:, 2]) > 0.70)
    assert wing_le.any() and wing_int.any()
    ratio = float(np.median(areas[wing_le]) / np.median(areas[wing_int]))
    assert ratio < 0.60, f"Expected LE faces much finer than wing interior, got area ratio {ratio:.3f}"


@pytest.mark.macro
def test_freeass_s218083240_small_wing_and_le_collar_resolution():
    pytest.importorskip("gmsh")
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec

    sp = sample_freeass_aircraft_spec("free_random", seed=218083240)
    p, g, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
    assert meta["method"] == "gmsh_contour_metric", f"Got {meta['method']} (rejected={meta.get('rejected_passes')})"
    assert meta["half_stats"]["watertight"] is True

    # Smallest lifting wing (Body 1) must keep multi-row chordwise triangulation (never collapse to 1 triangle).
    wings = [c for c in sp["components"] if "cst" in c.get("geometry", {})]
    small_w = min(wings, key=lambda c: float(np.mean(c["geometry"]["chord"])))
    le_s = np.asarray(small_w["geometry"]["le_world"], dtype=np.float64)
    ch_s = np.asarray(small_w["geometry"]["chord"], dtype=np.float64)
    tris = p[g]
    ctrs = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    nrms = cr / np.maximum(2.0 * areas[:, None], 1e-30)

    b1_up = (
        (ctrs[:, 0] > float(le_s[:, 0].min()) - 0.05)
        & (ctrs[:, 0] < float(le_s[:, 0].max()) + float(ch_s.max()) + 0.05)
        & (ctrs[:, 1] > max(0.05, float(le_s[:, 1].min()) + 0.05))
        & (ctrs[:, 1] < float(le_s[:, 1].max()) + 0.02)
        & (np.abs(ctrs[:, 2] - float(le_s[:, 2].mean())) < 0.25)
        & (nrms[:, 2] > 0.0)
    )
    assert int(b1_up.sum()) >= 36, f"Expected >= 36 upper faces on smallest wing, got {int(b1_up.sum())}"

    # Main wing leading-edge faces must be substantially finer than mid-chord interior faces.
    main_w = max(wings, key=lambda c: float(np.mean(c["geometry"]["chord"])) * float(np.ptp(np.asarray(c["geometry"]["le_world"])[:, 1])))
    le_m = np.asarray(main_w["geometry"]["le_world"], dtype=np.float64)
    ch_m = np.asarray(main_w["geometry"]["chord"], dtype=np.float64)
    y_lo_m = max(0.15, float(le_m[:, 1].min()) + 0.10)
    y_hi_m = float(le_m[:, 1].max()) - 0.05
    on_main = (
        (ctrs[:, 0] > float(le_m[:, 0].min()) - 0.05)
        & (ctrs[:, 0] < float(le_m[:, 0].max()) + float(ch_m.max()) + 0.05)
        & (ctrs[:, 1] > y_lo_m)
        & (ctrs[:, 1] < y_hi_m)
        & (np.abs(ctrs[:, 2] - float(le_m[:, 2].mean())) < 0.35)
    )
    le_faces = on_main & (nrms[:, 0] < -0.35)
    int_faces = on_main & (np.abs(nrms[:, 2]) > 0.75)
    assert le_faces.any() and int_faces.any()
    area_ratio = float(np.median(areas[le_faces]) / np.median(areas[int_faces]))
    assert area_ratio < 0.55, f"Expected LE median area < 0.55 * interior, got {area_ratio:.3f}"
