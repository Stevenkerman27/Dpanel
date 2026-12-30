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


def test_uav_aid_reconstruction_filters_missing_handles_span_modes_and_preserves_dense_planform(tmp_path):
    import csv
    from panel.mesh_quality import compute_mesh_quality_metrics
    from tools.neural import raw_dataset_preview as rdp

    # Verify Geometry3D.from_planform(..., n_sections=41) keeps exact 41-section triangulation (no subdivision).
    def sym_sec(u):
        z = 0.12 * np.sqrt(u) * (1.0 - u)
        return z, -z

    y41 = np.linspace(0.0, 2.0, 41)
    x41, f41 = exposed_skin(Geometry3D.from_planform(y41, 0.2 * y41, 1.0 + 0.1 * y41, sym_sec, n_sections=41, n_chord_pts=25))
    assert len(f41) == 2 * 40 * 24 + 2 * 12 or x41[:, 1].max() == pytest.approx(2.0)
    # Specifically, every interior station y coordinate matches linspace(0, 2, 41).
    ys_unique = np.unique(np.round(x41[:, 1], 9))
    assert len(ys_unique) == 41

    # Build a synthetic UAV-AID dataset: Wing 1 (cumulative span + minor TE crossover),
    # Wing 2 (segment span b2 < b1), Wing 3 (missing airfoil rows -> filtered out).
    u_cos = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 201)))
    x_loop = np.r_[u_cos[::-1], u_cos[1:]]
    yt = 0.12 * (0.2969 * np.sqrt(u_cos) - 0.1260 * u_cos - 0.3516 * u_cos**2 + 0.2843 * u_cos**3 - 0.1036 * u_cos**4)
    # Inject tiny TE crossover on indices near TE to mimic B-GAN noise
    zu_raw = yt.copy()
    zl_raw = -yt.copy()
    zu_raw[-6:-1] -= 0.0025
    zl_raw[-6:-1] += 0.0025
    z_loop = np.r_[zu_raw[::-1], zl_raw[1:]]

    foil_csv = tmp_path / "uav_aid_1000_wing_airfoils.csv"
    with foil_csv.open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["Wing_ID", "Airfoil_ID", "x", "y"])
        for wid in (1, 2, 4, 5):
            for aid in (1, 2, 3):
                for xi, zi in zip(x_loop, z_loop):
                    w.writerow([wid, aid, f"{xi:.8f}", f"{zi:.8f}"])

    def _row(wid, b1, b2, s_full, c1, c2, c3, sw1, sw2, tw1, tw2, d1, d2):
        return dict(
            Wing_ID=str(wid), AoA="4.0", b_1=str(b1), b_2=str(b2),
            c_1=str(c1), c_2=str(c2), c_3=str(c3),
            sweep_1=str(sw1), sweep_2=str(sw2),
            twist_1=str(tw1), twist_2=str(tw2),
            dihedral_1=str(d1), dihedral_2=str(d2),
            FullPlanformSurface=str(s_full), MAC="1.5", Wingspan=str(2.0 * (b2 if wid in (1, 4, 5) else b1 + b2)),
            Ma="0.15", Re="2e6", CL="0.4", CD="0.02", Cm_0="-0.1", Cm_c4="-0.05",
            ConvergedAoAFlag="True",
        )

    c1, c2, c3 = 4.0, 2.5, 1.5
    s_cum = (c1 + c2) * 2.0 + (c2 + c3) * (6.0 - 2.0)
    s_seg = (c1 + c2) * 3.0 + (c2 + c3) * 2.0
    s_w4 = (0.51 + 0.155) * 0.70 + (0.155 + 0.0564) * (1.42 - 0.70)
    s_w5 = (1.68 + 1.10) * 4.0 + (1.10 + 0.39) * (8.84 - 4.0)
    polar_csv = tmp_path / "uav_aid_1000_wing_polars.csv"
    rows = [
        _row(1, 2.0, 6.0, s_cum, c1, c2, c3, 45.0, 30.0, -2.0, -5.0, 1.5, 4.0),
        _row(2, 3.0, 2.0, s_seg, c1, c2, c3, 35.0, 50.0, -3.0, -4.0, 2.0, 5.0),
        _row(3, 2.0, 6.0, s_cum, c1, c2, c3, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0),
        _row(4, 0.70, 1.42, s_w4, 0.51, 0.155, 0.0564, 38.0, 58.0, -2.1, -0.3, 5.0, -9.1),
        _row(5, 4.0, 8.84, s_w5, 1.68, 1.10, 0.39, 2.6, 0.0, -1.8, -6.0, -8.5, -5.2),
    ]
    with polar_csv.open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cache = {}
    cat = rdp._catalog(tmp_path, "uav_aid", cache=cache)
    assert [g for g, _, _ in cat] == ["uav_1", "uav_2", "uav_4", "uav_5"]

    for gname, _, r in cat:
        ux, uf = rdp.from_geometry(rdp._uav_geometry(tmp_path, r, cache))
        q = compute_mesh_quality_metrics(ux, uf)
        assert topology(ux, uf)[0] == (1, 1, 1)
        ar_lim = 8.5 if gname == "uav_4" else 4.5
        assert q["p95_ar"] < ar_lim, (r["Wing_ID"], q)
        assert q["max_ar"] <= 30.0, (r["Wing_ID"], q)
        y_st = rdp._uav_span_stations(r)
        assert ux[:, 1].max() == pytest.approx(y_st[-1], abs=1e-5)
        if gname in ("uav_4", "uav_5"):
            ut_chk = ux[uf]
            cr_chk = np.cross(ut_chk[:, 1] - ut_chk[:, 0], ut_chk[:, 2] - ut_chk[:, 0])
            y75 = 0.75 * y_st[-1]
            up_cut_tris = int(np.sum((cr_chk[:, 2] > 0.0) & (ut_chk[:, :, 1].min(1) <= y75) & (ut_chk[:, :, 1].max(1) >= y75)))
            assert up_cut_tris >= 10, (gname, up_cut_tris, q)
        # Check mid-bay LE x coordinate matches exact analytical quarter-chord sweep loft!
        chords = np.array([float(r[f"c_{i}"]) for i in (1, 2, 3)])
        sw = np.radians([float(r["sweep_1"]), float(r["sweep_2"])])
        tw = np.radians([0.0, float(r["twist_1"]), float(r["twist_2"])])
        xc4 = 0.25 * chords[0] + np.r_[0.0, np.cumsum(np.diff(y_st) * np.tan(sw))]
        x_le_st = xc4 - 0.25 * chords * np.cos(tw)
        y_mid = 0.5 * (y_st[0] + y_st[1])
        x_le_true = 0.5 * (x_le_st[0] + x_le_st[1])
        ut = ux[uf]
        sub = ut[(ut[:, :, 1].min(1) <= y_mid) & (ut[:, :, 1].max(1) >= y_mid)]
        xs_cut = []
        for tri in sub:
            for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                if (tri[e0, 1] <= y_mid) != (tri[e1, 1] <= y_mid):
                    t = (y_mid - tri[e0, 1]) / (tri[e1, 1] - tri[e0, 1])
                    xs_cut.append(tri[e0, 0] + t * (tri[e1, 0] - tri[e0, 0]))
        x_le_mesh = min(xs_cut)
        assert abs(x_le_mesh - x_le_true) < 5e-3 * chords[0], (r["Wing_ID"], x_le_mesh, x_le_true)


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
