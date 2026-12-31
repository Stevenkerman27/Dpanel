"""Adversarial pure-geometry input-invariance suite for the DPanel surface mesher.

Every test feeds the *exact same continuous 3D geometry* under a radical change in
input representation (index permutation, unshared STL triangle soup, rigid translation,
6-decade scaling, 3,500:1 anisotropic curve clustering, 16x localized flat-patch
subdivision bomb, and multi-row blunt trailing-edge subdivision) and verifies that
physical size fields, duct classification, face budgets, and output meshes stay invariant.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from panel.automatic_wake import candidate_mesh
from panel.contour_skin import _fast_cavity_faces, mesh_contour_skin
from panel.mesh_quality import compute_mesh_quality_metrics
from panel.metric_skin import _hinges, build_contour_sizes
from panel.skin_mesh import estimate_convergence_face_budget, positive_skin, topology
from panel.universal_mesher import Geometry3D, exposed_skin


def _swept_twisted_wing(
    xi: np.ndarray,
    *,
    n_span: int = 33,
    sweep_deg: tuple[float, float] = (50.0, 56.0),
    twist_deg: tuple[float, float] = (-3.0, -6.5),
    span_half: float = 6.0,
    chords: tuple[float, float, float] = (1.35, 0.90, 0.52),
    te_half_gap: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a continuous 3D high-AR swept twisted cambered wing sampled at chord fractions ``xi``."""
    ys = np.array([0.0, 0.42 * span_half, span_half], dtype=np.float64)
    c_arr = np.array(chords, dtype=np.float64)
    sw = np.radians(list(sweep_deg))
    tw = np.radians([0.0, twist_deg[0], twist_deg[1]])[:, None]
    xc4 = 0.25 * c_arr[0] + np.r_[0.0, np.cumsum(np.diff(ys) * np.tan(sw))]
    # Cambered 12% NACA 4-digit section (optionally blunt TE if te_half_gap > 0)
    m, p, t = 0.025, 0.4, 0.12
    c4_coeff = -0.1015 if te_half_gap > 0.0 else -0.1036
    yt = 5.0 * t * (
        0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 + c4_coeff * xi**4
    )
    yt[0] = 0.0
    yt[-1] = te_half_gap
    yc = np.where(
        xi < p,
        m / p**2 * (2.0 * p * xi - xi**2),
        m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * xi - xi**2),
    )
    zu, zl = yc + yt, yc - yt
    dx = (xi[None, :] - 0.25) * c_arr[:, None]
    ct, st = np.cos(tw), np.sin(tw)
    xu = xc4[:, None] + dx * ct + (zu[None, :] * c_arr[:, None]) * st
    z_u = -dx * st + (zu[None, :] * c_arr[:, None]) * ct
    xl = xc4[:, None] + dx * ct + (zl[None, :] * c_arr[:, None]) * st
    z_l = -dx * st + (zl[None, :] * c_arr[:, None]) * ct

    if te_half_gap <= 0.0:
        geom = Geometry3D.from_sections(ys, xu, z_u, xl, z_l)
        return exposed_skin(geom, sampling=max(1.0, (n_span - 1) / 32.0))

    # Explicit blunt-TE closed ring loft (supports arbitrary chord & span sampling)
    ys_d = np.linspace(0.0, span_half, n_span)
    xu_d = np.array([np.interp(ys_d, ys, xu[:, k]) for k in range(len(xi))]).T
    zu_d = np.array([np.interp(ys_d, ys, z_u[:, k]) for k in range(len(xi))]).T
    xl_d = np.array([np.interp(ys_d, ys, xl[:, k]) for k in range(len(xi))]).T
    zl_d = np.array([np.interp(ys_d, ys, z_l[:, k]) for k in range(len(xi))]).T
    # Closed ring: TE_upper -> ... -> LE -> ... -> TE_lower (TE_u != TE_l)
    m_ring = 2 * len(xi) - 1
    verts = []
    for j in range(n_span):
        yj = float(ys_d[j])
        for k in range(len(xi) - 1, -1, -1):
            verts.append([float(xu_d[j, k]), yj, float(zu_d[j, k])])
        for k in range(1, len(xi)):
            verts.append([float(xl_d[j, k]), yj, float(zl_d[j, k])])
    faces = []
    for j in range(n_span - 1):
        b0 = j * m_ring
        b1 = (j + 1) * m_ring
        for i in range(m_ring):
            inxt = (i + 1) % m_ring
            faces.append([b0 + i, b1 + i, b1 + inxt])
            faces.append([b0 + i, b1 + inxt, b0 + inxt])
    # Flat tip cap at y = span_half (quads between upper TE->LE and lower TE->LE pairs)
    bt = (n_span - 1) * m_ring
    le_i = len(xi) - 1
    for k in range(le_i - 1):
        u0, u1 = bt + k, bt + k + 1
        l0, l1 = bt + (m_ring - 1 - k), bt + (m_ring - 2 - k)
        faces.append([u0, l0, l1])
        faces.append([u0, l1, u1])
    faces.append([bt + le_i - 1, bt + le_i + 1, bt + le_i])
    return positive_skin(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64))


def _hollow_half_duct(x0: float = 1.0, length: float = 3.5, r_in: float = 0.28, r_out: float = 0.56, n_x: int = 9, n_t: int = 13):
    """Watertight y>=0 open hollow cylindrical flow-through duct."""
    xs = np.linspace(x0, x0 + length, n_x)
    thetas = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_t)
    verts = []
    for r in (r_out, r_in):
        for xv in xs:
            for th in thetas:
                verts.append([float(xv), float(r * math.cos(th)), float(r * math.sin(th))])
    verts = np.asarray(verts, dtype=np.float64)
    stride = n_x * n_t

    def _vid(shell: int, ix: int, it: int) -> int:
        return shell * stride + ix * n_t + it

    faces = []
    for ix in range(n_x - 1):
        for it in range(n_t - 1):
            a, b, c, d = _vid(0, ix, it), _vid(0, ix + 1, it), _vid(0, ix + 1, it + 1), _vid(0, ix, it + 1)
            faces.extend(((a, c, b), (a, d, c)))
            ai, bi, ci, di = _vid(1, ix, it), _vid(1, ix + 1, it), _vid(1, ix + 1, it + 1), _vid(1, ix, it + 1)
            faces.extend(((ai, bi, ci), (ai, ci, di)))
    for it in range(n_t - 1):
        ao, bo = _vid(0, 0, it), _vid(0, 0, it + 1)
        ai, bi = _vid(1, 0, it), _vid(1, 0, it + 1)
        faces.extend(((ao, bi, bo), (ao, ai, bi)))
        ao, bo = _vid(0, n_x - 1, it), _vid(0, n_x - 1, it + 1)
        ai, bi = _vid(1, n_x - 1, it), _vid(1, n_x - 1, it + 1)
        faces.extend(((ao, bo, bi), (ao, bi, ai)))
    return positive_skin(verts, np.asarray(faces, dtype=np.int64))


def _wing_plus_duct():
    xi = 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 33))
    xw, fw = _swept_twisted_wing(xi, n_span=17, span_half=3.0, chords=(1.2, 0.9, 0.6), sweep_deg=(20.0, 20.0), twist_deg=(0.0, 0.0))
    xd, fd = _hollow_half_duct(x0=0.0, length=2.4, r_in=0.28, r_out=0.52, n_x=9, n_t=13)
    xd = xd + np.array([0.0, 0.0, 1.15])
    return np.vstack([xw, xd]), np.vstack([fw, fd + len(xw)])


def _conformal_subdivide_patch(x: np.ndarray, f: np.ndarray, mask_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide ``mask_f`` triangles 1-to-4 with conformal 1-to-2/3 transitions on neighboring faces."""
    e_mark: set[tuple[int, int]] = set()
    for a, b, c in f[mask_f]:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            e_mark.add((u, v) if u < v else (v, u))
    mid_map: dict[tuple[int, int], int] = {}
    new_pts = []
    for u, v in sorted(e_mark):
        mid = 0.5 * (x[u] + x[v])
        if x[u, 1] == 0.0 and x[v, 1] == 0.0:
            mid[1] = 0.0
        mid_map[(u, v)] = len(x) + len(new_pts)
        new_pts.append(mid)
    x_new = np.vstack([x, np.asarray(new_pts, dtype=np.float64)]) if new_pts else x.copy()
    f_new = []
    for a, b, c in f:
        ai, bi, ci = int(a), int(b), int(c)
        e_ab = (ai, bi) if ai < bi else (bi, ai)
        e_bc = (bi, ci) if bi < ci else (ci, bi)
        e_ca = (ci, ai) if ci < ai else (ai, ci)
        mab, mbc, mca = mid_map.get(e_ab), mid_map.get(e_bc), mid_map.get(e_ca)
        cnt = int(mab is not None) + int(mbc is not None) + int(mca is not None)
        if cnt == 0:
            f_new.append((ai, bi, ci))
        elif cnt == 3:
            f_new.extend(((ai, mab, mca), (mab, bi, mbc), (mca, mbc, ci), (mab, mbc, mca)))
        elif cnt == 2:
            if mab is None:
                f_new.extend(((ci, mca, mbc), (mca, ai, bi), (mca, bi, mbc)))
            elif mbc is None:
                f_new.extend(((ai, mab, mca), (mab, bi, ci), (mab, ci, mca)))
            else:
                f_new.extend(((bi, mbc, mab), (mbc, ci, ai), (mbc, ai, mab)))
        else:
            if mab is not None:
                f_new.extend(((ai, mab, ci), (mab, bi, ci)))
            elif mbc is not None:
                f_new.extend(((bi, mbc, ai), (mbc, ci, ai)))
            else:
                f_new.extend(((ci, mca, bi), (mca, ai, bi)))
    return positive_skin(x_new, np.asarray(f_new, dtype=np.int64))


def _chord_frac(x: np.ndarray) -> np.ndarray:
    x_rel = np.zeros(len(x), dtype=np.float64)
    for yv in np.unique(np.round(x[:, 1], 7)):
        mk = np.abs(x[:, 1] - yv) < 1e-6
        x0, x1 = float(x[mk, 0].min()), float(x[mk, 0].max())
        x_rel[mk] = (x[mk, 0] - x0) / max(x1 - x0, 1e-9)
    return x_rel


def test_combinatorial_permutation_and_stl_soup_invariance():
    pytest.importorskip("gmsh")
    x0, f0 = _wing_plus_duct()
    rng = np.random.default_rng(12345)
    v_perm = rng.permutation(len(x0))
    v_inv = np.empty_like(v_perm)
    v_inv[v_perm] = np.arange(len(x0))
    f_perm = v_inv[f0[rng.permutation(len(f0))]]
    rot = rng.integers(0, 3, size=len(f_perm))
    f_perm = np.array([np.roll(tri, int(r)) for tri, r in zip(f_perm, rot)], dtype=np.int64)
    # Unshared reversed-winding STL triangle soup
    soup_x = x0[f0[::-1, ::-1]].reshape(-1, 3)
    soup_f = np.arange(len(soup_x), dtype=np.int64).reshape(-1, 3)

    b0, c0 = estimate_convergence_face_budget(x0, f0, base_target=2200, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
    assert 1.02 < c0 < 1.29, f"Expected unclamped complexity, got {c0}"
    cav0 = _fast_cavity_faces(x0, f0)
    c0_keys = {tuple(np.round(c, 7)) for c in x0[f0[cav0]].mean(axis=1)}
    assert len(c0_keys) > 0, "Expected enclosed duct liner faces to be detected"
    h0 = _hinges(f0)
    s0, _, _ = build_contour_sizes(x0, f0, 2600, h0, np.linalg.norm(x0[h0[0][:, 0]] - x0[h0[0][:, 1]], axis=1))
    out_x0, out_f0, m0 = mesh_contour_skin(x0, f0, target_faces=2400, return_meta=True)

    for label, (xa, fa) in (("permuted", (x0[v_perm], f_perm)), ("stl_soup", (soup_x, soup_f))):
        xc, fc = positive_skin(xa, fa)
        bc, _ = estimate_convergence_face_budget(xc, fc, base_target=2200, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
        assert bc == b0, f"{label}: budget mismatch {bc} vs {b0}"
        # Re-orient outward (as _mesh_canonical_skin does before calling _fast_cavity_faces) when testing reversed soup.
        from panel.skin_mesh import _measures
        _, labs_c, _ = topology(xc, fc)
        _, vols_c = _measures(xc, fc)
        fc_out = fc.copy()
        neg_sh = np.bincount(labs_c, weights=vols_c) < 0
        if np.any(neg_sh):
            fc_out[neg_sh[labs_c]] = fc_out[neg_sh[labs_c]][:, [0, 2, 1]]
        cav_c = _fast_cavity_faces(xc, fc_out)
        cc_keys = {tuple(np.round(c, 7)) for c in xc[fc_out[cav_c]].mean(axis=1)}
        assert cc_keys == c0_keys, f"{label}: cavity mask changed under permutation"
        hc = _hinges(fc_out)
        sc, _, _ = build_contour_sizes(xc, fc_out, 2600, hc, np.linalg.norm(xc[hc[0][:, 0]] - xc[hc[0][:, 1]], axis=1))
        _, nn = cKDTree(x0).query(xc, k=1)
        np.testing.assert_allclose(sc, s0[nn], rtol=1e-11, atol=1e-12)
        out_xc, out_fc, mc = mesh_contour_skin(xc, fc, target_faces=2400, return_meta=True)
        assert len(out_fc) == len(out_f0), f"{label}: face count drifted {len(out_fc)} vs {len(out_f0)}"
        assert mc["area_ratio"] == pytest.approx(m0["area_ratio"], abs=1e-10)
        assert mc["volume_ratio"] == pytest.approx(m0["volume_ratio"], abs=1e-10)
        np.testing.assert_allclose(out_xc, out_x0, atol=1e-10)


def test_rigid_translation_and_six_decade_scale_equivariance():
    pytest.importorskip("gmsh")
    xi = 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 61))
    x0, f0 = _swept_twisted_wing(xi, n_span=25, span_half=4.0, chords=(1.2, 0.85, 0.55), sweep_deg=(42.0, 48.0), twist_deg=(-2.0, -5.0))
    b0, c0 = estimate_convergence_face_budget(x0, f0, base_target=1350, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
    assert 1.02 < c0 < 1.29, f"Expected unclamped complexity, got {c0}"
    h0 = _hinges(f0)
    s0, _, _ = build_contour_sizes(x0, f0, 2600, h0, np.linalg.norm(x0[h0[0][:, 0]] - x0[h0[0][:, 1]], axis=1))
    out_x0, out_f0, m0 = mesh_contour_skin(x0, f0, target_faces=2400, return_meta=True)

    shift = np.array([17.5, 0.0, -4.2], dtype=np.float64)
    for scale in (0.01, 1.0, 1000.0):
        xt = scale * x0 + shift
        bt, _ = estimate_convergence_face_budget(xt, f0, base_target=1350, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
        assert bt == b0, f"scale={scale}: budget drifted {bt} vs {b0}"
        ht = _hinges(f0)
        st, _, _ = build_contour_sizes(xt, f0, 2600, ht, np.linalg.norm(xt[ht[0][:, 0]] - xt[ht[0][:, 1]], axis=1))
        np.testing.assert_allclose(st, scale * s0, rtol=1e-9, atol=1e-9 * scale)
        out_xt, out_ft, mt = mesh_contour_skin(xt, f0, target_faces=2400, return_meta=True)
        assert len(out_ft) == len(out_f0), f"scale={scale}: face count drifted {len(out_ft)} vs {len(out_f0)}"
        assert mt["area_ratio"] == pytest.approx(m0["area_ratio"], abs=1e-6)
        assert mt["volume_ratio"] == pytest.approx(m0["volume_ratio"], abs=1e-6)
        np.testing.assert_allclose(out_xt, scale * out_x0 + shift, rtol=1e-6, atol=1e-6 * scale)


def test_anisotropic_curve_parameterization_invariance():
    pytest.importorskip("gmsh")
    u_lin = np.linspace(0.0, 1.0, 131)
    # Extra point concentration around x/c = 0.75 (adversarial mid-aft clustering)
    xi_aft = np.unique(np.clip(np.r_[
        1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 71)),
        np.linspace(0.70, 0.80, 61),
    ], 0.0, 1.0))
    variants = (
        ("halfcos_81x32", 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 81)), 33),
        ("fullcos_201x32", 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, 201))), 33),
        ("span_dense_91x80", 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 91)), 81),
        ("aft_clustered_131x32", xi_aft, 33),
    )
    del u_lin

    # Shared 3D reference surface vertices from balanced halfcos_81x32 for size-field comparison
    budgets, field_counts, out_counts = [], [], []
    ref_x = None
    ref_s = None
    for label, xi, n_span in variants:
        x, f = _swept_twisted_wing(xi, n_span=n_span, sweep_deg=(50.0, 56.0), twist_deg=(-3.0, -6.5), span_half=6.0, chords=(1.35, 0.90, 0.52))
        b_faces, b_comp = estimate_convergence_face_budget(x, f, base_target=1350, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
        assert 1.02 < b_comp < 1.29, f"{label}: budget complexity clamped at {b_comp}"
        budgets.append(b_faces)
        h = _hinges(f)
        d = np.linalg.norm(x[h[0][:, 0]] - x[h[0][:, 1]], axis=1)
        sizes, _, _ = build_contour_sizes(x, f, 3200, h, d, flat_coarsen_factor=1.65)
        xr = _chord_frac(x)
        le_med = float(np.median(sizes[xr < 0.08]))
        aft_med = float(np.median(sizes[xr > 0.75]))
        assert le_med < 0.75 * aft_med, f"{label}: LE/Aft density inverted ({le_med:.4f} vs {aft_med:.4f})"
        if ref_x is None:
            ref_x, ref_s = x, sizes
        else:
            _, nn = cKDTree(x).query(ref_x, k=1)
            rel_diff = float(np.mean(np.abs(sizes[nn] - ref_s) / np.maximum(ref_s, 1e-12)))
            assert rel_diff <= 0.12, f"{label}: size field mean rel diff {rel_diff:.3f} > 0.12"
        px, gf, meta = mesh_contour_skin(x, f, return_meta=True)
        q = compute_mesh_quality_metrics(px, gf)
        assert meta["area_ratio"] >= 0.99, (label, meta["area_ratio"])
        assert meta["volume_ratio"] >= 0.97, (label, meta["volume_ratio"])
        assert q["p95_ar"] < 4.5, (label, q["p95_ar"])
        field_counts.append(float(meta["trial_field_faces"]))
        out_counts.append(len(gf))

    assert (max(budgets) - min(budgets)) / max(budgets) <= 0.04, f"Budgets drifted: {budgets}"
    assert (max(field_counts) - min(field_counts)) / max(field_counts) <= 0.025, f"Metric field complexity drifted: {field_counts}"
    assert (max(out_counts) - min(out_counts)) / max(out_counts) <= 0.11, f"Output face counts drifted: {out_counts}"


def test_localized_flat_patch_subdivision_bomb_invariance():
    pytest.importorskip("gmsh")
    # (a) Wing + localized 16x flat-patch subdivision bomb
    xi = 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 51))
    x0, f0 = _swept_twisted_wing(xi, n_span=25, sweep_deg=(28.0, 32.0), twist_deg=(-1.0, -3.0), span_half=4.0, chords=(1.2, 0.9, 0.6))
    y_max = float(x0[:, 1].max())
    c_x = _chord_frac(x0)[f0].mean(axis=1)
    c_y = x0[f0, 1].mean(axis=1)
    patch_box = (c_x >= 0.55) & (c_x <= 0.85) & (c_y >= 0.40 * y_max) & (c_y <= 0.85 * y_max)
    assert int(patch_box.sum()) >= 20
    # Record 3D box bounds of the subdivided region
    p_verts = x0[np.unique(f0[patch_box].ravel())]
    b_lo, b_hi = p_verts.min(axis=0), p_verts.max(axis=0)

    xb, fb = x0, f0
    for _ in range(2):
        ct = xb[fb].mean(axis=1)
        in_b = np.all((ct >= b_lo) & (ct <= b_hi), axis=1)
        xb, fb = _conformal_subdivide_patch(xb, fb, in_b)
    assert len(fb) > len(f0) + 10 * int(patch_box.sum()), "Expected >=10x local face spike in bomb patch"

    b0, c0 = estimate_convergence_face_budget(x0, f0, base_target=1350, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
    bb, cb = estimate_convergence_face_budget(xb, fb, base_target=1350, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
    assert 1.02 < c0 < 1.29 and 1.02 < cb < 1.29, f"Expected unclamped complexity, got {c0}, {cb}"
    assert abs(bb - b0) / max(b0, 1) <= 0.03, f"Budget drifted after 16x flat bomb: {bb} vs {b0}"

    h0 = _hinges(f0)
    s0, _, _ = build_contour_sizes(x0, f0, 2600, h0, np.linalg.norm(x0[h0[0][:, 0]] - x0[h0[0][:, 1]], axis=1))
    hb = _hinges(fb)
    sb, _, _ = build_contour_sizes(xb, fb, 2600, hb, np.linalg.norm(xb[hb[0][:, 0]] - xb[hb[0][:, 1]], axis=1))
    in_box_v = np.all((xb >= b_lo) & (xb <= b_hi), axis=1)
    _, nn = cKDTree(x0).query(xb[in_box_v], k=1)
    rel_shift = float(np.median(np.abs(sb[in_box_v] - s0[nn]) / np.maximum(s0[nn], 1e-12)))
    assert rel_shift <= 0.08, f"Size field shifted {rel_shift:.3f} inside 16x subdivided flat patch"

    p0, g0, m0 = mesh_contour_skin(x0, f0, target_faces=2400, return_meta=True)
    pb, gb, mb = mesh_contour_skin(xb, fb, target_faces=2400, return_meta=True)
    assert mb["area_ratio"] >= 0.99 and mb["volume_ratio"] >= 0.97
    assert compute_mesh_quality_metrics(pb, gb)["p95_ar"] < 4.5
    n_in_0 = int(np.sum(np.all((p0[g0].mean(axis=1) >= b_lo) & (p0[g0].mean(axis=1) <= b_hi), axis=1)))
    n_in_b = int(np.sum(np.all((pb[gb].mean(axis=1) >= b_lo) & (pb[gb].mean(axis=1) <= b_hi), axis=1)))
    assert abs(n_in_b - n_in_0) / max(n_in_0, 1) <= 0.15, f"Output face count in bomb box shifted: {n_in_b} vs {n_in_0}"

    # (b) Hollow half-duct + wing: cavity detection must remain 100% unchanged after 16x outer-wing subdivision
    xd0, fd0 = _wing_plus_duct()
    cav_d0 = _fast_cavity_faces(xd0, fd0)
    d_ctrs0 = xd0[fd0].mean(axis=1)
    wing_patch = (d_ctrs0[:, 2] < 0.3) & (d_ctrs0[:, 1] > 1.0) & (d_ctrs0[:, 1] < 2.2)
    xdb, fdb = xd0, fd0
    for _ in range(2):
        ct = xdb[fdb].mean(axis=1)
        xdb, fdb = _conformal_subdivide_patch(xdb, fdb, (ct[:, 2] < 0.3) & (ct[:, 1] > 1.0) & (ct[:, 1] < 2.2))
    cav_db = _fast_cavity_faces(xdb, fdb)
    # Every duct face (z > 0.5) must have identical cavity classification
    duct_0 = {tuple(np.round(c, 7)) for c in d_ctrs0[cav_d0]}
    duct_b = {tuple(np.round(c, 7)) for c in xdb[fdb[cav_db]].mean(axis=1)}
    assert len(duct_0) > 0 and duct_0 == duct_b, f"Cavity mask changed after 16x wing subdivision ({len(duct_0)} vs {len(duct_b)})"


def test_subpanel_blunt_te_multirow_subdivision_invariance():
    pytest.importorskip("gmsh")
    xi = 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 49))
    x1, f1 = _swept_twisted_wing(xi, n_span=25, sweep_deg=(18.0, 18.0), twist_deg=(0.0, 0.0), span_half=3.5, chords=(1.2, 1.0, 0.8), te_half_gap=0.004)
    # Subdivide only the blunt aft trailing-edge faces (+x normal) to create 3+ rows across the exact same blunt TE
    tri1 = x1[f1]
    nrm1 = np.cross(tri1[:, 1] - tri1[:, 0], tri1[:, 2] - tri1[:, 0])
    nrm1 /= np.maximum(np.linalg.norm(nrm1, axis=1, keepdims=True), 1e-30)
    te_mask = nrm1[:, 0] > 0.85
    assert int(te_mask.sum()) >= 10
    x3, f3 = _conformal_subdivide_patch(x1, f1, te_mask)
    x3, f3 = _conformal_subdivide_patch(x3, f3, np.cross(x3[f3][:, 1] - x3[f3][:, 0], x3[f3][:, 2] - x3[f3][:, 0])[:, 0] > 0.85 * np.maximum(np.linalg.norm(np.cross(x3[f3][:, 1] - x3[f3][:, 0], x3[f3][:, 2] - x3[f3][:, 0]), axis=1), 1e-30))

    for label, (xin, fin) in (("blunt_1row", (x1, f1)), ("blunt_multi_row", (x3, f3))):
        px, gf, meta = mesh_contour_skin(xin, fin, target_faces=2200, return_meta=True)
        assert topology(px, gf)[0] == (1, 1, 1), label
        assert meta["volume_ratio"] >= 0.97, (label, meta["volume_ratio"])
        cm = candidate_mesh(
            px, gf,
            reference_area=7.0,
            reference_chord=1.0,
            max_wedge_deg=86.0,
            wake_panels=1,
            wake_chords=2.0,
            min_downstream=0.02,
            unstructured_auto_te=True,
        )
        assert len(cm.groups) == 1, f"{label}: expected 1 clean lifting TE group, got {len(cm.groups)}"


def test_thin_high_ar_wing_coarse_vs_subdivided_budget_invariance():
    # 3%-thick high-AR wing where coarse flat aft faces would exhaust duplicate-centroid kNN if sampled blindly.
    xi = 1.0 - np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 33))
    ys = np.array([0.0, 4.5, 10.0], dtype=np.float64)
    c_arr = np.array([1.0, 0.8, 0.6], dtype=np.float64)
    yt = 5.0 * 0.03 * (
        0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 - 0.1036 * xi**4
    )
    yt[0] = yt[-1] = 0.0
    xu = (xi[None, :] - 0.25) * c_arr[:, None]
    zu = yt[None, :] * c_arr[:, None]
    x_c, f_c = exposed_skin(Geometry3D.from_sections(ys, xu, zu, xu, -zu), sampling=1.0)
    ct = x_c[f_c].mean(axis=1)
    flat_aft = (ct[:, 0] > 0.30) & (ct[:, 1] > 1.0) & (ct[:, 1] < 9.0)
    assert int(flat_aft.sum()) >= 15
    x_s, f_s = x_c, f_c
    for _ in range(2):
        ct_s = x_s[f_s].mean(axis=1)
        x_s, f_s = _conformal_subdivide_patch(x_s, f_s, (ct_s[:, 0] > 0.30) & (ct_s[:, 1] > 1.0) & (ct_s[:, 1] < 9.0))
    b_coarse, c_coarse = estimate_convergence_face_budget(x_c, f_c, base_target=600, curvature_turn_deg=24.0, span_anisotropy_max=3.2)
    b_sub, c_sub = estimate_convergence_face_budget(x_s, f_s, base_target=600, curvature_turn_deg=24.0, span_anisotropy_max=3.2)
    assert 1.05 < c_coarse < 1.29, f"Expected unclamped complexity on thin high-AR wing, got {c_coarse}"
    assert abs(b_sub - b_coarse) / max(b_coarse, 1) <= 0.03, (
        f"Thin high-AR wing budget drifted under flat subdivision: {b_coarse} ({c_coarse:.4f}) vs {b_sub} ({c_sub:.4f})"
    )
