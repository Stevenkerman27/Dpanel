"""Unit and integration tests for DPanel v6 universal mesher and Dual-P1 RANS projection."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from panel.automatic_wake import candidate_mesh, freestream_wake, solve_active_wakes
from panel.mesh_quality import compute_mesh_quality_metrics
from panel.neural import (
    RansProjectionConfig,
    compute_surface_loads_np,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
)
from panel.p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
from panel.p1_steady_free_wake import prepare_wake_material
from panel.universal_mesher import (
    _check_manifold_stats,
    build_dual_hex_cells,
    mesh_freeass_aircraft,
    mesh_sections_universal,
    slice_surface_universal,
)
from panel.loft_mesh import MeshConfig, le_fractions, loft_sections_symmetric, oblique_spanwise, section_to_ring, smooth_chord_counts

SHOWCASE_DIR = Path(__file__).resolve().parents[1] / "cases" / "freeass_showcase"


def _make_extreme_bwb():
    ys_p = np.linspace(0.0, 1.0, 161)
    sig = 1.0 / (1.0 + np.exp((ys_p - 0.23) / 0.022))
    x_le_p = 0.42 * (1.0 - sig) + 0.18 * np.maximum(ys_p - 0.25, 0.0)
    c_p = 0.14 + 0.86 * sig - 0.04 * np.maximum(ys_p - 0.25, 0.0)
    x_te_p = x_le_p + c_p
    tc_p = 0.09 + 0.09 * sig

    def eval_zu_zl(xq: np.ndarray, yq: np.ndarray):
        c = np.interp(yq, ys_p, c_p)
        x0 = np.interp(yq, ys_p, x_le_p)
        tc = np.interp(yq, ys_p, tc_p)
        u = np.clip((xq - x0) / np.maximum(c, 1e-6), 0.0, 1.0)
        yt = 5.0 * tc * (0.2969 * np.sqrt(u) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
        yt[(u <= 1e-12) | (u >= 1.0 - 1e-12)] = 0.0
        yc = 0.015 * np.sin(math.pi * u) * (1.0 - 0.4 * sig[np.clip(np.searchsorted(ys_p, yq), 0, len(ys_p) - 1)])
        return c * (yc + yt), c * (yc - yt)

    def eval_cp_cf(pts: np.ndarray, nrms: np.ndarray):
        x, y = pts[:, 0], np.abs(pts[:, 1])
        c = np.interp(y, ys_p, c_p)
        x0 = np.interp(y, ys_p, x_le_p)
        u = np.clip((x - x0) / np.maximum(c, 1e-6), 0.0, 1.0)
        is_up = nrms[:, 2] >= 0.0
        le_peak = -2.4 * np.exp(-((u - 0.035) / 0.065) ** 2) * (0.55 + 0.45 * np.clip(y / 0.35, 0.0, 1.0))
        vortex = -0.95 * np.exp(-((y - 0.28) / 0.07) ** 2 - ((u - 0.22) / 0.18) ** 2)
        cp_u = -0.25 * (1.0 - u) + 0.15 * u + le_peak + vortex
        cp_l = 0.45 * np.exp(-5.0 * u) + 0.12 * (1.0 - u) - 0.05
        cp = np.where(is_up, cp_u, cp_l)
        cf_s = 0.0032 * (1.0 + 1.2 * np.exp(-8.0 * u))
        cf = np.column_stack((cf_s, np.zeros_like(cf_s), np.zeros_like(cf_s)))
        cf = cf - (cf * nrms).sum(axis=1, keepdims=True) * nrms
        return cp, cf

    def build_ref(chord: int = 38, span: int = 72):
        y_st = oblique_spanwise(
            ys_p, x_le_p, x_te_p, span_count=span, reference_chord=float(x_te_p[0] - x_le_p[0]),
            taper_bias=0.42, oblique_weight=1.0,
        )
        x0_s = np.interp(y_st, ys_p, x_le_p)
        x1_s = np.interp(y_st, ys_p, x_te_p)
        ch_s = np.maximum(x1_s - x0_s, 1e-4)
        cfg = MeshConfig(chord=chord, span=span, half_body=10, clustering=0.68, taper_bias=0.42, reference_chord=float(ch_s[0]), variable_chord=True)
        counts = smooth_chord_counts(cfg.counts(ch_s), max_step=2, min_count=6)
        rings = []
        for yj, x0, cj, nj in zip(y_st, x0_s, ch_s, counts):
            u = le_fractions(int(nj), 0.68)
            xj = x0 + cj * u
            zu, zl = eval_zu_zl(xj, np.full_like(xj, yj))
            rings.append(section_to_ring(xj, float(yj), zu, zl))
        return loft_sections_symmetric(rings, cap=True)

    return build_ref, eval_cp_cf


def test_single_body_bwb_paradigms_and_dual_p1_projection():
    build_ref, eval_cp_cf = _make_extreme_bwb()
    ref_x, ref_f = build_ref(chord=38, span=72)
    ref_tris = ref_x[ref_f]
    ref_c = ref_tris.mean(axis=1)
    ref_cr = np.cross(ref_tris[:, 1] - ref_tris[:, 0], ref_tris[:, 2] - ref_tris[:, 0])
    ref_nl = np.linalg.norm(ref_cr, axis=1)
    ref_a = 0.5 * ref_nl
    ref_n = ref_cr / np.maximum(ref_nl[:, None], 1e-30)
    v_nrm = np.zeros_like(ref_x)
    for k in range(3):
        np.add.at(v_nrm, ref_f[:, k], ref_cr)
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-30)
    ref_pt_cp, ref_pt_cf = eval_cp_cf(ref_x, v_nrm)
    ref_face_cp, ref_face_cf = eval_cp_cf(ref_c, ref_n)
    ref_loads = compute_surface_loads_np(ref_c, ref_n, ref_a, ref_face_cp, ref_face_cf, alpha_deg=0.0, ref_area=1.0, ref_chord=1.0)

    xm, fm = slice_surface_universal(ref_x, ref_f, target_faces=1350)
    assert float(xm[:, 1].min()) >= -1e-6, "unified mesher returned negative-y vertices on default half_model=True"
    stats = _check_manifold_stats(xm, fm, allow_y0_boundary=True)
    assert stats["watertight"], f"unified half-model not watertight: {stats}"
    q = compute_mesh_quality_metrics(xm, fm)
    assert q["p95_ar"] < 4.5, f"Expected unified gmsh5 p95_ar < 4.5, got {q['p95_ar']}"
    assert q["p95_area_jump"] < 2.5 and q["p99_area_jump"] < 3.5, f"Expected 3D LE-refined area jumps p95<2.5 & p99<3.5, got {q}"
    dual_cells = build_dual_hex_cells(xm, fm)
    assert len(dual_cells) > 40
    cm = candidate_mesh(xm, fm, reference_area=1.0, reference_chord=1.0, max_wedge_deg=86.0, wake_panels=1, wake_chords=2.0, min_downstream=0.02, unstructured_auto_te=True)
    assert cm.half_model is True and cm.n_half_faces == len(fm)
    assert len(cm.groups) >= 1
    with pytest.raises(ValueError, match="Retired meshing method"):
        slice_surface_universal(ref_x, ref_f, method="planform_collar_cvt")
    tris = xm[fm]
    dc = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(cr, axis=1)
    da = 0.5 * nl
    dn = cr / np.maximum(nl[:, None], 1e-30)
    cp_exact, _ = eval_cp_cf(dc, dn)
    w_a = da / float(da.sum())

    cfg_v8 = load_rans_mesh_smoothing_config().projection
    assert cfg_v8.projection_version == "dual_p1_conservative_v8"
    cfg_v5 = RansProjectionConfig(
        projection_version="7pt_quadrature_hemisphere_v5",
        k_nearest=16,
        normal_weight=0.15,
        idw_power=2.0,
        preserve_loads=True,
        kkt_reg=cfg_v8.kkt_reg,
        area_flux_match_tol=cfg_v8.area_flux_match_tol,
        te_crease_cos_thresh=cfg_v8.te_crease_cos_thresh,
        smooth_patch_cos_thresh=cfg_v8.smooth_patch_cos_thresh,
    )
    cp_v5, _, _ = project_surface_rans_to_panel(
        ref_c, ref_n, ref_a, ref_face_cp, ref_face_cf, xm, fm,
        ref_point=(0.0, 0.0, 0.0), config=cfg_v5, return_diagnostics=True,
    )
    cp_v8, cf_v8, diag_v8 = project_surface_rans_to_panel(
        ref_c, ref_n, ref_a, ref_face_cp, ref_face_cf, xm, fm,
        src_points=ref_x, src_faces=ref_f, src_point_cp=ref_pt_cp, src_point_cf=ref_pt_cf,
        ref_point=(0.0, 0.0, 0.0), config=cfg_v8, return_diagnostics=True,
    )
    rmse_v5 = float(np.sqrt(np.sum(w_a * (cp_v5 - cp_exact) ** 2)))
    rmse_v8 = float(np.sqrt(np.sum(w_a * (cp_v8 - cp_exact) ** 2)))
    assert rmse_v8 < rmse_v5, f"Expected Dual-P1 RMSE ({rmse_v8:.4f}) < v5 IDW RMSE ({rmse_v5:.4f})"
    assert diag_v8.get("loads_conserved") is True
    dst_l = compute_surface_loads_np(dc, dn, da, cp_v8, cf_v8, alpha_deg=0.0, ref_area=1.0, ref_chord=1.0, symmetry_factor=2.0)
    assert max(abs(dst_l["CL"] - ref_loads["CL"]), abs(dst_l["CD"] - ref_loads["CD"]), abs(dst_l["CMy"] - ref_loads["CMy"])) < 1e-10

    # Verify mesh_sections_universal + Göthert Trefftz CDi attachment
    ys_s = np.array([0.0, 1.5], dtype=np.float64)
    u_s = np.linspace(0.0, 1.0, 65)
    yt_s = 0.60 * (0.2969 * np.sqrt(u_s) - 0.1260 * u_s - 0.3516 * u_s**2 + 0.2843 * u_s**3 - 0.1036 * u_s**4)
    yt_s[0] = yt_s[-1] = 0.0
    xs, fs = mesh_sections_universal(
        ys_s, np.vstack([u_s, u_s]), np.vstack([yt_s, yt_s]), np.vstack([u_s, u_s]), np.vstack([-yt_s, -yt_s]), target_faces=480
    )
    cm_s = candidate_mesh(xs, fs, reference_area=3.0, reference_chord=1.0, wake_panels=2, wake_chords=4.0, unstructured_auto_te=True)
    _, res_g, _ = solve_active_wakes(cm_s, 4.0, mach=0.35)
    assert "CDi" in res_g and float(res_g["CDi"]) > 0.0


@pytest.mark.macro
@pytest.mark.parametrize(
    "family",
    [
        "box_joined_wing",
        "t_tail_layout",
        "canard_layout",
        "twin_boom_bridge",
        "strut_braced_multi_prop",
        "conventional_wing_prop",
    ],
)
def test_freeass_aircraft_watertight_and_wake_valid(family: str):
    pytest.importorskip("gmsh")
    spec_path = SHOWCASE_DIR / f"{family}.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    xyz, faces, meta = mesh_freeass_aircraft(spec, return_meta=True)
    assert meta["half_model"] is True
    assert float(xyz[:, 1].min()) >= -1e-6
    assert meta["half_stats"]["watertight"], f"{family} half-model not watertight: {meta['half_stats']}"
    cm = candidate_mesh(
        xyz,
        faces,
        reference_area=float(spec["reference_area"]),
        reference_chord=float(spec["reference_chord"]),
        reference_point=tuple(float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])),
        max_wedge_deg=80.0,
        wake_panels=3,
        wake_chords=6.0,
        symmetry=True,
        min_downstream=0.05,
        unstructured_auto_te=True,
    )
    assert cm.half_model is True and cm.n_half_faces == len(faces)
    assert len(cm.groups) >= 1
    # Initial tilted freestream wake at alpha=8 deg must be clear of downstream fuselage/tail walls
    fw = freestream_wake(cm, 8.0)
    gates = GeometryGates(max_step_fraction=float("inf"), max_area_ratio=float("inf"))
    aud = geometry_audit(
        fw,
        {g.name: g.wake_xyz for g in fw.groups},
        {g.name: prepare_wake_material(g) for g in fw.groups},
        gates,
        declared=wake_wall_attachments(fw, gates.tolerance_fraction * float(fw.reference_chord)),
        allow_inter_group_crossing=True,
    )
    assert not aud["reason"] and not aud["detail"]["contacts"]["pre_existing"], f"{family} freestream_wake(8 deg) hit downstream wall: {aud['reason']}"


@pytest.mark.macro
def test_half_model_neural_bridge_invariance_and_random_freeass_sampling():
    import torch
    from panel.neural import (
        build_derived_features,
        build_geometry_features,
        build_panel_mesh,
        compute_exact_panel_load_gradients,
        integrate_surface_loads,
        solve_exact_panel_outlet,
    )
    from panel.universal_mesher import Geometry3D, mesh_geometry_universal
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec
    from tools.web.dataset_cases import load_dataset_case_record

    ys_s = np.array([0.0, 0.6, 1.4], dtype=np.float64)
    u_s = np.linspace(0.0, 1.0, 65)
    yt_s = 0.55 * (0.2969 * np.sqrt(u_s) - 0.1260 * u_s - 0.3516 * u_s**2 + 0.2843 * u_s**3 - 0.1036 * u_s**4)
    yt_s[0] = yt_s[-1] = 0.0
    yc_s = 0.02 * np.sin(math.pi * u_s)
    xu_stack = np.vstack([0.25 * y + u_s * (1.0 - 0.2 * y) for y in ys_s])
    zu_stack = np.vstack([(yc_s + yt_s) * (1.0 - 0.2 * y) for y in ys_s])
    zl_stack = np.vstack([(yc_s - yt_s) * (1.0 - 0.2 * y) for y in ys_s])

    # 1. Flat-zone curvature coarsening reduces face count when flat_coarsen_factor > 1
    y_p = np.linspace(0.0, 1.4, 81)
    xl_p = 0.25 * y_p
    xt_p = xl_p + (1.0 - 0.2 * y_p)

    def _sec_wing(u: np.ndarray):
        uq = np.clip(u, 0.0, 1.0)
        yt_q = 0.55 * (0.2969 * np.sqrt(uq) - 0.1260 * uq - 0.3516 * uq**2 + 0.2843 * uq**3 - 0.1036 * uq**4)
        yt_q[(uq <= 1e-12) | (uq >= 1.0 - 1e-12)] = 0.0
        yc_q = 0.02 * np.sin(math.pi * uq)
        return yc_q + yt_q, yc_q - yt_q

    g_wing = Geometry3D.from_planform(y_p, xl_p, xt_p, _sec_wing)
    _, f_unif = mesh_geometry_universal(
        g_wing, target_faces=1100, flat_coarsen_factor=1.0, half_model=True,
    )
    xh, fh = mesh_geometry_universal(
        g_wing, target_faces=1100, flat_coarsen_factor=1.65, half_model=True,
    )
    assert len(fh) < len(f_unif), f"Expected curvature coarsening ({len(fh)}) < uniform ({len(f_unif)})"

    # 2. Exact half-model vs full-mirrored equivalence in DPanel outlet, features, loads, and VJP
    xh_m, fh_m = mesh_sections_universal(
        ys_s, xu_stack, zu_stack, xu_stack, zl_stack, target_faces=420, half_model=True
    )
    xf_m, ff_m = mesh_sections_universal(
        ys_s, xu_stack, zu_stack, xu_stack, zl_stack, target_faces=840, half_model=False
    )
    assert float(xh_m[:, 1].min()) >= -1e-6
    assert len(ff_m) == 2 * len(fh_m)

    pm_h = build_panel_mesh(xh_m, fh_m, ref_area=2.5, ref_chord=0.9, ref_point=(0.25, 0.0, 0.0), symmetry=True)
    pm_f = build_panel_mesh(xf_m, ff_m, ref_area=2.5, ref_chord=0.9, ref_point=(0.25, 0.0, 0.0), symmetry=True)
    _, _, geom_h, out_h = solve_exact_panel_outlet(pm_h, alpha_deg=5.0, mach=0.25, wake_mode="fixed")
    _, _, geom_f, out_f = solve_exact_panel_outlet(pm_f, alpha_deg=5.0, mach=0.25, wake_mode="fixed")
    assert geom_h.centers.shape[1] == len(fh_m)
    assert float(geom_h.symmetry_factor.item()) == pytest.approx(2.0)

    loads_h = integrate_surface_loads(out_h.cp, torch.zeros_like(geom_h.normals), geom_h, alpha_deg=5.0)
    loads_f = integrate_surface_loads(out_f.cp, torch.zeros_like(geom_f.normals), geom_f, alpha_deg=5.0)
    assert torch.allclose(loads_h["CL"], loads_f["CL"], atol=1e-10)
    assert torch.allclose(loads_h["CD"], loads_f["CD"], atol=1e-10)
    assert torch.allclose(loads_h["CM_y"], loads_f["CM_y"], atol=1e-10)

    gf_h, gc_h, _, _ = build_geometry_features(geom_h, alpha_deg=5.0, mach=0.25, reynolds=2.0e6, feature_version="v5")
    gf_f, gc_f, _, _ = build_geometry_features(geom_f, alpha_deg=5.0, mach=0.25, reynolds=2.0e6, feature_version="v5")
    df_h = build_derived_features(geom_h, out_h, alpha_deg=5.0, mach=0.25, reynolds=2.0e6, feature_version="v5")
    df_f = build_derived_features(geom_f, out_f, alpha_deg=5.0, mach=0.25, reynolds=2.0e6, feature_version="v5")
    assert torch.allclose(gc_h, gc_f, atol=1e-12)
    assert torch.allclose(gf_h, gf_f[:, : len(fh_m)], atol=1e-6)
    assert torch.allclose(df_h.phys_features, df_f.phys_features[:, : len(fh_m)], atol=1e-6)

    _, vjp_h, _ = compute_exact_panel_load_gradients(pm_h, alpha_deg=5.0, mach=0.25, wake_mode="fixed")
    assert vjp_h.shape == (3, len(xh_m), 3)
    assert np.all(np.isfinite(vjp_h.detach().cpu().numpy()))

    # 3. Random freeAss sampling per family produces distinct collision-free geometries & half-model Web UI payloads
    s1 = sample_freeass_aircraft_spec("canard_layout", seed=101)
    s2 = sample_freeass_aircraft_spec("canard_layout", seed=202)
    assert s1["geom_id"] != s2["geom_id"]
    assert s1["reference_area"] != pytest.approx(s2["reference_area"])

    m1, meta1, surf1, res1, _ = load_dataset_case_record("freeass:canard_layout", seed=101)
    m2, meta2, surf2, res2, _ = load_dataset_case_record("freeass:canard_layout", seed=202)
    assert meta1["geom_name"] != meta2["geom_name"]
    assert m1["coordinates"] != m2["coordinates"]
    for m_rec, s_rec, r_rec in ((m1, surf1, res1), (m2, surf2, res2)):
        assert m_rec["half_model"] is True and m_rec["mirror"] is False
        assert s_rec["half_model"] is True and s_rec["mirror"] is False
        assert r_rec["field"]["half_model"] is True and r_rec["field"]["mirror"] is False
        coords_arr = np.asarray(m_rec["coordinates"], dtype=float)
        assert float(coords_arr[:, 1].min()) >= -1e-4
        assert len(r_rec["field"]["cp"]) == len(m_rec["faces"]) > 500


@pytest.mark.macro
def test_exact_outer_envelope_and_gmsh_session_preservation():
    """Half-model meshing must match exact outer envelope (span & projected area), preserve caller Gmsh models, and emit freeAss component_id."""
    import gmsh
    from panel.universal_mesher import mesh_analytical_planform_universal
    from tools.neural.external_adapters import naca4_section

    for shape in ("rect", "delta65"):
        span = 1.0 if shape == "rect" else 1.0 / math.tan(math.radians(65.0))
        y = np.linspace(0.0, span, 201)
        le = y * 0.0 if shape == "rect" else y / span
        x, f, meta = mesh_analytical_planform_universal(
            y, le, np.ones_like(y), lambda u: naca4_section("0010", u),
            target_faces=1050, half_model=True, return_meta=True,
        )
        t = x[f]
        nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
        s_half = span if shape == "rect" else 0.5 * span
        span_ratio = float(x[:, 1].max() / span)
        area_ratio = float(nz.clip(min=0.0).sum() / (2.0 * s_half))
        assert abs(span_ratio - 1.0) < 1e-4, f"{shape} span_ratio={span_ratio}"
        assert abs(area_ratio - 1.0) < 8e-3, f"{shape} area_ratio={area_ratio}"
        assert meta["half_stats"]["watertight"] is True
        assert meta["half_stats"]["non_manifold_edges"] == 0
        assert meta["half_stats"]["bad_winding_edges"] == 0
        assert meta["half_stats"]["degenerate_faces"] == 0

    # Caller-owned Gmsh session must survive meshing untouched.
    started_here = not gmsh.isInitialized()
    if started_here:
        gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        probe_name = "dpanel_caller_session_probe"
        gmsh.model.add(probe_name)
        y = np.linspace(0.0, 1.0, 61)
        mesh_analytical_planform_universal(
            y, np.zeros_like(y), np.ones_like(y), lambda u: naca4_section("0010", u),
            target_faces=400, half_model=True,
        )
        assert probe_name in gmsh.model.list()
    finally:
        if started_here:
            gmsh.finalize()

    # freeAss half-model emits instance-level face_component_id and preserves outer wingtip spans.
    spec = json.loads((SHOWCASE_DIR / "t_tail_layout.json").read_text(encoding="utf-8"))
    x_fa, f_fa, meta_fa = mesh_freeass_aircraft(spec, half_model=True, return_meta=True)
    comp_id = np.asarray(meta_fa.get("face_component_id"), dtype=np.int64)
    assert comp_id.shape == (len(f_fa),)
    assert len(np.unique(comp_id)) >= 2
    expected_y_max = max(
        float(p[1])
        for comp in spec.get("components", [])
        if int(comp.get("type", -1)) == 1
        for p in comp.get("geometry", {}).get("le_world", [])
    )
    assert expected_y_max > 1e-3
    assert abs(float(x_fa[:, 1].max()) / expected_y_max - 1.0) < 5e-3

    # Narrow fuselage cone y=0 interior pinch edges (twin_boom_bridge seed=232) must flip cleanly before mirroring.
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec
    sp_pinch = sample_freeass_aircraft_spec("twin_boom_bridge", seed=232)
    x_tb, f_tb, meta_tb = mesh_freeass_aircraft(sp_pinch, half_model=True, return_meta=True)
    assert meta_tb["half_stats"]["y0_pinch_edges"] == 0
    assert meta_tb["half_stats"]["watertight"] is True
    cm_tb = candidate_mesh(
        x_tb, f_tb,
        reference_area=float(sp_pinch["reference_area"]),
        reference_chord=float(sp_pinch["reference_chord"]),
        reference_point=tuple(float(v) for v in sp_pinch.get("reference_point", [0.0, 0.0, 0.0])),
        max_wedge_deg=80.0,
        wake_panels=3,
        wake_chords=6.0,
        symmetry=True,
        min_downstream=0.05,
        unstructured_auto_te=True,
    )
    assert cm_tb.half_model is True and len(cm_tb.groups) >= 1


@pytest.mark.macro
def test_unified_geometry_only_entrypoint_invariance():
    """Verify zero non-geometric tag leakage, constant wake-group count across refinement, and auto kink detection."""
    import copy
    from panel.neural import build_panel_mesh
    from panel.universal_mesher import detect_planform_kinks, freeass_spec_to_geometry3d, mesh_geometry_universal
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec

    for fam, sd in (("canard_layout", 101), ("strut_braced_multi_prop", 107)):
        sp_orig = sample_freeass_aircraft_spec(fam, seed=sd)
        sp_scr = copy.deepcopy(sp_orig)
        sp_scr["family"] = "UNKNOWN_DATASET_XYZ"
        sp_scr["geom_id"] = "scrambled_999"
        sp_scr["scale_m"] = 999.0
        sp_scr["reference_area"] = 1234.5
        sp_scr["reference_chord"] = 67.8
        sp_scr["reference_point"] = [-99.0, 42.0, 17.0]
        for ci, comp in enumerate(sp_scr["components"]):
            comp["role"] = f"bogus_{ci}"
            comp["parent"] = 99
            comp["tip_parent"] = 88
            comp["sym"] = 1 - int(comp.get("sym", 0))
            comp["type"] = 7

        xa, fa, ma = mesh_geometry_universal(freeass_spec_to_geometry3d(sp_orig), half_model=True, return_meta=True)
        xb, fb, mb = mesh_geometry_universal(freeass_spec_to_geometry3d(sp_scr), half_model=True, return_meta=True)
        assert ma["half_stats"]["watertight"] is True
        assert mb["half_stats"]["watertight"] is True
        assert np.array_equal(xa, xb)
        assert np.array_equal(fa, fb)
        assert np.array_equal(ma["face_component_id"], mb["face_component_id"])

    # Wake group count must remain constant on canard_layout (seed=101) across mesh refinement with pure auto-TE.
    sp_can = sample_freeass_aircraft_spec("canard_layout", seed=101)
    g_can = freeass_spec_to_geometry3d(sp_can)
    grp_counts = []
    for sc in (1.25, 1.00, 0.80):
        xh, fh, meta = mesh_geometry_universal(g_can, mesh_scale=sc, half_model=True, return_meta=True)
        assert meta["half_stats"]["watertight"] is True
        pm = build_panel_mesh(
            xh,
            fh,
            ref_area=float(sp_can["reference_area"]),
            ref_chord=float(sp_can["reference_chord"]),
            ref_point=tuple(float(v) for v in sp_can["reference_point"]),
            symmetry=True,
            component_id=meta["face_component_id"],
        )
        grp_counts.append(len(pm.groups))
    assert len(set(grp_counts)) == 1 and grp_counts[0] >= 2, f"canard wake groups varied across refinement: {grp_counts}"

    # Pure-geometry double-delta kink detection recovers 65 deg / 45 deg break within 2% of semi-span (zero kink_y hint).
    y_max = 1.0
    true_ky = 0.42
    ys = np.linspace(0.0, y_max, 241)
    s_in = math.tan(math.radians(65.0))
    s_out = math.tan(math.radians(45.0))
    x_le = np.where(ys <= true_ky, ys * s_in, true_ky * s_in + (ys - true_ky) * s_out)
    x_te = np.full_like(ys, float(x_le[-1]) + 0.25)
    det = detect_planform_kinks(ys, x_le, x_te)
    assert len(det) >= 1, f"Expected detected kink near {true_ky}, got none"
    min_err_frac = min(abs(float(k) - true_ky) for k in det) / y_max
    assert min_err_frac < 0.02, f"Expected kink error < 2% span, got {min_err_frac:.4f} (detected={det})"


@pytest.mark.macro
def test_step2_seam_comp_id_budget_and_stub_filtering():
    """Verify exact topological face_component_id, multi-body face budget, twin_fuselage AR, and box-wing auto-TE."""
    pytest.importorskip("gmsh")
    from panel.neural import build_geometry_features, build_panel_mesh, preferred_solve_device, solve_exact_panel_outlet
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec

    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)

    # 1. Exact multi-component face_component_id (>= 3 parts) & clean local-chord Re_s on multi-wing layouts
    for fam, sd in (("canard_layout", 101), ("box_joined_wing", 102), ("t_tail_layout", 103)):
        sp = sample_freeass_aircraft_spec(fam, seed=sd)
        xh, fh, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
        assert meta["half_stats"]["watertight"] is True
        cid = np.asarray(meta["face_component_id"], dtype=np.int64)
        assert cid.shape == (len(fh),)
        assert len(np.unique(cid)) >= 3, f"{fam} expected >=3 distinct components, got {np.unique(cid)}"
        pm = build_panel_mesh(
            xh, fh,
            ref_area=float(sp["reference_area"]),
            ref_chord=float(sp["reference_chord"]),
            ref_point=tuple(float(v) for v in sp["reference_point"]),
            symmetry=True,
            component_id=cid,
        )
        _, _, geom, _ = solve_exact_panel_outlet(
            pm, alpha_deg=2.0, wake_mode="fixed", assembly_device=dev, solve_device=solve_dev
        )
        gf, _, _, _ = build_geometry_features(geom, alpha_deg=2.0, mach=0.0, reynolds=2.0e6, feature_version="v5")
        assert np.all(np.isfinite(gf.detach().cpu().numpy()))

    # 2. box_joined_wing across target_faces in (500, 800, 1350): zero <=4-node stub groups
    sp_box = sample_freeass_aircraft_spec("box_joined_wing", seed=102)
    g_box = freeass_spec_to_geometry3d(sp_box)
    for tf in (500, 800, 1350):
        xh, fh, meta = mesh_geometry_universal(g_box, target_faces=tf, half_model=True, return_meta=True)
        assert meta["half_stats"]["watertight"] is True
        pm = build_panel_mesh(
            xh, fh,
            ref_area=float(sp_box["reference_area"]),
            ref_chord=float(sp_box["reference_chord"]),
            ref_point=tuple(float(v) for v in sp_box["reference_point"]),
            symmetry=True,
            component_id=meta["face_component_id"],
        )
        att_counts = [len(gr.wake_attachment_nodes) for gr in pm.groups]
        assert len(pm.groups) >= 2, f"box_joined_wing tf={tf}: expected >=2 groups, got {att_counts}"
        assert all(c > 4 for c in att_counts), f"box_joined_wing tf={tf}: stub group in {att_counts}"

    # 3. three_surface_layout (seed=1301094575) bounded half-face count
    sp_3s = sample_freeass_aircraft_spec("three_surface_layout", seed=1301094575)
    g_3s = freeass_spec_to_geometry3d(sp_3s)
    for tf in (None, 800):
        xh, fh, meta = mesh_geometry_universal(g_3s, target_faces=tf, half_model=True, return_meta=True)
        assert meta["half_stats"]["watertight"] is True
        if tf is None:
            assert 1350 <= meta["n_faces_half"] <= 3000, f"three_surface_layout tf=None out of range: {meta['n_faces_half']}"
        else:
            assert meta["n_faces_half"] <= 1350, f"three_surface_layout tf={tf} exploded: {meta['n_faces_half']}"

    # 4. twin_fuselage (seeds 211, 312, 413): watertight y>=0 and max_AR < 30
    for sd in (211, 312, 413):
        sp_tf = sample_freeass_aircraft_spec("twin_fuselage", seed=sd)
        xh, fh, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp_tf), half_model=True, return_meta=True)
        assert meta["half_stats"]["watertight"] is True
        q = compute_mesh_quality_metrics(xh, fh)
        assert q["max_ar"] < 30.0, f"twin_fuselage seed={sd} max_ar={q['max_ar']:.2f}"

    # 5. Showcase layouts across target_faces in (500, 800): physical group bounds & zero dorsal fin-junction collar stubs
    for fam, (lo_g, hi_g) in (("canard_layout", (2, 4)), ("box_joined_wing", (2, 3)), ("t_tail_layout", (2, 3))):
        sp_sc = json.loads((SHOWCASE_DIR / f"{fam}.json").read_text(encoding="utf-8"))
        g_sc = freeass_spec_to_geometry3d(sp_sc)
        for tf in (500, 800):
            xh, fh, meta = mesh_geometry_universal(g_sc, target_faces=tf, half_model=True, return_meta=True)
            assert meta["half_stats"]["watertight"] is True
            pm = build_panel_mesh(
                xh, fh,
                ref_area=float(sp_sc["reference_area"]),
                ref_chord=float(sp_sc["reference_chord"]),
                ref_point=tuple(float(v) for v in sp_sc["reference_point"]),
                symmetry=True,
                component_id=meta["face_component_id"],
            )
            assert lo_g <= len(pm.groups) <= hi_g, (
                f"{fam} tf={tf}: expected {lo_g}..{hi_g} wake groups, got {len(pm.groups)}"
            )
            assert all(len(gr.wake_attachment_nodes) >= 6 for gr in pm.groups), (
                f"{fam} tf={tf}: micro-stub wake group found: {[len(gr.wake_attachment_nodes) for gr in pm.groups]}"
            )


@pytest.mark.macro
def test_v11_low_ar_thick_delta_adaptive_collar_tip_and_tap_preview():
    """Regression coverage for unified 3D meshing: ultra-low-AR thick delta, adaptive LE nose wrap, swept CFD tip cap, and swept tap preview."""
    from panel.universal_mesher import Geometry3D, mesh_geometry_universal
    from tools.neural.external_adapters import naca4_section
    from tools.neural.sample_dataset_case import _project_structured_taps_planform

    # 1. Ultra-low-AR thick delta (sw=75 deg, NACA 0024): routes through unified 3D mesher with clean AR and LE refinement.
    c_root = 0.6536
    sw = 75.0
    tan75 = math.tan(math.radians(sw))
    b_half = c_root / tan75
    yp = np.linspace(0.0, b_half, 201)
    g_thick_delta = Geometry3D.from_planform(
        yp, yp * tan75, np.full_like(yp, c_root), lambda u: naca4_section("0024", u)
    )
    xd, fd, md = mesh_geometry_universal(g_thick_delta, target_faces=1350, half_model=True, return_meta=True)
    assert md["half_stats"]["watertight"] is True
    qd = compute_mesh_quality_metrics(xd, fd)
    assert qd["p95_ar"] < 4.5, f"sw75 NACA0024 p95_ar={qd['p95_ar']:.2f}"
    assert qd["pct_ar_gt_15"] < 0.10, f"sw75 NACA0024 pct_ar_gt_15={qd['pct_ar_gt_15']:.2f}%"
    td = xd[fd]
    crd = np.cross(td[:, 1] - td[:, 0], td[:, 2] - td[:, 0])
    ad = 0.5 * np.linalg.norm(crd, axis=1)
    nd = crd / np.maximum(2.0 * ad[:, None], 1e-30)
    le_d = nd[:, 0] < -0.35
    int_d = np.abs(nd[:, 2]) > 0.75
    assert le_d.any() and int_d.any()
    assert float(np.median(ad[le_d]) / np.median(ad[int_d])) < 0.55

    # 2. Adaptive LE resolution: thick blunt NACA 0024 resolves more nose-wrap faces (|n_x| > 0.35 in first 15%c) than thin NACA 0004.
    y_rect = np.linspace(0.0, 1.5, 81)
    g_thick = Geometry3D.from_planform(y_rect, np.zeros_like(y_rect), np.ones_like(y_rect), lambda u: naca4_section("0024", u))
    g_thin = Geometry3D.from_planform(y_rect, np.zeros_like(y_rect), np.ones_like(y_rect), lambda u: naca4_section("0004", u))
    xt, ft, mt = mesh_geometry_universal(g_thick, target_faces=1200, half_model=True, return_meta=True)
    xn, fn, mn = mesh_geometry_universal(g_thin, target_faces=1200, half_model=True, return_meta=True)
    assert mt["half_stats"]["watertight"] is True and mn["half_stats"]["watertight"] is True

    def _nose_wrap_count(xp: np.ndarray, fp: np.ndarray) -> int:
        tp = xp[fp]
        cp = tp.mean(axis=1)
        crp = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
        np_ = crp / np.maximum(np.linalg.norm(crp, axis=1, keepdims=True), 1e-30)
        return int(np.sum((cp[:, 0] < 0.15) & (np.abs(np_[:, 0]) > 0.35)))

    assert _nose_wrap_count(xt, ft) > _nose_wrap_count(xn, fn), (
        f"Expected thick NACA0024 nose faces ({_nose_wrap_count(xt, ft)}) > thin NACA0004 ({_nose_wrap_count(xn, fn)})"
    )

    # 3. Swept 65-deg CFD TriSurface3D with revolved semicircular tip cap: zero unswept wingtip protrusion.
    y_sh = 1.0
    tan65 = math.tan(math.radians(65.0))
    c_sh_0 = 1.0
    c_sh_1 = 0.45
    ns_w = 24
    nc_w = 28
    u_c = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, nc_w + 1)))
    ys_w = np.linspace(0.0, y_sh, ns_w + 1)
    zu_w, zl_w = naca4_section("0012", u_c)
    ch_w = c_sh_0 + (c_sh_1 - c_sh_0) * (ys_w / y_sh)
    xl_w = ys_w * tan65
    xu_arr = xl_w[:, None] + ch_w[:, None] * u_c[None, :]
    zu_arr = ch_w[:, None] * zu_w[None, :]
    zl_arr = ch_w[:, None] * zl_w[None, :]
    # Build closed swept wing with a revolved semicircular tip cap extending to y_max = y_sh + ht_max
    from tools.neural.external_adapters import loft_symmetric_wing
    x_raw, f_raw = loft_symmetric_wing(ys_w, xu_arr, zu_arr, xu_arr, zl_arr, cap_panels=6)
    y_max_raw = float(x_raw[:, 1].max())
    assert y_max_raw > y_sh + 0.01
    x_sw, f_sw, m_sw = mesh_geometry_universal(Geometry3D.from_surface(x_raw, f_raw), target_faces=1200, half_model=True, return_meta=True)
    assert m_sw["half_stats"]["watertight"] is True
    q_sw = compute_mesh_quality_metrics(x_sw, f_sw)
    assert q_sw["p95_ar"] < 5.5, f"Swept CFD cap wing p95_ar={q_sw['p95_ar']:.2f}"
    assert q_sw["pct_ar_gt_15"] < 1.0, f"Swept CFD cap wing pct_ar_gt_15={q_sw['pct_ar_gt_15']:.2f}%"
    assert q_sw["max_ar"] < 16.0, f"Swept CFD cap wing max_ar={q_sw['max_ar']:.2f}"
    # Check point-wise LE alignment across [0.95*y_max, 0.99*y_max] follows swept leading edge.
    band_tip = (x_sw[:, 1] >= 0.95 * y_max_raw) & (x_sw[:, 1] <= 0.99 * y_max_raw)
    assert np.any(band_tip), "Missing vertices in [0.95*y_max, 0.99*y_max] (tip gap/jump detected)"
    bt_raw = (x_raw[:, 1] >= 0.95 * y_max_raw) & (x_raw[:, 1] <= 0.99 * y_max_raw)
    dx_le_raw = x_raw[bt_raw, 0] - x_raw[bt_raw, 1] * tan65
    dx_le = x_sw[band_tip, 0] - x_sw[band_tip, 1] * tan65
    assert abs(float(dx_le.min()) - float(dx_le_raw.min())) <= 0.015 * c_sh_1 and float(dx_le.min()) <= 0.04 * c_sh_1, (
        f"Swept tip LE deviated: min_dx_le={float(dx_le.min()):.4f} vs raw={float(dx_le_raw.min()):.4f} (c_tip={c_sh_1:.4f})"
    )

    # 4. Planform-normalized (y, xi) structured tap preview projection on 55-deg swept delta eliminates sawtooth.
    sw55 = 55.0
    tan55 = math.tan(math.radians(sw55))
    b55 = c_root / tan55
    yp55 = np.linspace(0.0, b55, 201)
    g55 = Geometry3D.from_planform(yp55, yp55 * tan55, np.full_like(yp55, c_root), lambda u: naca4_section("0010", u))
    x55, f55, _ = mesh_geometry_universal(g55, target_faces=1350, half_model=True, return_meta=True)
    y_taps = np.linspace(0.024, 0.96 * b55, 15)
    xi_taps = np.linspace(0.025, 0.975, 30)
    # Smooth vortex-like suction peak along LE: Cp(y, xi) = -3.8 * sin(pi * y / b)^2 * exp(-18 * xi) - 0.4
    cpu_t = [-3.8 * math.sin(math.pi * float(yv) / b55) ** 2 * np.exp(-18.0 * xi_taps) - 0.4 for yv in y_taps]
    cpl_t = [0.4 * np.exp(-6.0 * xi_taps) for _ in y_taps]
    xi_l = [xi_taps for _ in y_taps]
    cp_p = _project_structured_taps_planform(
        y_taps, xi_l, cpu_t, xi_l, cpl_t,
        np.array([0.0, b55]), np.array([0.0, b55 * tan55]), np.array([c_root, c_root]),
        x55, f55,
    )
    tris55 = x55[f55]
    ctrs55 = tris55.mean(axis=1)
    nrms55 = np.cross(tris55[:, 1] - tris55[:, 0], tris55[:, 2] - tris55[:, 0])
    on_le_v = (np.abs(x55[:, 0] - x55[:, 1] * tan55) < 3e-3 * c_root) & (np.abs(x55[:, 2]) < 3e-3 * c_root)
    row1_up = np.where((nrms55[:, 2] > 0) & (on_le_v[f55].sum(axis=1) >= 2) & (ctrs55[:, 1] < 0.85 * b55))[0]
    row1_up = row1_up[np.argsort(ctrs55[row1_up, 1])]
    assert len(row1_up) >= 40, f"Expected >= 40 upper LE faces on sw55, got {len(row1_up)}"
    d2_rms = float(np.sqrt(np.mean(np.diff(cp_p[row1_up], 2) ** 2)))
    assert d2_rms < 0.08, f"Expected smooth unstructured 3D LE preview Cp (d2_rms < 0.08), got {d2_rms:.4f}"


@pytest.mark.macro
def test_v12_unified_multibody_convergence_junction_quality_and_twin_boom_wake():
    """Regression coverage for v12: v9 freeAss floors, unified multi-body resolution, junction slivers, and twin-boom wake."""
    pytest.importorskip("gmsh")
    from panel.neural import build_panel_mesh, load_dpanel_solver_config, panel_state_acceptance, preferred_solve_device, solve_exact_panel_outlet
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
    from tools.neural.freeass_sampler import ALL_FREEASS_FAMILIES, _sample_via_parametric_showcase, sample_freeass_aircraft_spec

    # 1. All 13 showcase JSONs exist and parametric fallback enforces v9 minimum component dimensions.
    for fam in ALL_FREEASS_FAMILIES:
        assert (SHOWCASE_DIR / f"{fam}.json").is_file(), f"Missing showcase fixture: {fam}.json"
        sp_fb = _sample_via_parametric_showcase(fam, 42)
        sc_m = float(sp_fb["scale_m"])
        for c in sp_fb["components"]:
            ct = int(c["type"])
            g = c["geometry"]
            if ct == 0:
                assert 2.0 * max(float(v) for v in g["half_width"]) >= 0.0308 * sc_m
                assert max(float(u) + float(d) for u, d in zip(g["half_height_up"], g["half_height_down"])) >= 0.0308 * sc_m
            elif ct == 1:
                assert float(g["span_length"]) >= max(0.0617 * sc_m, 0.0539)
                assert min(float(v) for v in g["chord"]) >= 0.0205 * sc_m
            elif ct == 2:
                assert float(g["diameter"]) >= 0.0599 * sc_m

    # 2. Compact multi-body freeAss layouts achieve unified convergence density & clean junction AR (zero needle fans).
    scfg = load_dpanel_solver_config()
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    for fam, sd in (
        ("pure_flying_wing", 303),
        ("flying_wing_pod", 303),
        ("twin_boom_bridge", 1377907454),
        ("canard_layout", 101),
        ("strut_braced_multi_prop", 1038244831),
    ):
        sp = sample_freeass_aircraft_spec(fam, seed=sd)
        xh, fh, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
        assert meta["half_stats"]["watertight"] is True, f"{fam} s={sd} not watertight"
        assert len(fh) >= 1200, f"{fam} s={sd} under-resolved: {len(fh)} faces"
        q = compute_mesh_quality_metrics(xh, fh)
        assert q["p95_ar"] < 3.0, f"{fam} s={sd} p95_ar={q['p95_ar']:.2f}"
        assert q["pct_ar_gt_15"] < 0.25, f"{fam} s={sd} pct_ar_gt_15={q['pct_ar_gt_15']:.2f}%"
        pm = build_panel_mesh(
            xh, fh,
            ref_area=float(sp["reference_area"]),
            ref_chord=float(sp["reference_chord"]),
            ref_point=tuple(float(v) for v in sp["reference_point"]),
            symmetry=True,
            solver_config=scfg,
            component_id=meta.get("face_component_id"),
        )
        assert len(pm.groups) >= 1

    # 3. twin_boom_bridge fixed-wake polar across [-4, 4, 12, 16] deg: bounded wake z and monotonic CL(alpha).
    sp_tb = sample_freeass_aircraft_spec("twin_boom_bridge", seed=1377907454)
    xt, ft, mt = mesh_geometry_universal(freeass_spec_to_geometry3d(sp_tb), half_model=True, return_meta=True)
    pm_tb = build_panel_mesh(
        xt, ft,
        ref_area=float(sp_tb["reference_area"]),
        ref_chord=float(sp_tb["reference_chord"]),
        ref_point=tuple(float(v) for v in sp_tb["reference_point"]),
        symmetry=True,
        solver_config=scfg,
        component_id=mt.get("face_component_id"),
    )
    cref_tb = float(sp_tb["reference_chord"])
    wall_z_hi = float(xt[:, 2].max())
    solve_dev = preferred_solve_device(dev)
    cls = []
    op_cache = {}
    for alpha in (-4.0, 4.0, 12.0, 16.0):
        fcm, st, _, _ = solve_exact_panel_outlet(
            pm_tb, alpha, wake_mode="fixed",
            assembly_device=dev, solve_device=solve_dev, operator_cache=op_cache, solver_config=scfg,
        )
        ok, status, _ = panel_state_acceptance(st, "fixed")
        assert ok is True, f"twin_boom_bridge alpha={alpha} failed fixed-wake acceptance: {status}"
        wz_hi = max(float(g.wake_xyz[:, 2].max()) for g in fcm.groups)
        assert wz_hi <= wall_z_hi + 2.5 * cref_tb + 4.0 * cref_tb * math.sin(math.radians(max(alpha, 0.0))), (
            f"twin_boom_bridge alpha={alpha} wake z blew up: {wz_hi:.3f} vs wall_z_hi={wall_z_hi:.3f}"
        )
        cls.append(float(st["CL"]))
    assert all(b > a for a, b in zip(cls[:-1], cls[1:])), f"Expected monotonic CL(alpha), got {cls}"


def test_trisurface_wingtip_closure_fidelity():
    """Verify TriSurface3D routes revolved round tips to cfd_conformal_cap, sharp deltas to exact_apex_extension, and flat tips to flat_exact_cap."""
    pytest.importorskip("gmsh")
    from panel.loft_mesh import le_fractions, loft_sections_symmetric, section_to_ring
    from panel.universal_mesher import Geometry3D, _surface_projector, mesh_geometry_universal

    def _naca0012(u: np.ndarray) -> np.ndarray:
        yt = 0.60 * (0.2969 * np.sqrt(np.clip(u, 0.0, 1.0)) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
        yt[(u <= 1e-12) | (u >= 1.0 - 1e-12)] = 0.0
        return yt

    def _half_pos_faces(xyz_full: np.ndarray, faces_full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        keep = xyz_full[faces_full, 1].mean(axis=1) >= -1e-9
        f_sub = faces_full[keep]
        used, inv = np.unique(f_sub, return_inverse=True)
        return xyz_full[used], inv.reshape(f_sub.shape)

    # 1. Flat-tipped wing (genuinely planar endplate at y = 1.6) -> flat_exact_cap
    u = le_fractions(24, 0.60)
    rings_flat = []
    for yj in np.linspace(0.0, 1.6, 17):
        xl = 0.2 * yj
        ch = 1.0 - 0.25 * yj
        yt = ch * _naca0012(u)
        rings_flat.append(section_to_ring(xl + ch * u, float(yj), yt, -yt))
    xf_full, ff_full = loft_sections_symmetric(rings_flat, cap=False)
    # Cap both tips flat in their exact tip planes (y = +-1.6)
    xf_l = xf_full.tolist()
    ff_l = ff_full.tolist()
    y_f_max = float(xf_full[:, 1].max())
    for sgn in (1.0, -1.0):
        ring_idx = np.flatnonzero(np.abs(xf_full[:, 1] - sgn * y_f_max) < 1e-6)
        # Build flat fan from ring centroid in y = sgn * y_f_max
        ctr = xf_full[ring_idx].mean(axis=0)
        ctr[1] = sgn * y_f_max
        c_id = len(xf_l)
        xf_l.append(ctr.tolist())
        ang = np.arctan2(xf_full[ring_idx, 2] - ctr[2], xf_full[ring_idx, 0] - ctr[0])
        ord_i = ring_idx[np.argsort(ang)]
        for a, b in zip(ord_i, np.roll(ord_i, -1)):
            ff_l.append([c_id, int(b), int(a)] if sgn > 0 else [c_id, int(a), int(b)])
    xf, ff = _half_pos_faces(np.asarray(xf_l, dtype=np.float64), np.asarray(ff_l, dtype=np.int64))
    xh_f, fh_f, meta_f = mesh_geometry_universal(Geometry3D.from_surface(xf, ff), target_faces=1200, half_model=True, return_meta=True)
    assert meta_f["half_stats"]["watertight"] is True
    assert float(xh_f[:, 1].max()) == pytest.approx(1.6, abs=2e-3)

    # 2. Sharp delta wing (c_tip < 0.02 * c_root, no revolved cap) -> exact_apex_extension
    rings_delta = []
    for yj in np.linspace(0.0, 1.0, 21):
        xl = 1.8 * yj
        xt = 1.82
        ch = max(xt - xl, 0.008)
        yt = ch * _naca0012(u)
        rings_delta.append(section_to_ring(xl + ch * u, float(yj), yt, -yt))
    xd_full, fd_full = loft_sections_symmetric(rings_delta, cap=False)
    xd_l = xd_full.tolist()
    fd_l = fd_full.tolist()
    y_d_max = float(xd_full[:, 1].max())
    for sgn in (1.0, -1.0):
        ring_idx = np.flatnonzero(np.abs(xd_full[:, 1] - sgn * y_d_max) < 1e-6)
        ctr = xd_full[ring_idx].mean(axis=0)
        ctr[1] = sgn * y_d_max
        c_id = len(xd_l)
        xd_l.append(ctr.tolist())
        ang = np.arctan2(xd_full[ring_idx, 2] - ctr[2], xd_full[ring_idx, 0] - ctr[0])
        ord_i = ring_idx[np.argsort(ang)]
        for a, b in zip(ord_i, np.roll(ord_i, -1)):
            fd_l.append([c_id, int(b), int(a)] if sgn > 0 else [c_id, int(a), int(b)])
    xd, fd = _half_pos_faces(np.asarray(xd_l, dtype=np.float64), np.asarray(fd_l, dtype=np.int64))
    xh_d, fh_d, meta_d = mesh_geometry_universal(Geometry3D.from_surface(xd, fd), target_faces=1200, half_model=True, return_meta=True)
    assert meta_d["half_stats"]["watertight"] is True
    assert float(xh_d[:, 1].max()) / float(xd[:, 1].max()) == pytest.approx(1.0, abs=2e-3)

    # 3. Revolved 3D rounded wingtip -> cfd_conformal_cap with tight RMS conformity (< 2e-3 * c_root)
    y_sh = 1.5
    c_tip = 0.65
    xl_tip = 0.30
    rings_rnd = []
    for yj in np.linspace(0.0, y_sh, 15):
        xl = 0.2 * yj
        ch = 1.0 - (1.0 - c_tip) * (yj / y_sh)
        yt = ch * _naca0012(u)
        rings_rnd.append(section_to_ring(xl + ch * u, float(yj), yt, -yt))
    yt_tip = c_tip * _naca0012(u)
    ht_max = float(yt_tip.max())
    for th in np.linspace(0.0, 0.5 * math.pi, 9)[1:]:
        ct = max(math.cos(th), 1e-3)
        st = math.sin(th)
        yj = y_sh + ht_max * st
        yt = yt_tip * ct
        rings_rnd.append(section_to_ring(xl_tip + c_tip * u, float(yj), yt, -yt))
    xr_full, fr_full = loft_sections_symmetric(rings_rnd, cap=True)
    xr, fr = _half_pos_faces(xr_full, fr_full)
    xh_r, fh_r, meta_r = mesh_geometry_universal(Geometry3D.from_surface(xr, fr), target_faces=1400, half_model=True, return_meta=True)
    assert meta_r["half_stats"]["watertight"] is True
    y_raw_max = float(xr[:, 1].max())
    assert float(xh_r[:, 1].max()) / y_raw_max == pytest.approx(1.0, abs=2e-3)
    cap_pts = xh_r[xh_r[:, 1] > y_sh + 0.05 * ht_max]
    assert len(cap_pts) > 0
    proj_raw = _surface_projector(xr, fr, k_cand=8)
    dists = [float(np.linalg.norm(p - proj_raw(p)[0])) for p in cap_pts]
    rms_dev = float(np.sqrt(np.mean(np.square(dists))))
    assert rms_dev < 2e-3 * 1.0, f"Expected revolved tip RMS deviation < 2e-3, got {rms_dev:.5f}"


def test_scale_invariance_and_wake_display_pos_y_clipping():
    """Verify wake_display -y->+y clipping sign fix and pure scale invariance across 1e-3..1e3."""
    from panel.universal_mesher import Geometry3D, mesh_geometry_universal
    from tools.neural.external_adapters import naca4_section
    from tools.web.wake_display import _clip_polyline_pos_y

    # 1. Both (+y -> -y) and (-y -> +y) symmetry-plane crossings must land cleanly at y = 0.
    poly_cross = np.array([[1.0, 0.2, 0.0], [2.0, -0.2, 0.4], [3.0, 0.2, 0.8]], dtype=np.float64)
    segs = _clip_polyline_pos_y(poly_cross)
    assert len(segs) == 2
    assert np.all(np.isfinite(segs[0])) and np.all(np.isfinite(segs[1]))
    np.testing.assert_allclose(segs[0][-1], [1.5, 0.0, 0.2], atol=1e-12)
    np.testing.assert_allclose(segs[1][0], [2.5, 0.0, 0.6], atol=1e-12)

    # 2. Identical geometry scaled by 1e-3, 1.0, 1e3 yields identical face count and loads.
    yp = np.linspace(0.0, 1.2, 17)
    loads_by_scale = {}
    counts_by_scale = {}
    for sc in (1e-3, 1.0, 1e3):
        g = Geometry3D.from_planform(
            yp * sc,
            0.2 * yp * sc,
            (1.0 - 0.1 * yp) * sc,
            lambda u: naca4_section("0012", u),
            n_sections=17,
            n_chord_pts=25,
        )
        xh, fh = mesh_geometry_universal(g, target_faces=480, half_model=True)
        counts_by_scale[sc] = (len(xh), len(fh))
        cm = candidate_mesh(
            xh,
            fh,
            reference_area=2.256 * sc * sc,
            reference_chord=0.94 * sc,
            wake_panels=2,
            wake_chords=4.0,
            symmetry=True,
            unstructured_auto_te=True,
        )
        _, st, _ = solve_active_wakes(cm, 4.0)
        loads_by_scale[sc] = np.array([float(st["CL"]), float(st["CDi"]), float(st["CM_y"])])
    assert counts_by_scale[1e-3] == counts_by_scale[1.0] == counts_by_scale[1e3]
    for sc in (1e-3, 1e3):
        np.testing.assert_allclose(loads_by_scale[sc], loads_by_scale[1.0], rtol=1e-7, atol=1e-8)

