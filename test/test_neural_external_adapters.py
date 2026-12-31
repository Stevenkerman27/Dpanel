"""Contract tests for external dataset adapters, real tap mapping, and multi-dataset joint loading."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from panel.loft_mesh import (
    le_fractions,
    loft_sections_symmetric,
    oblique_spanwise,
    section_to_ring,
    slice_tri_surface_to_loft,
    smooth_chord_counts,
)
from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    VirtualSensorSuite,
    build_panel_mesh,
    compact_surface_mesh,
    compute_le_cp_jump_metrics,
    compute_mesh_quality_metrics,
)
from tools.neural.external_adapters import (
    _build_delta_wing_mesh,
    _build_optiwing3d_mesh,
    loft_symmetric_wing,
    map_taps_to_faces,
    naca4_section,
)
from tools.neural.precompute_engine import (
    AeroCaseSpec,
    case_content_signature,
    precompute_cases,
)
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _check_geometry_entity_isolation,
    _collate_cases,
    _split_by_geometry,
    build_balanced_sampler,
    evaluate_model,
    filter_records_by_domain,
    load_multi_dataset_records,
)


def test_loft_symmetric_wing_delta_and_optiwing_build_clean_panel_mesh():
    # 1. Pure NACA 4-digit cambered delta wing
    xyz_d, f_d = _build_delta_wing_mesh(60.0, "2416", c_root=0.65364, b_half=0.37738, nc=8, ns_half=6)
    xyz_d, f_d, _ = compact_surface_mesh(xyz_d, f_d)
    pm_d = build_panel_mesh(
        xyz_d, f_d, ref_area=0.246673, ref_chord=0.43576, ref_point=(0.43576, 0.0, 0.0), symmetry=True
    )
    assert len(pm_d.groups) == 1
    assert pm_d.half_model is True and pm_d.n_half_vertices == len(xyz_d) and pm_d.n_half_faces == len(f_d)

    # 2. Synthetic OptiWing3D 9-station loft
    ys = np.linspace(0.1, 2.2333333, 9)
    x_u = np.linspace(1.0, 0.0, 96)
    x_l = np.linspace(0.0, 1.0, 96)
    zu, zl = naca4_section("2412", x_u[::-1])
    coords = np.zeros((9, 192, 2), dtype=np.float64)
    for s in range(9):
        coords[s, :96, 0] = x_u
        coords[s, :96, 1] = zu[::-1]
        coords[s, 96:, 0] = x_l
        coords[s, 96:, 1] = zl
    xyz_o, f_o = _build_optiwing3d_mesh(coords, ys, np.zeros(9, dtype=np.float64), half_span=2.50, nc=8, ns_half=6)
    xyz_o, f_o, _ = compact_surface_mesh(xyz_o, f_o)
    pm_o = build_panel_mesh(xyz_o, f_o, ref_area=5.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0), symmetry=True)
    assert len(pm_o.groups) == 1
    assert pm_o.half_model is True and pm_o.n_half_vertices == len(xyz_o) and pm_o.n_half_faces == len(f_o)


def test_map_taps_to_faces_separates_upper_lower_and_masks_nonfinite():
    xyz, faces = _build_delta_wing_mesh(55.0, "0012", c_root=1.0, b_half=0.70, nc=8, ns_half=6)
    xyz, faces, _ = compact_surface_mesh(xyz, faces)
    tris = xyz[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)

    pts_xy = np.array([[0.45, 0.15], [0.45, 0.15], [0.60, 0.20], [1.0, 0.90]], dtype=np.float64)
    sides = np.array([1, -1, 1, 1], dtype=np.int64)
    cps = np.array([-0.85, 0.25, float("nan"), -0.50], dtype=np.float64)
    res = map_taps_to_faces(pts_xy, sides, cps, xyz, faces, k=3, use_xy_only=True, max_dist=0.10)

    assert res["tap_face_idx"].shape == (4, 3)
    assert res["tap_weights"].shape == (4, 3)
    assert list(res["tap_mask"]) == [True, True, False, False]
    assert np.allclose(res["tap_weights"][:2].sum(axis=1), 1.0, atol=1e-5)
    assert float(res["tap_weights"][3].sum()) == 0.0
    # Upper tap maps strictly to n_z > 0 faces; lower tap maps strictly to n_z < 0 faces
    assert np.all(nrms[res["tap_face_idx"][0], 2] > 0.1)
    assert np.all(nrms[res["tap_face_idx"][1], 2] < -0.1)
    assert float(res["tap_cp"][2]) == 0.0
    assert float(res["tap_cp"][3]) == 0.0


def test_case_content_signature_backward_compat_and_meta_sensitivity():
    base = AeroCaseSpec(
        dataset="test_ds",
        split="train",
        case_name="c0",
        geom_name="g0",
        alpha_deg=4.0,
        mach=0.3,
        reynolds=1e6,
        mesh_loader=lambda: (np.zeros((3, 3)), np.zeros((1, 3), dtype=np.int64)),
        loads_rans=(0.4, 0.02, -0.05),
    )
    sig_plain = case_content_signature(base, "abc123")
    with_meta = AeroCaseSpec(
        dataset="test_ds",
        split="train",
        case_name="c0",
        geom_name="g0",
        alpha_deg=4.0,
        mach=0.3,
        reynolds=1e6,
        mesh_loader=base.mesh_loader,
        loads_rans=(0.4, 0.02, -0.05),
        extra_meta={"max_local_mach": 0.88, "shock_free_max098": True},
    )
    sig_meta = case_content_signature(with_meta, "abc123")
    assert sig_meta != sig_plain

    with_tap_h = AeroCaseSpec(
        dataset="test_ds",
        split="train",
        case_name="c0",
        geom_name="g0",
        alpha_deg=4.0,
        mach=0.3,
        reynolds=1e6,
        mesh_loader=base.mesh_loader,
        loads_rans=(0.4, 0.02, -0.05),
        tap_content_hash="tap_hash_v1",
    )
    assert case_content_signature(with_tap_h, "abc123") != sig_plain


def test_geometry_balance_preserves_source_mass_and_groups_trajectory():
    records = [{"dataset": "big", "geom_name": name, "meta": {"geom_entity": group}}
               for name, group in (("a1", "a"), ("a2", "a"), ("b", "b"))]
    records.append({"dataset": "small", "geom_name": "c"})
    sampler = build_balanced_sampler(records, temperature=0., balance_geometry=True)
    assert np.allclose(sampler.weights.numpy(), [0.25, 0.25, 0.5, 1.])


def test_multi_dataset_precompute_filter_isolation_and_by_dataset_eval(tmp_path: Path):
    # Exercise the real free-wake data path on four distinct small half meshes.
    from panel.p1_lifting_g1 import make_wing
    def half(span):
        w = make_wing(chord_panels=4, span_panels=4, span=span)
        return w.xyz, w.faces[w.xyz[w.faces, 1].mean(1) > 0]
    (xyz1, f1), (xyz2, f2), (xyz3, f3), (xyz4, f4) = map(half, (4., 4.2, 4.4, 4.6))

    def _tap_fn(cp_val: float):
        def _load(xyz: np.ndarray, faces: np.ndarray):
            pts = np.array([[0.45, 0.12], [0.45, 0.12]], dtype=np.float64)
            sides = np.array([1, -1], dtype=np.int64)
            cps = np.array([-cp_val, 0.2 * cp_val], dtype=np.float64)
            return map_taps_to_faces(pts, sides, cps, xyz, faces, k=3, use_xy_only=True)

        return _load

    ds1_dir = tmp_path / "ds_taps"
    precompute_cases(
        [
            AeroCaseSpec(
                dataset="ds_taps", split="train", case_name="t_tr_ok", geom_name="g_tr1",
                alpha_deg=4.0, mach=0.4, reynolds=2e6, ref_area=0.70, ref_chord=0.67,
                loads_rans=(0.20, 0.025, 0.0), integral_mask=(True, True, False),
                mesh_loader=lambda: (xyz1, f1), tap_loader=_tap_fn(0.6), tap_content_hash="h1",
                extra_meta={"geom_entity": "ent_tr1", "max_local_mach": 0.72, "shock_free_max098": True},
            ),
            AeroCaseSpec(
                dataset="ds_taps", split="train", case_name="t_tr_shock", geom_name="g_tr1",
                alpha_deg=8.0, mach=0.68, reynolds=2e6, ref_area=0.70, ref_chord=0.67,
                loads_rans=(0.45, 0.060, 0.0), integral_mask=(True, True, False),
                mesh_loader=lambda: (xyz1, f1), tap_loader=_tap_fn(1.1), tap_content_hash="h2",
                extra_meta={"geom_entity": "ent_tr1", "max_local_mach": 1.12, "shock_free_max098": False},
            ),
        ],
        ds1_dir, "train", dataset_config={"ds": "ds_taps"}, device="cpu", wake_mode="fixed",
    )
    precompute_cases(
        [
            AeroCaseSpec(
                dataset="ds_taps", split="val", case_name="t_va_ok", geom_name="g_va1",
                alpha_deg=4.0, mach=0.4, reynolds=2e6, ref_area=0.466, ref_chord=0.67,
                loads_rans=(0.15, 0.022, 0.0), integral_mask=(True, True, False),
                mesh_loader=lambda: (xyz2, f2), tap_loader=_tap_fn(0.5), tap_content_hash="h3",
                extra_meta={"geom_entity": "ent_va1", "max_local_mach": 0.70, "shock_free_max098": True},
            ),
        ],
        ds1_dir, "val", dataset_config={"ds": "ds_taps"}, device="cpu", wake_mode="fixed",
    )

    ds2_dir = tmp_path / "ds_int"
    precompute_cases(
        [
            AeroCaseSpec(
                dataset="ds_int", split="train", case_name="i_tr", geom_name="g_tr2",
                alpha_deg=4.0, mach=0.1, reynolds=6e5, ref_area=0.839, ref_chord=0.67,
                loads_rans=(0.24, 0.030, 0.0), integral_mask=(True, True, False),
                mesh_loader=lambda: (xyz3, f3),
                extra_meta={"geom_entity": "ent_tr2"},
            ),
        ],
        ds2_dir, "train", dataset_config={"ds": "ds_int"}, device="cpu", wake_mode="fixed",
    )
    precompute_cases(
        [
            AeroCaseSpec(
                dataset="ds_int", split="val", case_name="i_va", geom_name="g_va2",
                alpha_deg=4.0, mach=0.1, reynolds=6e5, ref_area=0.364, ref_chord=0.67,
                loads_rans=(0.12, 0.020, 0.0), integral_mask=(True, True, False),
                mesh_loader=lambda: (xyz4, f4),
                extra_meta={"geom_entity": "ent_va2"},
            ),
        ],
        ds2_dir, "val", dataset_config={"ds": "ds_int"}, device="cpu", wake_mode="fixed",
    )

    manifest_p = tmp_path / "joint_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "datasets": [
                    {"name": "ds_taps", "precomputed_dir": str(ds1_dir), "require_shock_free_max098": True},
                    {"name": "ds_int", "precomputed_dir": str(ds2_dir)},
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_multi_dataset_records(manifest_p, load_test=False)
    assert len(loaded["train_recs"]) == 2  # shock case filtered out!
    assert len(loaded["val_recs"]) == 2
    assert loaded["load_stats"]["ds_taps"]["train_filter"]["dropped_shock_max098"] == 1
    assert loaded["test_recs"] == []

    sampler = build_balanced_sampler(loaded["train_recs"], temperature=0.5, seed=0)
    assert sampler is not None

    # Heterogeneous mixed-batch collation + by_dataset evaluation
    val_loader = DataLoader(PrecomputedAeroDataset(loaded["val_recs"]), batch_size=2, collate_fn=_collate_cases)
    model = HybridAeroModel(AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,)))
    ev = evaluate_model(model, val_loader, VirtualSensorSuite(), torch.device("cpu"))
    assert set(ev["by_dataset"].keys()) == {"ds_taps", "ds_int"}
    assert ev["by_dataset"]["ds_taps"]["valid_taps"] == 2
    assert ev["by_dataset"]["ds_taps"]["taps_rmse"] is not None
    assert ev["by_dataset"]["ds_taps"]["CMy_mae"] is None
    assert ev["by_dataset"]["ds_int"]["valid_taps"] == 0
    assert ev["by_dataset"]["ds_int"]["taps_rmse"] is None

    # Verify geom_entity leakage across train/val is strictly rejected even when geom_names differ!
    bad_rec = dict(loaded["val_recs"][0])
    bad_rec["meta"] = {"geom_entity": "ent_tr1"}
    with pytest.raises(ValueError, match="Geometry entity leakage"):
        _check_geometry_entity_isolation(loaded["train_recs"], [bad_rec], [])


def test_split_by_geometry_unifies_identical_mesh_aliases():
    # Two distinct geometry names sharing identical mesh_sha16 (like Double-Delta suffix twins)
    # must never be split across train and val.
    recs = [
        {"dataset": "dd", "geom_name": f"g_{i:02d}", "mesh_sha16": f"hash_{i:02d}"}
        for i in range(10)
    ]
    # Add two suffix twins sharing hash_00
    recs.append({"dataset": "dd", "geom_name": "g_00_twinA", "mesh_sha16": "hash_00"})
    recs.append({"dataset": "dd", "geom_name": "g_00_twinB", "mesh_sha16": "hash_00"})
    for seed in range(20):
        tr, va = _split_by_geometry(recs, val_fraction=0.3, seed=seed)
        assert tr and va
        _check_geometry_entity_isolation(tr, va, [])
        tr_names = {r["geom_name"] for r in tr}
        twins_in_tr = {"g_00", "g_00_twinA", "g_00_twinB"} & tr_names
        assert len(twins_in_tr) in (0, 3)


def test_mesh_quality_conditioning_delta_optiwing_and_bwb_helpers():
    # 1. Swept delta wings (55/65/75 deg) satisfy strict AR bounds via native loft_mesh and build clean wake meshes.
    for sw, bh in ((55.0, 0.456), (65.0, 0.303), (75.0, 0.174)):
        xd, fd = _build_delta_wing_mesh(sw, "0010", c_root=0.65, b_half=bh)
        xd, fd, _ = compact_surface_mesh(xd, fd)
        q = compute_mesh_quality_metrics(xd, fd)
        assert q["p95_ar"] < 6.5, f"delta sw={sw}: p95_ar={q['p95_ar']}"
        assert q["max_ar"] < 15.0, f"delta sw={sw}: max_ar={q['max_ar']}"
        assert q["pct_ar_gt_15"] == 0.0, f"delta sw={sw}: pct_ar_gt_15={q['pct_ar_gt_15']}"
        pm = build_panel_mesh(xd, fd, ref_area=0.20, ref_chord=0.43, ref_point=(0.43, 0.0, 0.0), symmetry=True)
        assert pm.half_model is True and pm.n_half_faces == len(fd)
        assert len(pm.groups) == 1
        # Half-model output strictly on y >= 0, internal solver mirror strictly bilateral
        assert float(xd[:, 1].min()) >= -1e-8
        assert np.isclose(pm.xyz[pm.faces].mean(axis=1)[:, 1].sum(), 0.0, atol=1e-10)

    # 2. OptiWing3D loft satisfies p95_ar < 6.0, pct_ar_gt_15 < 0.5% and builds clean wake mesh.
    ys = np.linspace(0.1, 2.2333333, 9)
    x_u = np.linspace(1.0, 0.0, 96)
    x_l = np.linspace(0.0, 1.0, 96)
    zu, zl = naca4_section("2412", x_u[::-1])
    coords = np.zeros((9, 192, 2), dtype=np.float64)
    for s in range(9):
        coords[s, :96, 0] = x_u
        coords[s, :96, 1] = zu[::-1]
        coords[s, 96:, 0] = x_l
        coords[s, 96:, 1] = zl
    xo, fo = _build_optiwing3d_mesh(coords, ys, np.zeros(9, dtype=np.float64))
    xo, fo, _ = compact_surface_mesh(xo, fo)
    qo = compute_mesh_quality_metrics(xo, fo)
    assert qo["p95_ar"] < 6.0, f"optiwing3d p95_ar={qo['p95_ar']}"
    assert qo["pct_ar_gt_15"] < 0.5, f"optiwing3d pct_ar_gt_15={qo['pct_ar_gt_15']}"
    pm_o = build_panel_mesh(xo, fo, ref_area=5.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0), symmetry=True)
    assert len(pm_o.groups) == 1

    # 3. Native loft_mesh slicing round-trip preserves symmetry, watertightness, and clean wake topology.
    x_src, f_src = _build_delta_wing_mesh(60.0, "2412", c_root=0.80, b_half=0.45, chord=16, span=14)
    x_sl, f_sl = slice_tri_surface_to_loft(x_src, f_src, chord=14, span=12, tip_clip=0.96)
    x_sl, f_sl, _ = compact_surface_mesh(x_sl, f_sl)
    pm_sl = build_panel_mesh(x_sl, f_sl, ref_area=0.36, ref_chord=0.53, ref_point=(0.4, 0.0, 0.0), symmetry=True)
    assert len(pm_sl.groups) == 1
    assert np.isclose(x_sl[f_sl].mean(axis=1)[:, 1].sum(), 0.0, atol=1e-10)

    # 4. smooth_chord_counts & le_fractions & oblique_spanwise invariants
    u = le_fractions(12, 0.58)
    assert u[0] == 0.0 and u[-1] == 1.0 and np.all(np.diff(u) > 0.0)
    sc = smooth_chord_counts([22, 18, 6, 4], max_step=2, min_count=4)
    assert np.all(np.abs(np.diff(sc)) <= 2) and np.all(sc >= 4)
    ys_ob = oblique_spanwise(np.linspace(0.0, 1.0, 51), np.linspace(0.0, 1.5, 51), np.linspace(1.0, 1.7, 51), span_count=12, reference_chord=1.0)
    assert len(ys_ob) == 13 and ys_ob[0] == 0.0 and ys_ob[-1] == 1.0 and np.all(np.diff(ys_ob) > 0.0)

    # 5. compute_le_cp_jump_metrics returns exact zero jump on constant Cp
    le_j = compute_le_cp_jump_metrics(xo, fo, np.full(len(fo), -0.5))
    assert le_j["le_edge_count"] > 0 and le_j["max_le_dcp"] == 0.0
    assert le_j["p90_spanwise_le_dcp"] == 0.0 and le_j["max_spanwise_le_dcp"] == 0.0

    # 6. Drooped/tapered wingtip (dz/dy = -0.25) with beveled tip cap never triggers spurious wake ridge
    y_dr = np.linspace(0.0, 0.8, 11)
    u_dr = le_fractions(12, 0.66)
    zu_u, zl_u = naca4_section("0012", u_dr)
    rings_dr = []
    for yj in y_dr:
        ch = 1.0 - 0.55 * (yj / 0.8)
        x0 = 0.7 * yj
        z0 = -0.25 * yj
        rings_dr.append(section_to_ring(x0 + ch * u_dr, float(yj), z0 + ch * zu_u, z0 + ch * zl_u))
    x_dr, f_dr = loft_sections_symmetric(rings_dr, cap=True)
    x_dr, f_dr, _ = compact_surface_mesh(x_dr, f_dr)
    q_dr = compute_mesh_quality_metrics(x_dr, f_dr)
    assert q_dr["pct_ar_gt_15"] == 0.0, f"drooped tip pct_ar_gt_15={q_dr['pct_ar_gt_15']}"
    pm_dr = build_panel_mesh(x_dr, f_dr, ref_area=0.9, ref_chord=0.72, ref_point=(0.5, 0.0, 0.0), symmetry=True)
    assert len(pm_dr.groups) == 1


def test_optiwing3d_all_mach_admits_high_freestream_subcritical(tmp_path: Path):
    """Freestream M > 0.70 with local Mach < 0.98 is admitted; local Mach >= 0.98 is flagged."""
    from tools.neural.external_adapters import build_optiwing3d_specs, optiwing3d_split_npz_path

    ow_root = tmp_path / "optiwing3d"
    ready = ow_root / "dpanel_ready"
    ready.mkdir(parents=True)
    (ready / "manifest.json").write_text(json.dumps({"schema": "dpanel_optiwing3d_ready_v2"}), encoding="utf-8")

    # 2 synthetic rows: M_inf=0.74 with max_loc=0.96 (OK) and M_inf=0.68 with max_loc=0.985 (flagged)
    coords = np.zeros((2, 9, 192, 2), dtype=np.float32)
    cp = np.zeros((2, 9, 192), dtype=np.float32)
    spans = np.tile(np.linspace(0.1, 2.2, 9, dtype=np.float32), (2, 1))
    te_shifts = np.zeros((2, 9), dtype=np.float32)
    np.savez(
        ready / "train_all_mach.npz",
        coords=coords,
        coef_pressure=cp,
        span_stations=spans,
        te_shifts=te_shifts,
        case_num=np.array([1, 2], dtype=np.int32),
        slice_num=np.array([0, 0], dtype=np.int32),
        initial=np.array([1, 1], dtype=np.int8),
        final=np.array([0, 0], dtype=np.int8),
        mach=np.array([0.74, 0.68], dtype=np.float32),
        alpha_deg=np.array([2.0, 2.0], dtype=np.float32),
        reynolds=np.array([3e6, 3e6], dtype=np.float32),
        cl_val=np.array([0.4, 0.5], dtype=np.float32),
        cd_val_raw=np.array([2.0, 2.5], dtype=np.float32),
        max_local_mach=np.array([0.96, 0.985], dtype=np.float32),
        q995_local_mach=np.array([0.94, 0.95], dtype=np.float32),
    )
    assert optiwing3d_split_npz_path(ow_root, "train").name == "train_all_mach.npz"
    specs, _ = build_optiwing3d_specs(ow_root, "train")
    assert len(specs) == 2
    assert specs[0].mach == pytest.approx(0.74, abs=1e-5)
    assert specs[0].extra_meta["shock_free_max098"] is True
    assert specs[1].extra_meta["shock_free_max098"] is False


def test_optiwing3d_te_shifts_restores_3d_twist_and_preserves_nose_wraparound():
    from scipy.spatial import cKDTree
    from panel.universal_mesher import _closest_points_on_triangles
    from tools.neural.external_adapters import (
        _optiwing3d_tap_arrays,
        apply_optiwing3d_te_shifts,
        optiwing3d_geometry,
    )

    ys = np.linspace(0.1, 2.2333333, 9)
    u_cos = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 96)))
    zu, zl = naca4_section("2412", u_cos)
    # Build TE-centered slices of a wing whose true LE sits at z=0 and TE shifts down to -0.10:
    # z_true(x) = z_airfoil(x) + te_shifts[s] * x -> TE-centered coords = z_airfoil(x) + te_shifts[s] * (x - 1).
    te_shifts = np.linspace(0.0, -0.10, 9)
    coords = np.zeros((9, 192, 2), dtype=np.float64)
    for s in range(9):
        coords[s, :96, 0] = u_cos[::-1]
        coords[s, :96, 1] = zu[::-1] + te_shifts[s] * (u_cos[::-1] - 1.0)
        coords[s, 96:, 0] = u_cos
        coords[s, 96:, 1] = zl + te_shifts[s] * (u_cos - 1.0)
        # Inject real ADflow 4-block blunt-TE duplicate corner seam nodes (idx 1==2, 189==190 at x=1.0).
        coords[s, 1] = [1.0, 7.26e-4]
        coords[s, 2] = [1.0, 7.26e-4]
        coords[s, 189] = [1.0, -9.68e-4]
        coords[s, 190] = [1.0, -9.68e-4]
    assert np.allclose(coords[:, 0, 1], 0.0, atol=1e-12)
    # Force slight nose wraparound at tip station lower surface (idx 97 slightly behind idx 96 in x).
    coords[8, 96, 0] = 0.0005
    coords[8, 97, 0] = -0.0002
    assert int(np.argmin(coords[8, :, 0])) == 97

    shifted = apply_optiwing3d_te_shifts(coords, te_shifts)
    assert np.allclose(shifted[:, 0, 1], te_shifts, atol=1e-12)
    assert np.allclose(shifted[:, 95, 1], 0.0, atol=1e-12)

    geom = optiwing3d_geometry(coords, ys, te_shifts, half_span=2.5)
    # Ring ordering in LoftedSolid3D: TE -> upper -> LE -> lower; station 9 is y = ys[8].
    tip_ring = geom.bodies[0].sections[9]
    assert tip_ring[0, 2] == pytest.approx(te_shifts[8], abs=1e-12)
    assert float(tip_ring[:, 0].min()) == pytest.approx(-0.0002, abs=1e-12)

    # Verify fail-closed validation when te_shifts shape mismatches.
    with pytest.raises(ValueError, match="te_shifts shape"):
        apply_optiwing3d_te_shifts(coords, np.zeros(8))

    # Measure exact point-to-triangle surface distance on tip station (y = ys[8]):
    # shifted taps must lie directly on the shifted 3D surface (< 1e-3), unshifted taps far off (> 0.05).
    xyz_o, f_o = _build_optiwing3d_mesh(coords, ys, te_shifts, half_span=2.5)
    tris = xyz_o[f_o]
    ctrs = tris.mean(axis=1)
    tree = cKDTree(ctrs)
    cp_9 = np.zeros((9, 192), dtype=np.float64)

    def _surface_dist(pts: np.ndarray) -> np.ndarray:
        _, nn = tree.query(pts, k=16)
        m_pts = len(pts)
        cand_tris = tris[nn.reshape(-1)]
        rep_pts = np.repeat(pts, 16, axis=0)
        closest, _ = _closest_points_on_triangles(rep_pts, cand_tris)
        d = np.linalg.norm(rep_pts - closest, axis=1).reshape(m_pts, 16)
        return d.min(axis=1)

    t_pts_sh, _, _ = _optiwing3d_tap_arrays(coords, ys, cp_9, te_shifts, stride=4)
    tip_mask = np.isclose(t_pts_sh[:, 1], ys[8])
    d_sh = _surface_dist(t_pts_sh[tip_mask])
    assert float(np.median(d_sh)) < 1e-3 and float(np.quantile(d_sh, 0.95)) < 2e-3

    t_pts_un, _, _ = _optiwing3d_tap_arrays(coords, ys, cp_9, np.zeros(9), stride=4)
    d_un = _surface_dist(t_pts_un[tip_mask])
    assert float(np.median(d_un)) > 0.05


def test_naca4_section_cambered_matches_exact_perpendicular_offset():
    xi = np.linspace(0.02, 0.98, 97)
    zu, zl = naca4_section("4416", xi)
    # Independent dense parametric perpendicular curve check.
    tau = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 16001)))
    m, p, t = 0.04, 0.4, 0.16
    yt = 5.0 * t * (0.2969 * np.sqrt(tau) - 0.1260 * tau - 0.3516 * tau**2 + 0.2843 * tau**3 - 0.1036 * tau**4)
    yc = np.where(tau < p, m / p**2 * (2 * p * tau - tau**2), m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * tau - tau**2))
    dyc = np.where(tau < p, 2 * m / p**2 * (p - tau), 2 * m / (1 - p)**2 * (p - tau))
    th = np.arctan(dyc)
    xu_ref, zu_ref = tau - yt * np.sin(th), yc + yt * np.cos(th)
    xl_ref, zl_ref = tau + yt * np.sin(th), yc - yt * np.cos(th)
    iu, il = int(np.argmin(xu_ref)), int(np.argmin(xl_ref))
    assert float(np.max(np.abs(zu - np.interp(xi, xu_ref[iu:], zu_ref[iu:])))) < 1.5e-4
    assert float(np.max(np.abs(zl - np.interp(xi, xl_ref[il:], zl_ref[il:])))) < 1.5e-4


def test_naca64a615_matches_nasa_tm_x3069_and_meshes_prowim():
    from panel.naca6_series import naca64a_coordinates
    from panel.universal_mesher import mesh_geometry_universal
    from tools.neural.external_adapters import prowim_wing_geometry

    xu, zu, xl, zl = naca64a_coordinates(toc=0.15, cli=0.60, n_chord_pts=161)
    assert xu[0] == 0.0 and xl[0] == 0.0 and zu[0] == 0.0 and zl[0] == 0.0
    assert xu[-1] == 1.0 and xl[-1] == 1.0 and zu[-1] == 0.0 and zl[-1] == 0.0

    # Max thickness ~0.15 near x/c ~ 0.38-0.42 (64A family, NOT NACA 4-digit 0.30).
    xg = np.linspace(0.0, 1.0, 1001)
    iu, il = int(np.argmin(xu)), int(np.argmin(xl))
    th = np.interp(xg, xu[iu:], zu[iu:]) - np.interp(xg, xl[il:], zl[il:])
    imax = int(np.argmax(th))
    assert abs(float(th[imax]) - 0.15) < 2e-4
    assert 0.37 <= float(xg[imax]) <= 0.42

    # Aft wedge fairing for x/c > 0.84 is strictly linear (constant slope).
    aft_u = xu > 0.84
    aft_l = xl > 0.84
    assert float(np.ptp(np.diff(zu[aft_u]) / np.diff(xu[aft_u]))) < 1e-10
    assert float(np.ptp(np.diff(zl[aft_l]) / np.diff(xl[aft_l]))) < 1e-10

    # Symmetric reflection invariant: negative cli mirrors positive cli across z = 0.
    xu_n, zu_n, xl_n, zl_n = naca64a_coordinates(toc=0.15, cli=-0.60, n_chord_pts=161)
    assert np.allclose(xu_n, xl, atol=1e-12)
    assert np.allclose(zu_n, -zl, atol=1e-12)
    assert np.allclose(xl_n, xu, atol=1e-12)
    assert np.allclose(zl_n, -zu, atol=1e-12)

    x_pw, f_pw = mesh_geometry_universal(prowim_wing_geometry(0.748, 0.240))
    assert x_pw[:, 1].max() == pytest.approx(0.748, abs=1e-4)
    assert len(f_pw) >= 400


def test_uav_aid_removed_from_cv5_and_web_catalog():
    from tools.neural.build_track1_cv5 import DATASET_RAW_SPLITS
    from tools.web.dataset_cases import DATASET_CATALOG

    assert "uav_aid" not in DATASET_RAW_SPLITS
    assert all(d["key"] != "uav_aid" for d in DATASET_CATALOG)
