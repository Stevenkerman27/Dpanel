"""Contract tests for external dataset adapters, real tap mapping, and multi-dataset joint loading."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    VirtualSensorSuite,
    build_panel_mesh,
    compact_surface_mesh,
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
    assert len(pm_d.xyz) == len(xyz_d)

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
    xyz_o, f_o = _build_optiwing3d_mesh(coords, ys, half_span=2.50, nc=8, ns_half=6)
    xyz_o, f_o, _ = compact_surface_mesh(xyz_o, f_o)
    pm_o = build_panel_mesh(xyz_o, f_o, ref_area=5.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0), symmetry=True)
    assert len(pm_o.groups) == 1
    assert len(pm_o.xyz) == len(xyz_o)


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
        extra_meta={"max_local_mach": 0.88, "shock_free_max095": True},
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


def test_multi_dataset_precompute_filter_isolation_and_by_dataset_eval(tmp_path: Path):
    # Precompute two tiny heterogeneous datasets (fixed wake for fast unit test on CPU):
    # ds_taps: real taps + (CL, CD) only + shock_free metadata
    # ds_int: pure integral (CL, CD) only
    xyz1, f1 = _build_delta_wing_mesh(55.0, "0012", c_root=1.0, b_half=0.70, nc=6, ns_half=4, tip_clip=0.82)
    xyz2, f2 = _build_delta_wing_mesh(65.0, "2416", c_root=1.0, b_half=0.466, nc=6, ns_half=4, tip_clip=0.82)
    xyz3, f3 = _build_delta_wing_mesh(50.0, "0015", c_root=1.0, b_half=0.839, nc=6, ns_half=4, tip_clip=0.82)
    xyz4, f4 = _build_delta_wing_mesh(70.0, "0010", c_root=1.0, b_half=0.364, nc=6, ns_half=4, tip_clip=0.82)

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
                extra_meta={"geom_entity": "ent_tr1", "max_local_mach": 0.72, "shock_free_max095": True},
            ),
            AeroCaseSpec(
                dataset="ds_taps", split="train", case_name="t_tr_shock", geom_name="g_tr1",
                alpha_deg=8.0, mach=0.68, reynolds=2e6, ref_area=0.70, ref_chord=0.67,
                loads_rans=(0.45, 0.060, 0.0), integral_mask=(True, True, False),
                mesh_loader=lambda: (xyz1, f1), tap_loader=_tap_fn(1.1), tap_content_hash="h2",
                extra_meta={"geom_entity": "ent_tr1", "max_local_mach": 1.12, "shock_free_max095": False},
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
                extra_meta={"geom_entity": "ent_va1", "max_local_mach": 0.70, "shock_free_max095": True},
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
                    {"name": "ds_taps", "precomputed_dir": str(ds1_dir), "require_shock_free_max095": True},
                    {"name": "ds_int", "precomputed_dir": str(ds2_dir)},
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_multi_dataset_records(manifest_p, load_test=False)
    assert len(loaded["train_recs"]) == 2  # shock case filtered out!
    assert len(loaded["val_recs"]) == 2
    assert loaded["load_stats"]["ds_taps"]["train_filter"]["dropped_shock_max095"] == 1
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
