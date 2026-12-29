"""Tests for RANS mesh smoothing JSON Schema, default loading, and 2x2 multi-field sampler."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from panel.neural import (
    RANS_MESH_SMOOTHING_JSON_SCHEMA,
    RANS_MESH_SMOOTHING_SCHEMA_ID,
    AphynityCorrectionNet,
    HybridAeroModel,
    RansMeshSmoothingConfig,
    face_neighbors_k3,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
    validate_rans_mesh_smoothing_dict,
)
from panel.p1_lifting_g1 import make_wing
from tools.neural.blendednet_io import project_blendednet_rans_to_panel
from tools.neural.precompute_engine import file_sha256, mesh_content_sha16, precompute_config_fingerprint
from tools.neural.sample_dataset_case import _find_latest_rans_checkpoint
from tools.neural.unified_db import UNIFIED_SCHEMA


def test_default_rans_config_loads_and_matches_schema():
    cfg = load_rans_mesh_smoothing_config()
    assert cfg.schema == RANS_MESH_SMOOTHING_SCHEMA_ID
    assert cfg.config_version == "rans_smoothing_v22"
    assert cfg.projection.projection_version == "dual_p1_conservative_v8"
    assert cfg.projection.k_nearest == 12
    assert cfg.projection.normal_weight == pytest.approx(0.15)
    assert cfg.projection.preserve_loads is True
    assert cfg.taps.k_nearest == 3
    assert cfg.taps.tip_margin_frac == pytest.approx(0.985)
    assert cfg.taps.max_dist_chord_frac == pytest.approx(0.06)
    assert cfg.taps.section_tap_stride == 2
    sm = cfg.surface_meshing
    assert sm.mesher_version == "gmsh5_contour_unified_v22"
    assert sm.engine == "gmsh5_unified_geom"
    assert sm.half_model is True
    assert sm.base_target_faces == 2650
    assert sm.target_faces_single == sm.base_target_faces
    assert sm.target_faces_multi == sm.base_target_faces
    assert sm.min_panels_per_chord == 11
    assert sm.span_anisotropy_max == pytest.approx(1.75)
    assert sm.tip_refine_factor == pytest.approx(0.58)
    assert sm.collar_le_rows == 3
    assert sm.collar_te_rows == 3
    assert sm.n_circ_fuselage == 16
    assert sm.grow_ratio == pytest.approx(1.22)
    assert sm.flat_coarsen_factor == pytest.approx(1.0)
    assert sm.curvature_turn_deg == pytest.approx(13.0)
    assert RANS_MESH_SMOOTHING_JSON_SCHEMA["properties"]["schema"]["const"] == RANS_MESH_SMOOTHING_SCHEMA_ID
    assert len(cfg.fingerprint()) == 16
    assert len(cfg.meshing_fingerprint()) == 16


def test_rans_config_validation_rejects_invalid_inputs():
    base = load_rans_mesh_smoothing_config().to_dict()

    # Unknown extra key
    d_extra = copy.deepcopy(base)
    d_extra["projection"]["unknown_knob"] = 123
    with pytest.raises(ValueError, match="unexpected extra keys"):
        validate_rans_mesh_smoothing_dict(d_extra)

    # Dataset-specific legacy block must be rejected
    d_legacy = copy.deepcopy(base)
    d_legacy["mesh_extraction"] = {}
    with pytest.raises(ValueError, match="unexpected extra keys"):
        validate_rans_mesh_smoothing_dict(d_legacy)

    # Split single/multi target face budgets must be rejected in unified v9 schema
    for bad_key in ("target_faces_single", "target_faces_multi"):
        d_split = copy.deepcopy(base)
        d_split["surface_meshing"][bad_key] = 1000
        with pytest.raises(ValueError, match="unexpected extra keys"):
            validate_rans_mesh_smoothing_dict(d_split)

    # Boolean passed for integer field
    d_bool = copy.deepcopy(base)
    d_bool["projection"]["k_nearest"] = True
    with pytest.raises(ValueError, match="not bool"):
        validate_rans_mesh_smoothing_dict(d_bool)

    # Out-of-range normal_weight
    d_nw = copy.deepcopy(base)
    d_nw["projection"]["normal_weight"] = -0.1
    with pytest.raises(ValueError, match=">= 0.0"):
        validate_rans_mesh_smoothing_dict(d_nw)

    # Invalid min_panels_per_chord range
    d_step = copy.deepcopy(base)
    d_step["surface_meshing"]["min_panels_per_chord"] = 2
    with pytest.raises(ValueError, match=">= 4"):
        validate_rans_mesh_smoothing_dict(d_step)

    # Invalid tip_margin_frac > 1.0
    d_tip = copy.deepcopy(base)
    d_tip["taps"]["tip_margin_frac"] = 1.2
    with pytest.raises(ValueError, match="<= 1.0"):
        validate_rans_mesh_smoothing_dict(d_tip)


def test_cross_entrypoint_defaults_and_fingerprint_binding():
    wing = make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2)
    tris = wing.xyz[wing.faces]
    c = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = np.linalg.norm(cr, axis=1)
    a = 0.5 * nrm
    n = cr / np.maximum(nrm[:, None], 1e-30)
    cp_src = -0.5 * np.sin(np.pi * c[:, 0]) + 0.1 * n[:, 2]
    cf_src = np.zeros_like(c)
    cf_src[:, 0] = 0.003

    _, _, d_sens = project_surface_rans_to_panel(
        c, n, a, cp_src, cf_src, wing.xyz, wing.faces, return_diagnostics=True
    )
    vtk_stub = {"face_centers": c, "face_normals": n, "face_areas": a, "face_cp": cp_src, "face_cf": cf_src}
    _, _, d_bn = project_blendednet_rans_to_panel(
        vtk_stub, wing.xyz, wing.faces, return_diagnostics=True
    )

    cfg = load_rans_mesh_smoothing_config()
    for diag in (d_sens, d_bn):
        assert diag["projection_version"] == cfg.projection.projection_version
        assert diag["k_nearest"] == cfg.projection.k_nearest
        assert diag["normal_weight"] == pytest.approx(cfg.projection.normal_weight)
        assert diag["preserve_loads"] is True
        assert diag["loads_conserved"] is True

    # Mutating smoothing config MUST change precompute_config_fingerprint
    fp0 = precompute_config_fingerprint(
        {"ds": "probe"}, wake_mode="free_filament", iterations=20, max_nfev=160, core_radius=0.08, wake_panels=4, wake_chords=4.0
    )
    raw_alt = cfg.to_dict()
    raw_alt["projection"]["k_nearest"] = 4
    cfg_alt = RansMeshSmoothingConfig.from_dict(raw_alt)
    fp1 = precompute_config_fingerprint(
        {"ds": "probe"},
        wake_mode="free_filament",
        iterations=20,
        max_nfev=160,
        core_radius=0.08,
        wake_panels=4,
        wake_chords=4.0,
        rans_smoothing_config=cfg_alt,
    )
    assert fp0["projection_k_nearest"] == 12
    assert fp1["projection_k_nearest"] == 4
    assert fp0["fingerprint"] != fp1["fingerprint"]
    assert fp0["rans_smoothing_fp"] != fp1["rans_smoothing_fp"]


def test_quadrature_projection_prevents_thin_le_bleed_and_reduces_jump():
    # Thin sharp-LE delta wing: upper Cp = -2.0 near LE -> -0.5 aft; lower Cp = +0.4 uniformly.
    wing = make_wing(chord_panels=6, span_panels=6, span=2.0, thickness=0.06, wake_panels=2)
    tris = wing.xyz[wing.faces]
    c = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = np.linalg.norm(cr, axis=1)
    a = 0.5 * nrm
    n = cr / np.maximum(nrm[:, None], 1e-30)

    # Build a dense source cloud on both upper and lower faces (subdivided 4 points per face).
    src_c, src_n, src_a, src_cp, src_cf = [], [], [], [], []
    for fi in range(len(wing.faces)):
        if abs(n[fi, 2]) < 0.2:
            continue
        is_up = n[fi, 2] > 0.0
        v0, v1, v2 = tris[fi]
        for b0, b1, b2 in ((0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6), (1/3, 1/3, 1/3)):
            pt = b0 * v0 + b1 * v1 + b2 * v2
            src_c.append(pt)
            src_n.append(n[fi])
            src_a.append(0.25 * a[fi])
            src_cp.append(-2.5 * np.exp(-6.0 * pt[0]) if is_up else 0.4)
            src_cf.append(np.array([0.002, 0.0, 0.0]))
    src_c = np.asarray(src_c)
    src_n = np.asarray(src_n)
    src_a = np.asarray(src_a)
    src_cp = np.asarray(src_cp)
    src_cf = np.asarray(src_cf)

    cp_q, _ = project_surface_rans_to_panel(
        src_c, src_n, src_a, src_cp, src_cf, wing.xyz, wing.faces, preserve_loads=False
    )
    up_mask = n[:, 2] > 0.2
    lo_mask = n[:, 2] < -0.2
    # Lower surface must have zero suction bleed from upper surface.
    assert np.allclose(cp_q[lo_mask], 0.4, atol=1e-6)
    # Upper surface LE faces must stay strictly negative and smooth.
    assert float(cp_q[up_mask].min()) < -1.0
    assert float(cp_q[up_mask].max()) < 0.0


def test_sample_dataset_case_stage_c_quad_fields_and_taps(tmp_path: Path):
    wing = make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2)
    half = wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]
    ids, idx = np.unique(half, return_inverse=True)
    xyz = wing.xyz[ids].astype(np.float32)
    faces = idx.reshape(half.shape).astype(np.int32)
    nbr, nmask = face_neighbors_k3(faces)
    nf = len(faces)
    mh = mesh_content_sha16(xyz, faces)

    # Create a Stage C checkpoint under models/rans_head/<run>/route_c_v3_sat/fold_0/best.pt
    models_root = tmp_path / "models" / "rans_head"
    ckpt_dir = models_root / "20261221_stage_c_test" / "route_c_v3_sat" / "fold_0"
    ckpt_dir.mkdir(parents=True)
    # Also create an older route_c_v3 to verify priority picks route_c_v3_sat
    old_dir = models_root / "20261220_stage_b_test" / "route_c_v3" / "fold_0"
    old_dir.mkdir(parents=True)
    torch.save({}, old_dir / "best.pt")

    torch.manual_seed(0)
    corr = AphynityCorrectionNet(
        backbone="hybrid_k3", width=16, edge_width=8, heads=2, layers=1, slices=(4,),
        feature_version="v5", suction_saturation=True,
    )
    hyb = HybridAeroModel(corr).eval()
    hyb.trust_monitor.fit(torch.randn(16, hyb.trust_monitor.feature_dim))
    hyb.risk_monitor.fit(
        torch.randn(20, hyb.risk_monitor.feature_dim),
        torch.rand(20) * 20.0 + 1.0,
        cp_rmse=torch.rand(20) * 0.1 + 0.01,
    )
    ckpt_path = ckpt_dir / "best.pt"
    torch.save(
        {
            "model_config": corr.config,
            "correction_head": corr.state_dict(),
            "trust_monitor": hyb.trust_monitor.state_dict(),
            "risk_monitor": hyb.risk_monitor.state_dict(),
            "cv_mode": "five_fold",
            "cv_fold": 0,
            "best_epoch": 5,
        },
        ckpt_path,
    )

    picked, is_oof = _find_latest_rans_checkpoint(models_root, fold=0)
    assert picked == ckpt_path and is_oof is True

    # Build minimal unified manifest with 1 dense case and 1 tap-only case
    policy = precompute_config_fingerprint({})
    def _base_rec(cname: str, ds: str) -> dict:
        return {
            "fingerprint": "fixture",
            **{k: policy[k] for k in ("dpanel_solver_fp", "rans_smoothing_fp")},
            "dataset": ds,
            "split": "fold_0",
            "case_name": cname,
            "geom_name": f"{ds}_g0",
            "mesh_sha16": mh,
            "xyz": torch.from_numpy(xyz),
            "faces": torch.from_numpy(faces),
            "neighbors": nbr.to(torch.int32),
            "neighbor_mask": nmask.to(torch.bool),
            "alpha_deg": 6.0,
            "mach": 0.35,
            "reynolds": 3e6,
            "ref_area": float(wing.reference_area),
            "ref_chord": float(wing.chord),
            "ref_point": (0.25, 0.0, 0.0),
            "cp_panel": torch.full((nf,), -0.4, dtype=torch.float32),
            "u_e_panel": torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(nf, 1),
            "loads_rans": torch.tensor([0.35, 0.025, -0.05], dtype=torch.float32),
            "integral_mask": torch.tensor([True, True, True], dtype=torch.bool),
            "converged": True,
            "has_panel_valid": True,
            "free_wake_status": "completed",
            "wake_mode": "free_filament", "half_model": True, "symmetry": True, "symmetry_factor": 2.0,
        }

    rec_dense = _base_rec("dense_c0", "blendednet")
    rec_dense["cp_rans"] = torch.full((nf,), -0.35, dtype=torch.float32)
    rec_dense["cf_rans"] = torch.tensor([[0.002, 0.0, 0.0]], dtype=torch.float32).repeat(nf, 1)
    pos_faces = np.flatnonzero(xyz[faces].mean(axis=1)[:, 1] > 1e-5)
    rec_dense["cf_rans"][int(pos_faces[0]), 0] = -0.001  # Force one separated face on y >= 0 half-model

    rec_tap = _base_rec("tap_c0", "optiwing3d")
    rec_tap["tap_face_idx"] = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    rec_tap["tap_weights"] = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    rec_tap["tap_cp"] = torch.tensor([-0.32, -0.28], dtype=torch.float32)
    rec_tap["tap_mask"] = torch.tensor([True, True], dtype=torch.bool)

    fd = tmp_path / "shards" / "fold_0"
    fd.mkdir(parents=True)
    sp = fd / "shard_0000.pt"
    torch.save([rec_dense, rec_tap], sp)
    idx_p = fd / "completed_cases.json"
    idx_p.write_text(
        json.dumps(
            {
                "schema": UNIFIED_SCHEMA,
                "fold": 0, "fingerprint": "fixture",
                "shards": [
                    {
                        "file": "shard_0000.pt",
                        "sha256": file_sha256(sp),
                        "count": 2,
                        "geoms": ["blendednet:blendednet_g0", "optiwing3d:optiwing3d_g0"],
                        "case_names": ["dense_c0", "tap_c0"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    mp = tmp_path / "unified_cv5_manifest.json"
    mp.write_text(
        json.dumps(
            {
                "schema": UNIFIED_SCHEMA,
                "folds": {
                    "fold_0": {
                        "fold": 0,
                        "dir": str(fd),
                        "by_dataset": {"blendednet": 1, "optiwing3d": 1},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    empty_surr_root = tmp_path / "models" / "empty_panel_surrogate"

    def _run_sample(ds_key: str, surr_root_override: Path | None = None) -> dict:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.neural.sample_dataset_case",
                "--mode",
                "full",
                "--dataset",
                ds_key,
                "--manifest",
                str(mp),
                "--models-root",
                str(models_root),
                "--surrogate-models-root",
                str(surr_root_override if surr_root_override is not None else empty_surr_root),
                "--seed",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        s = proc.stdout.index("__JSON_START__") + len("__JSON_START__")
        e = proc.stdout.index("__JSON_END__")
        return json.loads(proc.stdout[s:e].strip())

    # Dense case: all 6 quad quantities populated and finite
    pd = _run_sample("blendednet")
    assert pd["model_info"]["is_oof"] is True
    assert "route_c_v3_sat" in pd["model_info"]["ckpt_rel"]
    assert pd["guards"]["suction_saturation"] is True
    assert pd["guards"]["pred_cd_err_counts"] is not None
    flds = pd["fields"]
    nf_half = int(len(pos_faces))
    assert pd["case_info"]["n_faces"] == nf_half
    for k in (
        "cp", "cp_rans_head", "cp_rans_true", "cp_err_head",
        "cp_delta_panel", "cp_delta", "cp_delta_true", "cp_delta_err",
        "cf_panel", "cf_head", "cf_true", "cf_err_head",
        "cf_stream_panel", "cf_stream_head", "cf_stream_true", "cf_stream_err",
        "mach_panel", "mach_head", "mach_true", "mach_err",
        "cd_dens_panel", "cd_dens_head", "cd_dens_true", "cd_dens_err",
    ):
        assert flds[k] is not None and len(flds[k]) == nf_half
        assert np.isfinite(flds[k]).all()
    assert pd["metrics"]["sep_area_frac_true"] > 0.0

    # Tap-only case: taps_3d populated cleanly
    pt = _run_sample("optiwing3d")
    assert pt["fields"]["cp_rans_true"] is None
    assert pt["fields"]["taps_3d"] is not None
    assert len(pt["fields"]["taps_3d"]["xyz"]) == 2
    assert len(pt["fields"]["taps_3d"]["mach_true"]) == 2
    assert pt["metrics"]["tap_rmse_head"] is not None
    # When no surrogate checkpoint exists, backend falls back gracefully to Exact only
    assert pd["available_head_inputs"] == ["exact"]
    assert pd["mode_outputs"]["fast"] is None
    assert pd["surrogate_info"] is None

    # Attach a compatible panel_surrogate checkpoint (one_fold_overfit, non-OOF) and verify dual-mode output
    from panel.neural import PanelSurrogateNet

    surr_root = tmp_path / "models" / "panel_surrogate"
    surr_dir = surr_root / "20261224_track1_v3_fold0_overfit"
    surr_dir.mkdir(parents=True)
    surr = PanelSurrogateNet(width=16, edge_width=8, heads=2, layers=1, slices=(4,), feature_version="v5")
    hyb_s = HybridAeroModel(corr, panel_surrogate=surr).eval()
    hyb_s.fast_trust_monitor.fit(torch.randn(16, hyb_s.fast_trust_monitor.feature_dim))
    torch.save(
        {
            "schema": "dpanel_p3_surrogate_v2",
            "model_config": surr.config,
            "panel_surrogate": surr.state_dict(),
            "fast_trust_monitor": hyb_s.fast_trust_monitor.state_dict(),
            "cv_mode": "one_fold_overfit",
            "cv_fold": 0,
            "best_epoch": 3,
        },
        surr_dir / "best.pt",
    )
    proc_dual = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.neural.sample_dataset_case",
            "--mode",
            "full",
            "--dataset",
            "blendednet",
            "--manifest",
            str(mp),
            "--models-root",
            str(models_root),
            "--surrogate-models-root",
            str(surr_root),
            "--seed",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sd = proc_dual.stdout.index("__JSON_START__") + len("__JSON_START__")
    ed = proc_dual.stdout.index("__JSON_END__")
    p_dual = json.loads(proc_dual.stdout[sd:ed].strip())
    assert p_dual["available_head_inputs"] == ["exact", "fast"]
    assert p_dual["case_info"]["has_surrogate"] is True
    assert p_dual["surrogate_info"]["is_oof"] is False
    assert p_dual["surrogate_info"]["cv_mode"] == "one_fold_overfit"
    assert p_dual["surrogate_info"]["vs_panel"]["cp_rmse_vs_panel"] is not None
    fast_out = p_dual["mode_outputs"]["fast"]
    assert fast_out is not None
    assert len(fast_out["fields"]["cp"]) == nf_half
    assert len(fast_out["fields"]["cp_rans_head"]) == nf_half
    assert np.isfinite(fast_out["fields"]["cp"]).all()
    assert np.isfinite(fast_out["fields"]["cp_rans_head"]).all()
    assert fast_out["guards"]["trust_monitor_calibrated"] is True
    assert fast_out["loads"]["rans_head"]["CL"] is not None
