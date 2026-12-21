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
    assert cfg.config_version == "rans_smoothing_v3"
    assert cfg.projection.projection_version == "6d_area_weighted_v3"
    assert cfg.projection.k_nearest == 8
    assert cfg.projection.normal_weight == pytest.approx(0.08)
    assert cfg.projection.preserve_loads is True
    assert cfg.taps.k_nearest == 3
    assert cfg.mesh_extraction.blendednet_vsp.tess_w == 25
    assert cfg.mesh_extraction.blendednet_vsp.sect_tess_u == (1, 6, 2, 10)
    assert RANS_MESH_SMOOTHING_JSON_SCHEMA["properties"]["schema"]["const"] == RANS_MESH_SMOOTHING_SCHEMA_ID
    assert len(cfg.fingerprint()) == 16


def test_rans_config_validation_rejects_invalid_inputs():
    base = load_rans_mesh_smoothing_config().to_dict()

    # Unknown extra key
    d_extra = copy.deepcopy(base)
    d_extra["projection"]["unknown_knob"] = 123
    with pytest.raises(ValueError, match="unexpected extra keys"):
        validate_rans_mesh_smoothing_dict(d_extra)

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

    # Invalid sect_tess_u length
    d_stu = copy.deepcopy(base)
    d_stu["mesh_extraction"]["blendednet_vsp"]["sect_tess_u"] = [1, 2, 3]
    with pytest.raises(ValueError, match="length 4"):
        validate_rans_mesh_smoothing_dict(d_stu)

    # Odd cap_panels
    d_cap = copy.deepcopy(base)
    d_cap["mesh_extraction"]["mf_vortexnet_delta"]["cap_panels"] = 3
    with pytest.raises(ValueError, match="even integer"):
        validate_rans_mesh_smoothing_dict(d_cap)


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
    assert fp0["projection_k_nearest"] == 8
    assert fp1["projection_k_nearest"] == 4
    assert fp0["fingerprint"] != fp1["fingerprint"]
    assert fp0["rans_smoothing_fp"] != fp1["rans_smoothing_fp"]


def test_sample_dataset_case_stage_c_quad_fields_and_taps(tmp_path: Path):
    wing = make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2)
    xyz = wing.xyz.astype(np.float32)
    faces = wing.faces.astype(np.int32)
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
        feature_version="v3", suction_saturation=True,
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
    def _base_rec(cname: str, ds: str) -> dict:
        return {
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
        }

    rec_dense = _base_rec("dense_c0", "blendednet")
    rec_dense["cp_rans"] = torch.full((nf,), -0.35, dtype=torch.float32)
    rec_dense["cf_rans"] = torch.tensor([[0.002, 0.0, 0.0]], dtype=torch.float32).repeat(nf, 1)
    rec_dense["cf_rans"][0, 0] = -0.001  # Force one separated face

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
                "fold": 0,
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

    def _run_sample(ds_key: str) -> dict:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.neural.sample_dataset_case",
                "--dataset",
                ds_key,
                "--manifest",
                str(mp),
                "--models-root",
                str(models_root),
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
    for k in (
        "cp", "cp_rans_head", "cp_rans_true", "cp_err_head",
        "cp_delta_panel", "cp_delta", "cp_delta_true", "cp_delta_err",
        "cf_panel", "cf_head", "cf_true", "cf_err_head",
        "cf_stream_panel", "cf_stream_head", "cf_stream_true", "cf_stream_err",
        "mach_panel", "mach_head", "mach_true", "mach_err",
        "cd_dens_panel", "cd_dens_head", "cd_dens_true", "cd_dens_err",
    ):
        assert flds[k] is not None and len(flds[k]) == nf
        assert np.isfinite(flds[k]).all()
    assert pd["metrics"]["sep_area_frac_true"] > 0.0

    # Tap-only case: taps_3d populated cleanly
    pt = _run_sample("optiwing3d")
    assert pt["fields"]["cp_rans_true"] is None
    assert pt["fields"]["taps_3d"] is not None
    assert len(pt["fields"]["taps_3d"]["xyz"]) == 2
    assert len(pt["fields"]["taps_3d"]["mach_true"]) == 2
    assert pt["metrics"]["tap_rmse_head"] is not None
