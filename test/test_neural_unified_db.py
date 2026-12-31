"""Unit tests for Stage A unified 5-fold RANS DB, de-aliased projection, and CV leakage guards."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from panel.neural import face_neighbors_k3, project_surface_rans_to_panel
from tools.neural.precompute_engine import file_sha256, mesh_content_sha16
from tools.neural.training_common import assert_cv_ckpt_compatible, load_unified_cv_records
from tools.neural.unified_db import (
    UNIFIED_SCHEMA,
    _assign_stratified_5folds,
    _verify_cross_fold_isolation,
    classify_rans_defects,
    smooth_patch_roughness_metrics,
)


def _make_box_wing_mesh(nx: int = 8, ny: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Closed sharp-TE flat diamond-section wing mesh for projection tests."""
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(-1.0, 1.0, ny + 1)
    verts = []
    up = np.zeros((nx + 1, ny + 1), dtype=int)
    lo = np.zeros((nx + 1, ny + 1), dtype=int)
    for i, x in enumerate(xs):
        t = 0.08 * np.sin(np.pi * x)
        for j, y in enumerate(ys):
            if i in (0, nx):
                idx = len(verts)
                verts.append([x, y, 0.0])
                up[i, j] = lo[i, j] = idx
            else:
                up[i, j] = len(verts)
                verts.append([x, y, t])
                lo[i, j] = len(verts)
                verts.append([x, y, -t])
    faces = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = up[i, j], up[i + 1, j], up[i + 1, j + 1], up[i, j + 1]
            faces.append([a, b, c])
            faces.append([a, c, d])
            a, b, c, d = lo[i, j], lo[i + 1, j], lo[i + 1, j + 1], lo[i, j + 1]
            faces.append([a, c, b])
            faces.append([a, d, c])
    # Close side caps
    for j_side, flip in ((0, False), (ny, True)):
        for i in range(nx):
            u0, u1, l0, l1 = up[i, j_side], up[i + 1, j_side], lo[i, j_side], lo[i + 1, j_side]
            if i == 0:
                faces.append([u0, l1, u1] if not flip else [u0, u1, l1])
            elif i == nx - 1:
                faces.append([u0, l0, u1] if not flip else [u0, u1, l0])
            else:
                faces.append([u0, l0, l1] if not flip else [u0, l1, l0])
                faces.append([u0, l1, u1] if not flip else [u0, u1, l1])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_projection_k_nearest_reduces_sawtooth_and_conserves_loads():
    xyz, faces = _make_box_wing_mesh(8, 6)
    tris = xyz[faces]
    c = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = np.linalg.norm(cr, axis=1)
    a = 0.5 * nrm
    n = cr / np.maximum(nrm[:, None], 1e-30)

    # Create dense noisy source points on upper/lower skins with opposite signs (tests TE non-bleed).
    rng = np.random.default_rng(7)
    src_c = np.repeat(c, 4, axis=0) + rng.normal(0.0, 0.015, size=(len(c) * 4, 3))
    src_n = np.repeat(n, 4, axis=0)
    src_a = np.repeat(a / 4.0, 4, axis=0)
    sign = np.where(src_n[:, 2] >= 0.0, -1.0, 0.5)
    src_cp = sign * (0.4 + 0.6 * np.sin(np.pi * src_c[:, 0])) + rng.normal(0.0, 0.08, size=len(src_c))
    src_cf = np.zeros_like(src_c)
    src_cf[:, 0] = 0.003

    cp1, _, d1 = project_surface_rans_to_panel(
        src_c, src_n, src_a, src_cp, src_cf, xyz, faces,
        normal_weight=0.25, k_nearest=1, preserve_loads=True, return_diagnostics=True,
    )
    cp4, _, d4 = project_surface_rans_to_panel(
        src_c, src_n, src_a, src_cp, src_cf, xyz, faces,
        normal_weight=0.25, k_nearest=4, preserve_loads=True, return_diagnostics=True,
    )
    assert d1["post_max_load_residual"] < 1e-6
    assert d4["post_max_load_residual"] < 1e-6

    nbr, nmask = face_neighbors_k3(faces)
    r1 = smooth_patch_roughness_metrics(cp1, xyz, faces, nbr.numpy(), nmask.numpy())
    r4 = smooth_patch_roughness_metrics(cp4, xyz, faces, nbr.numpy(), nmask.numpy())
    assert r4["dirichlet_roughness"] < r1["dirichlet_roughness"]

    # Upper skin stays negative, lower stays positive (zero TE cross-bleed).
    assert float(cp4[n[:, 2] > 0.5].mean()) < -0.2
    assert float(cp4[n[:, 2] < -0.5].mean()) > 0.1


def test_defect_classifier_flags_all_five_categories():
    # AUSM fallback
    r, trans = classify_rans_defects(dataset="double_delta", loads_rans=(0.6, 0.08, -0.5), audit={}, scheme="AUSM")
    assert "scheme_fallback_ausm" in r and not trans
    # Load-VTK inconsistency
    r, _ = classify_rans_defects(
        dataset="blendednet", loads_rans=(0.3, 0.05, 0.10),
        audit={"delta_cl_rans_vtk": 0.05, "delta_cd_rans_vtk": 0.001, "delta_cmy_rans_vtk": 0.25},
    )
    assert "load_surface_inconsistency" in r
    # Bilateral asymmetry
    r, _ = classify_rans_defects(
        dataset="blendednet", loads_rans=(0.3, 0.05, -0.1),
        audit={"cy_raw": 0.008, "cl_roll_raw": 0.001, "cp_mirror_l2_raw": 0.01},
    )
    assert "broken_bilateral_symmetry" in r
    # Thermodynamic violation (Re-scaled friction blow-up)
    r, _ = classify_rans_defects(
        dataset="blendednet", loads_rans=(0.3, 0.05, -0.1),
        audit={"finite_ok": True, "cf_blow_area_frac": 0.02},
    )
    assert "thermodynamic_violation" in r
    # Transonic OOD (OptiWing3D metadata): local Mach >= 0.98 fails; < 0.98 passes even at high freestream Mach
    r_ok, trans_ok = classify_rans_defects(
        dataset="optiwing3d", loads_rans=(0.5, 0.03, 0.0), audit={}, meta={"max_local_mach": 0.97, "q995_local_mach": 0.96},
    )
    assert "transonic_shock_out_of_domain" not in r_ok and not trans_ok
    r, trans = classify_rans_defects(
        dataset="optiwing3d", loads_rans=(0.5, 0.03, 0.0), audit={}, meta={"max_local_mach": 0.985, "q995_local_mach": 0.91},
    )
    assert "transonic_shock_out_of_domain" in r and trans


def _write_dummy_unified_db(tmp_path: Path, *, sparse=False) -> Path:
    datasets = ("blendednet", "double_delta", "optiwing3d", "mf_vortexnet")
    if sparse:
        datasets += ("cocoanet",)
    from tools.neural.precompute_engine import precompute_config_fingerprint
    cfg = precompute_config_fingerprint({})
    xyz, faces = _make_box_wing_mesh(4, 6)
    half = faces[xyz[faces, 1].mean(1) > 0]
    ids, idx = np.unique(half, return_inverse=True)
    xyz, faces = xyz[ids], idx.reshape(half.shape)
    nbr, nmask = face_neighbors_k3(faces)
    nf = len(faces)
    m_sha = mesh_content_sha16(xyz, faces)

    all_recs = []
    for ds in datasets:
        for e_i in range(2 if ds == "cocoanet" else 5):
            # Make distinct slightly scaled mesh per entity to avoid cross-entity union collapse.
            sc = 1.0 + 0.05 * e_i + 0.01 * datasets.index(ds)
            xyz_e = (xyz * sc).astype(np.float32)
            mh = mesh_content_sha16(xyz_e, faces)
            # OptiWing3D: 2 slices sharing same geom_entity must stay in the same fold.
            n_slices = 2 if ds == "optiwing3d" else 1
            for s_i in range(n_slices):
                all_recs.append(
                    {
                        "dataset": ds,
                        "split": "train",
                        "case_name": f"{ds}_e{e_i}_s{s_i}",
                        "geom_name": f"{ds}_g{e_i}_s{s_i}",
                        "mesh_sha16": mh,
                        "meta": {"geom_entity": f"{ds}_ent_{e_i}"},
                        "xyz": torch.from_numpy(xyz_e),
                        "faces": torch.from_numpy(faces),
                        "neighbors": nbr,
                        "neighbor_mask": nmask,
                        "alpha_deg": 4.0,
                        "mach": 0.25,
                        "reynolds": 5e6,
                        "ref_area": 1.0,
                        "ref_chord": 1.0,
                        "ref_point": (0.0, 0.0, 0.0),
                        "cp_panel": torch.zeros(nf),
                        "u_e_panel": torch.ones(nf, 3) * 0.5,
                        "cp_rans": torch.zeros(nf),
                        "cf_rans": torch.zeros(nf, 3),
                        "loads_rans": torch.tensor([0.2, 0.02, -0.05]),
                        "integral_mask": torch.tensor([True, True, True]),
                        "converged": True,
                        "has_panel_valid": True, "loads_panel": torch.zeros(3),
                        **{k: cfg[k] for k in ("dpanel_solver_fp", "rans_smoothing_fp")},
                        "free_wake_status": "fixed_completed",
                        "wake_mode": "fixed", "half_model": True, "symmetry": True, "symmetry_factor": 2.0,
                        "has_valid_vjp": False,
                        "schema": UNIFIED_SCHEMA,
                        "fingerprint": "deadbeefdeadbeef",
                    }
                )
    ent_to_fold = _assign_stratified_5folds(all_recs, n_folds=5, seed=0)
    folds_recs = [[] for _ in range(5)]
    for r in all_recs:
        f_idx = ent_to_fold[f"{r['dataset']}:{r['meta']['geom_entity']}"]
        r["split"] = f"fold_{f_idx}"
        folds_recs[f_idx].append(r)
    _verify_cross_fold_isolation(folds_recs)

    folds_meta = {}
    for k, f_recs in enumerate(folds_recs):
        fd = tmp_path / "shards" / f"fold_{k}"
        fd.mkdir(parents=True, exist_ok=True)
        sp = fd / "shard_0000.pt"
        torch.save(f_recs, sp)
        idx_p = fd / "completed_cases.json"
        idx_p.write_text(
            json.dumps(
                {
                    "schema": UNIFIED_SCHEMA,
                    "fingerprint": "deadbeefdeadbeef",
                    "fold": k,
                    "shards": [{"file": "shard_0000.pt", "sha256": file_sha256(sp), "count": len(f_recs)}],
                }
            ),
            encoding="utf-8",
        )
        folds_meta[f"fold_{k}"] = {
            "fold": k,
            "dir": str(fd),
            "index_sha256": file_sha256(idx_p),
            "cases": len(f_recs),
        }
        if sparse:
            from collections import Counter
            folds_meta[f"fold_{k}"]["planned_by_dataset"] = Counter(r["dataset"] for r in f_recs)
    mp = tmp_path / "unified_cv5_manifest.json"
    mp.write_text(
        json.dumps(
            {
                "schema": UNIFIED_SCHEMA,
                "wake_mode": "fixed",
                "dataset_fingerprint": "deadbeefdeadbeef",
                "n_folds": 5,
                "datasets": list(datasets),
                "folds": folds_meta,
            }
        ),
        encoding="utf-8",
    )
    return mp


def test_both_models_share_folds_without_replicating_rare_aircraft(tmp_path):
    mp = _write_dummy_unified_db(tmp_path, sparse=True)
    paired = load_unified_cv_records(mp, fold=4)
    proxy = load_unified_cv_records(mp, fold=4, require_rans=False)
    assert paired["split_hash"] == proxy["split_hash"]
    assert sum(r["dataset"] == "cocoanet" for r in paired["train_recs"]) == 2
    assert not any(r["dataset"] == "cocoanet" for r in paired["val_recs"])
    doc = json.loads(mp.read_text())
    doc["folds"]["fold_4"]["planned_by_dataset"]["cocoanet"] = 1
    mp.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Missing planned datasets"):
        load_unified_cv_records(mp, fold=4)


def test_shared_training_rejects_old_local_multiwing_manifest(tmp_path):
    mp = _write_dummy_unified_db(tmp_path)
    doc = json.loads(mp.read_text())
    doc["datasets"].append("multiwing_sa_rans")
    mp.write_text(json.dumps(doc))
    for require_rans in (True, False):
        with pytest.raises(ValueError, match="Local multiwing RANS"):
            load_unified_cv_records(mp, fold=0, require_rans=require_rans)


def test_unified_cv_loader_and_cross_fold_leakage_guard(tmp_path: Path):
    mp = _write_dummy_unified_db(tmp_path)

    # five_fold mode
    loaded = load_unified_cv_records(mp, cv_mode="five_fold", fold=0)
    assert len(loaded["val_recs"]) > 0 and len(loaded["train_recs"]) > len(loaded["val_recs"])
    assert loaded["cv_mode"] == "five_fold" and loaded["cv_fold"] == 0

    # OptiWing3D slices stay together in one fold
    ow_tr = {r["meta"]["geom_entity"] for r in loaded["train_recs"] if r["dataset"] == "optiwing3d"}
    ow_va = {r["meta"]["geom_entity"] for r in loaded["val_recs"] if r["dataset"] == "optiwing3d"}
    assert ow_tr.isdisjoint(ow_va)

    # one_fold_overfit mode
    ov = load_unified_cv_records(mp, cv_mode="one_fold_overfit", fold=2)
    assert len(ov["train_recs"]) == len(ov["val_recs"])
    assert {r["dataset"] for r in ov["train_recs"]} == {"blendednet", "double_delta", "optiwing3d", "mf_vortexnet"}

    # Cross-fold surrogate-teacher pairing guard
    assert_cv_ckpt_compatible(
        {"wake_mode": "fixed", "cv_mode": "five_fold", "cv_fold": 0, "split_hash": loaded["split_hash"]},
        expected_cv_mode="five_fold",
        expected_fold=0,
        expected_split_hash=str(loaded["split_hash"]),
    )
    with pytest.raises(ValueError, match="Cross-fold leakage blocked"):
        assert_cv_ckpt_compatible(
            {"wake_mode": "fixed", "cv_mode": "five_fold", "cv_fold": 1, "split_hash": loaded["split_hash"]},
            expected_cv_mode="five_fold",
            expected_fold=0,
            expected_split_hash=str(loaded["split_hash"]),
        )
