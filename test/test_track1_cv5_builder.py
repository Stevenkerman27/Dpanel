"""Fast synthetic micro-tests for Track 1 fixed-wake 5-fold CV builder & partial-fold guards."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from panel.p1_lifting_g1 import make_wing
from tools.neural.build_track1_cv5 import (
    _read_mesh_failures,
    _save_fold_mesh_failures,
    _write_unified_manifest,
)
from tools.neural.precompute_engine import AeroCaseSpec, precompute_cases
from tools.neural.training_common import assert_cv_ckpt_compatible, load_unified_cv_records
from tools.neural.unified_db import _assign_stratified_5folds, _verify_cross_fold_isolation


def _half_wing_mesh():
    w = make_wing(chord_panels=3, span_panels=4, span=2.0, chord=1.0, camber=0.02, thickness=0.10, wake_panels=2, wake_length=6.0)
    mask = w.xyz[w.faces, 1].mean(axis=1) > 0.0
    return w.xyz, w.faces[mask]


def test_stratified_5fold_isolation_no_leakage():
    recs = []
    for ds in ("blendednet", "double_delta", "optiwing3d", "mf_vortexnet"):
        for g in range(10):
            recs.append(
                {
                    "dataset": ds,
                    "geom_name": f"{ds}_g{g}",
                    "meta": {"geom_entity": f"{ds}_ent_{g // 2}"},
                    "mesh_sha16": f"sha_{ds}_{g // 2}",
                }
            )
    mapping = _assign_stratified_5folds(recs, n_folds=5, seed=42)
    folds = [[] for _ in range(5)]
    for r in recs:
        k = mapping[f"{r['dataset']}:{r['meta']['geom_entity']}"]
        folds[k].append(r)
    _verify_cross_fold_isolation(folds)
    assert all(len(f) > 0 for f in folds)


def test_partial_fold_fixed_wake_manifest_guards(tmp_path: Path):
    xyz, faces = _half_wing_mesh()
    spec = AeroCaseSpec(
        dataset="blendednet",
        split="fold_0",
        case_name="bn_train_c0",
        geom_name="bn_train_g0",
        alpha_deg=4.0,
        mach=0.2,
        reynolds=2e6,
        ref_area=2.0,
        ref_chord=1.0,
        ref_point=(0.25, 0.0, 0.0),
        symmetry=True,
        loads_rans=(0.30, 0.02, -0.04),
        mesh_loader=lambda: (xyz, faces),
    )
    precompute_cases(
        [spec],
        tmp_path,
        "fold_0",
        dataset_config={"builder": "unit_test"},
        device="cpu",
        compute_vjp=True,
    )
    plan = {
        "n_folds": 5,
        "folds": {f"fold_{k}": ["bn_train_c0"] if k == 0 else [] for k in range(5)},
        "fold_stats": {f"fold_{k}": {} for k in range(5)},
        "case_meta": {
            "bn_train_c0": {
                "dataset": "blendednet",
                "orig_split": "train",
                "geom_name": "bn_train_g0",
                "geom_entity": "bn_gp_0",
                "fold": 0,
            }
        },
    }
    manifest_path = _write_unified_manifest(tmp_path, plan, built_folds=[0], seed=42)
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["wake_mode"] == "fixed"
    assert doc["populated_folds"] == [0]
    assert doc["folds"]["fold_0"]["populated"] is True
    assert doc["folds"]["fold_1"]["populated"] is False

    # 1-fold overfit on populated fold_0 succeeds with fixed wake + VJP
    loaded = load_unified_cv_records(
        manifest_path,
        cv_mode="one_fold_overfit",
        fold=0,
        analysis_only_dataset="blendednet",
    )
    assert len(loaded["train_recs"]) == 1
    assert loaded["train_recs"][0]["wake_mode"] == "fixed"
    assert loaded["train_recs"][0]["has_valid_vjp"] is True
    from tools.neural.training_common import _collate_cases, _build_diff_geom, _to_device
    from panel.neural.features import trailing_edge_jump
    batch = _to_device(_collate_cases(loaded["train_recs"]), torch.device("cpu"))
    geom = batch["geom"]
    assert geom.te_valid.any() and geom.te_top_face.shape == (*geom.te_valid.shape, 2)
    diff = _build_diff_geom(batch, batch["xyz"].requires_grad_())
    phi = batch["outlet"].phi
    torch.testing.assert_close(trailing_edge_jump(geom, phi), trailing_edge_jump(diff, phi))

    # Formal 5-fold mode MUST reject unpopulated fold_1..4
    with pytest.raises(RuntimeError, match="not populated"):
        load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=0)


    # The outer manifest, the shard payload and the paired head must independently agree.
    manifest_path.write_text(json.dumps(dict(doc, wake_mode="free_filament")), encoding="utf8")
    with pytest.raises(ValueError, match="fixed-wake"):
        load_unified_cv_records(manifest_path, cv_mode="one_fold_overfit", fold=0)
    from tools.neural.precompute_engine import file_sha256
    f_dir = Path(doc["folds"]["fold_0"]["dir"])
    index = f_dir / "completed_cases.json"
    payload = json.loads(index.read_text(encoding="utf8"))
    shard = payload["shards"][0]
    path = f_dir / shard["file"]
    rows = torch.load(path, weights_only=True)
    rows[0].update(wake_mode="free_filament", free_wake_status="completed")
    torch.save(rows, path)
    shard["sha256"] = file_sha256(path)
    index.write_text(json.dumps(payload), encoding="utf8")
    doc["folds"]["fold_0"]["index_sha256"] = file_sha256(index)
    manifest_path.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(RuntimeError, match="fixed-wake"):
        load_unified_cv_records(manifest_path, cv_mode="one_fold_overfit", fold=0)


@pytest.mark.parametrize("ckpt", [{}, {"wake_mode": "free_filament"}])
def test_non_cv_teacher_requires_fixed_wake_provenance(ckpt):
    with pytest.raises(ValueError, match="fixed-wake"):
        assert_cv_ckpt_compatible(ckpt, expected_cv_mode=None, expected_fold=None, expected_split_hash="")


def test_mesh_failures_persisted_and_filtered(tmp_path: Path):
    fail_rows = [
        {
            "dataset": "double_delta",
            "geom_name": "dd_bad_geom",
            "orig_split": "train",
            "error": "ValueError('Overlapping skins')",
        }
    ]
    p = _save_fold_mesh_failures(tmp_path, "fold_0", fail_rows)
    assert p.is_file()
    loaded_f = _read_mesh_failures(tmp_path)
    assert loaded_f["fold_0"] == fail_rows

    plan = {
        "n_folds": 5,
        "folds": {f"fold_{k}": [] for k in range(5)},
        "fold_stats": {f"fold_{k}": {} for k in range(5)},
        "case_meta": {},
    }
    manifest_path = _write_unified_manifest(tmp_path, plan, built_folds=[], seed=42)
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["mesh_failures"]["fold_0"] == fail_rows
