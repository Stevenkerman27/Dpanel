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


def test_pluggable_dataset_adapter_end_to_end(tmp_path: Path, monkeypatch):
    """A newly registered DatasetAdapter plugs into planning, fingerprinting, and spec building without core edits."""
    import subprocess
    import sys

    from tools.neural.build_track1_cv5 import _build_fold_specs, build_or_load_fold_plan
    from tools.neural.dataset_registry import DATASET_REGISTRY, DatasetAdapter, resolve_dataset_key
    from tools.neural.mesh_cache import dataset_effective_meshing_fp

    xyz, faces = _half_wing_mesh()

    def toy_fp(_data_root: Path, _opts: dict[str, object]) -> str:
        return "toy_src_sha_v1"

    def toy_catalog(_data_root: Path, _q: set[tuple[str, str]], _opts: dict[str, object]):
        return (
            [
                {
                    "dataset": "toy_modular_wing",
                    "orig_split": "raw",
                    "case_name": f"toy_g{g}_c{c}",
                    "geom_name": f"toy_g{g}",
                    "geom_entity": f"toy_ent_{g}",
                    "mesh_sha16": f"toy_sha_{g}",
                }
                for g in range(5)
                for c in range(2)
            ],
            0,
        )

    def toy_specs(_data_root, _out_dir, f_key, wanted_names, case_meta, meshing_fp, **_kw):
        out = []
        for cn in sorted(wanted_names):
            if case_meta[cn]["dataset"] != "toy_modular_wing":
                continue
            out.append(
                AeroCaseSpec(
                    dataset="toy_modular_wing",
                    split=f_key,
                    case_name=cn,
                    geom_name=str(case_meta[cn]["geom_name"]),
                    alpha_deg=4.0,
                    mach=0.2,
                    reynolds=1e6,
                    loads_rans=(0.3, 0.02, -0.04),
                    mesh_loader=lambda: (xyz, faces),
                )
            )
        return out, [], f"toy_mesh_{meshing_fp}"

    adapter = DatasetAdapter(
        key="toy_modular_wing",
        web_label="Toy Wing",
        rel_dir="toy_modular_wing",
        case_prefixes=("toy_",),
        in_cv5_default=True,
        extra_mesh_dep_files=("tools/neural/dataset_registry.py",),
        source_fingerprint=toy_fp,
        collect_catalog=toy_catalog,
        build_specs=toy_specs,
    )
    monkeypatch.setitem(DATASET_REGISTRY, adapter.key, adapter)

    # Longest-prefix matching avoids shadowing when a more specific adapter is registered later.
    import inspect
    specific = DatasetAdapter(
        key="toy_specific_wing",
        web_label="Toy Specific",
        rel_dir="toy_specific_wing",
        case_prefixes=("toy_spec_",),
        in_cv5_default=False,
        in_web_catalog=False,
    )
    monkeypatch.setitem(DATASET_REGISTRY, specific.key, specific)
    assert resolve_dataset_key("all", case_name="toy_g0_c0") == "toy_modular_wing"
    assert resolve_dataset_key("all", case_name="toy_spec_c0") == "toy_specific_wing"
    for mod in DATASET_REGISTRY.values():
        if mod.sample_overfit_cohort is not None:
            sig = inspect.signature(mod.sample_overfit_cohort)
            assert "n_cases" in sig.parameters, f"{mod.key}.sample_overfit_cohort missing uniform n_cases"
    with pytest.raises(FileNotFoundError, match="Explicit cocoanet_audit"):
        build_or_load_fold_plan(
            tmp_path, tmp_path / "bad_cocoa", cocoanet_audit=tmp_path / "missing.jsonl", datasets=("cocoanet",),
        )
    with pytest.raises(ValueError, match="yielded 0 catalog entries"):
        build_or_load_fold_plan(
            tmp_path, tmp_path / "missing_ds", datasets=("blendednet",),
        )

    base_fp = "base_fp_1234"
    assert dataset_effective_meshing_fp("toy_modular_wing", base_fp) != base_fp

    out_dir = tmp_path / "cv5"
    plan = build_or_load_fold_plan(
        tmp_path, out_dir, seed=7, n_folds=5, datasets=("toy_modular_wing",),
    )
    assert plan["total_clean_cases"] == 10
    assert plan["source_fingerprints"]["toy_modular_wing"] == "toy_src_sha_v1"

    # Reloading unchanged plan succeeds without hardcoded dataset whitelists.
    reloaded = build_or_load_fold_plan(
        tmp_path, out_dir, seed=7, n_folds=5, datasets=("toy_modular_wing",),
    )
    assert reloaded["folds"] == plan["folds"]

    specs, ds_cfg = _build_fold_specs(tmp_path, out_dir, plan, 0, prepare_meshes=False)
    assert len(specs) == len(plan["folds"]["fold_0"]) > 0
    assert ds_cfg["dataset_mesh_fps"]["toy_modular_wing"].startswith("toy_mesh_")

    # Lightweight Web catalog import must not pull torch into sys.modules.
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, tools.web.dataset_cases as dc; assert 'torch' not in sys.modules; assert len(dc.DATASET_CATALOG) >= 2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
