"""End-to-end regression suite for P3 neural P0-1 through P0-5 contracts and audit guards."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityAugmentedLagrangian,
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_derived_features,
    build_panel_mesh,
    compact_surface_mesh,
    differentiable_exact_panel_outlet,
    face_connected_components,
    face_neighbors_k3,
    integrate_surface_loads,
    panel_state_acceptance,
    solve_exact_panel_outlet,
)
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings
from tools.neural.audit_stage3 import _load_model_entry, _parse_spec_to_entry
from tools.neural.blendednet_io import export_blendednet_vsp_meshes, mesh_export_fingerprint
from tools.neural.precompute_engine import AeroCaseSpec, file_sha256, precompute_cases
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    composite_aero_score,
    evaluate_model,
    load_split_records,
    restore_al_from_ckpt,
)


def _wing_4x4():
    return make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2)


def test_fixed_training_reuses_only_one_immutable_mesh_and_mach():
    mesh = combine_wings([_wing_4x4()])
    cache = {}
    kwargs = dict(wake_mode="fixed", operator_cache=cache)
    solve_exact_panel_outlet(mesh, 2., mach=.3, **kwargs)
    _, warm, _, out = solve_exact_panel_outlet(mesh, 6., mach=.3, **kwargs)
    _, cold, _, ref = solve_exact_panel_outlet(mesh, 6., mach=.3, wake_mode="fixed")
    assert len(cache) == 1
    for field in ("CL", "CD_pressure", "CM_y"):
        assert warm[field] == pytest.approx(cold[field], abs=1e-8)
    torch.testing.assert_close(out.cp, ref.cp)
    solve_exact_panel_outlet(mesh, 2., mach=.2, **kwargs)
    solve_exact_panel_outlet(combine_wings([_wing_4x4()]), 2., mach=.3, **kwargs)
    assert len(cache) == 3


def test_powered_shard_is_a_direct_panel_solution(tmp_path):
    from tools.neural.precompute_engine import valid_panel_teacher

    wing = _wing_4x4()
    xyz, faces, _ = compact_surface_mesh(wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0])
    disk = dict(center=[-.3, .8, 0.], diameter=.8, CT=.25, CP=.30, J=.85,
                spin=-1, dCT_dJ=-.22, dCP_dJ=-.18)
    off = AeroCaseSpec("probe", "train", "off", "wing", 4., .15, 2.e6,
                       lambda: (xyz, faces), ref_area=4., extra_meta={"panel_mach": 0.},
                       shape_gradient_target=False)
    on = replace(off, case_name="on", extra_meta={"prop_active": True, "dpanel_disks": [disk],
                                                  "panel_mach": 0.}, shape_gradient_target=True)
    precompute_cases([off, on], tmp_path, "train", dataset_config={}, device="cpu",
                     compute_vjp=True, prefetch_workers=0)
    recs = _load_shards(tmp_path / "shards/train", require_rans=False)
    clean, powered = sorted(recs, key=lambda r: r["case_name"])
    assert clean["mesh_sha16"] == powered["mesh_sha16"]
    assert powered["mach"] == .15 and clean["panel_mach"] == powered["panel_mach"] == 0.
    assert powered["propulsion"]["disks"][0]["CT"] > disk["CT"]
    assert not torch.allclose(clean["cp_panel"], powered["cp_panel"])
    torch.testing.assert_close(powered["cp_panel"],
                               1 - powered["u_e_panel"].square().sum(-1) + powered["disk_dcp0"])
    assert powered["has_valid_vjp"] and torch.isfinite(powered["load_grad_xyz"]).all()
    assert not valid_panel_teacher(dict(powered, disk_teacher=None))
    assert not valid_panel_teacher(dict(powered, propulsion=dict(powered["propulsion"],
                                                                 coupling_converged=False)))
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    torch.save([clean, dict(powered, disk_teacher=None)], legacy / "shard_000.pt")
    (kept,), stats = _load_shards(legacy, only_converged=False, require_rans=False,
                                  require_manifest=False, return_stats=True)
    assert kept["case_name"] == "off" and stats["rejected_status"] == 1
    batch = _collate_cases([PrecomputedAeroDataset(recs)[i] for i in range(2)])
    assert batch["geom"].disk_dcp0.abs().max() > 0


def test_fixed_wake_teacher_defaults_to_incompressible_and_preserves_true_mach(tmp_path):
    """Track 1 fixed-wake teacher solves at panel_mach=0.0 while retaining true freestream Mach."""
    wing = _wing_4x4()
    xyz, faces, _ = compact_surface_mesh(wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0])
    m_low = AeroCaseSpec("probe", "train", "m02", "wing", 4., .20, 2.e6, lambda: (xyz, faces), ref_area=4.)
    m_hi = replace(m_low, case_name="m06", mach=.60)
    assert m_low.panel_mach == 0.0 and m_hi.panel_mach == 0.0
    assert m_low.mach == 0.20 and m_hi.mach == 0.60
    precompute_cases([m_low, m_hi], tmp_path, "train", dataset_config={}, device="cpu", prefetch_workers=0)
    recs = sorted(_load_shards(tmp_path / "shards/train", require_rans=False), key=lambda r: r["case_name"])
    assert len(recs) == 2
    assert recs[0]["mach"] == pytest.approx(0.20) and recs[1]["mach"] == pytest.approx(0.60)
    assert recs[0]["panel_mach"] == 0.0 and recs[1]["panel_mach"] == 0.0
    torch.testing.assert_close(recs[0]["cp_panel"], recs[1]["cp_panel"])
    assert recs[0]["panel_acceptance"]["field_policy"] == "incompressible_prior_v2"
    batch = _collate_cases([PrecomputedAeroDataset(recs)[i] for i in range(2)])
    assert torch.allclose(batch["mach"], torch.tensor([0.20, 0.60]))
    assert torch.allclose(batch["panel_mach"], torch.tensor([0.0, 0.0]))


def test_audited_rans_survives_broken_panel_mesh_without_fake_teacher(tmp_path, monkeypatch):
    from panel.neural.rans_config import load_rans_mesh_smoothing_config
    from tools.neural import precompute_engine as engine

    wing = _wing_4x4()
    xyz, faces, _ = compact_surface_mesh(wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0])
    n = len(faces)
    projected = {"mesh_sha16": engine.mesh_content_sha16(xyz, faces),
                 "projection_fp": load_rans_mesh_smoothing_config().projection_fingerprint(),
                 "cp": np.full(n, -.2), "cf": np.zeros((n, 3)),
                 "diag": {"preserve_loads": True, "surface_support": np.ones(n, np.float32)},
                 "source_loads": [0., 0., 0.], "projected_loads": [0., 0., 0.]}
    gates = {k: {"passed": True} for k in ("cauchy_converged", "case_identity", "cell_budget",
             "yplus_mean", "subsonic_mach_q995", "wet_wall_reintegration", "cf_tangency",
             "projection_load_preserving")}
    spec = AeroCaseSpec("multiwing_sa_rans", "train", "case", "geom", 4., .2, 2e6,
                        lambda: (xyz, faces), projected_surface=projected, loads_rans=(0., 0., 0.),
                        extra_meta={"gates": gates, "convergence_tier": "dataset"})

    def faulty_panel(*args, **kwargs):
        raise ValueError("Trailing edge unavailable")

    monkeypatch.setattr(engine, "build_panel_mesh", faulty_panel)
    precompute_cases([spec], tmp_path, "train", dataset_config={}, prefetch_workers=0)
    shards = tmp_path / "shards" / "train"
    assert _load_shards(shards) == []
    (rec,), stats = _load_shards(shards, direct_rans=True, return_stats=True)
    assert stats["unpaired_rans"] == 1
    assert "cp_panel" not in rec and "loads_panel" not in rec
    assert rec["free_wake_status"] == "fixed_mesh_failed"
    batch = _collate_cases([PrecomputedAeroDataset([rec])[0]])
    assert not batch["has_panel"].any()
    assert batch["targets"]["has_surface_cp"].all()


def test_p0_1_fixed_wake_failure_rejected_and_missing_status_rejected(tmp_path: Path):
    """Failed fixed-wake solves and missing-status legacy records must never enter training."""
    wing = _wing_4x4()
    fail_spec = AeroCaseSpec(
        dataset="probe",
        split="train",
        case_name="c_fail",
        geom_name="g0",
        alpha_deg=18.0,
        mach=0.4,
        reynolds=2e6,
        mesh_loader=lambda: (wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        loads_rans=(0.0, 0.0, 0.0),
    )
    ok_spec = replace(fail_spec, case_name="c_ok", alpha_deg=4.0, mach=0.25)

    # 1. Failing fixed-wake solve (max_nfev=1 -> nonlinear.success=False, wake_activity=unresolved).
    out_fail = tmp_path / "fail_pre"
    sum_fail = precompute_cases(
        [fail_spec],
        out_fail,
        "train",
        dataset_config={"test": "p0_1"},
        device="cpu",
        wake_mode="fixed",
        max_nfev=1,
        compute_vjp=True,
        vjp_only_converged=False,
    )
    assert sum_fail["solved_this_run"] == 1
    assert sum_fail["converged_this_run"] == 0
    assert sum_fail["valid_vjp_this_run"] == 0
    recs_strict, st_strict = _load_shards(out_fail / "shards/train", only_converged=True, return_stats=True)
    assert len(recs_strict) == 0
    assert st_strict["rejected_unconverged"] == 1
    # Even in debug only_converged=False mode, failed solves must NOT be counted as valid VJP.
    recs_dbg, st_dbg = _load_shards(out_fail / "shards/train", only_converged=False, return_stats=True)
    assert len(recs_dbg) == 1
    assert st_dbg["valid_vjp"] == 0
    batch_dbg = _collate_cases([PrecomputedAeroDataset(recs_dbg)[0]])
    assert not bool(batch_dbg["has_vjp"].any())

    # 2. A converged fixed-wake solve is a valid Track 1 teacher (with valid VJP).
    out_ok = tmp_path / "ok_pre"
    sum_ok = precompute_cases(
        [ok_spec],
        out_ok,
        "train",
        dataset_config={"test": "p0_1"},
        device="cpu",
        wake_mode="fixed",
        max_nfev=160,
        compute_vjp=True,
    )
    assert sum_ok["converged_this_run"] == 1 and sum_ok["valid_vjp_this_run"] == 1
    recs_ok, st_ok = _load_shards(out_ok / "shards/train", only_converged=True, return_stats=True)
    assert len(recs_ok) == 1 and st_ok["valid_vjp"] == 1

    # 3. Record missing free_wake_status must be rejected (never defaulted to "completed").
    bad_dir = tmp_path / "missing_status"
    bad_dir.mkdir()
    bad_rec = dict(recs_ok[0])
    bad_rec.pop("free_wake_status")
    bad_shard = bad_dir / "shard_0000.pt"
    torch.save([bad_rec], bad_shard)
    (bad_dir / "completed_cases.json").write_text(
        json.dumps(
            {
                "schema": "dpanel_p3_precompute_v2",
                "fingerprint": bad_rec["fingerprint"],
                "shards": [{"file": "shard_0000.pt", "sha256": file_sha256(bad_shard)}],
            }
        ),
        encoding="utf-8",
    )
    recs_bad, st_bad = _load_shards(bad_dir, only_converged=True, return_stats=True)
    assert len(recs_bad) == 0 and st_bad["rejected_status"] == 1


def test_p0_2_resume_content_validation_manifests_orphans_and_vjp_backfill(tmp_path: Path):
    """Resume must reject same-name content drift, orphan/corrupt/duplicate shards, and support explicit VJP backfill."""
    wing = _wing_4x4()
    spec = AeroCaseSpec(
        dataset="probe",
        split="train",
        case_name="c0",
        geom_name="g0",
        alpha_deg=4.0,
        mach=0.25,
        reynolds=2e6,
        mesh_loader=lambda: (wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        loads_rans=(0.3, 0.02, -0.05),
    )
    out_dir = tmp_path / "pre"
    opts = dict(dataset_config={"k": "v"}, device="cpu", wake_mode="fixed")
    precompute_cases([spec], out_dir, "train", compute_vjp=False, **opts)

    # 1. Same case_name with changed alpha_deg must be rejected (no silent stale reuse).
    with pytest.raises(RuntimeError, match="Content mismatch on resume"):
        precompute_cases([replace(spec, alpha_deg=3.0)], out_dir, "train", compute_vjp=False, **opts)

    # 2. Turning on compute_vjp without backfill_vjp must raise; with backfill_vjp=True it populates VJP.
    with pytest.raises(RuntimeError, match="compute_vjp=False"):
        precompute_cases([spec], out_dir, "train", compute_vjp=True, backfill_vjp=False, **opts)
    bf_sum = precompute_cases([spec], out_dir, "train", compute_vjp=True, backfill_vjp=True, **opts)
    assert bf_sum["backfilled_vjp_this_run"] == 1
    recs_bf, st_bf = _load_shards(out_dir / "shards/train", only_converged=True, return_stats=True)
    assert len(recs_bf) == 1 and st_bf["valid_vjp"] == 1

    # 3. Unregistered orphan shard file must be rejected by both _load_shards and precompute_cases.
    shard_dir = out_dir / "shards/train"
    orphan = shard_dir / "shard_0001.pt"
    torch.save(recs_bf, orphan)
    with pytest.raises(RuntimeError, match="orphan"):
        _load_shards(shard_dir)
    with pytest.raises(RuntimeError, match="orphan"):
        precompute_cases([spec], out_dir, "train", compute_vjp=True, **opts)
    orphan.unlink()

    # 4. Corrupted shard checksum must be rejected.
    orig_bytes = (shard_dir / "shard_0000.pt").read_bytes()
    (shard_dir / "shard_0000.pt").write_bytes(orig_bytes + b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _load_shards(shard_dir)
    (shard_dir / "shard_0000.pt").write_bytes(orig_bytes)

    # 5. BlendedNet mesh cache must bind per-geometry geom_params hashes.
    mesh_cache = tmp_path / "vsp_cache"
    mesh_cache.mkdir()
    dummy_vsp = tmp_path / "model.vsp3"
    dummy_vsp.write_text("<vsp/>", encoding="utf-8")
    np.savez(mesh_cache / "geom_000.npz", xyz=wing.xyz, faces=wing.faces)
    fp = mesh_export_fingerprint(dummy_vsp)
    fp["geom_param_hashes"] = {"geom_000": "0000000000000000"}
    (mesh_cache / "mesh_fingerprint.json").write_text(json.dumps(fp), encoding="utf-8")
    with pytest.raises(RuntimeError, match="geom_params hash mismatch"):
        export_blendednet_vsp_meshes(dummy_vsp, {"geom_000": {"B1": 12.34}}, mesh_cache)

    # 6. Identical mesh content under different geom_names across train/val splits must raise leakage error.
    leak_root = tmp_path / "leak_pre"
    rec_a = dict(recs_bf[0], case_name="ca", geom_name="g_train")
    rec_b = dict(recs_bf[0], case_name="cb", geom_name="g_val")
    sdir = leak_root / "shards/train"
    sdir.mkdir(parents=True)
    sf = sdir / "shard_0000.pt"
    torch.save([rec_a, rec_b], sf)
    (sdir / "completed_cases.json").write_text(
        json.dumps(
            {
                "schema": "dpanel_p3_precompute_v2",
                "fingerprint": rec_a["fingerprint"],
                "config": json.loads((shard_dir / "completed_cases.json").read_text())["config"],
                "shards": [{"file": "shard_0000.pt", "sha256": file_sha256(sf)}],
            }
        ),
        encoding="utf-8",
    )
    split_f = tmp_path / "leak_split.json"
    split_f.write_text(json.dumps({"train_geoms": ["g_train"], "val_geoms": ["g_val"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Identical geometry mesh content leaked"):
        load_split_records(leak_root, split_file=split_f, load_test=False)


def test_p0_3_real_sparse_taps_loss_and_grad_and_null_metrics_fail_closed():
    """Real sparse taps must survive collation, drive non-zero gradients, and missing metrics must be None."""
    wing = _wing_4x4()
    mesh = build_panel_mesh(wing.xyz, wing.faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    _, _, geom, outlet = solve_exact_panel_outlet(mesh, 4.0, mach=0.2, wake_mode="fixed")

    def _make_tap_rec(tap_val: float, cname: str = "tap_0") -> dict:
        return {
            "geom_name": "wing_0",
            "case_name": cname,
            "alpha_deg": 4.0,
            "mach": 0.2,
            "reynolds": 2e6,
            "xyz": torch.tensor(mesh.xyz, dtype=torch.float32),
            "faces": torch.tensor(mesh.faces, dtype=torch.int64),
            "neighbors": geom.neighbors[0],
            "neighbor_mask": geom.neighbor_mask[0],
            "component_id": geom.component_id[0],
            "cp_panel": outlet.cp[0].to(torch.float32),
            "u_e_panel": outlet.u_e[0].to(torch.float32),
            "tap_face_idx": torch.tensor([[1]], dtype=torch.long),
            "tap_weights": torch.ones((1, 1), dtype=torch.float32),
            "tap_cp": torch.tensor([tap_val], dtype=torch.float32),
            "tap_mask": torch.tensor([True], dtype=torch.bool),
        }

    r1 = _make_tap_rec(-0.42)
    r2 = _make_tap_rec(-1.15)
    b1 = _collate_cases([PrecomputedAeroDataset([r1])[0]])
    b2 = _collate_cases([PrecomputedAeroDataset([r2])[0]])

    assert int(b1["targets"]["tap_mask"].sum()) == 1
    assert int(b1["targets"]["has_surface_cp"].sum()) == 0
    assert int(b1["targets"]["has_surface_cf"].sum()) == 0
    assert int(b1["targets"]["integral_mask"].sum()) == 0

    torch.manual_seed(0)
    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=16, edge_width=8, heads=2, layers=1, slices=(4,))
    model = HybridAeroModel(corr)
    sensors = VirtualSensorSuite()

    def _loss_and_grad(batch: dict) -> tuple[float, torch.Tensor]:
        model.zero_grad()
        out = model(batch["geom"], batch["alpha_deg"], batch["mach"], batch["reynolds"], panel_outlet=batch["outlet"])
        sens = sensors.evaluate(out["cp"], out["cf"], batch["geom"], batch["alpha_deg"], batch["targets"])
        assert sens["active"]["taps"] is True and sens["counts"]["taps"] == 1
        assert sens["active"]["surface_cp"] is False and sens["active"]["integral"] is False
        loss = sens["losses"]["taps"]
        loss.backward()
        grad_vec = torch.cat([p.grad.detach().reshape(-1) for p in corr.parameters() if p.grad is not None])
        return float(loss.detach()), grad_vec

    l1, g1 = _loss_and_grad(b1)
    l2, g2 = _loss_and_grad(b2)
    assert l1 != l2
    assert float((g1 - g2).abs().max()) > 1e-6

    # Mutating masked-out dummy fields must NOT change loss or gradients.
    b1_mut = {**b1, "targets": {**b1["targets"], "surface_cp": b1["targets"]["surface_cp"] + 99.0, "integral_loads": b1["targets"]["integral_loads"] + 50.0}}
    l1_m, g1_m = _loss_and_grad(b1_mut)
    assert abs(l1 - l1_m) < 1e-12 and float((g1 - g1_m).abs().max()) < 1e-12

    # Simulated taps_only must use identical fixed tap indices across conditions of the same geometry.
    n_f = len(mesh.faces)
    dense_a = {**r1, "case_name": "da", "alpha_deg": 2.0, "cp_rans": torch.zeros(n_f)}
    dense_b = {**r1, "case_name": "db", "alpha_deg": 8.0, "cp_rans": torch.zeros(n_f)}
    dense_a.pop("tap_cp"); dense_a.pop("tap_face_idx")
    dense_b.pop("tap_cp"); dense_b.pop("tap_face_idx")
    ds_sim = PrecomputedAeroDataset([dense_a, dense_b], taps_only_geoms={"wing_0"}, n_taps=8, seed=7)
    assert np.array_equal(ds_sim[0]["tap_idx"], ds_sim[1]["tap_idx"])

    # evaluate_model on taps-only must report None (not 0.0) for missing loads/surface and fail-closed on score.
    loader = DataLoader(PrecomputedAeroDataset([r1]), batch_size=1, collate_fn=_collate_cases)
    ev = evaluate_model(model, loader, sensors, torch.device("cpu"), return_per_case=True)
    assert ev["CL_mae"] is None and ev["CD_counts_mae"] is None and ev["Cp_rmse"] is None
    assert ev["taps_rmse"] is not None and ev["valid_counts"]["taps"] == 1
    assert "CL_mae" in ev["missing_reasons"]
    assert ev["per_case"][0]["CL_err"] is None and ev["per_case"][0]["tap_cp_rmse"] is not None
    with pytest.raises(ValueError, match="required validation metrics are missing"):
        composite_aero_score(ev)


def test_p0_4_constraint_violations_batch_invariance_and_ckpt_restore():
    """Unevaluated constraints must be None (not 0.0), and sample-weighted evaluation must be batch-size invariant."""
    wing = _wing_4x4()
    mesh = build_panel_mesh(wing.xyz, wing.faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    _, _, geom, outlet = solve_exact_panel_outlet(mesh, 4.0, mach=0.2, wake_mode="fixed")
    n_f = len(mesh.faces)

    recs = []
    for i in range(5):
        recs.append(
            {
                "geom_name": f"g{i}",
                "case_name": f"c{i}",
                "alpha_deg": 2.0 + 1.5 * i,
                "mach": 0.2 + 0.03 * i,
                "reynolds": 2e6,
                "xyz": torch.tensor(mesh.xyz, dtype=torch.float32),
                "faces": torch.tensor(mesh.faces, dtype=torch.int64),
                "neighbors": geom.neighbors[0],
                "neighbor_mask": geom.neighbor_mask[0],
                "component_id": geom.component_id[0],
                "cp_panel": outlet.cp[0].to(torch.float32),
                "u_e_panel": outlet.u_e[0].to(torch.float32),
                "cp_rans": (outlet.cp[0] + 0.05 * (i + 1)).to(torch.float32),
                "cf_rans": torch.full((n_f, 3), 0.002 * (i + 1), dtype=torch.float32),
                "loads_rans": torch.tensor([0.3 + 0.05 * i, 0.02 + 0.002 * i, -0.05], dtype=torch.float32),
            }
        )

    torch.manual_seed(1)
    corr = AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,))
    model = HybridAeroModel(corr).eval()
    sensors = VirtualSensorSuite()
    al = AphynityAugmentedLagrangian(tolerances={"surface_cp": 1e-4, "surface_cf": 1e-4, "integral": 1e-4})

    # 1. Without al -> None (never 0.0).
    loader_full = DataLoader(PrecomputedAeroDataset(recs), batch_size=5, shuffle=False, collate_fn=_collate_cases)
    ev_no_al = evaluate_model(model, loader_full, sensors, torch.device("cpu"), al=None)
    assert ev_no_al["constraint_violations"] is None
    assert ev_no_al["max_constraint_violation"] is None
    assert ev_no_al["constraint_status"] == "not_evaluated_no_tolerances"

    # 2. Restored AL reports real positive violations and is invariant across batch sizes 1, 2, 3, 5 and order!
    al_restored = restore_al_from_ckpt({"al_state": al.state_dict()})
    assert al_restored is not None
    ref = evaluate_model(model, loader_full, sensors, torch.device("cpu"), al=al_restored)
    assert ref["constraint_status"] == "evaluated"
    assert ref["max_constraint_violation"] is not None and ref["max_constraint_violation"] > 0.0

    for bsz, order in ((1, [0, 1, 2, 3, 4]), (2, [4, 2, 0, 3, 1]), (3, [2, 4, 1, 0, 3])):
        sub_recs = [recs[idx] for idx in order]
        ld = DataLoader(PrecomputedAeroDataset(sub_recs), batch_size=bsz, shuffle=False, collate_fn=_collate_cases)
        cur = evaluate_model(model, ld, sensors, torch.device("cpu"), al=al_restored)
        assert abs(cur["mean_h1"] - ref["mean_h1"]) < 1e-6
        assert abs(cur["max_constraint_violation"] - ref["max_constraint_violation"]) < 1e-6
        for k, v in ref["sensor_losses"].items():
            assert abs(cur["sensor_losses"][k] - v) < 1e-6


def test_p0_5_multi_wing_components_isolated_vertices_and_trust_monitor_isolation(tmp_path: Path):
    """Multi-wing bridge/diff/cached paths must share component_id; unreferenced vertices rejected; fast monitor isolated."""
    wing = _wing_4x4()
    mesh = combine_wings([wing, wing], origins=[(0.0, 0.0, 0.0), (2.0, 0.0, 0.5)])
    _, state, geom_ord, outlet_ord = solve_exact_panel_outlet(mesh, 4.0, mach=0.2, wake_mode="fixed")
    comp = face_connected_components(geom_ord.neighbors[0], geom_ord.neighbor_mask[0])
    assert int(comp.max()) == 1

    # Ordinary online bridge matches explicit component_id identically.
    d_ord = build_derived_features(geom_ord, outlet_ord, 4.0, 0.2, 2e6)
    l_ord = integrate_surface_loads(outlet_ord.cp, d_ord.cf_base, geom_ord, 4.0)
    g_exp = replace(geom_ord, component_id=comp[None])
    d_exp = build_derived_features(g_exp, outlet_ord, 4.0, 0.2, 2e6)
    l_exp = integrate_surface_loads(outlet_ord.cp, d_exp.cf_base, g_exp, 4.0)
    assert abs(float(d_ord.re_x[0, comp == 1].median()) - float(d_exp.re_x[0, comp == 1].median())) < 1e-9
    assert abs(float(l_ord["CD_friction"][0]) - float(l_exp["CD_friction"][0])) < 1e-12

    # Differentiable exact bridge also preserves component_id identically.
    xyz_t = torch.tensor(mesh.xyz, dtype=torch.float64, requires_grad=True)
    geom_diff, outlet_diff, _ = differentiable_exact_panel_outlet(mesh, xyz_t, 4.0, mach=0.2, wake_mode="fixed")
    assert torch.equal(geom_diff.component_id[0], comp)
    d_diff = build_derived_features(geom_diff, outlet_diff, 4.0, 0.2, 2e6)
    assert abs(float(d_diff.re_x[0, comp == 1].median().detach()) - float(d_exp.re_x[0, comp == 1].median())) < 1e-6

    # Isolated unreferenced vertex: build_panel_mesh fails closed; precompute_cases compacts and keeps VJP aligned.
    xyz_iso = np.vstack([wing.xyz, np.array([[9.0, 9.0, 9.0]])])
    with pytest.raises(ValueError, match="unreferenced vertices"):
        build_panel_mesh(xyz_iso, wing.faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    x_c, f_c, used = compact_surface_mesh(xyz_iso, wing.faces)
    assert x_c.shape == wing.xyz.shape and len(used) == len(wing.xyz)
    spec_iso = AeroCaseSpec(
        dataset="iso",
        split="train",
        case_name="c_iso",
        geom_name="g_iso",
        alpha_deg=4.0,
        mach=0.2,
        reynolds=2e6,
        mesh_loader=lambda: (xyz_iso, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        loads_rans=(0.3, 0.02, -0.05),
    )
    precompute_cases(
        [spec_iso], tmp_path / "iso_pre", "train", dataset_config={"iso": True}, device="cpu", wake_mode="fixed", compute_vjp=True
    )
    iso_recs = _load_shards(tmp_path / "iso_pre/shards/train")
    nv = int((wing.xyz[:, 1] >= 0).sum())
    assert iso_recs[0]["xyz"].shape[0] == nv
    assert tuple(iso_recs[0]["load_grad_xyz"].shape) == (3, nv, 3)

    # Fast mode must NEVER silently borrow the Exact trust monitor when fast_trust_monitor is unfitted.
    corr = AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,))
    surr = PanelSurrogateNet(width=16, heads=2, layers=1, slices=(4,), use_local_k3=False)
    hyb = HybridAeroModel(corr, panel_surrogate=surr).eval()
    hyb.trust_monitor.fit(torch.randn(16, hyb.trust_monitor.feature_dim))
    assert bool(hyb.trust_monitor.fitted) and not bool(hyb.fast_trust_monitor.fitted)

    g32 = replace(
        geom_ord,
        centers=geom_ord.centers.float(),
        normals=geom_ord.normals.float(),
        areas=geom_ord.areas.float(),
        ref_area=geom_ord.ref_area.float(),
        ref_chord=geom_ord.ref_chord.float(),
        ref_length=geom_ord.ref_length.float(),
        ref_point=geom_ord.ref_point.float(),
    )
    out_fast = hyb(g32, 4.0, 0.2, 2e6, panel_outlet=None)
    assert out_fast["guards"]["trust_monitor_calibrated"] is False
    assert out_fast["guards"]["trust_monitor_source"] == "uncalibrated_fast"
    assert "ood_warning" not in out_fast["guards"]

    out_exact = hyb(g32, 4.0, 0.2, 2e6, panel_outlet=replace(outlet_ord, cp=outlet_ord.cp.float(), u_e=outlet_ord.u_e.float()))
    assert out_exact["guards"]["trust_monitor_calibrated"] is True
    assert out_exact["guards"]["trust_monitor_source"] == "exact"
    assert "ood_warning" in out_exact["guards"]


def test_audit_windows_path_parsing_and_teacher_mismatch_guard(tmp_path: Path):
    """Windows drive-letter paths must parse cleanly and surrogate-teacher hash mismatches must be caught."""
    e_dir = _parse_spec_to_entry(r"route_a=direct:D:\3D\Projects\panel\models\best.pt")
    assert e_dir == {"name": "route_a", "kind": "direct", "ckpt": r"D:\3D\Projects\panel\models\best.pt"}

    e_fast = _parse_spec_to_entry(r"d1=fast:D:\a\surr.pt:C:\b\corr.pt")
    assert e_fast == {
        "name": "d1",
        "kind": "fast",
        "surrogate_ckpt": r"D:\a\surr.pt",
        "correction_ckpt": r"C:\b\corr.pt",
    }

    # Verify parent_ckpt_sha256 mismatch is caught by _load_model_entry.
    corr = AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,))
    surr = PanelSurrogateNet(width=16, heads=2, layers=1, slices=(4,), use_local_k3=False)
    cp = tmp_path / "corr.pt"
    sp = tmp_path / "surr.pt"
    torch.save({"model_config": corr.config, "correction_head": corr.state_dict()}, cp)
    torch.save(
        {
            "model_config": surr.config,
            "panel_surrogate": surr.state_dict(),
            "parent_ckpt_sha256": "deadbeef" * 8,
        },
        sp,
    )
    with pytest.raises(ValueError, match="trained against teacher sha256"):
        _load_model_entry(
            {"name": "d1", "kind": "fast", "surrogate_ckpt": str(sp), "correction_ckpt": str(cp)},
            torch.device("cpu"),
            verify_teacher=True,
        )

    # Verify append-only final test evaluator refuses overwriting an existing report and writes ledger.
    import subprocess
    import sys

    wing = _wing_4x4()
    spec = AeroCaseSpec(
        dataset="probe",
        split="test",
        case_name="t0",
        geom_name="gt0",
        alpha_deg=4.0,
        mach=0.2,
        reynolds=2e6,
        mesh_loader=lambda: (wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        loads_rans=(0.3, 0.02, -0.05),
    )
    pre_t = tmp_path / "pre_eval"
    precompute_cases([spec], pre_t, "test", dataset_config={"t": 1}, device="cpu", wake_mode="fixed")
    out_eval = tmp_path / "eval_out"
    al = AphynityAugmentedLagrangian(tolerances={"integral": 1e-4})
    torch.save({"model_config": corr.config, "correction_head": corr.state_dict(), "al_state": al.state_dict()}, cp)
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps([{"name": "physics", "kind": "physics"}, {"name": "route_c", "kind": "exact", "ckpt": str(cp)}]),
        encoding="utf-8",
    )
    cmd = [
        sys.executable, "-m", "tools.neural.eval_final_test",
        "--precomputed", str(pre_t),
        "--model-manifest", str(manifest_p),
        "--out-dir", str(out_eval),
        "--run-label", "r1",
        "--reason", "unit_test",
        "--device", "cpu",
    ]
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    rep = json.loads((out_eval / "final_eval_test_r1.json").read_text(encoding="utf-8"))
    assert rep["evaluations_l1_intersection"]["route_c"]["constraint_status"] == "evaluated"
    assert rep["evaluations_l1_intersection"]["route_c"]["max_constraint_violation"] is not None
    assert rep["evaluations_l1_intersection"]["physics"]["constraint_status"] == "not_evaluated_no_tolerances"
    assert rep["evaluations_l1_intersection"]["physics"]["max_constraint_violation"] is None
    assert (out_eval / "test_eval_ledger.jsonl").exists()
    # Second run with same --run-label MUST fail (refuses overwrite).
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.returncode != 0 and "Refusing to overwrite" in r2.stderr


def test_half_model_symmetry_transfer_copy_and_mixed_batch():
    """Explicit symmetry_factor=2.0 must survive collate, _to_device, _build_diff_geom, mixed batches, and evaluate_surrogate."""
    from tools.neural.train_surrogate import evaluate_surrogate
    from tools.neural.training_common import _build_diff_geom, _to_device
    from panel.universal_mesher import mesh_analytical_planform_universal
    from tools.neural.external_adapters import naca4_section

    y = np.linspace(0.0, 1.0, 61)
    xh, fh = mesh_analytical_planform_universal(
        y, np.zeros_like(y), np.ones_like(y), lambda u: naca4_section("0010", u),
        target_faces=400, half_model=True,
    )
    nbr_h, mask_h = face_neighbors_k3(fh, xh)
    tris_h = xh[fh]
    cp_h = (-6.0 * tris_h.mean(axis=1)[:, 2]).astype(np.float32)

    rec_h = {
        "geom_name": "rect_half",
        "xyz": torch.tensor(xh, dtype=torch.float32),
        "faces": torch.tensor(fh, dtype=torch.int64),
        "neighbors": nbr_h,
        "neighbor_mask": mask_h,
        "cp_panel": torch.tensor(cp_h, dtype=torch.float32),
        "u_e_panel": torch.zeros((len(fh), 3), dtype=torch.float32),
        "alpha_deg": 5.0,
        "mach": 0.25,
        "reynolds": 2e6,
        "ref_area": 2.0,
        "ref_chord": 1.0,
        "ref_point": (0.25, 0.0, 0.0),
        "half_model": True,
    }
    # Build mirrored full wing record for mixed half/full batch test.
    xh_neg = xh.copy()
    xh_neg[:, 1] *= -1.0
    fh_neg = fh[:, [0, 2, 1]] + len(xh)
    xf = np.vstack([xh, xh_neg])
    ff = np.vstack([fh, fh_neg])
    nbr_f, mask_f = face_neighbors_k3(ff, xf)
    cp_f = (-6.0 * xf[ff].mean(axis=1)[:, 2]).astype(np.float32)
    rec_f = {
        **rec_h,
        "geom_name": "rect_full",
        "xyz": torch.tensor(xf, dtype=torch.float32),
        "faces": torch.tensor(ff, dtype=torch.int64),
        "neighbors": nbr_f,
        "neighbor_mask": mask_f,
        "cp_panel": torch.tensor(cp_f, dtype=torch.float32),
        "u_e_panel": torch.zeros((len(ff), 3), dtype=torch.float32),
        "half_model": False,
    }

    ds = PrecomputedAeroDataset([rec_h, rec_f])
    raw = _collate_cases([ds[0], ds[1]])
    moved = _to_device(raw, torch.device("cpu"))
    diff = _build_diff_geom(moved, moved["xyz"].detach().requires_grad_(True))

    assert raw["geom"].symmetry_factor.tolist() == pytest.approx([2.0, 1.0])
    assert moved["geom"].symmetry_factor.tolist() == pytest.approx([2.0, 1.0])
    assert diff.symmetry_factor.tolist() == pytest.approx([2.0, 1.0])

    # Pressure loads must agree across collate, _to_device, _build_diff_geom, and Fy must be strictly 0 on half-model.
    l_raw = integrate_surface_loads(raw["outlet"].cp, torch.zeros_like(raw["geom"].normals), raw["geom"], raw["alpha_deg"])
    l_mov = integrate_surface_loads(moved["outlet"].cp, torch.zeros_like(moved["geom"].normals), moved["geom"], moved["alpha_deg"])
    l_dif = integrate_surface_loads(moved["outlet"].cp, torch.zeros_like(diff.normals), diff, moved["alpha_deg"])
    assert torch.allclose(l_raw["loads"], l_mov["loads"], atol=1e-6)
    assert torch.allclose(l_raw["loads"], l_dif["loads"], atol=1e-6)
    assert abs(float(l_raw["force"][0, 1])) == 0.0
    assert abs(float(l_mov["force"][0, 1])) == 0.0
    assert abs(float(l_dif["force"][0, 1].detach())) == 0.0
    assert torch.allclose(l_raw["loads"][0], l_raw["loads"][1], atol=1e-5)

    # Perfect-copy surrogate must yield zero load error across has_vjp False, True, and mixed.
    for vjp_flags in ([False, False], [True, True], [True, False]):
        b = _collate_cases([ds[0], ds[1]])
        b["has_vjp"] = torch.tensor(vjp_flags, dtype=torch.bool)
        b["load_grad_xyz"] = torch.zeros((2, 3, b["xyz"].shape[1], 3), dtype=torch.float32)

        class _Copy(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return b["outlet"]

        ev = evaluate_surrogate(_Copy(), [b], torch.device("cpu"))
        assert ev["cp_rmse"] == pytest.approx(0.0, abs=1e-7)
        assert ev["u_e_rmse"] == pytest.approx(0.0, abs=1e-7)
        assert ev["CL_mae"] == pytest.approx(0.0, abs=1e-7)
        assert ev["CDp_counts_mae"] == pytest.approx(0.0, abs=1e-5)
        assert ev["CMy_mae"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("nodal", [True, False])
def test_crossing_rans_wall_matches_manual_positive_cut(nodal):
    from panel.neural import project_surface_rans_to_panel
    from tools.neural.unified_db import mesh_face_geometry_np

    # The first source centroid is on the discarded side, but its tip is wet.
    # The last triangle has large pressure and must not enter load correction.
    xyz = np.array([[0., -2., 0.], [1., -2., 0.], [0., 1., 0.], [1., 1., 0.],
                    [0., -3., 0.]])
    f = np.array([[0, 1, 2], [1, 3, 2], [0, 4, 1]])
    xh = np.array([[0., 0., 0.], [1./3., 0., 0.], [0., 1., 0.],
                   [1., 0., 0.], [1., 1., 0.]])
    fh = np.array([[0, 1, 2], [3, 4, 2], [3, 2, 1]])

    def project(x, faces, values):
        centers, normals, areas = mesh_face_geometry_np(x, faces)
        pressure = 1. + x[:, 1]
        pressure[x[:, 1] < -2.] = 500.
        fields = dict(src_points=x, src_faces=faces, return_diagnostics=True, return_face_support=True)
        if nodal:
            fields.update(src_point_cp=pressure, src_point_cf=np.zeros_like(x))
            values = pressure[faces].mean(1)
        return project_surface_rans_to_panel(centers, normals, areas, values, np.zeros_like(centers),
                                             xh, fh, **fields)
    cp, cf, diag = project(xyz, f, [2., 1., 500.])
    ref_cp, ref_cf, _ = project(xh, fh, [2., 1., 1.])
    assert diag["crossing_triangles"] == 2
    assert diag["area_rel_diff"] < 1.e-10
    np.testing.assert_allclose(diag["surface_support"], 1.)
    np.testing.assert_allclose(cp, ref_cp, atol=1.e-6)
    np.testing.assert_allclose(cf, ref_cf, atol=1.e-6)


def test_dual_p1_unified_projection_provenance_and_half_raw_cfd():
    """audit_raw_surface_and_reproject must match Dual-P1 exactly, report fallback honestly, and integrate loads_proj independently."""
    from panel.neural import project_surface_rans_to_panel
    from panel.universal_mesher import mesh_analytical_planform_universal
    from tools.neural.external_adapters import naca4_section
    from tools.neural.unified_db import audit_raw_surface_and_reproject, mesh_face_geometry_np

    y = np.linspace(0.0, 1.0, 61)
    xs, fs = mesh_analytical_planform_universal(
        y, np.zeros_like(y), np.ones_like(y), lambda u: naca4_section("0010", u),
        target_faces=1200, half_model=True,
    )
    xd, fd = mesh_analytical_planform_universal(
        y, np.zeros_like(y), np.ones_like(y), lambda u: naca4_section("0010", u),
        target_faces=400, half_model=True,
    )
    c, n, a = mesh_face_geometry_np(xs, fs)
    p = (0.55 * np.sin(11.0 * xs[:, 0]) - 6.0 * xs[:, 2] + 0.2 * xs[:, 1] ** 2).astype(np.float64)
    cf = np.zeros_like(xs)
    raw = {
        "points": xs,
        "faces": fs,
        "cp": p,
        "cf": cf,
        "face_cp": p[fs].mean(axis=1),
        "face_cf": cf[fs].mean(axis=1),
        "face_normals": n,
        "face_areas": a,
        "face_centers": c,
    }
    kw = dict(k_nearest=12, normal_weight=0.15, preserve_loads=True, ref_point=(0.25, 0.0, 0.0))
    cp_dir, cf_dir, d_dir = project_surface_rans_to_panel(
        c, n, a, raw["face_cp"], raw["face_cf"], xd, fd,
        src_points=xs, src_faces=fs, src_point_cp=p, src_point_cf=cf,
        return_diagnostics=True, **kw,
    )
    cp_uni, cf_uni, d_uni, audit = audit_raw_surface_and_reproject(
        raw, xd, fd, alpha_deg=5.0, mach=0.25, reynolds=2e6, ref_area=2.0, ref_chord=1.0,
        loads_rans=(0.0, 0.0, 0.0), symmetry_expected=True, **kw,
    )
    assert d_dir["projection_method_actual"] == "dual_p1"
    assert d_uni["projection_method_actual"] == "dual_p1"
    assert d_uni["fallback_used"] is False
    assert np.allclose(cp_dir, cp_uni, atol=1e-12)
    assert np.allclose(cf_dir, cf_uni, atol=1e-12)
    assert audit["src_half_model"] is True
    assert audit["dst_half_model"] is True
    assert audit["src_symmetry_factor"] == pytest.approx(2.0)
    assert audit["dst_symmetry_factor"] == pytest.approx(2.0)
    assert audit["cy_raw"] == 0.0
    assert audit["cl_roll_raw"] == 0.0
    assert audit["projection_fallback_used"] is False

    # Omitting vertex fields must report explicit fallback to quadrature_7pt (never pretend dual_p1).
    raw_novtx = {k: v for k, v in raw.items() if k not in ("points", "faces", "cp", "cf")}
    _, _, d_fb, audit_fb = audit_raw_surface_and_reproject(
        raw_novtx, xd, fd, alpha_deg=5.0, mach=0.25, reynolds=2e6, ref_area=2.0, ref_chord=1.0,
        loads_rans=(0.0, 0.0, 0.0), symmetry_expected=True, **kw,
    )
    assert d_fb["projection_method_actual"] == "quadrature_7pt"
    assert d_fb["fallback_used"] is True
    assert audit_fb["projection_fallback_used"] is True
    assert "loads_proj" in audit_fb and audit_fb["loads_proj"] is not audit_fb["loads_vtk"]


def test_multicomponent_features_v3_isolation_vertical_fin_and_section_stats_reuse():
    """features_v3 must isolate stagnation/suction-peak/Re_s per component_id, handle vertical fins, and reuse section_stats."""
    from panel.neural import build_geometry_features
    from panel.universal_mesher import mesh_analytical_planform_universal
    from tools.neural.external_adapters import naca4_section
    from tools.neural.unified_db import mesh_face_geometry_np

    y = np.linspace(0.0, 1.0, 41)
    xh, fh = mesh_analytical_planform_universal(
        y, np.zeros_like(y), np.ones_like(y), lambda u: naca4_section("0010", u),
        target_faces=400, half_model=True,
    )
    c, _, _ = mesh_face_geometry_np(xh, fh)
    cp_pair = np.tile(-6.0 * c[:, 2], 2).astype(np.float32)

    results = []
    for dx in (1.5, 3.0):
        x2 = np.vstack([xh, xh + np.array([dx, 0.0, 0.0])])
        f2 = np.vstack([fh, fh + len(xh)])
        nbr2, mask2 = face_neighbors_k3(f2, x2)
        rec = {
            "geom_name": "tandem_pair",
            "xyz": torch.tensor(x2, dtype=torch.float32),
            "faces": torch.tensor(f2, dtype=torch.int64),
            "neighbors": nbr2,
            "neighbor_mask": mask2,
            "cp_panel": torch.tensor(cp_pair, dtype=torch.float32),
            "u_e_panel": torch.tensor(np.tile([1.0, 0.0, 0.0], (len(f2), 1)), dtype=torch.float32),
            "alpha_deg": 5.0,
            "mach": 0.25,
            "reynolds": 2e6,
            "ref_area": 4.0,
            "ref_chord": 1.0,
            "ref_point": (0.25, 0.0, 0.0),
            "half_model": True,
        }
        b = _collate_cases([PrecomputedAeroDataset([rec])[0]])
        g = b["geom"]
        assert int(g.component_id.unique().numel()) == 2
        gf_a, gc_a, _, _, sec_stats = build_geometry_features(
            g, 5.0, 0.25, 2e6, feature_version="v5", return_section_stats=True
        )
        d_reuse = build_derived_features(g, b["outlet"], 5.0, 0.25, 2e6, feature_version="v5", section_stats=sec_stats)
        d_fresh = build_derived_features(g, b["outlet"], 5.0, 0.25, 2e6, feature_version="v5")
        assert torch.allclose(d_reuse.phys_features, d_fresh.phys_features, atol=1e-7)
        assert torch.allclose(d_reuse.re_x, d_fresh.re_x, atol=1e-6)
        results.append(d_reuse)

    nf = len(fh)
    assert abs(float(results[0].re_x[0, :nf].median() - results[1].re_x[0, :nf].median())) < 1e-6
    assert abs(float(results[0].phys_features[0, :nf, 5].median() - results[1].phys_features[0, :nf, 5].median())) < 1e-6

    # Vertical fin component (swap y <-> z) must remain finite with non-degenerate section_stats.
    xv = xh[:, [0, 2, 1]].copy()
    xv[:, 1] += 0.05
    xv[:, 2] += 0.5
    fv = fh[:, [0, 2, 1]]
    nbr_v, mask_v = face_neighbors_k3(fv, xv)
    rec_v = {
        "geom_name": "vfin",
        "xyz": torch.tensor(xv, dtype=torch.float32),
        "faces": torch.tensor(fv, dtype=torch.int64),
        "neighbors": nbr_v,
        "neighbor_mask": mask_v,
        "cp_panel": torch.zeros(len(fv), dtype=torch.float32),
        "u_e_panel": torch.tensor(np.tile([1.0, 0.0, 0.0], (len(fv), 1)), dtype=torch.float32),
        "alpha_deg": 5.0,
        "mach": 0.25,
        "reynolds": 2e6,
        "ref_area": 2.0,
        "ref_chord": 1.0,
        "ref_point": (0.25, 0.0, 0.0),
        "half_model": True,
    }
    bv = _collate_cases([PrecomputedAeroDataset([rec_v])[0]])
    gv = bv["geom"]
    gf_v, _, _, _, st_v = build_geometry_features(gv, 5.0, 0.25, 2e6, feature_version="v5", return_section_stats=True)
    dv = build_derived_features(gv, bv["outlet"], 5.0, 0.25, 2e6, feature_version="v5", section_stats=st_v)
    assert bool(st_v["is_vert"].all())
    assert torch.isfinite(gf_v).all() and torch.isfinite(dv.phys_features).all()


def test_karman_tsien_cp_exact_zero_mach_textbook_and_monotonic():
    import math
    from panel.neural import karman_tsien_cp

    cp_grid = torch.linspace(-0.6, 0.8, 15, dtype=torch.float64).unsqueeze(0)
    # Exact identity at M = 0
    kt_m0 = karman_tsien_cp(cp_grid, torch.tensor([0.0], dtype=torch.float64))
    assert torch.allclose(kt_m0, cp_grid, atol=1e-15)

    # Matches textbook formula on attached subsonic range at M = 0.70
    m = 0.70
    beta = math.sqrt(1.0 - m * m)
    ref = cp_grid / (beta + (m * m / (1.0 + beta)) * 0.5 * cp_grid)
    kt_m70 = karman_tsien_cp(cp_grid, torch.tensor([m], dtype=torch.float64))
    assert float((kt_m70 - ref).abs().max().item()) < 1e-3

    # Strictly monotonic and pole-free even at extreme inviscid suction spike Cp0 = -500, M = 0.85
    cp_ext = torch.tensor([[-500.0, -50.0, -5.0, -1.0, 0.0, 0.5, 1.0]], dtype=torch.float64, requires_grad=True)
    kt_ext = karman_tsien_cp(cp_ext, torch.tensor([0.85], dtype=torch.float64))
    assert torch.isfinite(kt_ext).all()
    assert float(kt_ext[0, 0].item()) < -100.0
    (grad,) = torch.autograd.grad(kt_ext.sum(), cp_ext)
    assert bool((grad > 0.0).all().item())


def test_intrinsic_k3_edge_frame_roll_invariance():
    import math
    from panel.neural.backbones import precompute_k3_edge_geom
    from panel.neural.features import SurfaceGeometry

    # Construct a small 3-face patch strictly in y > 0 with known orthonormal tangent frame
    centers = torch.tensor([[[0.0, 2.0, 0.0], [0.1, 2.0, 0.0], [0.0, 2.1, 0.0]]], dtype=torch.float64)
    normals = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]], dtype=torch.float64)
    s1 = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
    t2 = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float64)
    areas = torch.ones((1, 3), dtype=torch.float64)
    nbr = torch.tensor([[[1, 2, 0], [0, 2, 1], [0, 1, 2]]], dtype=torch.long)
    nmask = torch.tensor([[[True, True, False], [True, True, False], [True, True, False]]])
    valid = torch.ones((1, 3), dtype=torch.bool)
    cp = torch.tensor([[-0.2, -0.1, -0.3]], dtype=torch.float64)

    g0 = SurfaceGeometry(
        centers=centers, normals=normals, areas=areas, neighbors=nbr, neighbor_mask=nmask,
        valid=valid, ref_area=torch.ones(1, dtype=torch.float64),
        ref_chord=torch.ones(1, dtype=torch.float64), ref_length=torch.ones(1, dtype=torch.float64),
        ref_point=torch.zeros((1, 3), dtype=torch.float64),
    )
    e0 = precompute_k3_edge_geom(g0, cp, include_normal_dot=True, s1_hat=s1, t2_hat=t2)

    # Rotate 35 deg around x-axis (dihedral/roll) keeping strictly y > 0
    th = math.radians(35.0)
    c, s = math.cos(th), math.sin(th)
    rot = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float64)
    g1 = SurfaceGeometry(
        centers=centers @ rot.T, normals=normals @ rot.T, areas=areas, neighbors=nbr, neighbor_mask=nmask,
        valid=valid, ref_area=torch.ones(1, dtype=torch.float64),
        ref_chord=torch.ones(1, dtype=torch.float64), ref_length=torch.ones(1, dtype=torch.float64),
        ref_point=torch.zeros((1, 3), dtype=torch.float64),
    )
    e1 = precompute_k3_edge_geom(g1, cp, include_normal_dot=True, s1_hat=s1 @ rot.T, t2_hat=t2 @ rot.T)
    torch.testing.assert_close(e0, e1, atol=1e-12, rtol=1e-12)


def test_transfer_surrogate_trunk_preserves_zero_epoch0_and_blocks_cross_fold():
    from panel.neural import (
        AphynityCorrectionNet,
        PanelOutlet,
        PanelSurrogateNet,
        build_derived_features,
        transfer_surrogate_trunk_to_correction,
    )
    from panel.neural.features import SurfaceGeometry, feature_dims
    from tools.neural.training_common import assert_cv_ckpt_compatible

    geom_dim, _, _ = feature_dims("v5")
    surr = PanelSurrogateNet(width=32, heads=4, layers=2, slices=(8, 4), edge_width=16, use_local_k3=True, include_normal_dot=True, k3_hops=2)
    with torch.no_grad():
        surr.in_mean.fill_(0.25)
        surr.in_std.fill_(1.5)
    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=32, heads=4, layers=2, slices=(8, 4), edge_width=16, include_normal_dot=True, k3_hops=2)
    summary = transfer_surrogate_trunk_to_correction(corr, surr.state_dict(), surr.config)
    assert summary["transferred_params"] > 0 and summary["k3_copied_blocks"] == 2
    assert summary["k3_copied_normal_dot"] is True
    torch.testing.assert_close(corr.in_mean[:geom_dim], surr.in_mean[:geom_dim])
    torch.testing.assert_close(corr.in_std[:geom_dim], surr.in_std[:geom_dim])

    centers = torch.tensor([[[0.0, 0.2, 0.0], [0.5, 0.2, 0.0], [0.25, 0.6, 0.0]]])
    normals = torch.tensor([[[0.0, 0.0, 1.0]]]).expand(1, 3, 3).clone()
    g = SurfaceGeometry(
        centers=centers, normals=normals, areas=torch.ones((1, 3)),
        neighbors=torch.tensor([[[1, 2, 0], [0, 2, 1], [0, 1, 2]]], dtype=torch.long),
        neighbor_mask=torch.ones((1, 3, 3), dtype=torch.bool),
        valid=torch.ones((1, 3), dtype=torch.bool),
        ref_area=torch.ones(1), ref_chord=torch.ones(1), ref_length=torch.ones(1),
        ref_point=torch.zeros((1, 3)),
    )
    out_p = PanelOutlet(cp=torch.tensor([[-0.3, -0.1, -0.2]]), u_e=torch.tensor([[[1.1, 0.0, 0.0], [1.0, 0.0, 0.0], [1.05, 0.0, 0.0]]]))
    derived = build_derived_features(g, out_p, 4.0, 0.3, 2e6, feature_version="v5")
    dcp, dcf = corr(g, derived)
    assert torch.all(dcp == 0.0) and torch.all(dcf == 0.0)

    with pytest.raises(ValueError, match="Cross-fold leakage"):
        assert_cv_ckpt_compatible(
            {"wake_mode": "fixed", "cv_mode": "one_fold_split", "cv_fold": 1, "split_hash": "aaa"},
            expected_cv_mode="one_fold_split",
            expected_fold=0,
            expected_split_hash="bbb",
        )

