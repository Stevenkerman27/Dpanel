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
        mesh_loader=lambda: (wing.xyz, wing.faces),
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

    # 2. Normal converged fixed-wake control passes cleanly.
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
        mesh_loader=lambda: (wing.xyz, wing.faces),
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        loads_rans=(0.3, 0.02, -0.05),
    )
    out_dir = tmp_path / "pre"
    opts = dict(dataset_config={"k": "v"}, device="cpu", wake_mode="fixed", max_nfev=160)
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
    fp = mesh_export_fingerprint(dummy_vsp, tess_w=25, sect_tess_u=(1, 6, 2, 10), out_cluster=0.25)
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
        mesh_loader=lambda: (xyz_iso, wing.faces),
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        loads_rans=(0.3, 0.02, -0.05),
    )
    precompute_cases(
        [spec_iso], tmp_path / "iso_pre", "train", dataset_config={"iso": True}, device="cpu", wake_mode="fixed", compute_vjp=True
    )
    iso_recs = _load_shards(tmp_path / "iso_pre/shards/train")
    assert iso_recs[0]["xyz"].shape[0] == len(wing.xyz)
    assert tuple(iso_recs[0]["load_grad_xyz"].shape) == (3, len(wing.xyz), 3)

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
        mesh_loader=lambda: (wing.xyz, wing.faces),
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
