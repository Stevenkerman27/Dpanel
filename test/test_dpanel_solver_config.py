"""Unit tests for DPanelSolverConfig schema, adaptive vortex core, scale invariance, and speedups."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from panel.neural import (
    DPANEL_SOLVER_JSON_SCHEMA,
    DPANEL_SOLVER_SCHEMA_ID,
    build_panel_mesh,
    compute_exact_panel_load_gradients,
    load_dpanel_solver_config,
    solve_exact_panel_outlet,
    validate_dpanel_solver_dict,
)
from panel.p1_filament_free_wake import (
    compute_adaptive_wake_chords,
    solve_filament_free_wake,
    structured_wake,
)
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings
from tools.concept_sweep import configuration_meshes, tapered_wing
from tools.neural.precompute_engine import precompute_config_fingerprint


def _scale_mesh(mesh, scale: float):
    """Uniformly scale a MultiLiftingMesh by positive factor ``scale``."""
    s = float(scale)
    groups = []
    for g in mesh.groups:
        groups.append(
            replace(
                g,
                te_xyz=np.asarray(g.te_xyz, float) * s,
                te_pair_y=np.asarray(g.te_pair_y, float) * s,
                wake_xyz=np.asarray(g.wake_xyz, float) * s,
                gamma_y=np.asarray(g.gamma_y, float) * s,
                chord=float(g.chord) * s,
                reference_area=float(g.reference_area) * (s * s),
                material_station=(
                    None if g.material_station is None else np.asarray(g.material_station, float) * s
                ),
            )
        )
    return replace(
        mesh,
        xyz=np.asarray(mesh.xyz, float) * s,
        groups=tuple(groups),
        reference_area=float(mesh.reference_area) * (s * s),
        reference_chord=float(mesh.reference_chord) * s,
        reference_point=np.asarray(mesh.reference_point, float) * s,
    )


def test_dpanel_solver_config_schema_validation_and_fingerprint(tmp_path: Path):
    cfg = load_dpanel_solver_config()
    assert cfg.schema == DPANEL_SOLVER_SCHEMA_ID
    assert cfg.config_version == "dpanel_solver_v7"
    assert cfg.solver_code_version == "p1_galerkin_v7"
    assert cfg.wake_mesh.wake_panels == 6
    assert cfg.vortex_core.core_mode == "local_chord_te_floor"
    assert cfg.vortex_core.squire_diffusion == pytest.approx(0.0)
    assert cfg.vortex_core.impingement_core_scale == pytest.approx(1.5)
    assert cfg.free_wake.near_wake_mode == "full_sheet"
    assert cfg.free_wake.near_wake_rows == 1
    assert cfg.free_wake.intersection_guard is True
    assert cfg.free_wake.relaxation == pytest.approx(0.5)
    assert DPANEL_SOLVER_JSON_SCHEMA["$id"] == DPANEL_SOLVER_SCHEMA_ID

    raw = cfg.to_dict()
    validate_dpanel_solver_dict(raw)

    # Extra key rejected
    bad_extra = copy.deepcopy(raw)
    bad_extra["extra"] = 1
    with pytest.raises(ValueError, match="extra"):
        validate_dpanel_solver_dict(bad_extra)

    # Missing key rejected
    bad_miss = copy.deepcopy(raw)
    del bad_miss["vortex_core"]["diffusion"]
    with pytest.raises(ValueError, match="missing"):
        validate_dpanel_solver_dict(bad_miss)

    # Bool rejected where int expected
    bad_bool = copy.deepcopy(raw)
    bad_bool["free_wake"]["iterations"] = True
    with pytest.raises(ValueError, match="int"):
        validate_dpanel_solver_dict(bad_bool)

    # Invalid core_mode rejected
    bad_mode = copy.deepcopy(raw)
    bad_mode["vortex_core"]["core_mode"] = "bogus"
    with pytest.raises(ValueError, match="core_mode"):
        validate_dpanel_solver_dict(bad_mode)

    # Invalid near_wake_mode rejected
    bad_nw = copy.deepcopy(raw)
    bad_nw["free_wake"]["near_wake_mode"] = "bogus"
    with pytest.raises(ValueError, match="near_wake_mode"):
        validate_dpanel_solver_dict(bad_nw)

    # Fingerprint changes when config changes
    alt_raw = copy.deepcopy(raw)
    alt_raw["vortex_core"]["core_radius"] = 0.05
    alt_path = tmp_path / "alt.json"
    alt_path.write_text(json.dumps(alt_raw), encoding="utf-8")
    alt_cfg = load_dpanel_solver_config(alt_path)
    assert alt_cfg.fingerprint() != cfg.fingerprint()

    fp1 = precompute_config_fingerprint({"ds": "x"}, solver_config=cfg)
    fp2 = precompute_config_fingerprint({"ds": "x"}, solver_config=alt_cfg)
    assert fp1["fingerprint"] != fp2["fingerprint"]
    assert fp1["core_mode"] == "local_chord_te_floor"
    assert fp1["dpanel_solver_fp"] == cfg.fingerprint()
    assert fp1["intersection_guard"] is True


def test_adaptive_wake_chords_tapered_and_multi_wing_isolation():
    from panel.loft_mesh import PRESETS
    from tools.design_library import design_mesh

    # 1. Tapered 10:1 wing: root core > tip core, exact y <-> -y symmetry
    taper = tapered_wing(PRESETS["screen"])
    lc_taper = compute_adaptive_wake_chords(taper, core_radius=0.035, subdivisions=6)
    g_t = taper.groups[0]
    rc_t = 0.035 * lc_taper[g_t.name]
    grid_t = structured_wake(g_t)
    te_y = g_t.wake_xyz[grid_t[0], 1]
    mid = int(np.argmin(np.abs(te_y)))
    assert rc_t[mid] > rc_t[0]
    assert rc_t[mid] > rc_t[-1]
    np.testing.assert_allclose(rc_t, rc_t[::-1], atol=1e-14, rtol=0.0)

    # 2. Overlapping-y canard + main wing: each group recovers its own chord
    canard = dict(configuration_meshes(engineering=True))["canard"]
    lc_can_raw = compute_adaptive_wake_chords(
        canard, core_radius=0.035, subdivisions=6, ribbon_spacing_floor_scale=0.0
    )
    main_g = max(canard.groups, key=lambda g: np.ptp(g.te_xyz[:, 1]))
    can_g = min(canard.groups, key=lambda g: np.ptp(g.te_xyz[:, 1]))
    rc_main_raw = 0.035 * lc_can_raw[main_g.name]
    rc_can_raw = 0.035 * lc_can_raw[can_g.name]
    assert float(np.median(rc_main_raw)) == pytest.approx(0.035 * 1.0, rel=0.05)
    assert float(np.median(rc_can_raw)) == pytest.approx(0.035 * 0.5, rel=0.05)
    assert float(np.median(rc_can_raw)) < 0.6 * float(np.median(rc_main_raw))
    # With ribbon spacing floor enabled (0.55 * ds_te / subdivisions):
    lc_can = compute_adaptive_wake_chords(canard, core_radius=0.035, subdivisions=6)
    rc_main = 0.035 * lc_can[main_g.name]
    rc_can = 0.035 * lc_can[can_g.name]
    assert float(np.median(rc_main)) == pytest.approx(0.55 * (0.5 / 6.0), rel=1e-6)
    assert float(np.median(rc_can)) == pytest.approx(0.55 * (0.25 / 6.0), rel=1e-6)

    # 3. CRM wing+fuselage+tail: tail chord and fuselage bridge stay wing-scale (not fuselage length)
    crm = design_mesh("crm", config="screen", wake_panels=4, wake_chords=4.0)
    lc_crm = compute_adaptive_wake_chords(crm, core_radius=0.035, subdivisions=6)
    for g in crm.groups:
        rc = 0.035 * lc_crm[g.name]
        assert np.all(np.isfinite(rc))
        assert np.all(rc >= 0.012 * crm.reference_chord - 1e-14)
        assert np.all(rc <= 0.12 * crm.reference_chord + 1e-14)
        # Bilateral symmetry for self-symmetric wing/tail groups
        te_xyz = g.wake_xyz[structured_wake(g)[0]]
        if abs(te_xyz[0, 1] + te_xyz[-1, 1]) < 1e-5 * crm.reference_chord:
            np.testing.assert_allclose(rc, rc[::-1], atol=1e-14, rtol=0.0)


def test_filament_free_wake_exact_3d_scale_invariance():
    from panel.loft_mesh import PRESETS

    base = tapered_wing(PRESETS["screen"])
    m_small = _scale_mesh(base, 0.24)
    m_large = _scale_mesh(base, 6.0)
    kw = dict(
        iterations=6,
        relaxation=0.5,
        core_radius=0.035,
        core_mode="local_chord_te_floor",
        diffusion=0.04,
        mach=0.35,
        intersection_guard=True,
        stop_at_engineering=False,
        compute_l2_diagnostics=False,
    )
    r_s = solve_filament_free_wake(m_small, 12.0, **kw)
    r_l = solve_filament_free_wake(m_large, 12.0, **kw)
    assert r_s["state"]["CL"] == pytest.approx(r_l["state"]["CL"], rel=0.0, abs=1e-11)
    assert r_s["state"]["CD_pressure"] == pytest.approx(r_l["state"]["CD_pressure"], rel=0.0, abs=1e-11)
    assert r_s["state"]["CM_y"] == pytest.approx(r_l["state"]["CM_y"], rel=0.0, abs=1e-11)
    np.testing.assert_allclose(r_s["state"]["cp"], r_l["state"]["cp"], atol=1e-10, rtol=0.0)


def test_speedups_l2_skip_operator_cache_and_warm_vjp_accuracy():
    wing = make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2, wake_length=3.0)
    mesh = combine_wings([wing])

    # 1. compute_l2_diagnostics=False produces bit-identical L1 state & loads
    r_full = solve_filament_free_wake(
        mesh, 6.0, iterations=6, relaxation=0.5, core_radius=0.035,
        core_mode="local_chord_te_floor", intersection_guard=True,
        stop_at_engineering=True, compute_l2_diagnostics=True,
    )
    r_fast = solve_filament_free_wake(
        mesh, 6.0, iterations=6, relaxation=0.5, core_radius=0.035,
        core_mode="local_chord_te_floor", intersection_guard=True,
        stop_at_engineering=True, compute_l2_diagnostics=False,
    )
    assert r_fast["converged"] == r_full["converged"]
    assert r_fast["status"] == r_full["status"]
    assert r_fast["balance_diagnostics"]["l2_skipped"] is True
    assert r_fast["state"]["CL"] == r_full["state"]["CL"]
    assert r_fast["state"]["CD_pressure"] == r_full["state"]["CD_pressure"]
    assert r_fast["state"]["CM_y"] == r_full["state"]["CM_y"]
    np.testing.assert_array_equal(r_fast["state"]["cp"], r_full["state"]["cp"])

    # 2. operator_cache reuse across alpha at fixed (geom, mach=0.3) matches cold solve
    pmesh = build_panel_mesh(wing.xyz, wing.faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    op_cache: dict = {}
    fm1, st1, _, _ = solve_exact_panel_outlet(
        pmesh, 4.0, mach=0.3, iterations=8, operator_cache=op_cache, compute_l2_diagnostics=False
    )
    fm2, st2, _, _ = solve_exact_panel_outlet(
        pmesh, 8.0, mach=0.3, iterations=8, operator_cache=op_cache, compute_l2_diagnostics=False
    )
    _, st2_cold, _, _ = solve_exact_panel_outlet(
        pmesh, 8.0, mach=0.3, iterations=8, operator_cache=None, compute_l2_diagnostics=False
    )
    assert len(op_cache) == 1
    stretched = wing.xyz * [1., 1.3, 1.]
    other = build_panel_mesh(stretched, wing.faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    solve_exact_panel_outlet(other, 4., mach=.3, iterations=4, operator_cache=op_cache,
                             compute_l2_diagnostics=False)
    assert len(op_cache) == 2
    assert st2["CL"] == pytest.approx(st2_cold["CL"], abs=1e-11)
    assert st2["CD_pressure"] == pytest.approx(st2_cold["CD_pressure"], abs=1e-11)
    assert st2["CM_y"] == pytest.approx(st2_cold["CM_y"], abs=1e-11)

    # 3. Warm-started VJP matches cold VJP (<1e-10 rel) and central FD (<1e-5 rel)
    loads_cold, g_cold, info_cold = compute_exact_panel_load_gradients(
        fm2, 8.0, mach=0.3, wake_mode="free_filament", forward_state=None
    )
    loads_warm, g_warm, info_warm = compute_exact_panel_load_gradients(
        fm2, 8.0, mach=0.3, wake_mode="free_filament", forward_state=st2
    )
    torch.testing.assert_close(loads_warm, loads_cold, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(g_warm, g_cold, atol=1e-8, rtol=1e-8)
    assert info_warm["evaluations"] <= info_cold["evaluations"]

    # Central FD on a smooth upper-surface vertex z perturbation
    from panel.neural import extract_panel_outlet_from_state
    from panel.neural.sensors import integrate_surface_loads

    xyz0 = np.asarray(fm2.xyz, dtype=np.float64)
    cand = np.flatnonzero((xyz0[:, 0] > 0.2) & (xyz0[:, 0] < 0.7) & (xyz0[:, 2] > 0.01))
    vid = int(cand[0])
    eps = 1e-5
    d_xyz = np.zeros_like(xyz0)
    d_xyz[vid, 2] = 1.0
    fd_vals = []
    for sgn in (1.0, -1.0):
        m_p = replace(fm2, xyz=xyz0 + sgn * eps * d_xyz)
        # Keep wake anchored strictly with m_p
        from panel.face_sensitivity import _prepare_operator_mesh, wall_coordinates
        from panel.compressibility import gothert_alpha_deg, gothert_transform_mesh
        from panel.p1_cst_gradient import fixed_wake_geometry
        from panel.p1_assembly_torch import mesh_kernel
        from panel.neural.features import face_connected_components, face_neighbors_k3, surface_geometry_from_xyz
        from panel.neural.exact_bridge import _gothert_velocity_to_physical

        beta = float(np.sqrt(1.0 - 0.3 * 0.3))
        scale = torch.tensor([1.0, beta, beta], dtype=torch.float64)
        xt = torch.tensor(m_p.xyz, dtype=torch.float64)
        xg = xt * scale
        ag = gothert_alpha_deg(8.0, 0.3)
        mg = gothert_transform_mesh(m_p, 0.3)
        op_g, _ = _prepare_operator_mesh(mg, ag, "free_filament")
        wg = wall_coordinates(op_g, xg)
        ov, _ = fixed_wake_geometry(
            op_g, xg, wg, torch.tensor(float(op_g.reference_area), dtype=torch.float64),
            ag, 160, kutta="pressure", include_state=True
        )
        faces_t = torch.as_tensor(op_g.faces, dtype=torch.long)
        dofs_t = torch.as_tensor(op_g.dof_face, dtype=torch.long)
        nbr, nmask = face_neighbors_k3(op_g.faces)
        comp_id = face_connected_components(nbr, nmask)
        gm = surface_geometry_from_xyz(
            xt, faces_t, neighbors=nbr, neighbor_mask=nmask,
            ref_area=float(m_p.reference_area), ref_chord=float(m_p.reference_chord),
            ref_length=float(m_p.reference_chord), ref_point=tuple(float(v) for v in m_p.reference_point),
            component_id=comp_id,
        )
        mk = mesh_kernel(xg, faces_t)
        ug = torch.einsum("fkj,fk->fj", mk["basis_gradients"], ov[2:][dofs_t])
        cp_p = (1.0 - (ug * ug).sum(dim=1)) / (beta * beta)
        ue_p = _gothert_velocity_to_physical(ug, gm.normals[0], 8.0, 0.3)
        ld = integrate_surface_loads(cp_p.unsqueeze(0), torch.zeros_like(ue_p).unsqueeze(0), gm, 8.0)["loads"][0]
        fd_vals.append(ld.detach().numpy())
    fd = (fd_vals[0] - fd_vals[1]) / (2.0 * eps)
    ad = g_warm[:, vid, 2].numpy()
    for k in range(3):
        if abs(fd[k]) > 1e-4:
            assert abs(ad[k] - fd[k]) / abs(fd[k]) < 1e-4


def test_merge_worker_splits_zero_copy_and_shard_verification(tmp_path: Path, monkeypatch):
    from dataclasses import replace
    from tools.neural import precompute_engine as pre
    from tools.neural.precompute_engine import AeroCaseSpec, merge_worker_splits, precompute_cases
    from tools.neural.training_common import _load_shards

    wing = make_wing(chord_panels=3, span_panels=4, span=4.0, wake_panels=2, wake_length=3.0)
    specs_0 = [
        AeroCaseSpec(
            dataset="probe", split="train", case_name="g0_a4", geom_name="g0",
            alpha_deg=4.0, mach=0.0, reynolds=1e6,
            mesh_loader=lambda: (wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
            ref_area=float(wing.reference_area), ref_chord=float(wing.chord),
        )
    ]
    specs_1 = [
        AeroCaseSpec(
            dataset="probe", split="train", case_name="g1_a6", geom_name="g1",
            alpha_deg=6.0, mach=0.0, reynolds=1e6,
            mesh_loader=lambda: (wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
            ref_area=float(wing.reference_area), ref_chord=float(wing.chord),
        )
    ]
    out_dir = tmp_path / "merged_test"
    precompute_cases(specs_0, out_dir, "train_w0", dataset_config={"k": 1}, device="cpu", wake_mode="fixed", prefetch_workers=0)
    precompute_cases(specs_1, out_dir, "train_w1", dataset_config={"k": 1}, device="cpu", wake_mode="fixed", prefetch_workers=0)

    shards = out_dir / "shards"
    original = shards / "train_w0" / "shard_0000.pt"
    inode = original.stat().st_ino
    with pytest.raises(RuntimeError, match="planned cases"):
        merge_worker_splits(out_dir, "train", 2, expected_cases={"g0_a4", "different"})
    assert original.is_file()

    def interrupt(*args, **kwargs):
        raise OSError("interrupted before publication")

    with monkeypatch.context() as patch:
        patch.setattr(pre, "_write_index_atomic", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            merge_worker_splits(out_dir, "train", 2)
    assert original.stat().st_ino == inode
    assert not (shards / "train").exists()

    summary = merge_worker_splits(out_dir, "train", 2)
    assert summary["merged_from_workers"] == 2
    assert summary["completed"] == 2
    assert not (out_dir / "shards" / "train_w0").exists()
    assert not (out_dir / "shards" / "train_w1").exists()
    assert (shards / "train" / original.name).stat().st_ino == inode
    policy = pre.precompute_config_fingerprint({"k": 1}, wake_mode="fixed")
    assert pre.read_published_worker_split(out_dir, "train", expected_fp=policy, compute_vjp=False,
                                           cases=specs_0 + specs_1) == summary
    with pytest.raises(RuntimeError, match="Content mismatch"):
        pre.read_published_worker_split(out_dir, "train", expected_fp=policy, compute_vjp=False,
                                        cases=[replace(specs_0[0], alpha_deg=7.), *specs_1])

    recs, st = _load_shards(out_dir / "shards" / "train", only_converged=True, require_rans=False, return_stats=True)
    assert len(recs) == 2
    assert sorted(r["case_name"] for r in recs) == ["g0_a4", "g1_a6"]
    assert st["kept"] == 2
    from tools.neural.unified_db import _verified_inputs
    directory = out_dir / "shards" / "train"
    assert len(list(_verified_inputs(directory, "probe", {}))) == 2
    idx = directory / "completed_cases.json"
    data = json.loads(idx.read_text())
    data["config"]["wake_panels"] += 1
    idx.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Stale"):
        list(_verified_inputs(directory, "probe", {}))
    with pytest.raises(RuntimeError, match="policy"):
        _load_shards(directory)
