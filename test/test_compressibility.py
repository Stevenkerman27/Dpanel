"""Unit tests for subsonic Gothert / Prandtl-Glauert compressibility and drag guidance."""
import math
import numpy as np
import pytest

from panel.compressibility import (
    MAX_SUBSONIC_MACH,
    fixed_wake_drag_guidance,
    gothert_alpha_deg,
    gothert_transform_mesh,
    validate_mach,
)
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import FixedWakePolarSolver, combine_wings, solve_multi
from panel.trefftz_energy_exact import exact_trefftz_piecewise_linear


def _rect_mesh(ar=6.0, nc=4, ns=8):
    wing = make_wing(chord_panels=nc, span_panels=ns, span=ar, chord=1.0, wake_panels=2, wake_length=12.0)
    return combine_wings([wing])


def test_validate_mach_bounds():
    assert validate_mach(0.0) == (0.0, 1.0)
    m, b = validate_mach(0.6)
    assert m == pytest.approx(0.6)
    assert b == pytest.approx(0.8)
    for bad in (-0.1, 0.71, 1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="mach"):
            validate_mach(bad)
    assert MAX_SUBSONIC_MACH == pytest.approx(0.7)


def test_mach_zero_is_exact_incompressible_identity():
    mesh = _rect_mesh()
    s0 = solve_multi(mesh, 4.0, mach=0.0)
    assert s0["mach"] == 0.0
    assert s0["beta"] == 1.0
    assert s0["compressibility"] == "incompressible"
    assert gothert_transform_mesh(mesh, 0.0) is mesh
    assert gothert_alpha_deg(4.0, 0.0) == 4.0


def test_gothert_scaling_and_trefftz_invariance():
    mesh = _rect_mesh(ar=6.0, nc=4, ns=10)
    s0 = solve_multi(mesh, 4.0, mach=0.0)
    mach = 0.5
    beta = math.sqrt(1.0 - mach * mach)
    s_comp = solve_multi(mesh, 4.0, mach=mach)
    assert s_comp["mach"] == pytest.approx(mach)
    assert s_comp["beta"] == pytest.approx(beta)
    assert s_comp["compressibility"] == "gothert_prandtl_glauert"

    # 3D Gothert lift amplification sits between 1.0 and 2D Prandtl-Glauert 1/beta,
    # closely tracking the Helmbold/Gothert 3D factor (1 + 2/AR) / (beta + 2/AR).
    ratio = s_comp["CL"] / s0["CL"]
    expected_3d = (1.0 + 2.0 / 6.0) / (beta + 2.0 / 6.0)
    assert 1.0 < ratio < 1.0 / beta
    assert abs(ratio - expected_3d) < 0.03

    # Exact Trefftz invariance: physical CDi == CDi_incomp_transformed / beta^3 and e == e'.
    t_mesh = gothert_transform_mesh(mesh, mach)
    t_alpha = gothert_alpha_deg(4.0, mach)
    s_trans = solve_multi(t_mesh, t_alpha, mach=0.0)

    def _cdi_and_e(state, ref_area, span):
        g = state["group_results"][0]
        cdi = exact_trefftz_piecewise_linear(
            g["gamma_y"], [0.0, *g["gamma"], 0.0], U=1.0, density=1.0, reference_area=ref_area
        )["CDi_ideal"]
        e = state["CL_gamma"] ** 2 * ref_area / (math.pi * span * span * cdi)
        return cdi, e

    cdi_phys, e_phys = _cdi_and_e(s_comp, mesh.reference_area, 6.0)
    cdi_tr, e_tr = _cdi_and_e(s_trans, t_mesh.reference_area, 6.0 * beta)
    assert abs(cdi_phys - cdi_tr / (beta ** 3)) < 1e-12
    assert abs(e_phys - e_tr) < 1e-12


def test_fixed_wake_polar_solver_matches_independent_mach_solve():
    from tools.design_library import design_mesh

    mesh = design_mesh("crm", config="screen", wake_panels=2, wake_chords=4.0)
    mach = 0.35
    polar = FixedWakePolarSolver(mesh, symmetry=True, mach=mach)
    for alpha in (0.0, 4.0):
        p = polar.solve(alpha)
        ref = solve_multi(mesh, alpha, symmetry=True, mach=mach)
        for key in ("CL", "CL_gamma", "CD_pressure", "CM_y"):
            assert abs(p[key] - ref[key]) < 5e-10, (alpha, key, p[key], ref[key])


def test_preassembled_operators_reject_mismatched_mach():
    from panel.p1_galerkin_wall import assemble_galerkin_multi

    mesh = _rect_mesh()
    ops = assemble_galerkin_multi(mesh)
    with pytest.raises(ValueError, match="mach"):
        solve_multi(mesh, 4.0, operators=ops, mach=0.3)


def test_fixed_wake_drag_guidance_flags_coarse_meshes():
    g_coarse = fixed_wake_drag_guidance(panels=360, tier="screen")
    assert g_coarse["primary_induced_drag"] == "CDi"
    assert g_coarse["cd_pressure_recommended_tiers"] == ["design", "check"]
    assert g_coarse["mesh_coarse_warning"] is True
    assert "Trefftz" in g_coarse["summary"]

    g_fine = fixed_wake_drag_guidance(panels=1600, tier="design")
    assert g_fine["mesh_coarse_warning"] is False


def test_solve_runner_mach_single_and_polar_with_drag_guidance(tmp_path, capsys):
    import json
    from tools.concept_sweep import configuration_meshes
    from tools.web import solve_runner

    mesh = dict(configuration_meshes(engineering=True))["swept30"]
    surface = tmp_path / "surface.json"
    surface.write_text(
        json.dumps(
            dict(
                schema="dpanel.full_wall.v1",
                design={"name": "swept30", "config": "screen"},
                coordinates=mesh.xyz.tolist(),
                faces=mesh.faces.tolist(),
                reference_area=mesh.reference_area,
                reference_chord=mesh.reference_chord,
            )
        ),
        encoding="utf-8",
    )

    out_single = tmp_path / "single"
    solve_runner.main(
        ["--surface", str(surface), "--out", str(out_single), "--wake", "fixed", "--alpha", "4", "--mach", "0.3"]
    )
    single = json.loads((out_single / "result.json").read_text(encoding="utf-8"))
    assert single["mach"] == pytest.approx(0.3)
    assert single["beta"] == pytest.approx(math.sqrt(1.0 - 0.09))
    assert single["compressibility"] == "gothert_prandtl_glauert"
    assert single["CDi"] > 0.0
    assert single["drag_guidance"]["primary_induced_drag"] == "CDi"
    assert single["drag_guidance"]["mesh_coarse_warning"] is True

    out_polar = tmp_path / "polar"
    solve_runner.main(
        ["--surface", str(surface), "--out", str(out_polar), "--wake", "fixed", "--alphas", "0", "4", "--mach", "0.3"]
    )
    polar_res = json.loads((out_polar / "result.json").read_text(encoding="utf-8"))
    assert polar_res["mach"] == pytest.approx(0.3)
    assert polar_res["drag_guidance"]["primary_induced_drag"] == "CDi"
    row4 = polar_res["polar"][1]
    assert abs(row4["CL"] - single["CL"]) < 1e-10
    assert abs(row4["CDi"] - single["CDi"]) < 1e-10

    with pytest.raises(SystemExit):
        solve_runner.main(
            ["--surface", str(surface), "--out", str(tmp_path / "bad_m"), "--wake", "fixed", "--alpha", "4", "--mach", "0.8"]
        )
    assert "mach" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        solve_runner.main(
            ["--surface", str(surface), "--out", str(tmp_path / "bad_w"), "--wake", "free_filament", "--alpha", "4", "--mach", "0.3"]
        )
    assert "固定尾迹" in capsys.readouterr().err


def test_filament_free_wake_gothert_compressibility():
    from panel.p1_filament_free_wake import solve_filament_free_wake
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_lifting_g2 import combine_wings

    wing = make_wing(chord_panels=4, span_panels=8, thickness=0.12, span=4.0, chord=1.0,
                     wake_panels=4, wake_length=6.0, taper=0.5, tip_cap="round", cap_panels=4)
    mesh = combine_wings([wing])
    r0 = solve_filament_free_wake(mesh, 4.0, iterations=6, relaxation=0.5,
                                  stop_at_engineering=True, intersection_guard=True, mach=0.0)
    r25 = solve_filament_free_wake(mesh, 4.0, iterations=6, relaxation=0.5,
                                   stop_at_engineering=True, intersection_guard=True, mach=0.25)
    assert r0["mach"] == 0.0 and r25["mach"] == pytest.approx(0.25)
    assert r25["compressibility"] == "gothert_prandtl_glauert"
    assert r25["state"]["CL"] > r0["state"]["CL"]
    assert r25["mesh"].xyz.shape == mesh.xyz.shape
    assert np.allclose(r25["mesh"].xyz, mesh.xyz)


def test_compressible_free_wake_l1_uses_physical_loads_and_matches_history():
    from panel.compressibility import apply_gothert_loads
    from panel.p1_filament_free_wake import solve_filament_free_wake
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_lifting_g2 import combine_wings

    mesh = combine_wings([make_wing(chord_panels=3, span_panels=6, wake_panels=3, wake_length=3.0)])
    seen = []

    def cb(i, phys_mesh, phys_state, record):
        # Callback receives physical mesh, physical state, and physical record;
        # apply_gothert_loads must also be idempotent on an already-physical state.
        assert np.allclose(phys_mesh.xyz, mesh.xyz)
        idem = apply_gothert_loads(mesh, phys_state, 0.7, 18.0)
        for k in ("CL", "CD_pressure", "CM_y"):
            assert abs(phys_state[k] - record[k]) < 1e-14
            assert abs(idem[k] - phys_state[k]) < 1e-14
        seen.append({k: phys_state[k] for k in ("CL", "CD_pressure", "CM_y")})

    run = solve_filament_free_wake(
        mesh, 18.0, mach=0.7, relaxation=0.5, intersection_guard=True,
        stop_at_engineering=True, save_callback=cb,
    )
    assert run["converged"] is True
    last = run["history"][-1]
    assert last["coordinate_space"] == "physical"
    for k in ("CL", "CD_pressure", "CM_y"):
        assert abs(last[k] - run["state"][k]) < 1e-14
    span = {k: float(np.ptp([row[k] for row in seen[-4:]])) for k in ("CL", "CD_pressure", "CM_y")}
    for k, tol in (("CL", 1e-3), ("CD_pressure", 1e-4), ("CM_y", 5e-4)):
        assert abs(last["load_window_span"][k] - span[k]) < 1e-14
        assert span[k] < tol

    # Incompressible M=0 control stays exact identity.
    r0 = solve_filament_free_wake(
        mesh, 6.0, mach=0.0, iterations=4, relaxation=0.5,
        intersection_guard=True, stop_at_engineering=True,
    )
    for k in ("CL", "CD_pressure", "CM_y"):
        assert abs(r0["history"][-1][k] - r0["state"][k]) < 1e-14

