from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from panel.p1_cst_gradient import (cst_geometry, fixed_wake_cst, fixed_wake_sections,
                                   fixed_wake_geometry, galerkin_operators,
                                   grass_section_geometry)
from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g2 import combine_wings, solve_multi
from tools.web.params import GRASS_DEFAULTS

pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[2] / "GRASS-plane" / "cst_airfoil_codec.py").is_file(),
    reason="GRASS-plane CST codec is not installed alongside this repository")


def code():
    return torch.tensor([.17] * 8 + [-.17] * 8 + [0., 0.], dtype=torch.float64)


def test_cst_weak_operators_match_production():
    wing, xyz = cst_geometry(code(), chord_panels=3, span_panels=3)
    model, _, _, A, W, rhs, mass, _ = galerkin_operators(wing, xyz)
    reference = assemble_galerkin_multi(replace(model, xyz=xyz.detach().numpy()))
    for actual, key in ((A, "A"), (W, "W"), (rhs, "b_xyz"), (mass, "M")):
        np.testing.assert_allclose(actual.detach().numpy(), reference[key], atol=2e-13, rtol=2e-13)
    production = solve_multi(combine_wings([replace(wing, xyz=xyz.detach().numpy())]), 4.)
    actual, info = fixed_wake_cst(code(), chord_panels=3, span_panels=3)
    np.testing.assert_allclose(actual.detach().numpy(),
                               [production["CL"], production["CD_pressure"]], atol=2e-9)
    assert info["stationarity"] < 1e-8


@pytest.mark.parametrize("index", [0, 8, 16])
def test_cst_gradient_matches_central_difference(index):
    value = code().requires_grad_(True)
    output, info = fixed_wake_cst(value, chord_panels=3, span_panels=3)
    derivative = torch.stack([torch.autograd.grad(v, value, retain_graph=True)[0][index]
                              for v in output]).detach().numpy()
    assert info["stationarity"] < 1e-8
    # These steps keep finite differences above the pressure solver's stopping noise.
    for step in (1e-3, 3e-4):
        delta = torch.zeros_like(value)
        delta[index] = step
        plus, _ = fixed_wake_cst(value.detach() + delta, chord_panels=3, span_panels=3)
        minus, _ = fixed_wake_cst(value.detach() - delta, chord_panels=3, span_panels=3)
        finite_difference = ((plus - minus) / (2 * step)).detach().numpy()
        np.testing.assert_allclose(derivative, finite_difference, atol=2e-7, rtol=2e-5)


def test_potential_jump_matches_production_solver():
    """The production closure and the autograd path must be the same equation.

    panel/p1_potential_jump_torch.py is shared by solve_multi (production) and the
    differentiable route, so a mismatch here means one of the two affine/Newton steps drifted.
    """
    wing, xyz = cst_geometry(code(), chord_panels=3, span_panels=3)
    production = solve_multi(combine_wings([replace(wing, xyz=xyz.detach().numpy())]), 4.,
                             kutta="potential_jump")
    assert production["kutta"] == "potential_jump"
    assert production["nonlinear"]["success"]
    assert production["nonlinear"]["relative_step"] < 1e-10
    actual, info = fixed_wake_cst(code(), chord_panels=3, span_panels=3, kutta="potential_jump")
    assert info["kutta"] == "potential_jump"
    np.testing.assert_allclose(actual.detach().numpy(),
                               [production["CL"], production["CD_pressure"]], atol=2e-9)


@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_fixed_wake_forward_can_capture_cp_for_each_optimization_step(kutta):
    wing, xyz = cst_geometry(code(), chord_panels=3, span_panels=3)
    _, info = fixed_wake_geometry(wing, xyz, None, wing.reference_area, 4., 160,
                                  kutta=kutta, capture_cp=True)
    assert info["cp_field"].shape == (len(wing.faces),)
    assert torch.isfinite(info["cp_field"]).all()


@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_matched_recovery_production_and_implicit_gradient(kutta):
    value = code().requires_grad_(True)
    output, info = fixed_wake_cst(
        value, chord_panels=3, span_panels=3, kutta=kutta)
    weights = torch.tensor([.7, -.2], dtype=value.dtype)
    derivative = torch.autograd.grad(output @ weights, value)[0][0].item()
    delta = torch.zeros_like(value)
    delta[0] = 1e-5
    plus, _ = fixed_wake_cst(value.detach() + delta, chord_panels=3, span_panels=3,
                             kutta=kutta, pressure_recovery="area")
    minus, _ = fixed_wake_cst(value.detach() - delta, chord_panels=3, span_panels=3,
                              kutta=kutta, pressure_recovery="area")
    finite = float(((plus - minus) @ weights) / 2e-5)
    assert derivative == pytest.approx(finite, abs=2e-6, rel=2e-4)
    wing, xyz = cst_geometry(value.detach(), chord_panels=3, span_panels=3)
    production = solve_multi(combine_wings([replace(wing, xyz=xyz.numpy())]), 4.,
                             kutta=kutta, pressure_recovery="area")
    np.testing.assert_allclose(output.detach().numpy(),
                               [production["CL"], production["CD_pressure"]], atol=2e-9)
    assert info["pressure_recovery"] == production["pressure_recovery"] == "area"


@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_batched_load_gradients_match_independent_rows(kutta):
    wing, xyz = cst_geometry(code(), chord_panels=3, span_panels=3)
    xyz.requires_grad_(True)
    wake = torch.tensor(wing.wake_xyz, requires_grad=True)
    area = torch.tensor(wing.reference_area, dtype=xyz.dtype, requires_grad=True)
    loads, _ = fixed_wake_geometry(wing, xyz, wake, area, 4., 160, kutta=kutta,
                                   include_ideal_drag=True, ideal_drag="exact")
    seeds = loads.new_tensor([[1., 0., 0.], [.25, -.30, .70]])
    targets = (xyz, wake, area)
    expected = [torch.autograd.grad(loads, targets, seed, retain_graph=True) for seed in seeds]
    actual = torch.autograd.grad(loads, targets, seeds, is_grads_batched=True)
    for rows, reference in zip(actual, zip(*expected)):
        torch.testing.assert_close(rows, torch.stack(reference), rtol=1e-8, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_cuda_weak_assembly_preserves_loads_and_batched_vjp(kutta):
    wing, xyz = cst_geometry(code(), chord_panels=3, span_panels=3)
    xyz.requires_grad_(True)
    wake = torch.tensor(wing.wake_xyz, requires_grad=True)
    area = torch.tensor(wing.reference_area, dtype=xyz.dtype, requires_grad=True)
    options = dict(kutta=kutta, include_ideal_drag=True, include_circulation_lift=True,
                   ideal_drag="exact")
    cpu, _ = fixed_wake_geometry(wing, xyz, wake, area, 4., 160, **options)
    gpu, _ = fixed_wake_geometry(wing, xyz, wake, area, 4., 160, assembly_device="cuda", **options)
    seeds = cpu.new_tensor([[0., 0., 1., 0.], [0., 0., 0., 1.]])
    targets = (xyz, wake, area)
    cpu_vjp = torch.autograd.grad(cpu, targets, seeds, is_grads_batched=True)
    gpu_vjp = torch.autograd.grad(gpu, targets, seeds, is_grads_batched=True)
    torch.testing.assert_close(cpu, gpu, rtol=1e-8, atol=1e-10)
    # The pressure fit amplifies assembly roundoff in the coordinate derivatives.
    rtol, atol = (2e-5, 2e-7) if kutta == "pressure" else (1e-7, 1e-9)
    for actual, expected in zip(gpu_vjp, cpu_vjp):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_face_recovery_is_not_a_solver_option():
    wing, xyz = cst_geometry(code(), chord_panels=3, span_panels=3)
    with pytest.raises(ValueError, match="area or quadratic"):
        solve_multi(combine_wings([wing]), pressure_recovery="face")
    with pytest.raises(ValueError, match="area or quadratic"):
        fixed_wake_geometry(wing, xyz, None, wing.reference_area, 4., 160,
                            pressure_recovery="face")


def test_potential_jump_production_handles_two_groups():
    """J is block-structured over groups; the closure must cover all circulations at once."""
    wing, xyz, _, _ = grass_section_geometry(GRASS_DEFAULTS, chord_panels=4,
                                             span_panels_per_segment=2)
    w = replace(wing, xyz=xyz.detach().numpy())
    mesh = combine_wings([w, w], origins=[(0., 0., 0.), (0., 6., 0.)])
    out = solve_multi(mesh, 4., kutta="potential_jump")
    assert len(mesh.groups) == 2
    assert out["nonlinear"]["success"]
    assert out["jump_rms"] <= 1e-13          # affine map satisfies J by construction
    assert out["pressure_kutta_rms"] <= 1e-10
    assert out["CL"] > 0


def test_open_trailing_edge_rejected():
    value = code()
    value[17] = .01
    with pytest.raises(ValueError, match="sharp-TE"):
        cst_geometry(value)


def test_cambered_section_gradient():
    value = torch.tensor([.19] * 8 + [-.15] * 8 + [.01, 0.],
                         dtype=torch.float64, requires_grad=True)
    output, _ = fixed_wake_cst(value, chord_panels=3, span_panels=3)
    derivative = torch.stack([torch.autograd.grad(v, value, retain_graph=True)[0][3]
                              for v in output]).detach().numpy()
    delta = torch.zeros_like(value)
    delta[3] = 1e-5
    plus, _ = fixed_wake_cst(value.detach() + delta, chord_panels=3, span_panels=3)
    minus, _ = fixed_wake_cst(value.detach() - delta, chord_panels=3, span_panels=3)
    np.testing.assert_allclose(derivative, ((plus - minus) / 2e-5).detach().numpy(),
                               atol=2e-7, rtol=2e-5)


@pytest.mark.parametrize("index", [0, 8, 16])
def test_potential_jump_gradient_matches_central_difference(index):
    """One coefficient at a time.

    The pressure path is checked above with the same shape, but it took this separate case to
    catch the potential-jump adjoint: summing the per-coefficient adjoints without the upstream
    weights is only correct when every weight is one, so a gradient of (CL + CD) agreed with
    finite differences while dCL and dCD alone were wrong by percents.
    """
    value = code().requires_grad_(True)
    output, info = fixed_wake_cst(value, chord_panels=3, span_panels=3, kutta="potential_jump")
    assert info["kutta"] == "potential_jump" and info["success"]
    derivative = torch.stack([torch.autograd.grad(v, value, retain_graph=True)[0][index]
                              for v in output]).detach()
    step = 1e-5
    delta = torch.zeros_like(value)
    delta[index] = step
    plus, _ = fixed_wake_cst(value.detach() + delta, chord_panels=3, span_panels=3,
                             kutta="potential_jump")
    minus, _ = fixed_wake_cst(value.detach() - delta, chord_panels=3, span_panels=3,
                              kutta="potential_jump")
    np.testing.assert_allclose(derivative.numpy(), ((plus - minus) / (2 * step)).detach().numpy(),
                               atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_fixed_wake_geometry_cuda_solve_device_matches_cpu(kutta):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    wing, xyz0 = cst_geometry(code(), chord_panels=3, span_panels=3)
    x_cpu = xyz0.detach().clone().requires_grad_(True)
    out_cpu, _ = fixed_wake_geometry(
        wing, x_cpu, None, wing.reference_area, 4.0, 120, kutta=kutta,
    )
    g_cpu = torch.autograd.grad(out_cpu[0] + 0.5 * out_cpu[1], x_cpu)[0]

    x_gpu = xyz0.detach().clone().requires_grad_(True)
    out_gpu, _ = fixed_wake_geometry(
        wing, x_gpu, None, wing.reference_area, 4.0, 120,
        kutta=kutta, assembly_device="cuda", solve_device="cuda",
    )
    g_gpu = torch.autograd.grad(out_gpu[0] + 0.5 * out_gpu[1], x_gpu)[0]

    assert out_gpu.device == x_gpu.device
    assert g_gpu.device == x_gpu.device
    torch.testing.assert_close(out_gpu, out_cpu, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(g_gpu, g_cpu, rtol=1e-7, atol=1e-8)


def sections(parameters):
    c = code()
    return dict(leading_edge_xyz=torch.stack((torch.zeros(3, dtype=c.dtype), parameters[:3])),
                chord=torch.stack((parameters[6], parameters[3])),
                twist_radians=torch.stack((parameters[7], parameters[4])),
                cst=torch.stack((c, torch.cat((parameters[5:6], c[1:])))))


def test_grass_sections_forward_and_design_gradients():
    parameters = torch.tensor([.2, 2., .2, .8, .04, .19, 1., .02], dtype=torch.float64,
                              requires_grad=True)
    geometry = sections(parameters)
    output, info = fixed_wake_sections(geometry, chord_panels=3, span_panels_per_segment=2)
    derivatives = torch.stack([torch.autograd.grad(v, parameters, retain_graph=True)[0]
                               for v in output]).detach().numpy()
    wing, _, _, _ = grass_section_geometry(geometry, chord_panels=3, span_panels_per_segment=2)
    reference = solve_multi(combine_wings([wing]), 4.)
    np.testing.assert_allclose(output.detach().numpy(), [reference["CL"], reference["CD_pressure"]],
                               atol=2e-9)
    assert info["stationarity"] < 1e-8
    for i in range(len(parameters)):
        delta = torch.zeros_like(parameters)
        delta[i] = 1e-5
        plus, _, _, _ = grass_section_geometry(sections(parameters.detach() + delta),
                                                chord_panels=3, span_panels_per_segment=2)
        minus, _, _, _ = grass_section_geometry(sections(parameters.detach() - delta),
                                                 chord_panels=3, span_panels_per_segment=2)
        forward_plus = solve_multi(combine_wings([plus]), 4.)
        forward_minus = solve_multi(combine_wings([minus]), 4.)
        finite = np.array([forward_plus["CL"] - forward_minus["CL"],
                           forward_plus["CD_pressure"] - forward_minus["CD_pressure"]]) / 2e-5
        np.testing.assert_allclose(derivatives[:, i], finite,
                                   atol=2e-6, rtol=2e-4)


def test_three_sections_middle_chord_gradient():
    def geometry(chord):
        c = code()
        return dict(leading_edge_xyz=torch.tensor([[0., 0., 0.], [.12, 1., .05], [.4, 2., .2]],
                                                  dtype=torch.float64),
                    chord=torch.stack((chord * 0 + 1, chord, chord * 0 + .6)),
                    twist_radians=torch.tensor([0., .02, .05], dtype=torch.float64),
                    cst=torch.stack((c, c, c)))

    chord = torch.tensor(.8, dtype=torch.float64, requires_grad=True)
    output, _ = fixed_wake_sections(geometry(chord), chord_panels=3, span_panels_per_segment=1)
    derivative = torch.stack([torch.autograd.grad(v, chord, retain_graph=True)[0]
                              for v in output]).detach().numpy()
    plus, _ = fixed_wake_sections(geometry(chord.detach() + 1e-5),
                                  chord_panels=3, span_panels_per_segment=1)
    minus, _ = fixed_wake_sections(geometry(chord.detach() - 1e-5),
                                   chord_panels=3, span_panels_per_segment=1)
    np.testing.assert_allclose(derivative, ((plus - minus) / 2e-5).detach().numpy(),
                               atol=2e-6, rtol=2e-4)


def test_three_sections_formal_solver_centered_differences():
    from panel.grass_mesh import build_grass_mesh, reconstruct_grass_mesh

    data = dict(leading_edge_xyz=[[0., 0., 0.], [.12, 1., .05], [.4, 2., .2]],
                chord=[1., .8, .6], twist_radians=[0., .02, .05],
                cst=[code().tolist(), code().tolist(), code().tolist()])
    mesh = build_grass_mesh(data, 2.)
    geometry, wing, xyz, wake, area = reconstruct_grass_mesh(mesh)
    from panel.p1_cst_gradient import fixed_wake_geometry
    values, _ = fixed_wake_geometry(wing, xyz, wake, area, 4., 160)
    variables = (("leading_edge_xyz", (1, 0)), ("leading_edge_xyz", (1, 1)),
                 ("leading_edge_xyz", (1, 2)), ("chord", (1,)),
                 ("twist_radians", (1,)), ("cst", (1, 0)))
    for name, index in variables:
        derivative = [torch.autograd.grad(value, geometry[name], retain_graph=True)[0][index].item()
                      for value in values]
        results = []
        for direction in (-1, 1):
            changed = {key: value.detach().clone() for key, value in geometry.items()}
            changed[name][index] += direction * 1e-5
            moved, _, _, _ = grass_section_geometry(
                changed, chord_panels=mesh["chord_panels"],
                span_panels_per_segment=mesh["span_panels_per_segment"])
            result = solve_multi(combine_wings([moved]), 4.)
            results.append([result["CL"], result["CD_pressure"]])
        finite = (np.asarray(results[1]) - results[0]) / 2e-5
        np.testing.assert_allclose(derivative, finite, atol=2e-6, rtol=2e-4)


def test_ideal_drag_gradient_matches_production_and_finite_difference():
    from panel.drag_consistency_audit import ideal_trefftz_piecewise_linear
    from panel.p1_cst_gradient import fixed_wake_geometry

    parameters = torch.tensor([.2, 2., .2, .8, .04, .19, 1., .02], dtype=torch.float64,
                              requires_grad=True)
    wing, xyz, wake, area = grass_section_geometry(sections(parameters), chord_panels=3,
                                                  span_panels_per_segment=2)
    values, _ = fixed_wake_geometry(wing, xyz, wake, area, 4., 160, include_ideal_drag=True)
    derivatives = torch.autograd.grad(values[2], parameters)[0].detach().numpy()
    results = []
    for x in (parameters.detach(), parameters.detach() + torch.eye(8)[4] * 1e-5,
              parameters.detach() - torch.eye(8)[4] * 1e-5):
        moved, _, _, _ = grass_section_geometry(sections(x), chord_panels=3,
                                                  span_panels_per_segment=2)
        state = solve_multi(combine_wings([moved]), 4.)
        gamma = np.r_[0., state["group_results"][0]["gamma"], 0.]
        results.append(ideal_trefftz_piecewise_linear(
            moved.gamma_y, gamma, U=1., density=1., reference_area=moved.reference_area)["CDi_ideal"])
    assert values[2].item() == pytest.approx(results[0], abs=2e-9)
    assert derivatives[4] == pytest.approx((results[1] - results[2]) / 2e-5, abs=2e-6)
