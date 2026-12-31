"""Unit tests for Phase 0 neural features, invariants, Virtual Sensors, and guards."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from panel.p1_lifting_g1 import make_wing
from panel.neural import (
    MahalanobisTrustMonitor,
    PanelOutlet,
    VirtualSensorSuite,
    build_derived_features,
    face_neighbors_k3,
    flat_plate_cf_base,
    integrate_surface_loads,
    local_isentropic_mach,
    pool_trust_summary,
    project_surface_field_conservative,
    shock_onset_guard,
    solve_exact_panel_outlet,
    surface_geometry_from_xyz,
    surface_gradient_k3,
)


def _small_wing():
    return make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2)


def test_face_neighbors_k3_closed_wing_and_open_patch():
    wing = _small_wing()
    nbr, mask = face_neighbors_k3(wing.faces)
    assert nbr.shape == (len(wing.faces), 3)
    assert mask.shape == (len(wing.faces), 3)
    assert bool(mask.all()), "Watertight closed wing must have 3 valid edge neighbors per face"
    # Symmetry: if j is a neighbor of i, i must be a neighbor of j.
    nbr_np = nbr.numpy()
    for i in range(len(nbr_np)):
        for j in nbr_np[i]:
            assert i in nbr_np[j]

    # Open two-triangle quad patch: 1 shared interior edge, 2 boundary edges each.
    open_faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int64)
    o_nbr, o_mask = face_neighbors_k3(open_faces)
    assert int(o_mask.sum()) == 2
    assert o_nbr[0, 1].item() == 1 and o_nbr[1, 0].item() == 0
    # Boundary slots point safely to self.
    assert o_nbr[0, 0].item() == 0 and not bool(o_mask[0, 0])


def test_multibody_padding_does_not_change_trust_or_features():
    # Two separated half-wing patches; one extra face represents batch padding.
    xyz = torch.tensor([[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]])
    xyz = torch.cat([xyz, xyz + torch.tensor([2.,0.,.5])]).requires_grad_()
    faces = torch.tensor([[0,1,2], [0,2,3], [4,5,6], [4,6,7], [0,0,0]])
    results = []
    for n in (4, 5):
        geom = surface_geometry_from_xyz(
            xyz, faces[:n], valid=torch.arange(n) < 4,
            component_id=torch.tensor([0,0,1,1,0])[:n], symmetry_factor=2.,
            neighbors=torch.arange(n)[:, None].expand(-1, 3),
            neighbor_mask=torch.zeros(n, 3, dtype=torch.bool),
        )
        outlet = PanelOutlet(cp=geom.centers[..., 0] * .1, u_e=torch.ones_like(geom.centers))
        d = build_derived_features(geom, outlet, 4., .3, 2e6, feature_version="v5")
        features = torch.cat([d.geom_features, d.phys_features], -1)
        trust = pool_trust_summary(d.phys_features, d.global_cond, geom.areas, geom.valid)
        assert torch.isfinite(features).all() and torch.isfinite(trust).all()
        assert torch.count_nonzero(features[~geom.valid]) == 0
        results.append((features[geom.valid], trust))
    torch.testing.assert_close(*results)


def test_derived_features_translation_and_scale_invariance():
    wing = _small_wing()
    xyz = torch.tensor(wing.xyz, dtype=torch.float64)
    faces = torch.tensor(wing.faces, dtype=torch.long)

    geom0 = surface_geometry_from_xyz(
        xyz, faces, ref_area=wing.reference_area, ref_chord=wing.chord, ref_point=(0.25, 0.0, 0.0)
    )
    cp = -0.6 * torch.sin(geom0.centers[..., 0]) + 0.2 * geom0.normals[..., 2]
    u_raw = torch.stack((torch.ones_like(cp), 0.1 * geom0.centers[..., 1], 0.05 * cp), dim=-1)
    u_e = u_raw - (u_raw * geom0.normals).sum(dim=-1, keepdim=True) * geom0.normals
    outlet = PanelOutlet(cp=cp, u_e=u_e)

    d0 = build_derived_features(geom0, outlet, alpha_deg=6.0, mach=0.45, reynolds=3e6)
    loads0 = integrate_surface_loads(cp, d0.cf_base, geom0, alpha_deg=6.0)

    # Translate by arbitrary offset and scale by s = 7.5.
    shift = torch.tensor([13.7, -8.2, 4.9], dtype=torch.float64)
    scale = 7.5
    xyz_t = xyz * scale + shift
    ref_pt_t = tuple(v * scale + float(s) for v, s in zip((0.25, 0.0, 0.0), shift))
    geom1 = surface_geometry_from_xyz(
        xyz_t, faces,
        ref_area=wing.reference_area * (scale ** 2),
        ref_chord=wing.chord * scale,
        ref_point=ref_pt_t,
    )
    d1 = build_derived_features(geom1, outlet, alpha_deg=6.0, mach=0.45, reynolds=3e6)
    loads1 = integrate_surface_loads(cp, d1.cf_base, geom1, alpha_deg=6.0)

    assert torch.allclose(d0.geom_features, d1.geom_features, atol=1e-11, rtol=1e-11)
    assert torch.allclose(d0.phys_features, d1.phys_features, atol=1e-11, rtol=1e-11)
    assert torch.allclose(d0.grad_cp, d1.grad_cp, atol=1e-11, rtol=1e-11)
    assert torch.allclose(d0.re_x, d1.re_x, atol=1e-10, rtol=1e-11)
    assert torch.allclose(d0.cf_base, d1.cf_base, atol=1e-12, rtol=1e-12)
    assert torch.allclose(loads0["loads"], loads1["loads"], atol=1e-11, rtol=1e-11)


def test_surface_gradient_k3_linear_exactness():
    # Planar tilted grid in 3D: z = 0.25 * x - 0.1 * y.
    nx, ny = 5, 5
    xs = torch.linspace(0.0, 2.0, nx, dtype=torch.float64)
    ys = torch.linspace(-1.0, 1.0, ny, dtype=torch.float64)
    verts = []
    for j in range(ny):
        for i in range(nx):
            x, y = xs[i], ys[j]
            verts.append((x, y, 0.25 * x - 0.1 * y))
    xyz = torch.tensor(verts, dtype=torch.float64)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = v00 + 1
            v01 = v00 + nx
            v11 = v01 + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    faces_t = torch.tensor(faces, dtype=torch.long)

    ref_len = 2.0
    geom = surface_geometry_from_xyz(xyz, faces_t, ref_chord=ref_len)
    a_vec = torch.tensor([1.7, -0.9, 0.4], dtype=torch.float64)
    field = torch.einsum("bni,i->bn", geom.centers, a_vec) / ref_len
    grad = surface_gradient_k3(
        field, geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length, reg=1e-8
    )
    # Interior faces (all 3 neighbors valid) must match exact tangential projection of a_vec.
    interior = geom.neighbor_mask.all(dim=-1)
    assert bool(interior.any())
    expected = a_vec.view(1, 1, 3) - (a_vec.view(1, 1, 3) * geom.normals).sum(dim=-1, keepdim=True) * geom.normals
    assert torch.allclose(grad[interior], expected[interior], atol=1e-4, rtol=1e-4)
    # Strictly tangential everywhere.
    assert float((grad * geom.normals).sum(dim=-1).abs().max()) < 1e-12


def test_local_isentropic_mach_accuracy_and_nan_free_grad():
    mach = torch.tensor([0.5, 0.0], dtype=torch.float64)
    # Include suction peak, zero Cp, stagnation Cp0, and extreme suction.
    cp = torch.tensor(
        [[-1.2, 0.0, 1.064, -8.0], [-1.0, 0.0, 1.0, -3.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    m_loc = local_isentropic_mach(cp, mach)
    assert torch.isfinite(m_loc).all()
    assert torch.allclose(m_loc[1], torch.zeros(4, dtype=torch.float64), atol=1e-12)
    # At Cp = 0, local Mach must equal freestream Mach = 0.5.
    assert abs(float(m_loc[0, 1].detach()) - 0.5) < 1e-6
    # Analytic check at M=0.5, Cp=-1.2.
    gamma = 1.4
    p_ratio = 1.0 + 0.5 * gamma * 0.25 * (-1.2)
    expected = math.sqrt((2.0 / (gamma - 1.0)) * ((1.0 + 0.5 * (gamma - 1.0) * 0.25) * (p_ratio ** (-(gamma - 1.0) / gamma)) - 1.0))
    assert abs(float(m_loc[0, 0].detach()) - expected) < 1e-6
    # Autograd must stay strictly finite everywhere (including stagnation and extreme suction).
    m_loc.sum().backward()
    assert torch.isfinite(cp.grad).all()


def test_flat_plate_cf_base_tangency_and_reynolds_scaling():
    normals = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.6, 0.8]]], dtype=torch.float64)
    u_e = torch.tensor([[[1.2, 0.3, 0.5], [1.0, -0.4, 0.3]]], dtype=torch.float64)
    re1 = torch.tensor([[1e6, 2e6]], dtype=torch.float64)
    re2 = re1 * 32.0  # 32^(-0.2) == 0.5
    cf1 = flat_plate_cf_base(u_e, normals, re1)
    cf2 = flat_plate_cf_base(u_e, normals, re2)
    assert float((cf1 * normals).sum(dim=-1).abs().max()) < 1e-14
    ratio = torch.linalg.vector_norm(cf2, dim=-1) / torch.linalg.vector_norm(cf1, dim=-1)
    assert torch.allclose(ratio, torch.full_like(ratio, 0.5), atol=1e-4)


def test_integrate_loads_matches_dpanel_exact_incompressible_and_compressible():
    wing = _small_wing()
    for mach in (0.0, 0.4):
        _, state, geom, outlet = solve_exact_panel_outlet(
            wing, alpha_deg=5.0, mach=mach, wake_mode="fixed", assembly_device="cpu", solve_device="cpu"
        )
        zeros_cf = torch.zeros_like(outlet.u_e)
        loads = integrate_surface_loads(outlet.cp, zeros_cf, geom, alpha_deg=5.0)
        assert abs(float(loads["CL"][0]) - float(state["CL"])) < 1e-11
        assert abs(float(loads["CD_pressure"][0]) - float(state["CD_pressure"])) < 1e-11
        assert abs(float(loads["CM_y"][0]) - float(state["CM_y"])) < 1e-11
        assert float((outlet.u_e * geom.normals).sum(dim=-1).abs().max()) < 1e-12


def test_conservative_surface_projection_preserves_integral():
    rng = np.random.default_rng(42)
    # Fine 20x20 unit square mesh -> coarse 5x5 mesh covering the exact same area.
    fx = np.linspace(0.025, 0.975, 20)
    fy = np.linspace(0.025, 0.975, 20)
    gx, gy = np.meshgrid(fx, fy)
    sc = np.stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)), axis=1)
    sa = np.full(len(sc), 1.0 / len(sc), dtype=np.float64)
    sv = np.stack((np.sin(np.pi * sc[:, 0]) * np.cos(sc[:, 1]), 0.005 * (1.0 + sc[:, 0])), axis=1)

    cx = np.linspace(0.1, 0.9, 5)
    cy = np.linspace(0.1, 0.9, 5)
    dx, dy = np.meshgrid(cx, cy)
    dc = np.stack((dx.ravel(), dy.ravel(), np.zeros(dx.size)), axis=1)
    da = np.full(len(dc), 1.0 / len(dc), dtype=np.float64)

    proj = project_surface_field_conservative(sc, sa, sv, dc, da, k_nearest=4)
    assert proj.shape == (len(dc), 2)
    src_int = (sa[:, None] * sv).sum(axis=0)
    dst_int = (da[:, None] * proj).sum(axis=0)
    assert np.allclose(src_int, dst_int, atol=1e-12, rtol=1e-12)


def test_conservative_projection_6d_normal_aware_prevents_upper_lower_mixing():
    # Two thin parallel plates separated by only 1 mm in z (far closer than 100 mm panel spacing).
    xs = np.linspace(0.05, 0.95, 10)
    sc_up = np.stack((xs, np.zeros_like(xs), np.full_like(xs, +0.0005)), axis=1)
    sc_lo = np.stack((xs, np.zeros_like(xs), np.full_like(xs, -0.0005)), axis=1)
    sc = np.concatenate((sc_up, sc_lo), axis=0)
    sn = np.concatenate((np.tile([0.0, 0.0, 1.0], (10, 1)), np.tile([0.0, 0.0, -1.0], (10, 1))), axis=0)
    sa = np.full(20, 0.1, dtype=np.float64)
    sv = np.concatenate((np.full(10, -1.0), np.full(10, +0.5)), axis=0)

    xd = np.array([0.25, 0.75])
    dc = np.concatenate(
        (
            np.stack((xd, [0.0, 0.0], [+0.0005, +0.0005]), axis=1),
            np.stack((xd, [0.0, 0.0], [-0.0005, -0.0005]), axis=1),
        ),
        axis=0,
    )
    dn = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    da = np.full(4, 0.5, dtype=np.float64)

    proj = project_surface_field_conservative(
        sc, sa, sv, dc, da, src_normals=sn, dst_normals=dn, normal_weight=0.25, k_nearest=1
    )
    assert np.allclose(proj[:2], -1.0, atol=1e-12)
    assert np.allclose(proj[2:], +0.5, atol=1e-12)


def test_sparse_taps_share_faces_and_cases_even_with_padding():
    wing = _small_wing()
    xyz = torch.tensor(wing.xyz, dtype=torch.float64).unsqueeze(0).expand(3, -1, -1)
    geom = surface_geometry_from_xyz(xyz, torch.tensor(wing.faces), ref_area=wing.reference_area,
                                     ref_chord=wing.chord)
    cp = torch.zeros((3, len(wing.faces)), dtype=torch.float64, requires_grad=True)
    cf = cp.new_zeros((*cp.shape, 3))

    def loss(ids):
        idx = torch.tensor(ids)
        valid = idx >= 0
        obs = torch.where(valid, idx.double() + 1, float("nan"))
        targets = {"tap_face_idx": idx.unsqueeze(-1), "tap_mask": valid,
                   "tap_weights": torch.ones_like(obs).unsqueeze(-1), "tap_cp": obs}
        return VirtualSensorSuite().evaluate(cp, cf, geom, alpha_deg=4., targets=targets)
    baseline_stats = loss([[0, 1], [1, -1], [-1, -1]])
    dense_stats = loss([[0, 0, 0, 1], [1, -1, -1, -1], [-1]*4])
    assert [stats["counts"]["taps"] for stats in (baseline_stats, dense_stats)] == [3, 5]
    assert [stats["denominators"]["taps"] for stats in (baseline_stats, dense_stats)] == [2, 2]
    baseline, dense = baseline_stats["losses"]["taps"], dense_stats["losses"]["taps"]
    torch.testing.assert_close(dense, baseline)
    dense.backward()
    assert torch.isfinite(cp.grad).all() and cp.grad[1].abs().sum() > 0
    assert cp.grad[2].abs().sum() == 0


def test_virtual_sensor_suite_heterogeneous_batch_and_guards():
    wing = _small_wing()
    xyz = torch.tensor(wing.xyz, dtype=torch.float64).unsqueeze(0).expand(3, -1, -1).contiguous()
    faces = torch.tensor(wing.faces, dtype=torch.long)
    geom = surface_geometry_from_xyz(xyz, faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    n_faces = len(wing.faces)

    cp_hat = torch.zeros((3, n_faces), dtype=torch.float64, requires_grad=True)
    cf_hat = torch.zeros((3, n_faces, 3), dtype=torch.float64, requires_grad=True)
    # Sample 0: full surface + integral; Sample 1: integral CL/CD only; Sample 2: taps + integral.
    targets = {
        "surface_cp": torch.full((3, n_faces), -0.3, dtype=torch.float64),
        "has_surface_cp": torch.tensor([True, False, False]),
        "surface_cf": torch.full((3, n_faces, 3), 0.003, dtype=torch.float64),
        "has_surface_cf": torch.tensor([True, False, False]),
        "tap_face_idx": torch.tensor([[[0, 1], [2, 3]]] * 3, dtype=torch.long),
        "tap_weights": torch.full((3, 2, 2), 0.5, dtype=torch.float64),
        "tap_cp": torch.full((3, 2), -0.4, dtype=torch.float64),
        "tap_mask": torch.tensor([[False, False], [False, False], [True, True]]),
        "integral_loads": torch.tensor([[0.4, 0.02, -0.05], [0.5, 0.03, 0.0], [0.3, 0.015, -0.02]], dtype=torch.float64),
        "integral_mask": torch.tensor([[True, True, True], [True, True, False], [True, True, True]]),
    }

    suite = VirtualSensorSuite()
    res = suite.evaluate(cp_hat, cf_hat, geom, alpha_deg=4.0, targets=targets)
    assert all(res["active"][k] for k in ("surface_cp", "surface_cf", "taps", "integral"))
    total = sum(res["losses"].values())
    total.backward()
    assert torch.isfinite(cp_hat.grad).all() and float(cp_hat.grad.abs().sum()) > 0.0
    assert torch.isfinite(cf_hat.grad).all() and float(cf_hat.grad.abs().sum()) > 0.0

    # Shock-onset guard & Mahalanobis monitor checks.
    m_loc = torch.tensor([[0.65, 0.72, 0.80], [0.50, 0.97, 0.60]], dtype=torch.float64)
    g = shock_onset_guard(m_loc, threshold=0.95)
    assert not bool(g["shock_onset_warning"][0]) and bool(g["shock_onset_warning"][1])
    assert float(g["shock_penalty"][1]) > float(g["shock_penalty"][0])

    rng = torch.Generator().manual_seed(0)
    train_sum = torch.randn((64, 12), generator=rng)
    monitor = MahalanobisTrustMonitor(12, confidence_quantile=0.95)
    monitor.fit(train_sum)
    in_dist = monitor(torch.zeros((2, 12)))
    ood = monitor(torch.full((2, 12), 10.0))
    assert float(in_dist["confidence"].mean()) > 0.95
    assert bool(ood["ood_warning"].all()) and float(ood["confidence"].mean()) < 0.05


def test_cap_open_wingtips_symmetric_watertight_and_mirror_symmetric():
    from tools.neural.blendednet_io import cap_open_wingtips_symmetric

    # Build a mirror-symmetric uncapped thick wing tube spanning y in [-1, 1] with 6-vertex airfoil loops.
    profile_xz = np.array(
        [
            [0.0, 0.0],    # LE
            [0.3, 0.08],   # upper 1
            [0.7, 0.05],   # upper 2
            [1.0, 0.0],    # TE
            [0.7, -0.05],  # lower 2
            [0.3, -0.08],  # lower 1
        ],
        dtype=np.float64,
    )
    n_p = len(profile_xz)
    ys = np.array([-1.0, 0.0, 1.0])
    xyz = np.vstack([np.column_stack((profile_xz[:, 0], np.full(n_p, y), profile_xz[:, 1])) for y in ys])
    faces = []
    for s in range(len(ys) - 1):
        b0, b1 = s * n_p, (s + 1) * n_p
        for i in range(n_p):
            j = (i + 1) % n_p
            # Outward normals for y0 -> y1 strip when profile runs LE->upper->TE->lower.
            faces.append([b0 + i, b1 + j, b1 + i])
            faces.append([b0 + i, b0 + j, b1 + j])
    faces_np = np.asarray(faces, dtype=np.int64)

    out_xyz, out_faces = cap_open_wingtips_symmetric(xyz, faces_np)
    # Every directed edge (u, v) must have its opposite (v, u) exactly once (closed oriented manifold).
    dir_edges = []
    for a, b, c in out_faces:
        dir_edges.extend([(int(a), int(b)), (int(b), int(c)), (int(c), int(a))])
    edge_set = set(dir_edges)
    assert len(edge_set) == len(dir_edges)
    assert all((v, u) in edge_set for (u, v) in edge_set)

    # Check exact y -> -y mirror symmetry of cap triangle centers & outward normals.
    cap_faces = out_faces[len(faces_np) :]
    tris = out_xyz[cap_faces]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    # Port tip (y < 0) normals point -y, starboard tip (y > 0) normals point +y.
    assert np.all(normals[centers[:, 1] < 0, 1] < -0.99)
    assert np.all(normals[centers[:, 1] > 0, 1] > +0.99)
    # Mirrored port centers match starboard centers exactly.
    port_mirrored = centers[centers[:, 1] < 0].copy()
    port_mirrored[:, 1] *= -1.0
    stbd = centers[centers[:, 1] > 0]
    for p in port_mirrored:
        assert np.min(np.linalg.norm(stbd - p, axis=1)) < 1e-12


def test_extract_panel_outlet_fp32_matches_fp64():
    wing = _small_wing()
    _, state, geom64, outlet64 = solve_exact_panel_outlet(
        wing, alpha_deg=5.0, mach=0.35, wake_mode="fixed", dtype=torch.float64
    )
    from panel.neural import extract_panel_outlet_from_state

    geom32, outlet32 = extract_panel_outlet_from_state(
        wing, state, alpha_deg=5.0, mach=0.35, dtype=torch.float32
    )
    assert geom32.centers.dtype == torch.float32 and outlet32.cp.dtype == torch.float32
    assert torch.allclose(outlet32.cp.double(), outlet64.cp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(outlet32.u_e.double(), outlet64.u_e, atol=1e-5, rtol=1e-5)
    assert float((outlet32.u_e * geom32.normals).sum(dim=-1).abs().max()) < 1e-5


def test_surface_gradient_k3_decouples_sharp_crease_and_multi_component_re_x():
    from panel.neural import approximate_streamwise_reynolds, face_connected_components

    # 1. Sharp 180-deg crease (two opposing faces sharing an edge): gradient must not leak across crease.
    xyz_c = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -1.0, 0.0]],
        dtype=torch.float64,
    )
    faces_c = torch.tensor([[0, 1, 2], [0, 1, 3]], dtype=torch.long)  # normals +z and -z
    geom_c = surface_geometry_from_xyz(xyz_c, faces_c, ref_chord=1.0)
    assert float((geom_c.normals[0, 0] * geom_c.normals[0, 1]).sum()) < -0.99
    field = torch.tensor([[-1.0, +1.0]], dtype=torch.float64)
    g_decoupled = surface_gradient_k3(
        field, geom_c.centers, geom_c.normals, geom_c.neighbors, geom_c.neighbor_mask,
        geom_c.ref_length, crease_decouple=True,
    )
    assert float(g_decoupled.abs().max()) < 1e-12

    # 2. Disconnected tandem wings: shifting front wing must not change rear wing running length s_tilde.
    w_front = _small_wing()
    w_rear = _small_wing()
    n_vf = len(w_front.xyz)
    xyz_f0 = torch.tensor(w_front.xyz, dtype=torch.float64)
    xyz_r = torch.tensor(w_rear.xyz, dtype=torch.float64) + torch.tensor([3.0, 0.0, 0.2], dtype=torch.float64)
    faces_comb = torch.cat(
        (torch.tensor(w_front.faces, dtype=torch.long), torch.tensor(w_rear.faces, dtype=torch.long) + n_vf),
        dim=0,
    )
    nbr, nmask = face_neighbors_k3(faces_comb)
    comp = face_connected_components(nbr, nmask)
    assert int(comp.max()) == 1
    n_ff = len(w_front.faces)

    g0 = surface_geometry_from_xyz(
        torch.cat((xyz_f0, xyz_r), dim=0), faces_comb, neighbors=nbr, neighbor_mask=nmask, component_id=comp
    )
    g1 = surface_geometry_from_xyz(
        torch.cat((xyz_f0 - torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64), xyz_r), dim=0),
        faces_comb, neighbors=nbr, neighbor_mask=nmask, component_id=comp,
    )
    s0, _ = approximate_streamwise_reynolds(
        g0.centers, g0.areas, g0.valid, torch.tensor([4.0], dtype=torch.float64),
        torch.tensor([2e6], dtype=torch.float64), g0.ref_length, component_id=g0.component_id,
    )
    s1, _ = approximate_streamwise_reynolds(
        g1.centers, g1.areas, g1.valid, torch.tensor([4.0], dtype=torch.float64),
        torch.tensor([2e6], dtype=torch.float64), g1.ref_length, component_id=g1.component_id,
    )
    assert torch.allclose(s0[:, n_ff:], s1[:, n_ff:], atol=1e-12, rtol=1e-12)


def test_load_conservative_projection_and_tangential_cf_sensor():
    from panel.neural import enforce_load_conservative_projection
    from tools.neural.blendednet_io import compute_surface_loads_np

    wing = _small_wing()
    xyz = np.asarray(wing.xyz, dtype=np.float64)
    faces = np.asarray(wing.faces, dtype=np.int64)
    tris = xyz[faces]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / norm[:, None]

    cp0 = -0.5 * normals[:, 2] + 0.1 * centers[:, 0]
    cf0 = np.tile([0.004, 0.0, 0.001], (len(faces), 1))
    # Target shifted pressure & friction (Fx, Fz, My) representing fine-mesh RANS reference.
    base_l = compute_surface_loads_np(centers, normals, areas, cp0, cf0, alpha_deg=6.0)
    tgt_p = (base_l["Fx_p"] + 0.0025, base_l["Fz_p"] + 0.015, base_l["My_p"] - 0.004)
    tgt_f = (base_l["Fx_f"] + 0.0012, base_l["Fz_f"] - 0.0003, base_l["My_f"] + 0.0005)
    cp_c, cf_c, diag = enforce_load_conservative_projection(
        cp0, cf0, centers, normals, areas, tgt_p, tgt_f
    )
    post_l = compute_surface_loads_np(centers, normals, areas, cp_c, cf_c, alpha_deg=6.0)
    assert abs(post_l["Fx_p"] - tgt_p[0]) < 1e-11
    assert abs(post_l["Fz_p"] - tgt_p[1]) < 1e-11
    assert abs(post_l["My_p"] - tgt_p[2]) < 1e-11
    assert abs(post_l["Fx_f"] - tgt_f[0]) < 1e-11
    assert abs(post_l["Fz_f"] - tgt_f[1]) < 1e-11
    assert abs(post_l["My_f"] - tgt_f[2]) < 1e-11
    assert float(np.max(np.abs((cf_c * normals).sum(axis=1)))) < 1e-14
    assert diag["dcp_rms"] > 0.0

    # VirtualSensorSuite surface_cf loss must be invariant to unreachable normal components in target Cf.
    geom = surface_geometry_from_xyz(torch.tensor(xyz), torch.tensor(faces, dtype=torch.long))
    cf_pred = torch.tensor(cf_c, dtype=torch.float64).unsqueeze(0)
    cp_pred = torch.tensor(cp_c, dtype=torch.float64).unsqueeze(0)
    cf_with_normal_noise = cf_pred + 0.02 * geom.normals
    suite = VirtualSensorSuite()
    l_clean = suite.evaluate(
        cp_pred, cf_pred, geom, 6.0,
        {"surface_cf": cf_pred, "has_surface_cf": torch.tensor([True])},
    )["losses"]["surface_cf"]
    l_noisy = suite.evaluate(
        cp_pred, cf_pred, geom, 6.0,
        {"surface_cf": cf_with_normal_noise, "has_surface_cf": torch.tensor([True])},
    )["losses"]["surface_cf"]
    assert float(l_clean) < 1e-24 and float(l_noisy) < 1e-24


def test_shard_loader_filtering_taps_mask_and_cache_fingerprint(tmp_path):
    from tools.neural.blendednet_io import export_blendednet_vsp_meshes
    from tools.neural.train_correction import PrecomputedAeroDataset, _collate_cases, _load_shards

    wing = _small_wing()
    from tools.neural.precompute_engine import precompute_config_fingerprint
    cfg = precompute_config_fingerprint({"unit_test": True})
    half = wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]
    ids, idx = np.unique(half, return_inverse=True)
    xyz, faces = wing.xyz[ids], idx.reshape(half.shape)
    nbr, nmask = face_neighbors_k3(faces)
    n_f = len(faces)
    base_rec = {
        "geom_name": "g0",
        "case_name": "c_ok", "loads_panel": torch.zeros(3),
        **{k: cfg[k] for k in ("dpanel_solver_fp", "rans_smoothing_fp", "fingerprint", "schema")},
        "alpha_deg": 4.0,
        "mach": 0.2,
        "reynolds": 2e6,
        "xyz": torch.tensor(xyz, dtype=torch.float32),
        "faces": torch.tensor(faces, dtype=torch.int32),
        "neighbors": nbr.to(torch.int32),
        "neighbor_mask": nmask.to(torch.bool),
        "cp_panel": torch.zeros(n_f, dtype=torch.float32),
        "u_e_panel": torch.zeros((n_f, 3), dtype=torch.float32),
        "converged": True, "has_panel_valid": True,
        "free_wake_status": "fixed_completed",
        "wake_mode": "fixed", "half_model": True, "symmetry": True, "symmetry_factor": 2.0,
    }
    rec_unconv = {**base_rec, "case_name": "c_unconv", "converged": False}
    rec_selfint = {**base_rec, "case_name": "c_selfint", "converged": True, "free_wake_status": "invalid_self_intersection"}
    rec_with_rans = {
        **base_rec,
        "case_name": "c_rans",
        "cp_rans": torch.zeros(n_f, dtype=torch.float32),
        "cf_rans": torch.zeros((n_f, 3), dtype=torch.float32),
        "loads_rans": torch.tensor([0.3, 0.02, -0.04], dtype=torch.float32),
    }
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    shard_file = shard_dir / "shard_0000.pt"
    torch.save([base_rec, rec_unconv, rec_selfint, rec_with_rans], shard_file)

    # Missing completed_cases.json manifest must be rejected by default (fail-closed).
    with pytest.raises(RuntimeError, match="Missing completed_cases.json"):
        _load_shards(shard_dir, only_converged=True, require_rans=True)

    import json
    from tools.neural.precompute_engine import file_sha256

    (shard_dir / "completed_cases.json").write_text(
        json.dumps(
            {
                "schema": "dpanel_p3_precompute_v2",
                "fingerprint": cfg["fingerprint"], "config": cfg,
                "shards": [{"file": "shard_0000.pt", "sha256": file_sha256(shard_file)}],
            }
        ),
        encoding="utf-8",
    )

    # Strict converged filter with require_rans=True keeps only c_rans; require_rans=False keeps c_ok & c_rans.
    recs_rans, stats_r = _load_shards(shard_dir, only_converged=True, require_rans=True, return_stats=True)
    assert [r["case_name"] for r in recs_rans] == ["c_rans"]
    assert stats_r["rejected_unconverged"] == 1 and stats_r["rejected_status"] == 1
    recs_panel = _load_shards(shard_dir, only_converged=True, require_rans=False)
    assert [r["case_name"] for r in recs_panel] == ["c_ok", "c_rans"]

    # taps_only must NOT secretly enable integral_mask!
    ds_taps = PrecomputedAeroDataset([rec_with_rans], taps_only_geoms={"g0"})
    b_taps = _collate_cases([ds_taps[0]])
    assert bool(b_taps["targets"]["tap_mask"].any())
    assert not bool(b_taps["targets"]["integral_mask"].any())
    assert not bool(b_taps["targets"]["has_surface_cp"].any())

    # Stale mesh cache without matching fingerprint must be rejected unless overwrite_stale=True.
    cache_dir = tmp_path / "mesh_cache"
    cache_dir.mkdir()
    np.savez(cache_dir / "geom_000.npz", xyz=wing.xyz, faces=wing.faces)
    dummy_vsp = tmp_path / "model.vsp3"
    dummy_vsp.write_text("<vsp/>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        export_blendednet_vsp_meshes(dummy_vsp, {"geom_000": {}}, cache_dir, out_cluster=0.25)


def test_features_v3_invariance_crease_stability_stagnation_and_double_backward():
    """Stage B verification for features_v3: zero sideslip, invariances, O(1) crease, stagnation, Sobolev VJP."""
    from panel.neural import AphynityCorrectionNet, HybridAeroModel, PanelSurrogateNet, feature_dims

    assert feature_dims("v5") == (20, 15, 3)

    # 1. Translation & scale invariance + zero sideslip slot
    wing = _small_wing()
    xyz = torch.tensor(wing.xyz, dtype=torch.float64)
    faces = torch.tensor(wing.faces, dtype=torch.long)
    g0 = surface_geometry_from_xyz(xyz, faces, ref_area=wing.reference_area, ref_chord=wing.chord, ref_point=(0.25, 0.0, 0.0))
    cp = -0.6 * torch.sin(g0.centers[..., 0]) + 0.2 * g0.normals[..., 2]
    u_raw = torch.stack((torch.ones_like(cp), 0.1 * g0.centers[..., 1], 0.05 * cp), dim=-1)
    u_e = u_raw - (u_raw * g0.normals).sum(dim=-1, keepdim=True) * g0.normals
    outlet = PanelOutlet(cp=cp, u_e=u_e)

    d0 = build_derived_features(g0, outlet, alpha_deg=6.0, mach=0.45, reynolds=3e6, feature_version="v5")
    assert d0.geom_features.shape[-1] == 20
    assert d0.phys_features.shape[-1] == 15
    assert d0.global_cond.shape[-1] == 3
    assert d0.s1_hat is not None and d0.t2_hat is not None

    shift = torch.tensor([11.3, -4.7, 2.9], dtype=torch.float64)
    scale = 3.5
    g1 = surface_geometry_from_xyz(
        xyz * scale + shift, faces,
        ref_area=wing.reference_area * scale * scale,
        ref_chord=wing.chord * scale,
        ref_point=tuple(v * scale + float(s) for v, s in zip((0.25, 0.0, 0.0), shift)),
    )
    d1 = build_derived_features(g1, outlet, alpha_deg=6.0, mach=0.45, reynolds=3e6, feature_version="v5")
    assert torch.allclose(d0.geom_features, d1.geom_features, atol=1e-10, rtol=1e-10)
    assert torch.allclose(d0.phys_features, d1.phys_features, atol=1e-10, rtol=1e-10)
    assert torch.allclose(d0.cf_base, d1.cf_base, atol=1e-12, rtol=1e-12)

    # 2. Sharp-TE / wingtip refinement stability: kappa_H & psi_crease stay bounded O(1) (no 1/h blow-up).
    w_coarse = make_wing(chord_panels=6, span_panels=8, span=4.0, wake_panels=2)
    w_fine = make_wing(chord_panels=12, span_panels=16, span=4.0, wake_panels=2)
    gc = surface_geometry_from_xyz(torch.tensor(w_coarse.xyz, dtype=torch.float64), torch.tensor(w_coarse.faces, dtype=torch.long), ref_chord=w_coarse.chord)
    gf = surface_geometry_from_xyz(torch.tensor(w_fine.xyz, dtype=torch.float64), torch.tensor(w_fine.faces, dtype=torch.long), ref_chord=w_fine.chord)
    oc = PanelOutlet(cp=torch.zeros((1, len(w_coarse.faces)), dtype=torch.float64), u_e=torch.zeros((1, len(w_coarse.faces), 3), dtype=torch.float64))
    of = PanelOutlet(cp=torch.zeros((1, len(w_fine.faces)), dtype=torch.float64), u_e=torch.zeros((1, len(w_fine.faces), 3), dtype=torch.float64))
    dc = build_derived_features(gc, oc, alpha_deg=4.0, mach=0.2, reynolds=2e6, feature_version="v5")
    df = build_derived_features(gf, of, alpha_deg=4.0, mach=0.2, reynolds=2e6, feature_version="v5")
    # psi_crease is channel 11 in geom_features; must stay in [0, 2.01].
    assert float(dc.geom_features[..., 11].max()) <= 2.01 and float(df.geom_features[..., 11].max()) <= 2.01
    # Crease-decoupled kappa_H (channel 10) must stay O(1) and mesh-invariant at mid-chord and sharp TE
    # (while resolving true rounded-LE curvature 1/r_le under refinement).
    for g_m, d_m in ((gc, dc), (gf, df)):
        xm = g_m.centers[0, :, 0]
        kh_m = d_m.geom_features[0, :, 10].abs()
        assert float(kh_m[(xm >= 0.2) & (xm <= 0.8)].max()) < 0.5
        assert float(kh_m[xm > 0.9].max()) < 0.1
    assert abs(float(df.geom_features[0, :, 11].max()) - float(dc.geom_features[0, :, 11].max())) < 0.05

    # 3. Exact stagnation safety (u_e = 0): orthonormal Drela frame & finite autograd w.r.t. xyz & u_e.
    xyz_req = xyz.clone().requires_grad_(True)
    u_zero = torch.zeros_like(u_e, requires_grad=True)
    g_st = surface_geometry_from_xyz(xyz_req, faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    d_st = build_derived_features(g_st, PanelOutlet(cp=cp, u_e=u_zero), alpha_deg=5.0, mach=0.3, reynolds=2e6, feature_version="v5")
    s1_n = torch.linalg.vector_norm(d_st.s1_hat, dim=-1)
    t2_n = torch.linalg.vector_norm(d_st.t2_hat, dim=-1)
    assert torch.allclose(s1_n, torch.ones_like(s1_n), atol=1e-10)
    assert torch.allclose(t2_n, torch.ones_like(t2_n), atol=1e-10)
    assert float((d_st.s1_hat * d_st.t2_hat).sum(dim=-1).abs().max()) < 1e-10
    assert float((d_st.s1_hat * g_st.normals).sum(dim=-1).abs().max()) < 1e-10
    (d_st.phys_features.sum() + d_st.geom_features.sum()).backward()
    assert torch.isfinite(xyz_req.grad).all() and torch.isfinite(u_zero.grad).all()

    # 4. Intrinsic 2-channel Cf tangency + second-order Sobolev VJP double-backward + FD check.
    torch.manual_seed(13)
    surr = PanelSurrogateNet(width=24, heads=4, layers=2, slices=(6, 4), use_local_k3=True, include_normal_dot=True, feature_version="v5").double()
    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=24, heads=4, layers=2, slices=(6, 4), include_normal_dot=True, feature_version="v5").double()
    assert corr.out_head.out_features == 4
    with torch.no_grad():
        corr.out_head.weight.normal_(0.0, 0.04)
        corr.out_head.bias.normal_(0.0, 0.01)
    hybrid = HybridAeroModel(corr, panel_surrogate=surr)
    assert hybrid.trust_monitor.feature_dim == 33

    # Check FD match of Fast Mode v3 geometry VJP.
    def _eval(x_in: torch.Tensor) -> torch.Tensor:
        gm = surface_geometry_from_xyz(x_in, faces, ref_area=wing.reference_area, ref_chord=wing.chord)
        out = hybrid(gm, alpha_deg=6.0, mach=0.35, reynolds=3e6, panel_outlet=None)
        assert float((out["delta_cf"] * gm.normals).sum(dim=-1).abs().max().detach()) < 1e-13
        return out["CL"][0] - 2.0 * out["CD"][0] + 0.5 * out["CM_y"][0]

    xr = xyz.clone().requires_grad_(True)
    val = _eval(xr)
    gx = torch.autograd.grad(val, xr, create_graph=True)[0]
    assert torch.isfinite(gx).all()
    # Second-order double-backward into PanelSurrogateNet & AphynityCorrectionNet weights!
    gx.square().sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in surr.parameters())

    direction = torch.zeros_like(xyz)
    direction[:, 2] = 0.04 * torch.sin(math.pi * xyz[:, 0]) * torch.cos(0.5 * xyz[:, 1])
    with torch.no_grad():
        fd = float((_eval(xyz + 1e-6 * direction) - _eval(xyz - 1e-6 * direction)) / 2e-6)
    ad = float((gx.detach() * direction).sum())
    assert abs(ad - fd) / max(abs(fd), 1e-8) < 1e-5


def test_saturate_panel_cp_identity_vacuum_and_vjp():
    from panel.neural import saturate_panel_cp

    # 1. Near-identity on attached subsonic flows.
    cp_att_lo = torch.linspace(-4.0, 1.2, 128, dtype=torch.float64).unsqueeze(0)
    for m_val in (0.0, 0.25, 0.50):
        sat = saturate_panel_cp(cp_att_lo, m_val)
        assert float((sat - cp_att_lo).abs().max()) < 1e-3, f"Identity failed at M={m_val}"

    cp_att_hi = torch.linspace(-0.75, 1.10, 128, dtype=torch.float64).unsqueeze(0)
    sat_hi = saturate_panel_cp(cp_att_hi, 0.70)
    assert float((sat_hi - cp_att_hi).abs().max()) < 1e-3

    # 2. Strict thermodynamic positivity & M->0 incompressible suction floor on unphysical spikes.
    cp_ext = torch.tensor([[-1000.0, -500.0, -250.0, -20.0, 0.0, 5.0, 100.0]], dtype=torch.float64)
    for m_val in (0.05, 0.15, 0.35, 0.50, 0.70):
        sat = saturate_panel_cp(cp_ext, m_val)
        p_ratio = 1.0 + 0.5 * 1.4 * (m_val * m_val) * sat
        assert float(p_ratio.min()) >= 0.045, f"Vacuum violation at M={m_val}: p_ratio={float(p_ratio.min())}"
        assert float(sat.min()) >= -12.05
        assert float(sat.max()) <= 2.51

    # 3. Finite-difference gradient check across saturation knee.
    cp_r = torch.tensor([[-500.0, -12.0, -3.5, 0.0, 2.5, 50.0]], dtype=torch.float64, requires_grad=True)
    m_t = torch.tensor([0.35], dtype=torch.float64)
    y = saturate_panel_cp(cp_r, m_t)
    w = torch.linspace(0.5, 1.5, cp_r.shape[1], dtype=torch.float64).unsqueeze(0)
    (g_ad,) = torch.autograd.grad((y * w).sum(), cp_r)
    assert torch.isfinite(g_ad).all()
    eps = 1e-6
    for j in range(cp_r.shape[1]):
        dp = torch.zeros_like(cp_r)
        dp[0, j] = eps
        with torch.no_grad():
            fd = float((((saturate_panel_cp(cp_r + dp, m_t) - saturate_panel_cp(cp_r - dp, m_t)) * w).sum()) / (2.0 * eps))
        assert abs(float(g_ad[0, j]) - fd) < 1e-5


def test_v5_full_3d_coordinates_separate_stacked_multilayer_surfaces():
    """Universal 3D coordinates (xi_glob, eta_glob, zeta_glob, zeta_rel_layer) preserve full XYZ rank and separate stacked shells."""
    from panel.neural import build_geometry_features
    w_lo = make_wing(chord_panels=4, span_panels=4, span=2.0, chord=1.0, thickness=0.06, camber=0.0, wake_panels=1)
    w_hi = make_wing(chord_panels=4, span_panels=4, span=2.0, chord=1.0, thickness=0.06, camber=0.0, wake_panels=1)
    xyz_lo = np.asarray(w_lo.xyz, dtype=np.float64)
    f_lo = np.asarray(w_lo.faces, dtype=np.int64)
    xyz_hi = np.asarray(w_hi.xyz, dtype=np.float64) + np.array([0.0, 0.0, 0.35])
    f_hi = np.asarray(w_hi.faces, dtype=np.int64) + len(xyz_lo)

    xyz_all = torch.tensor(np.vstack([xyz_lo, xyz_hi]), dtype=torch.float64)
    faces_all = torch.tensor(np.vstack([f_lo, f_hi]), dtype=torch.long)
    # Deliberately collapse component_id to 0 (single fused manifold, worst-case for z_mid aliasing)
    comp_zero = torch.zeros((len(faces_all),), dtype=torch.long)
    geom = surface_geometry_from_xyz(
        xyz_all, faces_all, ref_area=4.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0), component_id=comp_zero
    )
    gf, _, _, _ = build_geometry_features(geom, alpha_deg=5.0, mach=0.0, reynolds=2e6, feature_version="v5")
    assert gf.shape[-1] == 20

    # Exact linear reconstructibility of all 3 physical coordinates (x, y, z) from geom_features
    X = torch.cat((gf[0], torch.ones((gf.shape[1], 1), dtype=torch.float64)), dim=1)
    for axis in range(3):
        y = geom.centers[0, :, axis]
        beta = torch.linalg.lstsq(X, y.unsqueeze(1), driver="gelsd").solution
        r2 = 1.0 - float((y.unsqueeze(1) - X @ beta).square().sum() / (y - y.mean()).square().sum())
        assert r2 > 0.999999, f"Expected R^2 > 0.999999 on axis {axis}, got {r2:.6f}"

    # Upper-facing (n_z > 0.5) faces on lower vs upper stacked shells MUST be clearly separated
    n_lo = len(f_lo)
    up_lo = (geom.normals[0, :n_lo, 2] > 0.5)
    up_hi = (geom.normals[0, n_lo:, 2] > 0.5)
    assert bool(up_lo.any()) and bool(up_hi.any())
    z_sep = float(gf[0, n_lo:, 18][up_hi].mean() - gf[0, :n_lo, 18][up_lo].mean())
    layer_sep = float(gf[0, n_lo:, 19][up_hi].mean() - gf[0, :n_lo, 19][up_lo].mean())
    assert z_sep > 0.30, f"Expected zeta_glob separation > 0.30, got {z_sep:.4f}"
    assert layer_sep > 0.50, f"Expected zeta_rel_layer separation > 0.50, got {layer_sep:.4f}"


