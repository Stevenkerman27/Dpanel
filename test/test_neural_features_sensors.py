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
