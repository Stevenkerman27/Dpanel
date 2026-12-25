"""Fast unit tests (< 3 s) for FEATURE_SCHEMA_V5 (native 4-channel Conway actuator-disk inputs)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from panel.actuator_disk import ActuatorDisk
from panel.neural import (
    FEATURE_SCHEMA_V5,
    AphynityCorrectionNet,
    DirectAeroNet,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    attach_actuator_disk_fields,
    build_derived_features,
    build_geometry_features,
    build_risk_summary,
    face_neighbors_k3,
    feature_dims,
    feature_mach_index,
    gothert_pullback_outlet,
    gothert_transform_surface_geometry,
    risk_feature_dim,
    surface_geometry_from_xyz,
)
from panel.p1_lifting_g1 import make_wing
from tools.neural.training_common import _collate_cases, _to_device


def _make_half_wing_tensors():
    wing = make_wing(chord_panels=4, span_panels=4, span=2.0, wake_panels=2)
    half = wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]
    ids, idx = np.unique(half, return_inverse=True)
    xyz = torch.from_numpy(wing.xyz[ids].astype(np.float64))
    faces = torch.from_numpy(idx.reshape(half.shape).astype(np.int64))
    nbr, nmask = face_neighbors_k3(faces, xyz)
    return xyz, faces, nbr, nmask, float(wing.reference_area), float(wing.chord)


def test_v5_dims_and_zero_disk_reduction_to_v4():
    assert FEATURE_SCHEMA_V5 == "dpanel_p3_features_v5"
    assert feature_dims("v5") == (16, 13, 3)
    assert feature_mach_index("v5") == 1
    assert risk_feature_dim("v5") == risk_feature_dim("v4") + 4

    xyz, faces, nbr, nmask, s_ref, c_ref = _make_half_wing_tensors()
    geom = surface_geometry_from_xyz(
        xyz.float(), faces, neighbors=nbr, neighbor_mask=nmask,
        ref_area=s_ref, ref_chord=c_ref, ref_point=(0.25, 0.0, 0.0), symmetry_factor=2.0,
    )
    nf = faces.shape[0]
    outlet = PanelOutlet(
        cp=torch.full((1, nf), -0.35, dtype=torch.float32),
        u_e=torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32).repeat(1, nf, 1),
        phi=torch.linspace(-0.2, 0.2, nf, dtype=torch.float32).unsqueeze(0),
    )

    g4, c4, _, _ = build_geometry_features(geom, 4.0, 0.30, 3e6, feature_version="v4")
    g5, c5, _, _ = build_geometry_features(geom, 4.0, 0.30, 3e6, feature_version="v5")
    assert g5.shape == (1, nf, 16)
    assert torch.allclose(g5[..., :12], g4, atol=1e-6)
    assert torch.allclose(g5[..., 12:16], torch.zeros_like(g5[..., 12:16]), atol=0.0)
    assert torch.allclose(c5, c4, atol=1e-6)

    d4 = build_derived_features(geom, outlet, 4.0, 0.30, 3e6, feature_version="v4")
    d5 = build_derived_features(geom, outlet, 4.0, 0.30, 3e6, feature_version="v5")
    assert d5.phys_features.shape == (1, nf, 13)
    assert torch.allclose(d5.phys_features, d4.phys_features, atol=1e-6)
    assert torch.allclose(d5.m_loc, d4.m_loc, atol=1e-6)


def test_v5_conway_disk_fields_gothert_and_autograd():
    xyz, faces, nbr, nmask, s_ref, c_ref = _make_half_wing_tensors()
    xyz_req = xyz.clone().requires_grad_(True)
    geom0 = surface_geometry_from_xyz(
        xyz_req, faces, neighbors=nbr, neighbor_mask=nmask,
        ref_area=s_ref, ref_chord=c_ref, ref_point=(0.25, 0.0, 0.0), symmetry_factor=2.0,
    )
    disk = ActuatorDisk(
        name="tractor_0", center=(-0.25, 0.45, 0.0), axis=(1.0, 0.0, 0.0),
        diameter=0.60, hub_diameter=0.12, Tc=0.35, Qc=0.20,
        spin=-1, mirror_spin="counter", swirl=True, loading="conway_elliptic",
    )
    tc_param = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    geom_d = attach_actuator_disk_fields(
        geom0, [disk], 6.0, param_overrides=[{"Tc": tc_param}],
    )
    assert geom_d.disk_vel is not None and geom_d.disk_dcp0 is not None
    assert float(geom_d.disk_vel.abs().max()) > 0.05
    assert float(geom_d.disk_dcp0.max()) > 0.1

    nf = faces.shape[0]
    outlet = PanelOutlet(
        cp=torch.full((1, nf), -0.45, dtype=torch.float64),
        u_e=torch.tensor([[[1.05, 0.0, 0.0]]], dtype=torch.float64).repeat(1, nf, 1),
        phi=torch.linspace(-0.1, 0.1, nf, dtype=torch.float64).unsqueeze(0),
    )

    # Göthert transform + pullback round-trip consistency on disk_dcp0
    geom_g, a_g, beta = gothert_transform_surface_geometry(geom_d, 6.0, 0.45)
    assert geom_g.disk_vel is not None and geom_g.disk_dcp0 is not None
    b2 = beta * beta
    assert torch.allclose(geom_g.disk_dcp0, geom_d.disk_dcp0 * b2[:, None], atol=1e-12)
    pb_disk = gothert_pullback_outlet(
        PanelOutlet(cp=geom_g.disk_dcp0, u_e=torch.zeros_like(geom_g.disk_vel), phi=None),
        geom_d, 6.0, a_g, beta,
    )
    assert torch.allclose(pb_disk.cp, geom_d.disk_dcp0, atol=1e-12)

    # Slipstream total-pressure rise raises effective local Mach relative to unblown case
    d_unblown = build_derived_features(geom0, outlet, 6.0, 0.45, 3e6, feature_version="v5")
    d_blown = build_derived_features(geom_d, outlet, 6.0, 0.45, 3e6, feature_version="v5")
    assert torch.isfinite(d_blown.geom_features).all() and torch.isfinite(d_blown.phys_features).all()
    assert float(d_blown.geom_features[..., 12:16].abs().max()) > 0.1
    assert float(d_blown.m_loc.max()) > float(d_unblown.m_loc.max())

    # End-to-end differentiable forward + backward w.r.t. xyz and disk Tc across F_hat_p, F_a, Hybrid, Direct
    torch.manual_seed(0)
    surr = PanelSurrogateNet(
        width=16, heads=2, layers=1, slices=(4,), use_local_k3=True,
        feature_version="v5", gothert_wrapper=True,
    ).double()
    corr = AphynityCorrectionNet(
        backbone="hybrid_k3", width=16, edge_width=8, heads=2, layers=1, slices=(4,),
        feature_version="v5", suction_saturation=True,
    ).double()
    hybrid = HybridAeroModel(corr, panel_surrogate=surr).double()
    out_exact = hybrid(geom_d, 6.0, 0.45, 3e6, panel_outlet=outlet)
    out_fast = hybrid(geom_d, 6.0, 0.45, 3e6)
    loss = out_exact["CL"].sum() + out_fast["CD"].sum()
    loss.backward()
    assert xyz_req.grad is not None and torch.isfinite(xyz_req.grad).all() and float(xyz_req.grad.abs().max()) > 0.0
    assert tc_param.grad is not None and torch.isfinite(tc_param.grad) and abs(float(tc_param.grad)) > 0.0

    # Risk summary dimension matches risk_feature_dim("v5")
    r_sum = build_risk_summary(
        geom_d.detach() if hasattr(geom_d, "detach") else surface_geometry_from_xyz(
            xyz.float(), faces, neighbors=nbr, neighbor_mask=nmask,
            ref_area=s_ref, ref_chord=c_ref, ref_point=(0.25, 0.0, 0.0), symmetry_factor=2.0,
            disk_vel=geom_d.disk_vel.detach().float(), disk_dcp0=geom_d.disk_dcp0.detach().float(),
        ),
        build_derived_features(
            surface_geometry_from_xyz(
                xyz.float(), faces, neighbors=nbr, neighbor_mask=nmask,
                ref_area=s_ref, ref_chord=c_ref, ref_point=(0.25, 0.0, 0.0), symmetry_factor=2.0,
                disk_vel=geom_d.disk_vel.detach().float(), disk_dcp0=geom_d.disk_dcp0.detach().float(),
            ),
            PanelOutlet(cp=outlet.cp.detach().float(), u_e=outlet.u_e.detach().float(), phi=outlet.phi.detach().float()),
            6.0, 0.45, 3e6, feature_version="v5",
        ),
        out_fast["delta_cp"].detach().float(),
        out_fast["delta_cf"].detach().float(),
        feature_version="v5",
    )
    assert r_sum.shape == (1, risk_feature_dim("v5"))

    # DirectAeroNet(v5) & _collate_cases propagation
    direct = DirectAeroNet(width=16, edge_width=8, heads=2, layers=1, slices=(4,), feature_version="v5")
    rec = {
        "case_name": "c0", "geom_name": "g0", "dataset": "probe",
        "xyz": xyz.float(), "faces": faces, "neighbors": nbr, "neighbor_mask": nmask,
        "ref_area": s_ref, "ref_chord": c_ref, "ref_point": (0.25, 0.0, 0.0),
        "cp_panel": outlet.cp[0].detach().float(), "u_e_panel": outlet.u_e[0].detach().float(),
        "phi_panel": outlet.phi[0].detach().float(),
        "disk_vel": geom_d.disk_vel[0].detach().float(),
        "disk_dcp0": geom_d.disk_dcp0[0].detach().float(),
        "alpha_deg": 6.0, "mach": 0.45, "reynolds": 3e6,
        "half_model": True, "symmetry": True, "symmetry_factor": 2.0,
    }
    batch = _to_device(_collate_cases([rec]), torch.device("cpu"))
    assert batch["geom"].disk_vel is not None and batch["geom"].disk_dcp0 is not None
    d_out = direct(batch["geom"], batch["alpha_deg"], batch["mach"], batch["reynolds"])
    assert torch.isfinite(d_out["cp"]).all() and torch.isfinite(d_out["cf"]).all()
