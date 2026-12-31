"""Shapley/SAGE interpretability & Mach compressibility boundary audit for Track 1 v4 models.

Evaluates BOTH:
  1. ``PanelSurrogateNet`` (F_hat_p, 14 channels, 5 physical groups, exact 2^5=32 coalitions)
  2. ``AphynityCorrectionNet`` (F_a, 28 channels, 8 physical groups, exact 2^8=256 coalitions)

Measures:
  - Output SHAP (signed & |phi_j|) on predicted loads/field magnitudes
  - SAGE loss-reduction Shapley (Covert et al. 2020): reduction in physical error against
    exact DPanel teacher (F_hat_p) or true RANS/taps (F_a)
  - Regime- and dataset-conditioned attributions
  - Physical directional understanding checks (e.g., sin_alpha->CL, Mach->Cp, stagnation 1/beta^2
    overshoot correction toward isentropic Cp_0(M_inf), Stratford/cp_rec high-alpha effect,
    zero check on w_wake_cross_n for single-body fold_0)
  - Direct Mach compressibility division-of-labor experiment comparing M=0 incompressible
    fixed-wake vs M=M_inf 3D Gothert fixed-wake vs vacuum-saturated Cp vs full Track 1 (Gothert+F_a)

All outputs (JSON metrics + PNG figures) are saved strictly inside the corresponding
``models/panel_surrogate/<exp>/`` and ``models/rans_head/<exp>/`` directories.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.compressibility import validate_mach
from panel.neural import (
    AphynityCorrectionNet,
    DerivedPanelFeatures,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    SurfaceGeometry,
    build_derived_features,
    build_geometry_features,
    build_panel_mesh,
    feature_dims,
    integrate_surface_loads,
    solve_exact_panel_outlet,
)
from panel.neural.features import gothert_pullback_outlet, saturate_panel_cp, trailing_edge_jump
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _to_device,
    load_unified_cv_records,
)

# ---------------------------------------------------------------------------
# Canonical v4 Channel & Physical-Group Catalogs
# ---------------------------------------------------------------------------

SURROGATE_V4_CHANNELS: tuple[str, ...] = (
    "dx_mid", "y_rel", "z_mid",
    "n_x", "n_y", "n_z",
    "xi_hat", "log_c_loc", "tc_loc", "cos_lam_le",
    "kappa_h", "psi_crease",
    "disk_vx", "disk_vy", "disk_vz", "disk_dcp0",
    "xi_glob", "eta_glob", "zeta_glob", "zeta_rel_layer",
    "sin_alpha", "Mach",
)

SURROGATE_V4_GROUPS: dict[str, tuple[int, ...]] = {
    "planform_pos": (0, 1, 2, 16, 17, 18, 19),
    "surface_normals": (3, 4, 5),
    "section_shape": (6, 7, 8, 9),
    "curvature_crease": (10, 11),
    "actuator_disk": (12, 13, 14, 15),
    "inviscid_flow_cond": (20, 21),
}

CORRECTION_V4_CHANNELS: tuple[str, ...] = (
    "g_dx_mid", "g_y_rel", "g_z_mid",
    "g_n_x", "g_n_y", "g_n_z",
    "g_xi_hat", "g_log_c_loc", "g_tc_loc", "g_cos_lam_le",
    "g_kappa_h", "g_psi_crease",
    "g_disk_vx", "g_disk_vy", "g_disk_vz", "g_disk_dcp0",
    "g_xi_glob", "g_eta_glob", "g_zeta_glob", "g_zeta_rel_layer",
    "p_asinh_cp", "p_ue_out",
    "p_dcp_s1", "p_dcp_t2",
    "p_psi_sonic", "p_xi_stag", "p_cp_rec", "p_stratford", "p_kappa_aniso",
    "p_asinh_phi", "p_w_wake_cross_n", "p_du_wake_deflect_n", "p_div_s1",
    "p_psi_uhlman", "p_psi_wake_q",
    "c_sin_alpha", "c_Mach", "c_log10_Re",
)

CORRECTION_V4_GROUPS: dict[str, tuple[int, ...]] = {
    "geom_position_normals": (0, 1, 2, 3, 4, 5, 16, 17, 18, 19),
    "geom_section_curvature": (6, 7, 8, 9, 10, 11),
    "actuator_disk": (12, 13, 14, 15),
    "panel_cp_crossflow": (20, 21),
    "pressure_gradients": (22, 23),
    "bl_recovery_separation": (25, 26, 27, 28),
    "v4_wake_causal": (29, 30, 31, 32, 33, 34),
    "compressibility_mach": (24, 36),
    "incidence_reynolds": (35, 37),
}


def _isentropic_cp0(mach: float | np.ndarray, gamma: float = 1.4) -> float | np.ndarray:
    """Exact isentropic stagnation pressure coefficient C_{p,0}(M) for compressible ideal gas."""
    m = np.asarray(mach, dtype=np.float64)
    m2 = m * m
    p0_over_p = np.power(1.0 + 0.5 * (gamma - 1.0) * m2, gamma / (gamma - 1.0))
    cp0 = np.where(m > 1e-6, (p0_over_p - 1.0) / (0.5 * gamma * np.maximum(m2, 1e-12)), 1.0)
    return float(cp0) if np.ndim(mach) == 0 else cp0


def _shapley_weights(num_groups: int) -> np.ndarray:
    """Exact combinatorial Shapley weight w(|S|) = |S|!(G-|S|-1)!/G!."""
    g_fact = math.factorial(num_groups)
    return np.array(
        [math.factorial(s) * math.factorial(num_groups - s - 1) / g_fact for s in range(num_groups)],
        dtype=np.float64,
    )


def _area_weighted_rmse(pred: torch.Tensor, target: torch.Tensor, areas: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = areas * mask.to(dtype=pred.dtype)
    denom = w.sum(dim=1).clamp_min(1e-12)
    return torch.sqrt(((pred - target).square() * w).sum(dim=1) / denom)


def _area_weighted_rms(field: torch.Tensor, areas: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = areas * mask.to(dtype=field.dtype)
    denom = w.sum(dim=1).clamp_min(1e-12)
    if field.ndim == 3:
        return torch.sqrt((field.square().sum(dim=-1) * w).sum(dim=1) / denom)
    return torch.sqrt((field.square() * w).sum(dim=1) / denom)


def _taps_rmse_per_case(cp_pred: torch.Tensor, targets: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    idx = targets["tap_face_idx"]
    tw = targets["tap_weights"]
    tcp = targets["tap_cp"]
    tm = targets["tap_mask"].to(dtype=cp_pred.dtype)
    n_f = cp_pred.shape[1]
    gathered = torch.gather(cp_pred.unsqueeze(1).expand(-1, idx.shape[1], -1), 2, idx.clamp(0, max(n_f - 1, 0)))
    pred_tap = (gathered * tw).sum(dim=-1)
    cnt = tm.sum(dim=1)
    mse = ((pred_tap - tcp).square() * tm).sum(dim=1) / cnt.clamp_min(1.0)
    return torch.sqrt(mse), cnt > 0


# ---------------------------------------------------------------------------
# Coalition Forward Helpers (intervening on EVERY skip/FiLM/edge path)
# ---------------------------------------------------------------------------

def eval_surrogate_coalition(
    model: PanelSurrogateNet,
    geom: SurfaceGeometry,
    x_full: torch.Tensor,
    u_bg: torch.Tensor,
    mask_1d: torch.Tensor,
    alpha_deg: torch.Tensor,
    *,
    work_geom: SurfaceGeometry | None = None,
    alpha_g_deg: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate ``PanelSurrogateNet`` under feature coalition ``mask_1d`` ([14] or [13] if Göthert-wrapped)."""
    is_gw = bool(getattr(model, "gothert_wrapper", False))
    w_geom = work_geom if (is_gw and work_geom is not None) else geom
    valid_2d = w_geom.valid.to(dtype=x_full.dtype)
    valid_f = valid_2d.unsqueeze(-1)
    bg = u_bg.to(dtype=x_full.dtype, device=x_full.device)
    if bg.ndim == 1:
        bg = bg.view(1, 1, -1)
    elif bg.ndim == 2:
        bg = bg.unsqueeze(1)
    m_b = mask_1d.to(dtype=torch.bool, device=x_full.device).view(1, 1, -1)
    x_coal = torch.where(m_b, x_full, bg.expand_as(x_full)) * valid_f
    cond_dim = int(getattr(model, "inviscid_cond_dim", 2))
    geom_dim = feature_dims(str(getattr(model, "feature_version", "v5")))[0]
    inviscid_cond = x_coal[:, 0, geom_dim : geom_dim + cond_dim]

    hidden, _ = model.encode_trunk(
        x_coal,
        w_geom,
        global_cond=inviscid_cond,
        use_k3=model.use_local_k3,
        include_normal_dot=model.include_normal_dot,
        return_balance=False,
    )
    raw_out = model.head(hidden) * model.out_std.to(hidden) + model.out_mean.to(hidden)
    cp = raw_out[..., 0] * valid_2d
    u_raw = raw_out[..., 1:4]
    u_tan = (u_raw - (u_raw * w_geom.normals).sum(dim=-1, keepdim=True) * w_geom.normals) * valid_f
    phi_out = None
    if model.predict_phi:
        phi_raw = raw_out[..., 4] * valid_2d
        w_a = (w_geom.areas * valid_2d).clamp_min(0.0)
        phi_mean = (phi_raw * w_a).sum(dim=1, keepdim=True) / w_a.sum(dim=1, keepdim=True).clamp_min(1e-12)
        phi_out = (phi_raw - phi_mean) * valid_2d
    if is_gw:
        assert alpha_g_deg is not None and beta is not None
        out_p = gothert_pullback_outlet(PanelOutlet(cp=cp, u_e=u_tan, phi=phi_out), geom, alpha_deg, alpha_g_deg, beta)
        cp, u_tan, phi_out = out_p.cp, out_p.u_e, out_p.phi
    zero_cf = torch.zeros_like(u_tan)
    loads = integrate_surface_loads(cp, zero_cf, geom, alpha_deg)
    return {
        "cp": cp,
        "u_e": u_tan,
        "phi": phi_out if phi_out is not None else torch.zeros_like(cp),
        "CL": loads["CL"],
        "CDp": loads["CD"],
        "CMy": loads["CM_y"],
    }


def eval_correction_coalition(
    corr: AphynityCorrectionNet,
    geom: SurfaceGeometry,
    derived: DerivedPanelFeatures,
    x_full: torch.Tensor,
    u_bg: torch.Tensor,
    mask_1d: torch.Tensor,
    alpha_deg: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate ``AphynityCorrectionNet`` under feature coalition ``mask_1d`` [28].

    Masks ALL four pathways simultaneously: main input ``x_raw``, PGML ``phys_skip``,
    FiLM ``global_cond``, and ``K=3`` edge ``cp_panel`` delta-pressure. Holds physical
    baselines ``(cp_base, cf_base)`` fixed as the case carrier so residual attributions
    measure purely what F_a learns from each feature.
    """
    valid_2d = geom.valid.to(dtype=x_full.dtype)
    valid_f = valid_2d.unsqueeze(-1)
    bg = u_bg.to(dtype=x_full.dtype, device=x_full.device)
    if bg.ndim == 1:
        bg = bg.view(1, 1, -1)
    elif bg.ndim == 2:
        bg = bg.unsqueeze(1)
    m_b = mask_1d.to(dtype=torch.bool, device=x_full.device).view(1, 1, -1)
    x_coal = torch.where(m_b, x_full, bg.expand_as(x_full)) * valid_f
    geom_dim = feature_dims(str(getattr(corr, "feature_version", "v5")))[0]
    n_phys_c = int(corr.phys_mean.numel())
    phys_coal = x_coal[..., geom_dim : geom_dim + n_phys_c]
    phys_norm = (
        (phys_coal - corr.phys_mean.to(phys_coal))
        / corr.phys_std.to(phys_coal).clamp_min(1e-6)
    )
    cond_coal = x_coal[:, 0, geom_dim + n_phys_c : geom_dim + n_phys_c + 3]
    if bool(mask_1d[geom_dim].item()):
        cp_edge_coal = derived.cp_panel
    else:
        cp_edge_coal = torch.sinh(x_coal[..., geom_dim].clamp(-10.0, 10.0)) * valid_2d

    hidden, _ = corr.encode_trunk(
        x_coal,
        geom,
        phys_features=phys_norm,
        global_cond=cond_coal,
        cp_panel=cp_edge_coal,
        use_k3=(corr.backbone == "hybrid_k3"),
        include_normal_dot=corr.include_normal_dot,
        return_balance=False,
    )
    raw = corr.out_head(corr.out_norm(hidden))
    cp_base = corr.effective_cp_base(derived, geom.valid)
    if corr.correct_mode == "cf_only":
        delta_cp = torch.zeros_like(derived.cp_panel)
    elif corr.head_mode == "additive":
        delta_cp = raw[..., 1] * valid_2d
    else:
        delta_cp = (torch.tanh(raw[..., 0]) * cp_base + raw[..., 1]) * valid_2d
    if corr.correct_mode == "cp_only":
        delta_cf = torch.zeros_like(derived.cf_base)
    elif corr.intrinsic_cf:
        dcf_s1 = raw[..., 2:3] * corr.cf_output_scale
        dcf_t2 = raw[..., 3:4] * corr.cf_output_scale
        delta_cf = (dcf_s1 * derived.s1_hat + dcf_t2 * derived.t2_hat) * valid_f
    else:
        dcf_raw = raw[..., 2:5] * corr.cf_output_scale
        delta_cf = (dcf_raw - (dcf_raw * geom.normals).sum(dim=-1, keepdim=True) * geom.normals) * valid_f

    cp_hat = cp_base + delta_cp
    cf_hat = derived.cf_base + delta_cf
    loads = integrate_surface_loads(cp_hat, cf_hat, geom, alpha_deg)
    return {
        "cp": cp_hat,
        "cf": cf_hat,
        "delta_cp": delta_cp,
        "delta_cf": delta_cf,
        "CL": loads["CL"],
        "CD": loads["CD"],
        "CDp": loads["CD_pressure"],
        "CDf": loads["CD_friction"],
        "CMy": loads["CM_y"],
    }


def _surrogate_metrics_vec(
    out: dict[str, torch.Tensor],
    geom: SurfaceGeometry,
    tgt: PanelOutlet,
    tgt_loads: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Per-case scalar outputs & errors for ``PanelSurrogateNet``."""
    v = geom.valid
    v_main = v & (tgt.cp.abs() <= 10.0)
    u_err = torch.sqrt(((out["u_e"] - tgt.u_e).square().mean(dim=-1) * geom.areas * v.float()).sum(dim=1) / (geom.areas * v.float()).sum(dim=1).clamp_min(1e-12))
    gamma_rmse = torch.zeros_like(out["CL"])
    if geom.te_top_face is not None and geom.te_bot_face is not None and geom.te_valid is not None and geom.te_valid.shape[1] > 0:
        tv = geom.te_valid.to(dtype=out["phi"].dtype)
        gp = trailing_edge_jump(geom, out["phi"])
        gt = trailing_edge_jump(geom, tgt.phi)
        gamma_rmse = torch.sqrt(((gp - gt).square() * tv).sum(dim=1) / tv.sum(dim=1).clamp_min(1.0))
    return {
        # Outputs (for output SHAP)
        "out_CL": out["CL"],
        "out_CDp": out["CDp"] * 1e4,
        "out_CMy": out["CMy"],
        "out_cp_rms": _area_weighted_rms(out["cp"], geom.areas, v),
        "out_phi_rms": _area_weighted_rms(out["phi"], geom.areas, v),
        # Errors (SAGE = err(S) - err(S U {j}), positive = reduces error)
        "err_Cp_rmse": _area_weighted_rmse(out["cp"], tgt.cp, geom.areas, v),
        "err_Cp_main_rmse": _area_weighted_rmse(out["cp"], tgt.cp, geom.areas, v_main),
        "err_u_e_rmse": u_err,
        "err_phi_rmse": _area_weighted_rmse(out["phi"], tgt.phi, geom.areas, v),
        "err_gamma_te_rmse": gamma_rmse,
        "err_CL_mae": (out["CL"] - tgt_loads["CL"]).abs(),
        "err_CDp_cts": (out["CDp"] - tgt_loads["CD"]).abs() * 1e4,
        "err_CMy_mae": (out["CMy"] - tgt_loads["CM_y"]).abs(),
    }


def _correction_metrics_vec(
    out: dict[str, torch.Tensor],
    geom: SurfaceGeometry,
    targets: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Per-case scalar outputs & errors for ``AphynityCorrectionNet``."""
    v = geom.valid
    has_cp = targets["has_surface_cp"].to(dtype=out["cp"].dtype)
    has_cf = targets["has_surface_cf"].to(dtype=out["cf"].dtype)
    im = targets["integral_mask"].to(dtype=out["CL"].dtype)
    t_loads = targets["integral_loads"]
    cp_err = _area_weighted_rmse(out["cp"], targets["surface_cp"], geom.areas, v)
    cf_err = torch.sqrt(
        ((out["cf"] - targets["surface_cf"]).square().mean(dim=-1) * geom.areas * v.float()).sum(dim=1)
        / (geom.areas * v.float()).sum(dim=1).clamp_min(1e-12)
    )
    tap_err, has_tap = _taps_rmse_per_case(out["cp"], targets)
    return {
        # Outputs
        "out_CL": out["CL"],
        "out_CD_cts": out["CD"] * 1e4,
        "out_CDf_cts": out["CDf"] * 1e4,
        "out_CMy": out["CMy"],
        "out_dcp_rms": _area_weighted_rms(out["delta_cp"], geom.areas, v),
        "out_dcf_rms": _area_weighted_rms(out["delta_cf"], geom.areas, v) * 1e3,
        # Errors (masked by availability during aggregation)
        "err_Cp_rmse": cp_err,
        "err_Cf_rmse": cf_err,
        "err_taps_rmse": tap_err,
        "err_CL_mae": (out["CL"] - t_loads[:, 0]).abs(),
        "err_CD_cts": (out["CD"] - t_loads[:, 1]).abs() * 1e4,
        "err_CMy_mae": (out["CMy"] - t_loads[:, 2]).abs(),
        # Validity masks (not averaged as Shapley)
        "_has_cp": has_cp,
        "_has_cf": has_cf,
        "_has_tap": has_tap.to(dtype=out["cp"].dtype),
        "_has_CL": im[:, 0],
        "_has_CD": im[:, 1],
        "_has_CMy": im[:, 2],
    }


def compute_exact_grouped_shapley(
    eval_mask_fn,
    groups: dict[str, tuple[int, ...]],
    n_channels: int,
    metric_keys: tuple[str, ...],
    err_keys: tuple[str, ...],
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Compute exact 2^G coalition Shapley values (output SHAP & SAGE error reduction)."""
    g_names = list(groups.keys())
    g_cnt = len(g_names)
    weights = _shapley_weights(g_cnt)
    n_coal = 1 << g_cnt

    # Cache all 2^G coalition evaluations on CPU float64 for exact zero-rounding accumulation
    coal_vals: list[dict[str, np.ndarray]] = []
    for bm in range(n_coal):
        m = torch.zeros((n_channels,), dtype=torch.bool, device=device)
        for gi, gn in enumerate(g_names):
            if (bm >> gi) & 1:
                for ci in groups[gn]:
                    m[ci] = True
        res = eval_mask_fn(m)
        coal_vals.append({k: res[k].detach().double().cpu().numpy() for k in res})

    n_cases = len(coal_vals[0][metric_keys[0]])
    phi_signed: dict[str, np.ndarray] = {k: np.zeros((n_cases, g_cnt), dtype=np.float64) for k in metric_keys}
    for bm in range(n_coal):
        s_size = bm.bit_count()
        for gi in range(g_cnt):
            if (bm >> gi) & 1:
                continue
            bm_plus = bm | (1 << gi)
            w = weights[s_size]
            for k in metric_keys:
                delta = coal_vals[bm_plus][k] - coal_vals[bm][k]
                if k in err_keys:
                    # SAGE: positive = feature REDUCES prediction error
                    delta = -delta
                phi_signed[k][:, gi] += w * delta

    # Efficiency verification: sum_g phi_g == v(full) - v(empty)
    eff_err: dict[str, torch.Tensor] = {}
    full_bm = n_coal - 1
    for k in metric_keys:
        rhs = coal_vals[full_bm][k] - coal_vals[0][k]
        if k in err_keys:
            rhs = -rhs
        eff_err[k] = torch.tensor(float(np.max(np.abs(phi_signed[k].sum(axis=1) - rhs))))

    out = {
        k: {
            "signed": torch.from_numpy(phi_signed[k]),
            "empty": torch.from_numpy(coal_vals[0][k]),
            "full": torch.from_numpy(coal_vals[full_bm][k]),
        }
        for k in metric_keys
    }
    return out, eff_err


def compute_antithetic_channel_shapley(
    eval_mask_fn_with_bg,
    bg_samples: list[torch.Tensor],
    n_channels: int,
    metric_keys: tuple[str, ...],
    err_keys: tuple[str, ...],
    *,
    seed: int = 42,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Antithetic permutation Shapley/SAGE across individual channels using real background draws."""
    rng = random.Random(seed)
    m_pairs = len(bg_samples)
    total_perms = 2 * m_pairs
    first_res = eval_mask_fn_with_bg(torch.ones((n_channels,), dtype=torch.bool, device=device), bg_samples[0])
    n_cases = int(first_res[metric_keys[0]].shape[0])
    full_np = {k: first_res[k].detach().double().cpu().numpy() for k in metric_keys}

    phi_signed = {k: np.zeros((n_cases, n_channels), dtype=np.float64) for k in metric_keys}
    phi_abs = {k: np.zeros((n_cases, n_channels), dtype=np.float64) for k in metric_keys}
    empty_sum = {k: np.zeros((n_cases,), dtype=np.float64) for k in metric_keys}

    for bg in bg_samples:
        perm = list(range(n_channels))
        rng.shuffle(perm)
        for p_order in (perm, list(reversed(perm))):
            cur_mask = torch.zeros((n_channels,), dtype=torch.bool, device=device)
            prev_res = eval_mask_fn_with_bg(cur_mask, bg)
            prev_np = {k: prev_res[k].detach().double().cpu().numpy() for k in metric_keys}
            for k in metric_keys:
                empty_sum[k] += prev_np[k]
            for ch in p_order:
                cur_mask[ch] = True
                nxt_res = eval_mask_fn_with_bg(cur_mask, bg)
                nxt_np = {k: nxt_res[k].detach().double().cpu().numpy() for k in metric_keys}
                for k in metric_keys:
                    d = nxt_np[k] - prev_np[k]
                    if k in err_keys:
                        d = -d
                    phi_signed[k][:, ch] += d
                    phi_abs[k][:, ch] += np.abs(d)
                prev_np = nxt_np

    for k in metric_keys:
        phi_signed[k] /= total_perms
        phi_abs[k] /= total_perms
        empty_sum[k] /= total_perms

    eff_err: dict[str, torch.Tensor] = {}
    for k in metric_keys:
        rhs = full_np[k] - empty_sum[k]
        if k in err_keys:
            rhs = -rhs
        eff_err[k] = torch.tensor(float(np.max(np.abs(phi_signed[k].sum(axis=1) - rhs))))

    out = {
        k: {
            "signed": torch.from_numpy(phi_signed[k]),
            "abs": torch.from_numpy(phi_abs[k]),
            "empty": torch.from_numpy(empty_sum[k]),
            "full": torch.from_numpy(full_np[k]),
        }
        for k in metric_keys
    }
    return out, eff_err


def _sample_empirical_backgrounds(
    x_pool: list[np.ndarray],
    n_draws: int,
    *,
    seed: int = 123,
) -> list[np.ndarray]:
    """Draw empirical single-face feature vectors evenly across pooled cases."""
    rng = np.random.default_rng(seed)
    n_cases = len(x_pool)
    draws: list[np.ndarray] = []
    for _ in range(n_draws):
        ci = int(rng.integers(0, n_cases))
        mat = x_pool[ci]
        fi = int(rng.integers(0, mat.shape[0]))
        draws.append(mat[fi].astype(np.float32))
    return draws


def _stratified_subset(recs: list[dict], max_cases: int, *, seed: int = 42) -> list[dict]:
    if max_cases <= 0 or len(recs) <= max_cases:
        return list(recs)
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_ds[str(r.get("dataset", "unknown"))].append(r)
    rng = random.Random(seed)
    for lst in by_ds.values():
        rng.shuffle(lst)
    out: list[dict] = []
    # Proportional allocation with floor so smaller datasets (mf_vortexnet, optiwing3d) stay well represented
    ds_names = sorted(by_ds.keys())
    quotas: dict[str, int] = {}
    rem = max_cases
    for dn in ds_names:
        min_q = min(len(by_ds[dn]), max(24, max_cases // (2 * len(ds_names))))
        quotas[dn] = min_q
        rem -= min_q
    if rem > 0:
        spare_tot = sum(max(0, len(by_ds[dn]) - quotas[dn]) for dn in ds_names)
        for dn in ds_names:
            spare = max(0, len(by_ds[dn]) - quotas[dn])
            add = int(round(rem * (spare / max(spare_tot, 1))))
            quotas[dn] += min(spare, add)
    for dn in ds_names:
        out.extend(by_ds[dn][: quotas[dn]])
    if len(out) > max_cases:
        rng.shuffle(out)
        out = out[:max_cases]
    return out


# ---------------------------------------------------------------------------
# Plotting Helpers (strictly inside models/{panel_surrogate,rans_head}/<exp>/)
# ---------------------------------------------------------------------------

def _plot_surrogate_shapley(out_path: Path, report: dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ch_names = list(report["per_channel_sage"]["err_Cp_main_rmse"].keys())
    sage_cp = report["per_channel_sage"]["err_Cp_main_rmse"]
    sage_cl = report["per_channel_sage"]["err_CL_mae"]
    shap_cp = report["per_channel_abs_shap"]["out_cp_rms"]
    grp_names = list(report["grouped_exact_sage"]["err_Cp_main_rmse"].keys())
    grp_sage = report["grouped_exact_sage"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), constrained_layout=True)

    # Panel 1: Per-channel SAGE on Cp_main & |SHAP| on cp_rms
    y_pos = np.arange(len(ch_names))
    vals_cp = np.array([sage_cp[c] for c in ch_names])
    order = np.argsort(vals_cp)
    axes[0].barh(y_pos, vals_cp[order], color=["#2a788e" if v >= 0 else "#d95f02" for v in vals_cp[order]], height=0.72)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([ch_names[i] for i in order], fontsize=8.5)
    axes[0].axvline(0.0, color="#444", linewidth=0.9)
    axes[0].set_xlabel("SAGE Error Reduction (Cp_main RMSE)")
    axes[0].set_title("F̂_p Per-Channel SAGE (Cp_main)")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    # Panel 2: Exact 2^5 Grouped SAGE normalized share
    x_g = np.arange(len(grp_names))
    w = 0.20
    metrics_p = [("err_Cp_main_rmse", "Cp_main"), ("err_u_e_rmse", "u_e"), ("err_phi_rmse", "phi"), ("err_CL_mae", "CL")]
    colors = ["#1b9e77", "#7570b3", "#e7298a", "#d95f02"]
    for mi, (mk, ml) in enumerate(metrics_p):
        arr = np.array([grp_sage[mk][gn] for gn in grp_names])
        denom = max(float(np.sum(np.abs(arr))), 1e-12)
        axes[1].bar(x_g + (mi - 1.5) * w, 100.0 * arr / denom, width=w, label=ml, color=colors[mi])
    axes[1].set_xticks(x_g)
    axes[1].set_xticklabels(grp_names, rotation=24, ha="right", fontsize=8)
    axes[1].axhline(0.0, color="#444", linewidth=0.9)
    axes[1].set_ylabel("Exact Shapley Share (% of Σ|Φ|)")
    axes[1].set_title("F̂_p Exact 2^5 Grouped SAGE")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 3: Physical Directional Checks (sin_alpha -> CL & Mach -> cp_rms)
    sc = report["directional_scatter"]
    al = np.asarray(sc["alpha_deg"])
    phi_al = np.asarray(sc["phi_sin_alpha_to_CL"])
    ma = np.asarray(sc["mach"])
    phi_ma = np.asarray(sc["phi_mach_to_cp_rms"])
    c_sc = axes[2].scatter(al, phi_al, c=ma, cmap="viridis", s=18, alpha=0.78)
    cb = fig.colorbar(c_sc, ax=axes[2], shrink=0.88)
    cb.set_label("Mach M_∞")
    r_al = report["physics_checks"]["corr_sin_alpha_phi_CL_vs_alpha"]
    axes[2].set_xlabel("Angle of Attack α (deg)")
    axes[2].set_ylabel("Shapley φ(sin α → CL)")
    axes[2].set_title(f"Physics Check: φ(sin α → CL) vs α (r={r_al:+.3f})")
    axes[2].grid(True, linestyle=":", alpha=0.5)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_correction_shapley(out_path: Path, report: dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ch_names = list(CORRECTION_V4_CHANNELS)
    sage_cd = report["per_channel_sage"]["err_CD_cts"]
    sage_cp = report["per_channel_sage"]["err_Cp_rmse"]
    grp_names = list(CORRECTION_V4_GROUPS.keys())
    reg_grp = report["grouped_exact_sage_by_regime"]
    ds_grp = report["grouped_exact_sage_by_dataset"]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 6.2), constrained_layout=True)

    # Panel 1: All 28 channels SAGE on CD (counts)
    vals_cd = np.array([sage_cd[c] for c in ch_names])
    order = np.argsort(vals_cd)
    y_pos = np.arange(len(ch_names))
    axes[0].barh(y_pos, vals_cd[order], color=["#2b8cbe" if v >= 0 else "#d95f02" for v in vals_cd[order]], height=0.72)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([ch_names[i] for i in order], fontsize=7.5)
    axes[0].axvline(0.0, color="#444", linewidth=0.9)
    axes[0].set_xlabel("SAGE Error Reduction (CD counts)")
    axes[0].set_title("F_a All 28-Channel SAGE (CD MAE)")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    # Panel 2: Exact 2^8 Grouped SAGE by Regime (CD counts, normalized share)
    x_g = np.arange(len(grp_names))
    reg_keys = [k for k in ("attached_low_M", "high_subsonic_M35", "high_alpha_12deg") if k in reg_grp]
    w = 0.25
    rc = ["#1b9e77", "#7570b3", "#d95f02"]
    for ri, rk in enumerate(reg_keys):
        arr = np.array([reg_grp[rk]["err_CD_cts"].get(gn, 0.0) for gn in grp_names])
        denom = max(float(np.sum(np.abs(arr))), 1e-12)
        axes[1].bar(x_g + (ri - 1) * w, 100.0 * arr / denom, width=w, label=f"{rk} (n={reg_grp[rk]['count']})", color=rc[ri])
    axes[1].set_xticks(x_g)
    axes[1].set_xticklabels(grp_names, rotation=28, ha="right", fontsize=7.8)
    axes[1].axhline(0.0, color="#444", linewidth=0.9)
    axes[1].set_ylabel("Exact Shapley Share (% of Σ|Φ|)")
    axes[1].set_title("F_a Exact 2^8 Grouped SAGE by Regime (CD)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 3: Exact 2^8 Grouped SAGE by Dataset (Cp/taps error reduction)
    ds_keys = sorted(ds_grp.keys())
    mat = np.zeros((len(grp_names), len(ds_keys)), dtype=np.float64)
    for di, dk in enumerate(ds_keys):
        metric_use = "err_Cp_rmse" if ds_grp[dk].get("has_surface_cp", 0) > 0 else "err_taps_rmse"
        arr = np.array([ds_grp[dk][metric_use].get(gn, 0.0) for gn in grp_names])
        denom = max(float(np.sum(np.abs(arr))), 1e-12)
        mat[:, di] = 100.0 * arr / denom
    im = axes[2].imshow(mat, cmap="RdBu_r", vmin=-50.0, vmax=50.0, aspect="auto")
    axes[2].set_xticks(np.arange(len(ds_keys)))
    axes[2].set_xticklabels([f"{dk}\n(n={ds_grp[dk]['count']})" for dk in ds_keys], fontsize=8)
    axes[2].set_yticks(np.arange(len(grp_names)))
    axes[2].set_yticklabels(grp_names, fontsize=8)
    for gi in range(len(grp_names)):
        for di in range(len(ds_keys)):
            axes[2].text(di, gi, f"{mat[gi, di]:+.0f}%", ha="center", va="center", fontsize=7.5, color="#111")
    cb = fig.colorbar(im, ax=axes[2], shrink=0.82)
    cb.set_label("Share of Σ|Φ| (Cp / taps RMSE)")
    axes[2].set_title("F_a Group SAGE by Dataset (Cp / taps)")

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_mach_boundary(out_path: Path, mach_report: dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rows = mach_report["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)

    # Panel 1: Cp/taps RMSE vs Mach bin comparing M=0, 3D Gothert, Gothert+Sat, Full Track 1
    bins = mach_report["by_mach_bin"]
    labels = [b["label"] for b in bins]
    x = np.arange(len(labels))
    w = 0.20
    keys = [("cp_err_m0", "M=0 Incomp"), ("cp_err_gothert", "3D Gothert"), ("cp_err_sat", "Gothert+Sat"), ("cp_err_full", "Track 1 (Gothert+F_a)")]
    cols = ["#737373", "#3182bd", "#fd8d3c", "#2ca02c"]
    for ki, (k, lbl) in enumerate(keys):
        vals = [b[k] if b[k] is not None else 0.0 for b in bins]
        axes[0].bar(x + (ki - 1.5) * w, vals, width=w, label=lbl, color=cols[ki])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{b['label']}\n(n={b['count']})" for b in bins], fontsize=8.5)
    axes[0].set_ylabel("Mean Surface Cp / Taps RMSE")
    axes[0].set_title("Mach Division of Labor: Linear Gothert vs F_a")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 2: Stagnation Cp vs M_inf compared to theoretical 1/beta^2 and exact isentropic Cp_0(M)
    m_line = np.linspace(0.0, 0.65, 100)
    beta2_inv = 1.0 / (1.0 - m_line * m_line)
    cp0_isen = _isentropic_cp0(m_line)
    axes[1].plot(m_line, beta2_inv, "--", color="#3182bd", linewidth=1.8, label="Linear Gothert 1/β²")
    axes[1].plot(m_line, cp0_isen, "-", color="#111111", linewidth=2.0, label="Exact Isentropic Cp₀(M)")
    ms = np.array([r["mach"] for r in rows])
    sg = np.array([r["max_cp_gothert"] for r in rows])
    sf = np.array([r["max_cp_full"] for r in rows])
    sr = np.array([r["max_cp_rans"] for r in rows if r["max_cp_rans"] is not None])
    msr = np.array([r["mach"] for r in rows if r["max_cp_rans"] is not None])
    axes[1].scatter(ms, np.clip(sg, 0.0, 2.2), s=18, alpha=0.65, color="#3182bd", label="DPanel max Cp (Gothert)")
    axes[1].scatter(ms, np.clip(sf, 0.0, 2.2), s=18, alpha=0.75, color="#2ca02c", label="Track 1 max Cp (Gothert+F_a)")
    if len(sr) > 0:
        axes[1].scatter(msr, np.clip(sr, 0.0, 2.2), s=16, marker="x", alpha=0.70, color="#d95f02", label="RANS max Cp")
    axes[1].set_xlabel("Freestream Mach M_∞")
    axes[1].set_ylabel("Maximum Stagnation Cp")
    axes[1].set_ylim(0.85, 1.65)
    axes[1].set_title("Stagnation Overshoot: 1/β² vs Isentropic Cp₀(M)")
    axes[1].legend(fontsize=7.5, loc="upper left")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Audit Runners
# ---------------------------------------------------------------------------

def _audit_surrogate(
    ckpt_path: Path,
    recs: list[dict],
    device: torch.device,
    *,
    n_perms: int = 16,
    batch_size: int = 64,
    seed: int = 42,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PanelSurrogateNet(**ckpt["model_config"]).to(device).eval()
    model.load_state_dict(ckpt["panel_surrogate"])
    ds = PrecomputedAeroDataset(recs, seed=seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)

    # First pass: collect empirical feature pool + sanity-check full-coalition equivalence
    is_gw = bool(getattr(model, "gothert_wrapper", False))
    ch_names = SURROGATE_V4_CHANNELS[:13] if is_gw else SURROGATE_V4_CHANNELS
    grp_map = (
        {**{k: v for k, v in SURROGATE_V4_GROUPS.items() if k != "inviscid_flow_cond"}, "inviscid_flow_cond": (12,)}
        if is_gw
        else SURROGATE_V4_GROUPS
    )
    n_ch = len(ch_names)
    batches = [_to_device(raw, device) for raw in loader]
    x_pool: list[np.ndarray] = []
    meta_rows: list[dict] = []
    max_eq_diff = 0.0
    x_full_list: list[torch.Tensor] = []
    work_meta_list: list[tuple[SurfaceGeometry, torch.Tensor, torch.Tensor]] = []
    tgt_loads_list: list[dict[str, torch.Tensor]] = []

    with torch.no_grad():
        for b in batches:
            g = b["geom"]
            geom_w, geom_feat, inviscid_cond, a_g_deg, beta_t = model.build_surrogate_inputs(
                g, b["alpha_deg"], b["mach"]
            )
            cond_exp = inviscid_cond[:, None, :].expand(-1, geom_feat.shape[1], -1)
            x_raw = torch.cat((geom_feat, cond_exp), dim=-1)
            x_full_list.append(x_raw)
            work_meta_list.append((geom_w, a_g_deg, beta_t))
            tgt_loads_list.append(integrate_surface_loads(b["outlet"].cp, torch.zeros_like(b["outlet"].u_e), g, b["alpha_deg"]))
            for bi in range(x_raw.shape[0]):
                vm = g.valid[bi]
                x_pool.append(x_raw[bi, vm].cpu().numpy())
                meta_rows.append({
                    "dataset": b["datasets"][bi],
                    "case_name": b["case_names"][bi],
                    "alpha_deg": float(b["alpha_deg"][bi].item()),
                    "mach": float(b["mach"][bi].item()),
                    "mean_tc": float(geom_feat[bi, vm, 8].mean().item()),
                })
        # Equivalence check on first batch
        ref_out = model(batches[0]["geom"], batches[0]["alpha_deg"], batches[0]["mach"], return_balance=False)
        gw0, ag0, b0 = work_meta_list[0]
        chk_out = eval_surrogate_coalition(
            model, batches[0]["geom"], x_full_list[0], x_full_list[0][0, 0],
            torch.ones((n_ch,), dtype=torch.bool, device=device), batches[0]["alpha_deg"],
            work_geom=gw0, alpha_g_deg=ag0, beta=b0,
        )
        max_eq_diff = max(
            float((ref_out.cp - chk_out["cp"]).abs().max()),
            float((ref_out.u_e - chk_out["u_e"]).abs().max()),
            float((ref_out.phi - chk_out["phi"]).abs().max()),
        )
    if max_eq_diff > 1e-4:
        raise RuntimeError(f"PanelSurrogateNet full-coalition equivalence failed: max_diff={max_eq_diff:.3e}")

    bg_np = _sample_empirical_backgrounds(x_pool, max(1, n_perms), seed=seed)
    bg_tensors = [torch.from_numpy(a).to(device) for a in bg_np]
    bg_mean_t = torch.from_numpy(np.mean(np.stack(bg_np, axis=0), axis=0)).to(device)

    metric_keys = (
        "out_CL", "out_CDp", "out_CMy", "out_cp_rms", "out_phi_rms",
        "err_Cp_rmse", "err_Cp_main_rmse", "err_u_e_rmse", "err_phi_rmse", "err_gamma_te_rmse",
        "err_CL_mae", "err_CDp_cts", "err_CMy_mae",
    )
    err_keys = tuple(k for k in metric_keys if k.startswith("err_"))

    # Exact 2^5 grouped Shapley using mean empirical background (and per-channel antithetic using all M draws)
    def _eval_grp(mask_1d: torch.Tensor) -> dict[str, torch.Tensor]:
        acc: dict[str, list[torch.Tensor]] = {k: [] for k in metric_keys}
        with torch.no_grad():
            for b, xf, wm, tl in zip(batches, x_full_list, work_meta_list, tgt_loads_list):
                out = eval_surrogate_coalition(
                    model, b["geom"], xf, bg_mean_t, mask_1d, b["alpha_deg"],
                    work_geom=wm[0], alpha_g_deg=wm[1], beta=wm[2],
                )
                mv = _surrogate_metrics_vec(out, b["geom"], b["outlet"], tl)
                for k in metric_keys:
                    acc[k].append(mv[k])
        return {k: torch.cat(v, dim=0) for k, v in acc.items()}

    def _eval_ch(mask_1d: torch.Tensor, bg_t: torch.Tensor) -> dict[str, torch.Tensor]:
        acc: dict[str, list[torch.Tensor]] = {k: [] for k in metric_keys}
        with torch.no_grad():
            for b, xf, wm, tl in zip(batches, x_full_list, work_meta_list, tgt_loads_list):
                out = eval_surrogate_coalition(
                    model, b["geom"], xf, bg_t, mask_1d, b["alpha_deg"],
                    work_geom=wm[0], alpha_g_deg=wm[1], beta=wm[2],
                )
                mv = _surrogate_metrics_vec(out, b["geom"], b["outlet"], tl)
                for k in metric_keys:
                    acc[k].append(mv[k])
        return {k: torch.cat(v, dim=0) for k, v in acc.items()}

    grp_res, grp_eff = compute_exact_grouped_shapley(
        _eval_grp, grp_map, n_ch, metric_keys, err_keys, device
    )
    ch_res, ch_eff = compute_antithetic_channel_shapley(
        _eval_ch, bg_tensors, n_ch, metric_keys, err_keys, seed=seed, device=device
    )

    # Physical directional checks
    alphas = np.array([m["alpha_deg"] for m in meta_rows])
    machs = np.array([m["mach"] for m in meta_rows])
    tcs = np.array([m["mean_tc"] for m in meta_rows])
    phi_al_cl = ch_res["out_CL"]["signed"][:, 12].numpy()
    phi_ma_cp = np.zeros_like(alphas) if is_gw else ch_res["out_cp_rms"]["signed"][:, 13].numpy()
    phi_tc_cp = ch_res["out_cp_rms"]["signed"][:, 8].numpy()

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    low_a = np.abs(alphas) < 3.0
    m_hi = machs >= 0.40
    m_lo = machs < 0.20
    mach_ratio = (
        float(np.mean(np.abs(phi_ma_cp[m_hi])) / max(np.mean(np.abs(phi_ma_cp[m_lo])), 1e-9))
        if (not is_gw and m_hi.any() and m_lo.any())
        else 0.0
    )

    grp_names = list(grp_map.keys())
    return {
        "n_cases": len(meta_rows),
        "n_perms_pairs": n_perms,
        "gothert_wrapper": is_gw,
        "full_coalition_max_diff": max_eq_diff,
        "exact_grouped_efficiency_max_err": {k: float(v) for k, v in grp_eff.items()},
        "per_channel_efficiency_max_err": {k: float(v) for k, v in ch_eff.items()},
        "full_metrics": {k: float(ch_res[k]["full"].mean()) for k in err_keys},
        "grouped_exact_sage": {
            k: {gn: float(grp_res[k]["signed"][:, gi].mean()) for gi, gn in enumerate(grp_names)}
            for k in err_keys
        },
        "grouped_exact_abs_shap": {
            k: {gn: float(grp_res[k]["signed"][:, gi].abs().mean()) for gi, gn in enumerate(grp_names)}
            for k in ("out_CL", "out_CDp", "out_CMy", "out_cp_rms", "out_phi_rms")
        },
        "per_channel_sage": {
            k: {cn: float(ch_res[k]["signed"][:, ci].mean()) for ci, cn in enumerate(ch_names)}
            for k in err_keys
        },
        "per_channel_abs_shap": {
            k: {cn: float(ch_res[k]["abs"][:, ci].mean()) for ci, cn in enumerate(ch_names)}
            for k in ("out_CL", "out_CDp", "out_CMy", "out_cp_rms", "out_phi_rms")
        },
        "physics_checks": {
            "corr_sin_alpha_phi_CL_vs_alpha": _safe_corr(phi_al_cl, alphas),
            "corr_mach_phi_cp_rms_vs_mach": _safe_corr(phi_ma_cp, machs),
            "mach_abs_shap_ratio_ge040_vs_lt020": mach_ratio,
            "corr_tc_phi_cp_rms_vs_tc_low_alpha": _safe_corr(phi_tc_cp[low_a], tcs[low_a]) if low_a.sum() >= 5 else None,
        },
        "directional_scatter": {
            "alpha_deg": [round(float(v), 3) for v in alphas],
            "mach": [round(float(v), 4) for v in machs],
            "phi_sin_alpha_to_CL": [round(float(v), 6) for v in phi_al_cl],
            "phi_mach_to_cp_rms": [round(float(v), 6) for v in phi_ma_cp],
        },
    }


def _masked_mean(vals: torch.Tensor, mask: torch.Tensor) -> float | None:
    sel = mask > 0.5
    if not bool(sel.any()):
        return None
    return float(vals[sel].mean().item())


def _audit_correction(
    ckpt_path: Path,
    recs: list[dict],
    device: torch.device,
    *,
    n_perms: int = 12,
    batch_size: int = 64,
    seed: int = 42,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device).eval()
    corr.load_state_dict(ckpt["correction_head"])
    hybrid = HybridAeroModel(corr).to(device).eval()
    ds = PrecomputedAeroDataset(recs, seed=seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)

    batches = [_to_device(raw, device) for raw in loader]
    derived_list: list[DerivedPanelFeatures] = []
    x_full_list: list[torch.Tensor] = []
    x_pool: list[np.ndarray] = []
    meta_rows: list[dict] = []
    mask_rows: dict[str, list[torch.Tensor]] = defaultdict(list)

    with torch.no_grad():
        for b in batches:
            g = b["geom"]
            der = build_derived_features(g, b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v5")
            cond_exp = der.global_cond[:, None, :].expand(-1, der.geom_features.shape[1], -1)
            x_raw = torch.cat((der.geom_features, der.phys_features, cond_exp), dim=-1)
            derived_list.append(der)
            x_full_list.append(x_raw)
            mv_ref = _correction_metrics_vec(
                eval_correction_coalition(corr, g, der, x_raw, x_raw[0, 0], torch.ones((28,), dtype=torch.bool, device=device), b["alpha_deg"]),
                g, b["targets"],
            )
            for mk in ("_has_cp", "_has_cf", "_has_tap", "_has_CL", "_has_CD", "_has_CMy"):
                mask_rows[mk].append(mv_ref[mk].detach().cpu())
            for bi in range(x_raw.shape[0]):
                vm = g.valid[bi]
                x_pool.append(x_raw[bi, vm].cpu().numpy())
                meta_rows.append({
                    "dataset": b["datasets"][bi],
                    "case_name": b["case_names"][bi],
                    "alpha_deg": float(b["alpha_deg"][bi].item()),
                    "mach": float(b["mach"][bi].item()),
                    "reynolds": float(b["reynolds"][bi].item()),
                })

        # Equivalence check against real HybridAeroModel.forward on first batch
        n_corr_ch = len(CORRECTION_V4_CHANNELS)
        ref_h = hybrid(batches[0]["geom"], batches[0]["alpha_deg"], batches[0]["mach"], batches[0]["reynolds"], panel_outlet=batches[0]["outlet"])
        chk_h = eval_correction_coalition(
            corr, batches[0]["geom"], derived_list[0], x_full_list[0], x_full_list[0][0, 0],
            torch.ones((n_corr_ch,), dtype=torch.bool, device=device), batches[0]["alpha_deg"],
        )
        max_eq_diff = max(
            float((ref_h["cp"] - chk_h["cp"]).abs().max()),
            float((ref_h["cf"] - chk_h["cf"]).abs().max()),
            float((ref_h["CL"] - chk_h["CL"]).abs().max()),
        )
    if max_eq_diff > 1e-4:
        raise RuntimeError(f"AphynityCorrectionNet full-coalition equivalence failed: max_diff={max_eq_diff:.3e}")

    bg_np = _sample_empirical_backgrounds(x_pool, max(1, n_perms), seed=seed)
    bg_tensors = [torch.from_numpy(a).to(device) for a in bg_np]
    bg_mean_t = torch.from_numpy(np.mean(np.stack(bg_np, axis=0), axis=0)).to(device)
    masks_all = {k: torch.cat(v, dim=0) for k, v in mask_rows.items()}

    metric_keys = (
        "out_CL", "out_CD_cts", "out_CDf_cts", "out_CMy", "out_dcp_rms", "out_dcf_rms",
        "err_Cp_rmse", "err_Cf_rmse", "err_taps_rmse", "err_CL_mae", "err_CD_cts", "err_CMy_mae",
    )
    err_keys = ("err_Cp_rmse", "err_Cf_rmse", "err_taps_rmse", "err_CL_mae", "err_CD_cts", "err_CMy_mae")
    err_mask_map = {
        "err_Cp_rmse": "_has_cp",
        "err_Cf_rmse": "_has_cf",
        "err_taps_rmse": "_has_tap",
        "err_CL_mae": "_has_CL",
        "err_CD_cts": "_has_CD",
        "err_CMy_mae": "_has_CMy",
    }

    def _eval_grp(mask_1d: torch.Tensor) -> dict[str, torch.Tensor]:
        acc: dict[str, list[torch.Tensor]] = {k: [] for k in metric_keys}
        with torch.no_grad():
            for b, der, xf in zip(batches, derived_list, x_full_list):
                out = eval_correction_coalition(corr, b["geom"], der, xf, bg_mean_t, mask_1d, b["alpha_deg"])
                mv = _correction_metrics_vec(out, b["geom"], b["targets"])
                for k in metric_keys:
                    acc[k].append(mv[k])
        return {k: torch.cat(v, dim=0) for k, v in acc.items()}

    def _eval_ch(mask_1d: torch.Tensor, bg_t: torch.Tensor) -> dict[str, torch.Tensor]:
        acc: dict[str, list[torch.Tensor]] = {k: [] for k in metric_keys}
        with torch.no_grad():
            for b, der, xf in zip(batches, derived_list, x_full_list):
                out = eval_correction_coalition(corr, b["geom"], der, xf, bg_t, mask_1d, b["alpha_deg"])
                mv = _correction_metrics_vec(out, b["geom"], b["targets"])
                for k in metric_keys:
                    acc[k].append(mv[k])
        return {k: torch.cat(v, dim=0) for k, v in acc.items()}

    n_corr_ch = len(CORRECTION_V4_CHANNELS)
    grp_res, grp_eff = compute_exact_grouped_shapley(
        _eval_grp, CORRECTION_V4_GROUPS, n_corr_ch, metric_keys, err_keys, device
    )
    ch_res, ch_eff = compute_antithetic_channel_shapley(
        _eval_ch, bg_tensors, n_corr_ch, metric_keys, err_keys, seed=seed, device=device
    )

    grp_names = list(CORRECTION_V4_GROUPS.keys())
    alphas = np.array([m["alpha_deg"] for m in meta_rows])
    machs = np.array([m["mach"] for m in meta_rows])
    dss = np.array([m["dataset"] for m in meta_rows])

    # Regime breakdown
    regime_defs = {
        "attached_low_M": (np.abs(alphas) < 6.0) & (machs < 0.30),
        "high_subsonic_M35": machs >= 0.35,
        "high_alpha_12deg": np.abs(alphas) >= 12.0,
    }
    reg_out: dict[str, dict] = {}
    for rn, rmask_np in regime_defs.items():
        rm = torch.from_numpy(rmask_np.astype(np.float64))
        entry: dict[str, object] = {"count": int(rmask_np.sum())}
        for ek in err_keys:
            em = masks_all[err_mask_map[ek]].double() * rm
            entry[ek] = {
                gn: _masked_mean(grp_res[ek]["signed"][:, gi], em)
                for gi, gn in enumerate(grp_names)
            }
        reg_out[rn] = entry

    # Dataset breakdown
    ds_out: dict[str, dict] = {}
    for dn in sorted(set(dss.tolist())):
        dm = torch.from_numpy((dss == dn).astype(np.float64))
        entry = {
            "count": int((dss == dn).sum()),
            "has_surface_cp": int((masks_all["_has_cp"].double() * dm).sum().item()),
        }
        for ek in err_keys:
            em = masks_all[err_mask_map[ek]].double() * dm
            entry[ek] = {
                gn: _masked_mean(grp_res[ek]["signed"][:, gi], em)
                for gi, gn in enumerate(grp_names)
            }
        ds_out[dn] = entry

    # Channel diagnostics (check zero/constant channels like w_wake_cross_n on single-body fold_0)
    w_cross_max_raw = max(float(np.abs(x[:, 26]).max()) for x in x_pool)
    w_cross_abs_shap = float(ch_res["out_dcp_rms"]["abs"][:, 26].max().item())

    # Key physics ratios
    m_hi = machs >= 0.35
    m_lo = machs < 0.25
    mach_grp_gi = grp_names.index("compressibility_mach")
    bl_grp_gi = grp_names.index("bl_recovery_separation")
    pg_grp_gi = grp_names.index("pressure_gradients")
    cd_m = masks_all["_has_CD"].double()
    mach_sage_hi = _masked_mean(grp_res["err_CD_cts"]["signed"][:, mach_grp_gi], cd_m * torch.from_numpy(m_hi.astype(np.float64)))
    mach_sage_lo = _masked_mean(grp_res["err_CD_cts"]["signed"][:, mach_grp_gi], cd_m * torch.from_numpy(m_lo.astype(np.float64)))
    bl_sage_hi = _masked_mean(grp_res["err_CD_cts"]["signed"][:, bl_grp_gi], cd_m * torch.from_numpy((np.abs(alphas) >= 12.0).astype(np.float64)))
    bl_sage_lo = _masked_mean(grp_res["err_CD_cts"]["signed"][:, bl_grp_gi], cd_m * torch.from_numpy((np.abs(alphas) < 6.0).astype(np.float64)))

    # Overall masked means
    full_metrics = {ek: _masked_mean(ch_res[ek]["full"], masks_all[err_mask_map[ek]].double()) for ek in err_keys}
    per_ch_sage = {
        ek: {
            cn: _masked_mean(ch_res[ek]["signed"][:, ci], masks_all[err_mask_map[ek]].double())
            for ci, cn in enumerate(CORRECTION_V4_CHANNELS)
        }
        for ek in err_keys
    }
    grp_sage_all = {
        ek: {
            gn: _masked_mean(grp_res[ek]["signed"][:, gi], masks_all[err_mask_map[ek]].double())
            for gi, gn in enumerate(grp_names)
        }
        for ek in err_keys
    }

    return {
        "n_cases": len(meta_rows),
        "n_perms_pairs": n_perms,
        "full_coalition_max_diff": max_eq_diff,
        "exact_grouped_efficiency_max_err": {k: float(v) for k, v in grp_eff.items()},
        "per_channel_efficiency_max_err": {k: float(v) for k, v in ch_eff.items()},
        "full_metrics": full_metrics,
        "grouped_exact_sage": grp_sage_all,
        "grouped_exact_sage_by_regime": reg_out,
        "grouped_exact_sage_by_dataset": ds_out,
        "per_channel_sage": per_ch_sage,
        "per_channel_abs_shap": {
            k: {cn: float(ch_res[k]["abs"][:, ci].mean()) for ci, cn in enumerate(CORRECTION_V4_CHANNELS)}
            for k in ("out_CL", "out_CD_cts", "out_CDf_cts", "out_CMy", "out_dcp_rms", "out_dcf_rms")
        },
        "physics_checks": {
            "w_wake_cross_n_max_raw_on_fold0": w_cross_max_raw,
            "w_wake_cross_n_max_abs_shap_dcp": w_cross_abs_shap,
            "mach_group_sage_CD_Mge035": mach_sage_hi,
            "mach_group_sage_CD_Mlt025": mach_sage_lo,
            "bl_group_sage_CD_age12": bl_sage_hi,
            "bl_group_sage_CD_alt6": bl_sage_lo,
        },
    }


def _audit_mach_compressibility_boundary(
    ckpt_path: Path,
    recs: list[dict],
    device: torch.device,
    *,
    max_cases: int = 80,
    seed: int = 42,
) -> dict:
    """Compare M=0 incompressible vs 3D Gothert vs Gothert+Sat vs Full Track 1 across Mach bins."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device).eval()
    corr.load_state_dict(ckpt["correction_head"])
    hybrid = HybridAeroModel(corr).to(device).eval()

    # Stratify across Mach bins [0.05..0.20, 0.20..0.35, 0.35..0.50, 0.50..0.70]
    bins_def = [
        ("0.05-0.20", 0.0, 0.20),
        ("0.20-0.35", 0.20, 0.35),
        ("0.35-0.50", 0.35, 0.50),
        ("0.50-0.70", 0.50, 0.71),
    ]
    rng = random.Random(seed)
    chosen: list[dict] = []
    per_bin = max(8, max_cases // len(bins_def))
    for _, lo, hi in bins_def:
        cand = [r for r in recs if lo <= float(r["mach"]) < hi]
        rng.shuffle(cand)
        chosen.extend(cand[:per_bin])

    rows: list[dict] = []
    for r in chosen:
        ds_one = PrecomputedAeroDataset([r], seed=seed)
        b = _to_device(_collate_cases([ds_one[0]]), device)
        g = b["geom"]
        v = g.valid
        m_val = float(r["mach"])
        a_val = float(r["alpha_deg"])

        # Re-solve exact same mesh at M=0.0 incompressible fixed-wake
        xyz_np = r["xyz"].detach().cpu().numpy()
        faces_np = r["faces"].detach().cpu().numpy()
        cid_np = r["component_id"].detach().cpu().numpy() if "component_id" in r else None
        pmesh = build_panel_mesh(
            xyz_np, faces_np,
            ref_area=float(r.get("ref_area", 1.0)),
            ref_chord=float(r.get("ref_chord", 1.0)),
            ref_point=tuple(float(x) for x in r.get("ref_point", (0.0, 0.0, 0.0))),
            symmetry=bool(r.get("symmetry", True)),
            component_id=cid_np,
        )
        _, _, _, out_m0 = solve_exact_panel_outlet(
            pmesh, a_val, mach=0.0, wake_mode="fixed",
            assembly_device=str(device), solve_device="auto",
            compute_l2_diagnostics=False, dtype=torch.float32, out_device=device,
        )
        cp_m0 = out_m0.cp
        cp_go = b["outlet"].cp
        cp_sat = saturate_panel_cp(cp_go, b["mach"]) * v.float()
        with torch.no_grad():
            res_full = hybrid(g, b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
        cp_full = res_full["cp"]

        has_surf = bool(b["targets"]["has_surface_cp"][0].item())
        if has_surf:
            e_m0 = float(_area_weighted_rmse(cp_m0, b["targets"]["surface_cp"], g.areas, v)[0].item())
            e_go = float(_area_weighted_rmse(cp_go, b["targets"]["surface_cp"], g.areas, v)[0].item())
            e_sat = float(_area_weighted_rmse(cp_sat, b["targets"]["surface_cp"], g.areas, v)[0].item())
            e_full = float(_area_weighted_rmse(cp_full, b["targets"]["surface_cp"], g.areas, v)[0].item())
            max_cp_rans = float(b["targets"]["surface_cp"][0, v[0]].max().item())
        else:
            e_m0 = float(_taps_rmse_per_case(cp_m0, b["targets"])[0][0].item())
            e_go = float(_taps_rmse_per_case(cp_go, b["targets"])[0][0].item())
            e_sat = float(_taps_rmse_per_case(cp_sat, b["targets"])[0][0].item())
            e_full = float(_taps_rmse_per_case(cp_full, b["targets"])[0][0].item())
            tm = b["targets"]["tap_mask"][0]
            max_cp_rans = float(b["targets"]["tap_cp"][0, tm].max().item()) if bool(tm.any()) else None

        rows.append({
            "case_name": str(r["case_name"]),
            "dataset": str(r["dataset"]),
            "mach": m_val,
            "alpha_deg": a_val,
            "has_surface_cp": has_surf,
            "cp_err_m0": e_m0,
            "cp_err_gothert": e_go,
            "cp_err_sat": e_sat,
            "cp_err_full": e_full,
            "max_cp_m0": float(cp_m0[0, v[0]].max().item()),
            "max_cp_gothert": float(cp_go[0, v[0]].max().item()),
            "max_cp_full": float(cp_full[0, v[0]].max().item()),
            "max_cp_rans": max_cp_rans,
            "cp0_isen": float(_isentropic_cp0(m_val)),
            "inv_beta2": float(1.0 / (1.0 - m_val * m_val)),
        })

    by_bin = []
    for lbl, lo, hi in bins_def:
        sub = [x for x in rows if lo <= x["mach"] < hi]
        if not sub:
            by_bin.append({"label": lbl, "count": 0, "cp_err_m0": None, "cp_err_gothert": None, "cp_err_sat": None, "cp_err_full": None})
            continue
        by_bin.append({
            "label": lbl,
            "count": len(sub),
            "cp_err_m0": float(np.mean([x["cp_err_m0"] for x in sub])),
            "cp_err_gothert": float(np.mean([x["cp_err_gothert"] for x in sub])),
            "cp_err_sat": float(np.mean([x["cp_err_sat"] for x in sub])),
            "cp_err_full": float(np.mean([x["cp_err_full"] for x in sub])),
            "mean_max_cp_gothert": float(np.mean([x["max_cp_gothert"] for x in sub])),
            "mean_max_cp_full": float(np.mean([x["max_cp_full"] for x in sub])),
            "mean_cp0_isen": float(np.mean([x["cp0_isen"] for x in sub])),
            "mean_inv_beta2": float(np.mean([x["inv_beta2"] for x in sub])),
        })
    return {"n_cases": len(rows), "by_mach_bin": by_bin, "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unified-manifest", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--surrogate-exp", type=Path, required=True)
    parser.add_argument("--correction-exp", type=Path, required=True)
    parser.add_argument("--n-cases", type=int, default=256)
    parser.add_argument("--surrogate-perms", type=int, default=16)
    parser.add_argument("--correction-perms", type=int, default=12)
    parser.add_argument("--mach-audit-cases", type=int, default=80)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    t0 = time.monotonic()
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    loaded = load_unified_cv_records(
        args.unified_manifest,
        cv_mode="one_fold_overfit",
        fold=args.fold,
        only_converged=True,
        require_rans=True,
    )
    recs_all = loaded["train_recs"]
    recs_sub = _stratified_subset(recs_all, args.n_cases, seed=args.seed)
    ds_cnt = defaultdict(int)
    for r in recs_sub:
        ds_cnt[str(r["dataset"])] += 1
    print(f"[shapley_v4] Selected {len(recs_sub)} stratified cases from fold_{args.fold} ({len(recs_all)} total): {dict(ds_cnt)}", flush=True)

    print("[shapley_v4] 1/3 Auditing PanelSurrogateNet (F_hat_p) ...", flush=True)
    surr_report = _audit_surrogate(
        args.surrogate_exp / "best.pt", recs_sub, dev,
        n_perms=args.surrogate_perms, batch_size=args.batch, seed=args.seed,
    )
    (args.surrogate_exp / "shapley_audit.json").write_text(json.dumps(surr_report, indent=2), encoding="utf-8")
    _plot_surrogate_shapley(args.surrogate_exp / "fig_shapley_surrogate.png", surr_report)
    print(f"[shapley_v4]   F_hat_p eq_diff={surr_report['full_coalition_max_diff']:.2e} "
          f"grp_eff={max(surr_report['exact_grouped_efficiency_max_err'].values()):.2e} "
          f"ch_eff={max(surr_report['per_channel_efficiency_max_err'].values()):.2e}", flush=True)

    print("[shapley_v4] 2/3 Auditing AphynityCorrectionNet (F_a) ...", flush=True)
    corr_report = _audit_correction(
        args.correction_exp / "best.pt", recs_sub, dev,
        n_perms=args.correction_perms, batch_size=args.batch, seed=args.seed,
    )
    (args.correction_exp / "shapley_audit.json").write_text(json.dumps(corr_report, indent=2), encoding="utf-8")
    _plot_correction_shapley(args.correction_exp / "fig_shapley_rans_head.png", corr_report)
    print(f"[shapley_v4]   F_a eq_diff={corr_report['full_coalition_max_diff']:.2e} "
          f"grp_eff={max(corr_report['exact_grouped_efficiency_max_err'].values()):.2e} "
          f"ch_eff={max(corr_report['per_channel_efficiency_max_err'].values()):.2e}", flush=True)

    print(f"[shapley_v4] 3/3 Running Mach compressibility boundary experiment ({args.mach_audit_cases} cases) ...", flush=True)
    mach_report = _audit_mach_boundary_safe(args.correction_exp / "best.pt", recs_all, dev, args.mach_audit_cases, args.seed)
    corr_report["mach_boundary_experiment"] = {k: v for k, v in mach_report.items() if k != "cases"}
    (args.correction_exp / "shapley_audit.json").write_text(json.dumps(corr_report, indent=2), encoding="utf-8")
    _plot_mach_boundary(args.correction_exp / "fig_mach_compressibility_boundary.png", mach_report)
    print(f"[shapley_v4] DONE in {time.monotonic() - t0:.1f}s.", flush=True)


def _audit_mach_boundary_safe(ckpt_path: Path, recs_all: list[dict], dev: torch.device, max_cases: int, seed: int) -> dict:
    return _audit_mach_compressibility_boundary(ckpt_path, recs_all, dev, max_cases=max_cases, seed=seed)


if __name__ == "__main__":
    main()
