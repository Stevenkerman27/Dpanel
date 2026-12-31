"""APHYNITY H^1 minimal-norm decomposition, adaptive augmented Lagrangian, and HybridAeroModel."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .backbones import AphynityCorrectionNet, PanelSurrogateNet
from .features import (
    DerivedPanelFeatures,
    PanelOutlet,
    SurfaceGeometry,
    _gather_neighbors,
    _mirror_self_edge_mask,
    _reflect_y_on_mask,
    build_derived_features,
    build_geometry_features,
    feature_dims,
    feature_mach_index,
    local_isentropic_mach,
)
from .guards import (
    DEFAULT_SHOCK_MACH_THRESHOLD,
    CalibratedRiskMonitor,
    MahalanobisTrustMonitor,
    build_risk_summary,
    pool_trust_summary,
    risk_feature_dim,
    shock_onset_guard,
)
from .sensors import integrate_surface_loads


def surface_h1_norm(
    delta_cp: torch.Tensor,
    delta_cf: torch.Tensor,
    geom: SurfaceGeometry,
    *,
    cp_scale: float = 1.0,
    cf_scale: float = 0.01,
    gamma_smooth: float = 0.05,
    eps_h: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Area-weighted surface H^1 minimal-norm penalty for APHYNITY.

    Combines normalized L^2 amplitude and K=3 surface-neighbor Dirichlet smoothness
    so underdetermined integral-only (CL/CD) virtual sensors have a unique smooth
    minimum-norm surface residual without checkerboard oscillations.
    """
    dtype = delta_cp.dtype
    valid_f = geom.valid.to(dtype=dtype)
    w_area = geom.areas * valid_f
    area_norm = w_area / w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)  # [B, N]

    # Use asinh on delta_cp so small attached-flow residuals stay strictly quadratic (asinh(x)~x)
    # while 1% inviscid LE suction-singularity cancellations do not strangle H^1 smoothness.
    p_norm = torch.asinh(delta_cp / float(cp_scale))
    f_norm = delta_cf / float(cf_scale)
    l2_face = p_norm.square() + f_norm.square().sum(dim=-1)
    l2_term = (l2_face * area_norm).sum(dim=1).mean()

    if gamma_smooth > 0.0:
        is_mir = _mirror_self_edge_mask(geom.neighbors, geom.neighbor_mask)
        p_nbr = _gather_neighbors(p_norm, geom.neighbors)      # [B, N, 3]
        f_nbr = _reflect_y_on_mask(_gather_neighbors(f_norm, geom.neighbors), is_mir)  # [B, N, 3, 3]
        c_nbr = _reflect_y_on_mask(_gather_neighbors(geom.centers, geom.neighbors), is_mir)
        n_nbr = _reflect_y_on_mask(_gather_neighbors(geom.normals, geom.neighbors), is_mir)
        inv_l = (1.0 / geom.ref_length.clamp_min(1e-12))[:, None, None, None]
        d2 = ((c_nbr - geom.centers.unsqueeze(2)) * inv_l).square().sum(dim=-1) + float(eps_h)

        # Piece-wise smooth H^1 weight: decouple smoothness across sharp geometric creases
        # (sharp trailing edges n_i·n_j ~ -1 and 90° wingtip rims n_i·n_j ~ 0) while
        # preserving full Dirichlet smoothness along smooth wing/body patches (n_i·n_j ~ 1).
        cos_n = (geom.normals.unsqueeze(2) * n_nbr).sum(dim=-1).clamp_min(0.0)
        smooth_w = geom.neighbor_mask.to(dtype=dtype) * (cos_n * cos_n)
        denom = smooth_w.sum(dim=-1).clamp_min(1.0)

        dp2 = (p_nbr - p_norm.unsqueeze(2)).square()
        df2 = (f_nbr - f_norm.unsqueeze(2)).square().sum(dim=-1)
        grad_face = (((dp2 + df2) / d2) * smooth_w).sum(dim=-1) / denom
        h1_grad = (grad_face * area_norm).sum(dim=1).mean()
    else:
        h1_grad = l2_term.new_zeros(())

    total = l2_term + float(gamma_smooth) * h1_grad
    return {"h1": total, "l2": l2_term, "grad": h1_grad}


class AphynityAugmentedLagrangian:
    """Adaptive Augmented Lagrangian enforcing L_k(H_k(F_p + F_a), z_k) <= eps_k while minimizing ||F_a||_{H^1}.

    Faithful to Yin et al. (ICLR 2021) APHYNITY, extended with per-sensor-type
    tolerances and dual multipliers for heterogeneous Virtual Sensors.
    """

    def __init__(
        self,
        tolerances: dict[str, float] | None = None,
        *,
        init_lambda: float = 10.0,
        rho: float | dict[str, float] = 20.0,
        lambda_min: float = 0.5,
        lambda_max: float = 1e4,
        slice_balance_weight: float = 2e-3,
    ) -> None:
        self.tolerances: dict[str, float] = dict(
            tolerances
            if tolerances is not None
            else {
                "surface_cp": 1e-3,
                "surface_cf": 2e-2,
                "taps": 1e-3,
                "integral": 1e-3,
            }
        )
        self.lambdas: dict[str, float] = {k: float(init_lambda) for k in self.tolerances}
        if isinstance(rho, dict):
            self.rhos = {k: float(rho.get(k, 20.0)) for k in self.tolerances}
        else:
            self.rhos = {k: float(rho) for k in self.tolerances}
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.slice_balance_weight = float(slice_balance_weight)

    def _ensure_key(self, key: str) -> None:
        if key not in self.tolerances:
            self.tolerances[key] = 1e-3
            self.lambdas[key] = 10.0
            self.rhos[key] = 20.0

    def compute_objective(
        self,
        h1_norm: torch.Tensor,
        sensor_losses: dict[str, torch.Tensor],
        sensor_active: dict[str, bool],
        *,
        slice_balance: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build differentiable APHYNITY augmented Lagrangian objective for one batch."""
        data_term = h1_norm.new_zeros(())
        for key, loss_val in sensor_losses.items():
            if not sensor_active.get(key, False):
                continue
            self._ensure_key(key)
            eps_k = self.tolerances[key]
            lam_k = self.lambdas[key]
            rho_k = self.rhos[key]
            violation = loss_val - eps_k
            # Keep linear gradient lambda_k * dL_k + quadratic penalty when L_k > eps_k.
            data_term = data_term + lam_k * loss_val + 0.5 * rho_k * F.relu(violation).square()

        total = h1_norm + data_term
        bal_term = h1_norm.new_zeros(())
        if slice_balance is not None and self.slice_balance_weight > 0.0:
            bal_term = self.slice_balance_weight * slice_balance
            total = total + bal_term

        return {
            "total": total,
            "h1": h1_norm,
            "data_al": data_term,
            "balance": bal_term,
        }

    def dual_step(self, mean_sensor_losses: dict[str, float]) -> dict[str, float]:
        """Perform one outer dual-ascent update on per-sensor multipliers."""
        updated = {}
        for key, mean_val in mean_sensor_losses.items():
            self._ensure_key(key)
            eps_k = self.tolerances[key]
            rho_k = self.rhos[key]
            new_lam = self.lambdas[key] + rho_k * (float(mean_val) - eps_k)
            new_lam = min(max(new_lam, self.lambda_min), self.lambda_max)
            self.lambdas[key] = new_lam
            updated[key] = new_lam
        return updated

    def constraint_violations(self, mean_sensor_losses: dict[str, float]) -> dict[str, float]:
        """Return signed constraint violations ``L_k - eps_k`` (> 0 means violated)."""
        out: dict[str, float] = {}
        for key, mean_val in mean_sensor_losses.items():
            self._ensure_key(key)
            out[key] = float(mean_val) - self.tolerances[key]
        return out

    def state_dict(self) -> dict[str, object]:
        return {
            "tolerances": dict(self.tolerances),
            "lambdas": dict(self.lambdas),
            "rhos": dict(self.rhos),
            "lambda_min": self.lambda_min,
            "lambda_max": self.lambda_max,
            "slice_balance_weight": self.slice_balance_weight,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.tolerances = {k: float(v) for k, v in state["tolerances"].items()}
        self.lambdas = {k: float(v) for k, v in state["lambdas"].items()}
        self.rhos = {k: float(v) for k, v in state["rhos"].items()}
        self.lambda_min = float(state["lambda_min"])
        self.lambda_max = float(state["lambda_max"])
        self.slice_balance_weight = float(state["slice_balance_weight"])


class HybridAeroModel(nn.Module):
    """Dual-mode swappable physics + shared APHYNITY aerodynamic model.

    - Exact Mode: caller supplies ``panel_outlet`` from ``exact_bridge`` (real DPanel
      vortex-filament free wake + 3D Gothert).
    - Fast Mode: ``panel_outlet=None`` invokes the lightweight No-Token Transolver
      ``panel_surrogate`` F_hat_p feeding the exact same derived features and shared F_a.
    """

    def __init__(
        self,
        correction_head: AphynityCorrectionNet,
        *,
        panel_surrogate: PanelSurrogateNet | None = None,
        trust_monitor: MahalanobisTrustMonitor | None = None,
        fast_trust_monitor: MahalanobisTrustMonitor | None = None,
        risk_monitor: CalibratedRiskMonitor | None = None,
        fast_risk_monitor: CalibratedRiskMonitor | None = None,
        shock_threshold: float = DEFAULT_SHOCK_MACH_THRESHOLD,
    ) -> None:
        super().__init__()
        self.correction_head = correction_head
        self.panel_surrogate = panel_surrogate
        self.feature_version = str(getattr(correction_head, "feature_version", "v5")).lower()
        _, phys_dim, cond_dim = feature_dims(self.feature_version)
        sum_dim = 2 * phys_dim + cond_dim
        r_dim = risk_feature_dim(self.feature_version)
        self.trust_monitor = (
            trust_monitor
            if trust_monitor is not None
            else MahalanobisTrustMonitor(sum_dim)
        )
        self.fast_trust_monitor = (
            fast_trust_monitor
            if fast_trust_monitor is not None
            else MahalanobisTrustMonitor(sum_dim)
        )
        self.risk_monitor = (
            risk_monitor
            if risk_monitor is not None
            else CalibratedRiskMonitor(r_dim)
        )
        self.fast_risk_monitor = (
            fast_risk_monitor
            if fast_risk_monitor is not None
            else CalibratedRiskMonitor(r_dim)
        )
        self.shock_threshold = float(shock_threshold)

    def forward(
        self,
        geom: SurfaceGeometry,
        alpha_deg: float | torch.Tensor,
        mach: float | torch.Tensor,
        reynolds: float | torch.Tensor,
        *,
        panel_outlet: PanelOutlet | None = None,
        precomputed_derived: DerivedPanelFeatures | None = None,
        symmetry_factor: float | torch.Tensor | None = None,
        return_balance: bool = False,
    ) -> dict[str, object]:
        surrogate_balance = None
        fv = self.feature_version
        if panel_outlet is not None and precomputed_derived is not None:
            mode = "exact"
            derived = precomputed_derived
        else:
            geom_feat, global_cond, s_tilde, re_x, st_reuse = build_geometry_features(
                geom, alpha_deg, mach, reynolds, feature_version=fv, return_section_stats=True
            )
            precomputed_geom = (geom_feat, global_cond, s_tilde, re_x)
            if panel_outlet is None:
                if self.panel_surrogate is None:
                    raise ValueError("Fast Mode requires panel_surrogate, or supply exact panel_outlet")
                mode = "fast"
                surr_fv = str(getattr(self.panel_surrogate, "feature_version", fv)).lower()
                surr_pre = precomputed_geom if surr_fv == fv else None
                if return_balance:
                    panel_outlet, surrogate_balance = self.panel_surrogate(
                        geom, alpha_deg, mach, precomputed_geom=surr_pre, return_balance=True
                    )
                else:
                    panel_outlet = self.panel_surrogate(
                        geom, alpha_deg, mach, precomputed_geom=surr_pre, return_balance=False
                    )
            else:
                mode = "exact"

            derived = build_derived_features(
                geom, panel_outlet, alpha_deg, mach, reynolds,
                precomputed_geom=precomputed_geom,
                section_stats=st_reuse,
                feature_version=fv,
            )
        if return_balance:
            delta_cp, delta_cf, corr_balance = self.correction_head(geom, derived, return_balance=True)
        else:
            delta_cp, delta_cf = self.correction_head(geom, derived, return_balance=False)
            corr_balance = None

        cp_base = self.correction_head.effective_cp_base(derived, geom.valid)
        cp_hat = cp_base + delta_cp
        cf_hat = derived.cf_base + delta_cf
        loads_dict = integrate_surface_loads(
            cp_hat, cf_hat, geom, alpha_deg, symmetry_factor=symmetry_factor
        )

        # Evaluate transonic shock guard on the corrected physical Cp field (area-quantile filtered)
        # so inviscid LE/tip spikes do not trigger spurious shock alerts on subsonic cases.
        mach_b = derived.global_cond[:, feature_mach_index(fv)]
        m_loc_hat = local_isentropic_mach(cp_hat, mach_b)
        guards = shock_onset_guard(
            m_loc_hat, geom.valid, areas=geom.areas, threshold=self.shock_threshold
        )
        guards["panel_max_local_mach"] = derived.max_local_mach
        # Strict mode isolation: Fast mode must NEVER silently borrow the Exact trust monitor.
        active_monitor = self.fast_trust_monitor if mode == "fast" else self.trust_monitor
        if bool(active_monitor.fitted):
            summary = pool_trust_summary(
                derived.phys_features, derived.global_cond, geom.areas, geom.valid
            )
            guards.update(active_monitor(summary))
            guards["trust_monitor_calibrated"] = True
            guards["trust_monitor_source"] = mode
        else:
            guards["trust_monitor_calibrated"] = False
            guards["trust_monitor_source"] = f"uncalibrated_{mode}"

        active_risk = self.fast_risk_monitor if mode == "fast" else self.risk_monitor
        if bool(active_risk.fitted):
            maha_d = guards.get("mahalanobis_distance")
            maha_ex = guards.get("mahalanobis_excess")
            r_sum = build_risk_summary(
                geom,
                derived,
                delta_cp,
                delta_cf,
                mahalanobis_distance=maha_d,
                feature_version=fv,
                symmetry_factor=symmetry_factor,
            )
            guards.update(active_risk(r_sum, mahalanobis_excess=maha_ex))
            guards["risk_monitor_calibrated"] = True
            guards["risk_monitor_source"] = mode
        else:
            guards["risk_monitor_calibrated"] = False
            guards["risk_monitor_source"] = f"uncalibrated_{mode}"

        sh_w = guards["shock_onset_warning"]
        oo_w = guards.get("ood_warning", torch.zeros_like(sh_w))
        rk_w = guards.get("risk_warning", torch.zeros_like(sh_w))
        guards["combined_guard_warning"] = sh_w | oo_w | rk_w

        out: dict[str, object] = {
            "mode": mode,
            "cp": cp_hat,
            "cf": cf_hat,
            "delta_cp": delta_cp,
            "delta_cf": delta_cf,
            "cp_panel": derived.cp_panel,
            "cp_panel_base": cp_base,
            "u_e_panel": derived.u_e_tan,
            "cf_base": derived.cf_base,
            "loads": loads_dict["loads"],
            "CL": loads_dict["CL"],
            "CD": loads_dict["CD"],
            "CM_y": loads_dict["CM_y"],
            "CD_pressure": loads_dict["CD_pressure"],
            "CD_friction": loads_dict["CD_friction"],
            "derived": derived,
            "guards": guards,
        }
        if return_balance:
            out["slice_balance"] = (
                corr_balance if surrogate_balance is None else 0.5 * (corr_balance + surrogate_balance)
            )
        return out
