"""Online trust-region and physics-domain guards for generator deployment.

Implements:
  1. ``shock_onset_guard``: monitors local isentropic ``max(M_loc) < 0.95`` so the
     shock-free subsonic model flags/penalizes transonic excursions.
  2. ``MahalanobisTrustMonitor``: regularized Mahalanobis distance in dimensionless
     pooled physical feature space with zero-leakage group-OOB threshold calibration.
  3. ``CalibratedRiskMonitor``: smooth C^inf selection-aware residual error-risk
     predictor calibrated strictly via group-grouped cross-fitting on training folds.
"""
from __future__ import annotations

from collections.abc import Sequence
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .features import DerivedPanelFeatures, SurfaceGeometry, feature_dims


def _deterministic_group_buckets(
    group_ids: Sequence[object] | torch.Tensor,
    n_folds: int,
) -> tuple[list[int], int]:
    """Deterministically map group IDs to ``[0, k_folds)`` using SHA-1 (no salt/leakage)."""
    if torch.is_tensor(group_ids):
        raw_ids = [str(v) for v in group_ids.detach().cpu().tolist()]
    else:
        raw_ids = [str(v) for v in group_ids]
    uniq = sorted(set(raw_ids))
    k_folds = min(max(int(n_folds), 1), len(uniq))
    if k_folds < 2:
        return [0] * len(raw_ids), 1
    # Sort by SHA-1 hash for balanced, seed-independent deterministic bucketing.
    uniq_hashed = sorted(uniq, key=lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())
    g_map = {g: i % k_folds for i, g in enumerate(uniq_hashed)}
    return [g_map[g] for g in raw_ids], k_folds


def _weighted_quantile_1d(values: torch.Tensor, weights: torch.Tensor, q: float) -> torch.Tensor:
    """Area-weighted quantile per batch row ``[B, N] -> [B]`` (non-differentiable index, smooth value)."""
    order = torch.argsort(values, dim=1)
    v_sorted = torch.gather(values, 1, order)
    w_sorted = torch.gather(weights, 1, order)
    w_sum = w_sorted.sum(dim=1, keepdim=True).clamp_min(1e-12)
    cdf = torch.cumsum(w_sorted, dim=1) / w_sum
    idx = (cdf >= float(q)).to(dtype=torch.long).argmax(dim=1, keepdim=True)
    return torch.gather(v_sorted, 1, idx).squeeze(1)


def shock_onset_guard(
    m_loc: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    areas: torch.Tensor | None = None,
    area_quantile: float = 0.995,
    threshold: float = 0.95,
    soft_margin: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Check whether a surface flow approaches transonic shock onset.

    When ``areas`` is provided, triggers ``shock_onset_warning`` on the area-weighted
    ``area_quantile`` (default 99.5%) local Mach number so isolated single-panel LE/tip
    discretization spikes do not cause false transonic alarms while real supersonic
    pockets (>=0.5% wetted area) are still flagged. ``max_local_mach`` is always reported.
    """
    if valid is not None:
        m_masked = m_loc.masked_fill(~valid, 0.0)
        valid_f = valid.to(dtype=m_loc.dtype)
    else:
        m_masked = m_loc
        valid_f = torch.ones_like(m_loc)
    max_mach = m_masked.max(dim=1).values
    if areas is not None and 0.0 < float(area_quantile) < 1.0:
        monitor_mach = _weighted_quantile_1d(m_masked, areas * valid_f, float(area_quantile))
    else:
        monitor_mach = max_mach
    warning = monitor_mach >= float(threshold)
    excess = F.softplus((monitor_mach - float(threshold)) / float(soft_margin)) * float(soft_margin)
    penalty = excess * excess
    return {
        "max_local_mach": max_mach,
        "q_local_mach": monitor_mach,
        "shock_onset_warning": warning,
        "shock_penalty": penalty,
    }


def pool_trust_summary(
    phys_features: torch.Tensor,
    global_cond: torch.Tensor,
    areas: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Area-weighted summary vector ``[B, 2*D_phys + D_cond]`` for OOD Mahalanobis scoring."""
    dtype = phys_features.dtype
    w = areas * valid.to(dtype=dtype)
    w_norm = (w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)).unsqueeze(-1)
    mean = (w_norm * phys_features).sum(dim=1)
    var = (w_norm * (phys_features - mean.unsqueeze(1)).square()).sum(dim=1)
    std = torch.sqrt(var + 1e-6)
    return torch.cat((mean, std, global_cond), dim=-1)


def risk_feature_dim(feature_version: str = "v3") -> int:
    """Dimension of the smooth summary vector consumed by ``CalibratedRiskMonitor``."""
    _, phys_dim, cond_dim = feature_dims(feature_version)
    base = 2 * phys_dim + cond_dim + 9
    return base + 4 if str(feature_version).lower() == "v5" else base


def build_risk_summary(
    geom: SurfaceGeometry,
    derived: DerivedPanelFeatures,
    delta_cp: torch.Tensor,
    delta_cf: torch.Tensor,
    *,
    mahalanobis_distance: torch.Tensor | None = None,
    feature_version: str = "v3",
    symmetry_factor: float = 1.0,
) -> torch.Tensor:
    """Build C^inf smooth risk-summary vector ``[B, 2*D_phys + D_cond + 9]``.

    Appends 3 geometry-vulnerability scalars, ``|sin(alpha)|``, 4 APHYNITY residual
    magnitudes (Cp asinh-RMS, Cp asinh-L4, Cf RMS, net drag-correction magnitude in
    100-count units), and the Mahalanobis OOD distance.
    """
    fv = str(feature_version).lower()
    trust_vec = pool_trust_summary(derived.phys_features, derived.global_cond, geom.areas, geom.valid)
    dtype = delta_cp.dtype
    w = geom.areas * geom.valid.to(dtype=dtype)
    w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)

    sin_a = derived.global_cond[:, 0]
    abs_sin_a = torch.sqrt(sin_a * sin_a + 1e-6)

    if fv in ("v3", "v4", "v5"):
        gv0 = (w_norm * derived.geom_features[..., 8]).sum(dim=1)   # tc_loc
        gv1 = (w_norm * derived.geom_features[..., 9]).sum(dim=1)   # cos_lam_le
        gv2 = (w_norm * derived.geom_features[..., 11]).sum(dim=1)  # psi_crease
    else:
        nz = geom.normals[..., 2]
        gv0 = (w_norm * torch.sqrt(nz * nz + 1e-6)).sum(dim=1)
        nz_mean = (w_norm * nz).sum(dim=1)
        gv1 = torch.sqrt((w_norm * (nz - nz_mean.unsqueeze(1)).square()).sum(dim=1) + 1e-6)
        gv2 = (w_norm * derived.geom_features[..., 0].square()).sum(dim=1)

    dcp_a = torch.asinh(delta_cp)
    dcp_rms = torch.sqrt((w_norm * dcp_a.square()).sum(dim=1) + 1e-6)
    dcp_l4 = ((w_norm * dcp_a.pow(4)).sum(dim=1) + 1e-8).pow(0.25)

    cf_tan_raw = delta_cf - (delta_cf * geom.normals).sum(dim=-1, keepdim=True) * geom.normals
    dcf_s = cf_tan_raw / 0.005
    dcf_rms = torch.sqrt((w_norm * dcf_s.square().sum(dim=-1)).sum(dim=1) + 1e-6)

    if fv == "v2":
        cos_a = derived.global_cond[:, 1]
    else:
        cos_a = torch.sqrt((1.0 - sin_a * sin_a).clamp_min(1e-6))
    drag_axis = torch.stack((cos_a, torch.zeros_like(sin_a), sin_a), dim=-1)
    if symmetry_factor is None:
        sym_b = (
            geom.symmetry_factor.to(dtype=dtype, device=delta_cp.device)
            if geom.symmetry_factor is not None
            else torch.ones((delta_cp.shape[0],), dtype=dtype, device=delta_cp.device)
        )
        eff_a = w * sym_b[:, None]
    elif torch.is_tensor(symmetry_factor):
        eff_a = w * symmetry_factor.to(dtype=dtype, device=delta_cp.device).view(-1, 1)
    else:
        eff_a = w * float(symmetry_factor)
    df_corr = (-(delta_cp * eff_a).unsqueeze(-1) * geom.normals + eff_a.unsqueeze(-1) * cf_tan_raw).sum(dim=1)
    dcd_100cts = (df_corr * drag_axis).sum(dim=-1) / geom.ref_area.clamp_min(1e-12) * 100.0
    abs_dcd_100cts = torch.sqrt(dcd_100cts * dcd_100cts + 1e-6)

    maha = (
        mahalanobis_distance.to(dtype=dtype, device=delta_cp.device)
        if mahalanobis_distance is not None
        else torch.zeros_like(dcp_rms)
    )
    extra = torch.stack(
        (gv0, gv1, gv2, abs_sin_a, dcp_rms, dcp_l4, dcf_rms, abs_dcd_100cts, maha),
        dim=-1,
    )
    if fv == "v5":
        disk_rms = torch.sqrt((w_norm.unsqueeze(-1) * derived.geom_features[..., 12:16].square()).sum(dim=1) + 1e-6)
        return torch.cat((trust_vec, extra, disk_rms), dim=-1)
    return torch.cat((trust_vec, extra), dim=-1)


class MahalanobisTrustMonitor(nn.Module):
    """Shrinkage-regularized Mahalanobis OOD monitor with zero-leakage group-OOB calibration."""

    def __init__(self, feature_dim: int, *, reg: float = 1e-2, confidence_quantile: float = 0.95) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.reg = float(reg)
        self.confidence_quantile = float(confidence_quantile)
        self.register_buffer("mean", torch.zeros(self.feature_dim))
        self.register_buffer("precision", torch.eye(self.feature_dim))
        self.register_buffer("threshold", torch.tensor(3.0))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def _fit_mu_prec(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_samples = int(x.shape[0])
        mu = x.mean(dim=0)
        centered = x - mu
        cov = (centered.T @ centered) / max(n_samples - 1, 1)
        # Adaptive diagonal shrinkage prevents singular / over-tight ellipsoids when M <= 4*D.
        diag_cov = torch.diag(cov.diagonal().clamp_min(1e-6))
        shrink = min(1.0, max(self.reg, float(self.feature_dim) / float(self.feature_dim + n_samples)))
        scale = cov.diagonal().mean().clamp_min(1e-6)
        cov_reg = (1.0 - shrink) * cov + shrink * diag_cov + (self.reg * scale) * torch.eye(
            self.feature_dim, dtype=torch.float64, device=x.device
        )
        prec = torch.linalg.inv(cov_reg)
        return mu, prec

    def _mahalanobis_distance(self, x: torch.Tensor, mu: torch.Tensor, prec: torch.Tensor) -> torch.Tensor:
        delta = x - mu
        d2 = torch.einsum("bi,ij,bj->b", delta, prec, delta).clamp_min(0.0) / float(self.feature_dim)
        return torch.sqrt(d2 + 1e-12)

    @torch.no_grad()
    def fit(
        self,
        summaries: torch.Tensor,
        *,
        val_summaries: torch.Tensor | None = None,
        group_ids: Sequence[object] | torch.Tensor | None = None,
        n_cv_folds: int = 5,
    ) -> None:
        """Fit mean and shrinkage-regularized precision matrix with zero-leakage threshold calibration.

        Priority:
          1. Explicit held-out ``val_summaries`` (legacy calibration API);
          2. Out-of-bucket group cross-fitting using ``group_ids`` (preferred for zero-leakage CV);
          3. In-sample quantile with finite-sample DOF inflation fallback.
        """
        x = summaries.detach().to(dtype=torch.float64)
        if x.ndim != 2 or x.shape[1] != self.feature_dim:
            raise ValueError(f"Expected summaries [M, {self.feature_dim}], got {tuple(x.shape)}")
        n_samples = int(x.shape[0])
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to fit MahalanobisTrustMonitor")
        mu, prec = self._fit_mu_prec(x)

        thresh: torch.Tensor | None = None
        if val_summaries is not None and int(val_summaries.shape[0]) >= 2:
            vx = val_summaries.detach().to(dtype=torch.float64, device=x.device)
            dist = self._mahalanobis_distance(vx, mu, prec)
            thresh = torch.quantile(dist, self.confidence_quantile)
        elif group_ids is not None and len(group_ids) == n_samples:
            buckets, k_folds = _deterministic_group_buckets(group_ids, n_cv_folds)
            if k_folds >= 3:
                b_t = torch.tensor(buckets, dtype=torch.long, device=x.device)
                counts_tr = [int((b_t != b_idx).sum().item()) for b_idx in range(k_folds)]
                if all(c >= 2 for c in counts_tr):
                    oob_dists = torch.empty((n_samples,), dtype=torch.float64, device=x.device)
                    for b_idx in range(k_folds):
                        va_m = b_t == b_idx
                        tr_m = ~va_m
                        if not bool(va_m.any()):
                            continue
                        mu_b, prec_b = self._fit_mu_prec(x[tr_m])
                        oob_dists[va_m] = self._mahalanobis_distance(x[va_m], mu_b, prec_b)
                    thresh = torch.quantile(oob_dists, self.confidence_quantile)

        if thresh is None:
            dist = self._mahalanobis_distance(x, mu, prec)
            # Mild finite-sample inflation when calibrating in-sample on small N.
            dof_boost = (1.0 + float(self.feature_dim) / max(float(n_samples), 1.0)) ** 0.5
            thresh = torch.quantile(dist, self.confidence_quantile) * min(dof_boost, 2.0)

        self.mean.copy_(mu.to(dtype=self.mean.dtype, device=self.mean.device))
        self.precision.copy_(prec.to(dtype=self.precision.dtype, device=self.precision.device))
        self.threshold.copy_(thresh.to(dtype=self.threshold.dtype, device=self.threshold.device))
        self.fitted.fill_(True)

    @torch.no_grad()
    def calibrate_threshold(self, val_summaries: torch.Tensor, *, quantile: float | None = None) -> float:
        """Recalibrate OOD distance threshold on held-out validation summaries."""
        if not bool(self.fitted):
            raise RuntimeError("MahalanobisTrustMonitor must be fitted before calibrating threshold")
        vx = val_summaries.detach().to(dtype=torch.float64, device=self.mean.device)
        mu = self.mean.to(dtype=torch.float64)
        prec = self.precision.to(dtype=torch.float64)
        dist = self._mahalanobis_distance(vx, mu, prec)
        q = self.confidence_quantile if quantile is None else float(quantile)
        thresh = torch.quantile(dist, q)
        self.threshold.copy_(thresh.to(dtype=self.threshold.dtype))
        return float(thresh)

    def forward(self, summaries: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return differentiable Mahalanobis distance, OOD flag, and distance-decay score in (0, 1].

        Note: ``confidence`` is a smooth distance decay (1.0 inside the calibration quantile
        threshold, decaying outside), NOT a calibrated probability of error bound.
        """
        mu = self.mean.to(dtype=summaries.dtype, device=summaries.device)
        prec = self.precision.to(dtype=summaries.dtype, device=summaries.device)
        thresh = self.threshold.to(dtype=summaries.dtype, device=summaries.device)
        dist = self._mahalanobis_distance(summaries, mu, prec)
        excess = F.relu(dist - thresh)
        confidence = torch.exp(-0.5 * excess * excess)
        return {
            "mahalanobis_distance": dist,
            "mahalanobis_threshold": thresh,
            "mahalanobis_excess": excess,
            "ood_warning": dist > thresh,
            "confidence": confidence,
        }


class CalibratedRiskMonitor(nn.Module):
    """Smooth C^inf selection-aware residual error-risk predictor calibrated via group CV.

    Predicts conservative upper-quantile drag-count error ``pred_cd_err_counts`` (plus
    expected surface ``pred_cp_rmse``) strictly from ``build_risk_summary`` and adds a
    monotone OOD penalty proportional to ``mahalanobis_excess``.
    """

    def __init__(
        self,
        feature_dim: int,
        *,
        threshold_counts: float = 25.0,
        conformal_quantile: float = 0.75,
        ood_slope_counts: float = 10.0,
        soft_margin_counts: float = 5.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.conformal_quantile = float(conformal_quantile)
        self.soft_margin_counts = float(soft_margin_counts)
        self.register_buffer("x_mean", torch.zeros(self.feature_dim))
        self.register_buffer("x_std", torch.ones(self.feature_dim))
        self.register_buffer("weight_cd", torch.zeros(self.feature_dim))
        self.register_buffer("bias_cd", torch.tensor(0.0))
        self.register_buffer("conformal_scale_cd", torch.tensor(1.0))
        self.register_buffer("weight_cp", torch.zeros(self.feature_dim))
        self.register_buffer("bias_cp", torch.tensor(0.0))
        self.register_buffer("threshold_counts", torch.tensor(float(threshold_counts)))
        self.register_buffer("ood_slope_counts", torch.tensor(float(ood_slope_counts)))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def _solve_ridge(x_tr: torch.Tensor, y_tr: torch.Tensor, reg: float) -> tuple[torch.Tensor, torch.Tensor]:
        d = int(x_tr.shape[1])
        y_mean = y_tr.mean()
        yc = y_tr - y_mean
        x_mean = x_tr.mean(dim=0)
        xc = x_tr - x_mean
        a = xc.T @ xc + float(reg) * torch.eye(d, dtype=x_tr.dtype, device=x_tr.device)
        rhs = xc.T @ yc
        w = torch.linalg.solve(a, rhs)
        b = y_mean - (x_mean @ w)
        return w, b

    @torch.no_grad()
    def fit(
        self,
        summaries: torch.Tensor,
        cd_counts_err: torch.Tensor,
        *,
        has_cd: torch.Tensor | None = None,
        cp_rmse: torch.Tensor | None = None,
        has_cp: torch.Tensor | None = None,
        group_ids: Sequence[object] | torch.Tensor | None = None,
        threshold_counts: float | None = None,
        reg_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 200.0),
    ) -> dict[str, float]:
        """Fit ridge risk heads & conformal scale via 5-fold group CV strictly inside training data."""
        x_all = summaries.detach().to(dtype=torch.float64)
        if x_all.ndim != 2 or x_all.shape[1] != self.feature_dim:
            raise ValueError(f"Expected summaries [M, {self.feature_dim}], got {tuple(x_all.shape)}")
        y_cd_all = cd_counts_err.detach().to(dtype=torch.float64, device=x_all.device)
        if has_cd is not None:
            m_cd = has_cd.detach().to(dtype=torch.bool, device=x_all.device)
        else:
            m_cd = torch.isfinite(y_cd_all)
        m_cd = m_cd & torch.isfinite(y_cd_all) & torch.isfinite(x_all).all(dim=1)
        n_cd = int(m_cd.sum().item())
        if n_cd < 8:
            raise ValueError(f"Need at least 8 valid CD samples to fit CalibratedRiskMonitor, got {n_cd}")

        x_cd = x_all[m_cd]
        y_cd = y_cd_all[m_cd].clamp_min(0.0)
        mu = x_cd.mean(dim=0)
        std = x_cd.std(dim=0, unbiased=False).clamp_min(1e-5)
        xn_cd = (x_cd - mu) / std
        z_cd = torch.log(y_cd + 1.0)

        if group_ids is not None and len(group_ids) == int(x_all.shape[0]):
            idx_list = m_cd.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
            if torch.is_tensor(group_ids):
                raw_g = group_ids.detach().cpu().tolist()
                g_sub = [raw_g[i] for i in idx_list]
            else:
                g_sub = [group_ids[i] for i in idx_list]
            buckets, k_folds = _deterministic_group_buckets(g_sub, 5)
            b_t = torch.tensor(buckets, dtype=torch.long, device=x_all.device)
        else:
            k_folds = min(5, n_cd)
            b_t = torch.arange(n_cd, device=x_all.device) % k_folds

        if k_folds < 2:
            k_folds = 2
            b_t = torch.arange(n_cd, device=x_all.device) % 2

        best_reg = float(reg_grid[0])
        best_mse = float("inf")
        best_z_oob = torch.zeros_like(z_cd)
        for reg in reg_grid:
            z_oob = torch.empty_like(z_cd)
            valid_cv = True
            for b_idx in range(k_folds):
                va_m = b_t == b_idx
                tr_m = ~va_m
                if int(tr_m.sum().item()) < 2 or not bool(va_m.any()):
                    valid_cv = False
                    break
                w_b, b_b = self._solve_ridge(xn_cd[tr_m], z_cd[tr_m], float(reg))
                z_oob[va_m] = xn_cd[va_m] @ w_b + b_b
            if not valid_cv:
                continue
            mse = float((z_oob - z_cd).square().mean().item())
            if mse < best_mse:
                best_mse = mse
                best_reg = float(reg)
                best_z_oob = z_oob

        if not torch.isfinite(torch.tensor(best_mse)):
            best_reg = float(reg_grid[len(reg_grid) // 2])
            w_cd, b_cd = self._solve_ridge(xn_cd, z_cd, best_reg)
            best_z_oob = xn_cd @ w_cd + b_cd
        else:
            w_cd, b_cd = self._solve_ridge(xn_cd, z_cd, best_reg)

        z_var = float((z_cd - z_cd.mean()).square().mean().item())
        oob_r2 = 1.0 - float((best_z_oob - z_cd).square().mean().item()) / max(z_var, 1e-12)
        z_oob_s = 6.5 * torch.tanh(best_z_oob / 6.5)
        raw_oob = F.softplus(torch.exp(z_oob_s) - 1.0).clamp_min(0.5)
        ratios = y_cd / raw_oob
        conf_scale = float(torch.quantile(ratios, self.conformal_quantile).clamp(0.85, 2.50).item())

        w_cp = torch.zeros_like(w_cd)
        b_cp = torch.tensor(0.0, dtype=torch.float64, device=x_all.device)
        if cp_rmse is not None:
            y_cp_all = cp_rmse.detach().to(dtype=torch.float64, device=x_all.device)
            if has_cp is not None:
                m_cp = has_cp.detach().to(dtype=torch.bool, device=x_all.device)
            else:
                m_cp = torch.isfinite(y_cp_all)
            m_cp = m_cp & torch.isfinite(y_cp_all) & torch.isfinite(x_all).all(dim=1)
            if int(m_cp.sum().item()) >= 8:
                xn_cp = (x_all[m_cp] - mu) / std
                z_cp = torch.log(100.0 * y_cp_all[m_cp].clamp_min(0.0) + 1.0)
                w_cp, b_cp = self._solve_ridge(xn_cp, z_cp, best_reg)

        self.x_mean.copy_(mu.to(dtype=self.x_mean.dtype, device=self.x_mean.device))
        self.x_std.copy_(std.to(dtype=self.x_std.dtype, device=self.x_std.device))
        self.weight_cd.copy_(w_cd.to(dtype=self.weight_cd.dtype, device=self.weight_cd.device))
        self.bias_cd.copy_(b_cd.to(dtype=self.bias_cd.dtype, device=self.bias_cd.device))
        self.conformal_scale_cd.copy_(
            torch.tensor(conf_scale, dtype=self.conformal_scale_cd.dtype, device=self.conformal_scale_cd.device)
        )
        self.weight_cp.copy_(w_cp.to(dtype=self.weight_cp.dtype, device=self.weight_cp.device))
        self.bias_cp.copy_(b_cp.to(dtype=self.bias_cp.dtype, device=self.bias_cp.device))
        if threshold_counts is not None:
            self.threshold_counts.copy_(
                torch.tensor(float(threshold_counts), dtype=self.threshold_counts.dtype, device=self.threshold_counts.device)
            )
        self.fitted.fill_(True)
        return {
            "reg_best": best_reg,
            "oob_r2_log_cd": oob_r2,
            "conformal_scale_cd": conf_scale,
            "threshold_counts": float(self.threshold_counts.item()),
            "n_fit_cd": n_cd,
        }

    def forward(
        self,
        summaries: torch.Tensor,
        *,
        mahalanobis_excess: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return smooth differentiable predicted error risk, warning flag, and soft penalty."""
        dtype, device = summaries.dtype, summaries.device
        mu = self.x_mean.to(dtype=dtype, device=device)
        std = self.x_std.to(dtype=dtype, device=device).clamp_min(1e-5)
        w_cd = self.weight_cd.to(dtype=dtype, device=device)
        b_cd = self.bias_cd.to(dtype=dtype, device=device)
        scale_cd = self.conformal_scale_cd.to(dtype=dtype, device=device)
        w_cp = self.weight_cp.to(dtype=dtype, device=device)
        b_cp = self.bias_cp.to(dtype=dtype, device=device)
        thresh = self.threshold_counts.to(dtype=dtype, device=device)
        ood_slope = self.ood_slope_counts.to(dtype=dtype, device=device)

        xn = (summaries - mu) / std
        z_cd = 6.5 * torch.tanh((xn @ w_cd + b_cd) / 6.5)
        base_cd = scale_cd * F.softplus(torch.exp(z_cd) - 1.0)
        if mahalanobis_excess is not None:
            ood_bump = ood_slope * mahalanobis_excess.to(dtype=dtype, device=device)
        else:
            ood_bump = torch.zeros_like(base_cd)
        pred_cd = base_cd + ood_bump

        z_cp = 6.5 * torch.tanh((xn @ w_cp + b_cp) / 6.5)
        pred_cp = 0.01 * F.softplus(torch.exp(z_cp) - 1.0)

        warn = pred_cd >= thresh
        sm = float(self.soft_margin_counts)
        exc = F.softplus((pred_cd - thresh) / sm) * sm
        return {
            "pred_cd_err_counts": pred_cd,
            "pred_cp_rmse": pred_cp,
            "risk_threshold_counts": thresh,
            "risk_warning": warn,
            "risk_penalty": exc * exc,
        }
