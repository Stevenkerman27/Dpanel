"""Online trust-region and physics-domain guards for generator deployment.

Implements:
  1. ``shock_onset_guard``: monitors local isentropic ``max(M_loc) < 0.95`` so the
     shock-free subsonic model flags/penalizes transonic excursions.
  2. ``MahalanobisTrustMonitor``: regularized Mahalanobis distance in dimensionless
     pooled physical feature space for OOD confidence reporting.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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


class MahalanobisTrustMonitor(nn.Module):
    """Shrinkage-regularized Mahalanobis OOD monitor with validation threshold calibration."""

    def __init__(self, feature_dim: int, *, reg: float = 1e-2, confidence_quantile: float = 0.95) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.reg = float(reg)
        self.confidence_quantile = float(confidence_quantile)
        self.register_buffer("mean", torch.zeros(self.feature_dim))
        self.register_buffer("precision", torch.eye(self.feature_dim))
        self.register_buffer("threshold", torch.tensor(3.0))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def _mahalanobis_distance(self, x: torch.Tensor, mu: torch.Tensor, prec: torch.Tensor) -> torch.Tensor:
        delta = x - mu
        d2 = torch.einsum("bi,ij,bj->b", delta, prec, delta).clamp_min(0.0) / float(self.feature_dim)
        return torch.sqrt(d2 + 1e-12)

    @torch.no_grad()
    def fit(self, summaries: torch.Tensor, *, val_summaries: torch.Tensor | None = None) -> None:
        """Fit mean and shrinkage-regularized precision matrix, calibrating threshold on val when available."""
        x = summaries.detach().to(dtype=torch.float64)
        if x.ndim != 2 or x.shape[1] != self.feature_dim:
            raise ValueError(f"Expected summaries [M, {self.feature_dim}], got {tuple(x.shape)}")
        n_samples = int(x.shape[0])
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to fit MahalanobisTrustMonitor")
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

        if val_summaries is not None and int(val_summaries.shape[0]) >= 2:
            vx = val_summaries.detach().to(dtype=torch.float64, device=x.device)
            dist = self._mahalanobis_distance(vx, mu, prec)
            thresh = torch.quantile(dist, self.confidence_quantile)
        else:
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
