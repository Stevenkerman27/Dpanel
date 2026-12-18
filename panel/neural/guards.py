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


def shock_onset_guard(
    m_loc: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    threshold: float = 0.95,
    soft_margin: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Check whether any surface face approaches transonic shock onset."""
    if valid is not None:
        m_masked = m_loc.masked_fill(~valid, 0.0)
    else:
        m_masked = m_loc
    max_mach = m_masked.max(dim=1).values
    warning = max_mach >= float(threshold)
    excess = F.softplus((max_mach - float(threshold)) / float(soft_margin)) * float(soft_margin)
    penalty = excess * excess
    return {
        "max_local_mach": max_mach,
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
    """Regularized Mahalanobis distance OOD monitor fitted on training physics features."""

    def __init__(self, feature_dim: int, *, reg: float = 1e-3, confidence_quantile: float = 0.95) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.reg = float(reg)
        self.confidence_quantile = float(confidence_quantile)
        self.register_buffer("mean", torch.zeros(self.feature_dim))
        self.register_buffer("precision", torch.eye(self.feature_dim))
        self.register_buffer("threshold", torch.tensor(3.0))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, summaries: torch.Tensor) -> None:
        """Fit mean, regularized inverse covariance, and empirical quantile threshold."""
        x = summaries.detach().to(dtype=torch.float64)
        if x.ndim != 2 or x.shape[1] != self.feature_dim:
            raise ValueError(f"Expected summaries [M, {self.feature_dim}], got {tuple(x.shape)}")
        if x.shape[0] < 2:
            raise ValueError("Need at least 2 samples to fit MahalanobisTrustMonitor")
        mu = x.mean(dim=0)
        centered = x - mu
        cov = (centered.T @ centered) / max(x.shape[0] - 1, 1)
        scale = cov.diagonal().mean().clamp_min(1e-6)
        cov_reg = cov + (self.reg * scale) * torch.eye(self.feature_dim, dtype=torch.float64, device=x.device)
        prec = torch.linalg.inv(cov_reg)
        d2 = torch.einsum("bi,ij,bj->b", centered, prec, centered).clamp_min(0.0) / float(self.feature_dim)
        dist = torch.sqrt(d2 + 1e-12)
        thresh = torch.quantile(dist, self.confidence_quantile)

        self.mean.copy_(mu.to(dtype=self.mean.dtype, device=self.mean.device))
        self.precision.copy_(prec.to(dtype=self.precision.dtype, device=self.precision.device))
        self.threshold.copy_(thresh.to(dtype=self.threshold.dtype, device=self.threshold.device))
        self.fitted.fill_(True)

    def forward(self, summaries: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return differentiable Mahalanobis distance, OOD flag, and smooth confidence in (0, 1]."""
        mu = self.mean.to(dtype=summaries.dtype, device=summaries.device)
        prec = self.precision.to(dtype=summaries.dtype, device=summaries.device)
        thresh = self.threshold.to(dtype=summaries.dtype, device=summaries.device)
        delta = summaries - mu
        d2 = torch.einsum("bi,ij,bj->b", delta, prec, delta).clamp_min(0.0) / float(self.feature_dim)
        dist = torch.sqrt(d2 + 1e-12)
        excess = F.relu(dist - thresh)
        confidence = torch.exp(-0.5 * excess * excess)
        return {
            "mahalanobis_distance": dist,
            "ood_warning": dist > thresh,
            "confidence": confidence,
        }
