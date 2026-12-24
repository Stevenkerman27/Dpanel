"""Neural backbones for DPanel P3: No-Token Transolver (Arm A / F_hat_p) and Hybrid K=3 (Arm B).

All activations are C^inf smooth (SiLU) for high-fidelity geometry gradients d/dX.
No-Token Physics-Slice provides O(N) global elliptic coupling across arbitrary 3D
closed meshes and disconnected multi-wing assemblies without dynamic graph clustering
or non-differentiable spatial sorting.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import (
    GEOM_FEATURE_DIM,
    GLOBAL_COND_DIM,
    PHYS_FEATURE_DIM,
    DerivedPanelFeatures,
    PanelOutlet,
    SurfaceGeometry,
    _gather_neighbors,
    _mirror_self_edge_mask,
    _reflect_y_on_mask,
    build_geometry_features,
    feature_dims,
    feature_mach_index,
    local_isentropic_mach,
    saturate_panel_cp,
)
from .guards import MahalanobisTrustMonitor, shock_onset_guard
from .sensors import integrate_surface_loads, project_tangential


class NoTokenPhysicsSlice(nn.Module):
    """Area-weighted Physics-Slice global mixing without token-to-token self-attention.

    When ``component_local_heads > 0`` (used by ``AphynityCorrectionNet`` in ``v4``),
    the first ``component_local_heads`` heads pool mass and numerator strictly within
    each ``component_id`` (reducing identically to whole-mesh pooling on single-wing
    meshes), while the remaining heads perform global cross-component coupling gated
    by a zero-initialized learnable scalar ``global_cross_gate``.
    """

    def __init__(
        self,
        width: int,
        heads: int,
        slices: int,
        dropout: float = 0.0,
        *,
        component_local_heads: int = 0,
    ) -> None:
        super().__init__()
        if min(width, heads, slices) < 1 or width % heads != 0:
            raise ValueError("Invalid NoTokenPhysicsSlice dimensions")
        self.width = int(width)
        self.heads = int(heads)
        self.slices = int(slices)
        self.head_width = self.width // self.heads
        self.dropout = float(dropout)
        self.component_local_heads = int(max(0, min(component_local_heads, self.heads)))

        self.in_project = nn.Linear(self.width, 2 * self.width)
        self.assignment = nn.Linear(self.head_width, self.slices)
        self.log_temperature = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(0.5)))
        self.token_map = nn.Linear(self.head_width, self.head_width)
        self.output = nn.Linear(self.width, self.width)
        if 0 < self.component_local_heads < self.heads:
            self.global_cross_gate = nn.Parameter(torch.zeros(1))
        else:
            self.global_cross_gate = None

    def _slice_weights(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, n_pts, _ = hidden.shape
        geom_w = self.in_project.weight[self.width:].reshape(self.heads, self.head_width, self.width)
        geom_b = self.in_project.bias[self.width:].reshape(self.heads, self.head_width)
        fused_w = torch.einsum("md,hdc->hmc", self.assignment.weight, geom_w).reshape(
            self.heads * self.slices, self.width
        )
        fused_b = F.linear(geom_b, self.assignment.weight, self.assignment.bias).reshape(
            1, 1, self.heads, self.slices
        )
        # Single dense GEMM [B*N, C] @ [C, H*S] is much faster on GPU than 4D einsum.
        logits = F.linear(hidden, fused_w).reshape(batch, n_pts, self.heads, self.slices) + fused_b
        logits = logits.permute(0, 2, 1, 3)  # [B, H, N, S]
        temp = self.log_temperature.exp().clamp_min(1e-4)
        return torch.softmax(logits / temp, dim=-1)

    @staticmethod
    def _slice_balance(weights: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = valid[:, None, :, None]
        count = valid.sum().clamp_min(1)
        mean_p = weights.masked_fill(~mask, 0.0).sum(dim=(0, 2)) / count
        return (weights.shape[-1] * mean_p.square().sum(dim=-1) - 1.0).mean()

    def effective_cp_base(
        self,
        derived: DerivedPanelFeatures,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return effective panel Cp baseline (smoothly suction-saturated when enabled)."""
        if not self.suction_saturation:
            base = derived.cp_panel
        else:
            m_idx = feature_mach_index(self.feature_version)
            mach_b = derived.global_cond[:, m_idx]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        if valid is not None:
            base = base * valid.to(dtype=base.dtype)
        return base

    def forward(
        self,
        hidden: torch.Tensor,
        areas: torch.Tensor,
        valid: torch.Tensor,
        *,
        component_id: torch.Tensor | None = None,
        return_balance: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, n_pts, _ = hidden.shape
        valid_f = valid.to(dtype=hidden.dtype)
        h_masked = hidden * valid_f.unsqueeze(-1)
        weights = self._slice_weights(h_masked)  # [B, H, N, S]

        area_valid = (areas * valid_f)[:, None, :, None]
        weighted = weights * area_valid  # [B, H, N, S]
        val_w = self.in_project.weight[:self.width].reshape(self.heads, self.head_width, self.width)
        val_b = self.in_project.bias[:self.width].reshape(self.heads, self.head_width)
        out_w = self.output.weight.reshape(self.width, self.heads, self.head_width)

        use_local = (
            self.component_local_heads > 0
            and component_id is not None
            and bool(valid.any())
            and int(component_id.masked_fill(~valid, 0).max().item()) >= 1
        )
        if not use_local:
            # Batched GEMM: [B, H*S, N] @ [B, N, C] -> [B, H, S, C].
            w_flat = weighted.permute(0, 1, 3, 2).reshape(batch, self.heads * self.slices, n_pts)
            numerator = torch.bmm(w_flat, h_masked).reshape(batch, self.heads, self.slices, self.width)
            mass = weighted.sum(dim=2)  # [B, H, S]
            cutoff = mass.sum(dim=-1, keepdim=True) * torch.finfo(mass.dtype).eps
            active = (mass > cutoff).unsqueeze(-1)
            denom = torch.where(active, mass.unsqueeze(-1), torch.ones_like(mass.unsqueeze(-1)))
            raw = torch.where(active, numerator / denom, torch.zeros_like(numerator))

            tokens = torch.einsum("bhmc,hdc->bhmd", raw, val_w) + val_b[None, :, None, :]
            states = self.token_map(tokens)
            if self.global_cross_gate is not None:
                n_loc = self.component_local_heads
                states = torch.cat(
                    (states[:, :n_loc], self.global_cross_gate.to(states) * states[:, n_loc:]),
                    dim=1,
                )
            projected = torch.einsum("bhmd,chd->bhmc", states, out_w).reshape(
                batch, self.heads * self.slices, self.width
            )
            w_deslice = weights.permute(0, 2, 1, 3).reshape(batch, n_pts, self.heads * self.slices)
            out = torch.bmm(w_deslice, projected) + self.output.bias
        else:
            n_loc = self.component_local_heads
            out = h_masked.new_zeros((batch, n_pts, self.width))
            # Local heads: pool mass/numerator strictly inside each component_id
            w_loc = weighted[:, :n_loc]
            wts_loc = weights[:, :n_loc]
            n_comp = int(component_id.masked_fill(~valid, 0).max().item()) + 1
            for cid in range(n_comp):
                cm = (valid & (component_id == cid)).to(dtype=hidden.dtype)  # [B, N]
                cm_4 = cm[:, None, :, None]
                wl_c = w_loc * cm_4
                wf_c = wl_c.permute(0, 1, 3, 2).reshape(batch, n_loc * self.slices, n_pts)
                num_c = torch.bmm(wf_c, h_masked * cm.unsqueeze(-1)).reshape(batch, n_loc, self.slices, self.width)
                mass_c = wl_c.sum(dim=2)
                cut_c = mass_c.sum(dim=-1, keepdim=True) * torch.finfo(mass_c.dtype).eps
                act_c = (mass_c > cut_c).unsqueeze(-1)
                den_c = torch.where(act_c, mass_c.unsqueeze(-1), torch.ones_like(mass_c.unsqueeze(-1)))
                raw_c = torch.where(act_c, num_c / den_c, torch.zeros_like(num_c))
                tok_c = torch.einsum("bhmc,hdc->bhmd", raw_c, val_w[:n_loc]) + val_b[None, :n_loc, None, :]
                st_c = self.token_map(tok_c)
                proj_c = torch.einsum("bhmd,chd->bhmc", st_c, out_w[:, :n_loc]).reshape(
                    batch, n_loc * self.slices, self.width
                )
                wd_c = (wts_loc * cm_4).permute(0, 2, 1, 3).reshape(batch, n_pts, n_loc * self.slices)
                out = out + torch.bmm(wd_c, proj_c)
            # Remaining heads: gated global cross-component coupling
            if n_loc < self.heads:
                w_gl = weighted[:, n_loc:]
                wf_g = w_gl.permute(0, 1, 3, 2).reshape(batch, (self.heads - n_loc) * self.slices, n_pts)
                num_g = torch.bmm(wf_g, h_masked).reshape(batch, self.heads - n_loc, self.slices, self.width)
                mass_g = w_gl.sum(dim=2)
                cut_g = mass_g.sum(dim=-1, keepdim=True) * torch.finfo(mass_g.dtype).eps
                act_g = (mass_g > cut_g).unsqueeze(-1)
                den_g = torch.where(act_g, mass_g.unsqueeze(-1), torch.ones_like(mass_g.unsqueeze(-1)))
                raw_g = torch.where(act_g, num_g / den_g, torch.zeros_like(num_g))
                tok_g = torch.einsum("bhmc,hdc->bhmd", raw_g, val_w[n_loc:]) + val_b[None, n_loc:, None, :]
                st_g = self.token_map(tok_g)
                if self.global_cross_gate is not None:
                    st_g = self.global_cross_gate.to(st_g) * st_g
                proj_g = torch.einsum("bhmd,chd->bhmc", st_g, out_w[:, n_loc:]).reshape(
                    batch, (self.heads - n_loc) * self.slices, self.width
                )
                wd_g = weights[:, n_loc:].permute(0, 2, 1, 3).reshape(batch, n_pts, (self.heads - n_loc) * self.slices)
                out = out + torch.bmm(wd_g, proj_g)
            out = out + self.output.bias

        out = F.dropout(out, self.dropout, self.training) * valid_f.unsqueeze(-1)
        if return_balance:
            return out, self._slice_balance(weights, valid)
        return out


def precompute_k3_edge_geom(
    geom: SurfaceGeometry,
    cp_panel: torch.Tensor | None = None,
    *,
    include_normal_dot: bool = False,
) -> torch.Tensor:
    """Precompute layer-invariant K=3 relative geometry & Cp-jump tensor ``[B, N, 3, D_e]``.

    Channel layout:
      - ``dx`` (3): dimensionless neighbor displacement ``(c_nbr - c) / L_ref``;
      - ``dcp`` (1): compressed ``asinh(cp_nbr - cp)`` (zero if ``cp_panel is None``);
      - ``cos_n`` (1, optional when ``include_normal_dot=True``): ``n_i · n_nbr`` so the
        edge filter can distinguish smooth wing patches (``~+1``) from sharp TE (``~-1``)
        and 90° wingtip rim (``~0``) creases.
    """
    is_mir = _mirror_self_edge_mask(geom.neighbors, geom.neighbor_mask)
    c_nbr = _reflect_y_on_mask(_gather_neighbors(geom.centers, geom.neighbors), is_mir)
    inv_l = (1.0 / geom.ref_length.clamp_min(1e-12))[:, None, None, None]
    dx = (c_nbr - geom.centers.unsqueeze(2)) * inv_l  # [B, N, 3, 3]
    if cp_panel is None:
        dcp = dx.new_zeros(dx.shape[:-1] + (1,))
    else:
        cp_nbr = _gather_neighbors(cp_panel, geom.neighbors)
        dcp = torch.asinh(cp_nbr - cp_panel.unsqueeze(2)).unsqueeze(-1)
    if include_normal_dot:
        n_nbr = _reflect_y_on_mask(_gather_neighbors(geom.normals, geom.neighbors), is_mir)
        cos_n = (geom.normals.unsqueeze(2) * n_nbr).sum(dim=-1, keepdim=True)
        return torch.cat((dx, dcp, cos_n), dim=-1)
    return torch.cat((dx, dcp), dim=-1)


class LocalK3EdgeResidual(nn.Module):
    """Fixed-width K=3 closed-triangle 1-hop anisotropic edge residual (dense gather, zero CSR).

    Factorizes edge conditioning on ``(dx, [dCp], [n_i·n_j])`` into multiplicative
    filter weights + bias modulating ``z_nbr - z``, moving nonlinearities to the
    node-level ``[B, N, E]`` tensor (3x fewer rows than edge-level 2-layer MLPs).
    """

    def __init__(
        self,
        width: int,
        edge_width: int | None = None,
        *,
        include_cp_diff: bool = True,
        include_normal_dot: bool = False,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.edge_width = int(edge_width if edge_width is not None else max(16, width // 3))
        self.include_cp_diff = bool(include_cp_diff)
        self.include_normal_dot = bool(include_normal_dot)
        geom_in = 3 + (1 if self.include_cp_diff else 0) + (1 if self.include_normal_dot else 0)

        self.proj_in = nn.Linear(self.width, self.edge_width)
        self.geom_filter = nn.Linear(geom_in, 2 * self.edge_width)
        self.node_act = nn.SiLU()
        self.proj_out = nn.Linear(self.edge_width, self.width)
        self.gate = nn.Parameter(torch.full((1, 1, self.width), 0.1))

    def effective_cp_base(
        self,
        derived: DerivedPanelFeatures,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return effective panel Cp baseline (smoothly suction-saturated when enabled)."""
        if not self.suction_saturation:
            base = derived.cp_panel
        else:
            m_idx = feature_mach_index(self.feature_version)
            mach_b = derived.global_cond[:, m_idx]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        if valid is not None:
            base = base * valid.to(dtype=base.dtype)
        return base

    def forward(
        self,
        hidden: torch.Tensor,
        geom: SurfaceGeometry,
        cp_panel: torch.Tensor | None = None,
        edge_geom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.proj_in(hidden)  # [B, N, E]
        z_nbr = _gather_neighbors(z, geom.neighbors)  # [B, N, 3, E]
        dz = z_nbr - z.unsqueeze(2)

        if edge_geom is None:
            edge_geom = precompute_k3_edge_geom(
                geom,
                cp_panel if self.include_cp_diff else None,
                include_normal_dot=self.include_normal_dot,
            )
        if self.include_cp_diff and self.include_normal_dot:
            eg = edge_geom[..., :5]
        elif self.include_cp_diff:
            eg = edge_geom[..., :4]
        elif self.include_normal_dot:
            eg = torch.cat((edge_geom[..., :3], edge_geom[..., 4:5]), dim=-1)
        else:
            eg = edge_geom[..., :3]
        filt = self.geom_filter(eg)
        scale, bias = filt.chunk(2, dim=-1)
        msg = dz * (1.0 + scale) + bias

        mask_f = geom.neighbor_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        count = mask_f.sum(dim=2).clamp_min(1.0)
        agg = self.node_act((msg * mask_f).sum(dim=2) / count)
        valid_f = geom.valid.to(dtype=hidden.dtype).unsqueeze(-1)
        return (self.gate * self.proj_out(agg)) * valid_f


class SurfaceOperatorBlock(nn.Module):
    """No-Token Physics-Slice block with optional K=3 local edge residual & PGML physics skip."""

    def __init__(
        self,
        width: int,
        heads: int,
        slices: int,
        ffn_width: int,
        *,
        dropout: float = 0.0,
        use_local_k3: bool = False,
        edge_width: int | None = None,
        include_normal_dot: bool = False,
        phys_skip_dim: int = 0,
        cond_dim: int = 0,
        component_local_heads: int = 0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.slice_op = NoTokenPhysicsSlice(
            width, heads, slices, dropout=dropout, component_local_heads=component_local_heads
        )
        self.local_k3 = (
            LocalK3EdgeResidual(
                width,
                edge_width=edge_width,
                include_cp_diff=(phys_skip_dim > 0),
                include_normal_dot=include_normal_dot,
            )
            if use_local_k3
            else None
        )
        self.phys_skip = nn.Linear(phys_skip_dim, width) if phys_skip_dim > 0 else None
        self.cond_film = nn.Linear(cond_dim, 2 * width) if cond_dim > 0 else None
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_width),
            nn.SiLU(),
            nn.Linear(ffn_width, width),
        )
        if self.cond_film is not None:
            nn.init.zeros_(self.cond_film.weight)
            nn.init.zeros_(self.cond_film.bias)

    def effective_cp_base(
        self,
        derived: DerivedPanelFeatures,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return effective panel Cp baseline (smoothly suction-saturated when enabled)."""
        if not self.suction_saturation:
            base = derived.cp_panel
        else:
            m_idx = feature_mach_index(self.feature_version)
            mach_b = derived.global_cond[:, m_idx]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        if valid is not None:
            base = base * valid.to(dtype=base.dtype)
        return base

    def forward(
        self,
        hidden: torch.Tensor,
        geom: SurfaceGeometry,
        *,
        phys_features: torch.Tensor | None = None,
        global_cond: torch.Tensor | None = None,
        cp_panel: torch.Tensor | None = None,
        edge_geom: torch.Tensor | None = None,
        return_balance: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        valid_f = geom.valid.to(dtype=hidden.dtype).unsqueeze(-1)
        normed = self.norm1(hidden)
        if return_balance:
            delta_global, balance = self.slice_op(
                normed, geom.areas, geom.valid, component_id=geom.component_id, return_balance=True
            )
        else:
            delta_global = self.slice_op(
                normed, geom.areas, geom.valid, component_id=geom.component_id, return_balance=False
            )
            balance = None

        if self.local_k3 is not None:
            delta_local = self.local_k3(normed, geom, cp_panel=cp_panel, edge_geom=edge_geom)
            hidden = hidden + delta_global + delta_local
        else:
            hidden = hidden + delta_global

        if self.phys_skip is not None and phys_features is not None:
            hidden = hidden + self.phys_skip(phys_features) * valid_f

        h2 = self.norm2(hidden)
        if self.cond_film is not None and global_cond is not None:
            gamma_f, beta_f = self.cond_film(global_cond).chunk(2, dim=-1)
            h2 = h2 * (1.0 + gamma_f.unsqueeze(1)) + beta_f.unsqueeze(1)
        hidden = (hidden + self.ffn(h2)) * valid_f
        if return_balance:
            return hidden, balance
        return hidden


def _init_linear_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    # Preserve exact zero-init on FiLM layers across blocks.
    for m in module.modules():
        if isinstance(m, SurfaceOperatorBlock) and m.cond_film is not None:
            nn.init.zeros_(m.cond_film.weight)
            nn.init.zeros_(m.cond_film.bias)


class PanelSurrogateNet(nn.Module):
    """Fast No-Token Transolver panel surrogate F_hat_p -> 4-channel PanelOutlet(cp, u_e).

    Strictly Reynolds-independent (inviscid compressible potential flow depends only on
    geometry, alpha, and Mach) and enforces exact surface tangency ``u_e · n = 0``.
    """

    def __init__(
        self,
        *,
        width: int = 96,
        heads: int = 4,
        layers: int = 2,
        slices: tuple[int, ...] | int = (16, 8),
        ffn_ratio: int = 2,
        dropout: float = 0.0,
        use_local_k3: bool = False,
        edge_width: int | None = None,
        include_normal_dot: bool = False,
        feature_version: str = "v2",
    ) -> None:
        super().__init__()
        slice_list = [slices] * layers if isinstance(slices, int) else list(slices)
        if len(slice_list) != layers:
            raise ValueError("slices length must match layers")
        self.use_local_k3 = bool(use_local_k3)
        self.include_normal_dot = bool(include_normal_dot)
        self.feature_version = str(feature_version).lower()
        geom_dim, _, cond_dim_all = feature_dims(self.feature_version)
        self.inviscid_cond_dim = 2 if self.feature_version in ("v3", "v4") else 4
        self.predict_phi = self.feature_version == "v4"
        self.out_channels = 5 if self.predict_phi else 4
        self.config = dict(
            width=int(width), heads=int(heads), layers=int(layers),
            slices=list(slice_list), ffn_ratio=int(ffn_ratio), dropout=float(dropout),
            use_local_k3=self.use_local_k3, edge_width=edge_width,
            include_normal_dot=self.include_normal_dot,
            feature_version=self.feature_version,
        )
        in_dim = geom_dim + self.inviscid_cond_dim
        self.preprocess = nn.Sequential(
            nn.Linear(in_dim, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.placeholder = nn.Parameter(torch.zeros(width))
        self.blocks = nn.ModuleList(
            [
                SurfaceOperatorBlock(
                    width, heads, s, width * ffn_ratio,
                    dropout=dropout,
                    use_local_k3=self.use_local_k3,
                    edge_width=edge_width,
                    include_normal_dot=self.include_normal_dot,
                    phys_skip_dim=0,
                    cond_dim=(self.inviscid_cond_dim if self.feature_version in ("v3", "v4") else 0),
                )
                for s in slice_list
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.out_channels))
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("out_mean", torch.zeros(self.out_channels))
        self.register_buffer("out_std", torch.ones(self.out_channels))
        _init_linear_weights(self)

    def effective_cp_base(
        self,
        derived: DerivedPanelFeatures,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return effective panel Cp baseline (smoothly suction-saturated when enabled)."""
        if not self.suction_saturation:
            base = derived.cp_panel
        else:
            m_idx = feature_mach_index(self.feature_version)
            mach_b = derived.global_cond[:, m_idx]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        if valid is not None:
            base = base * valid.to(dtype=base.dtype)
        return base

    def forward(
        self,
        geom: SurfaceGeometry,
        alpha_deg: float | torch.Tensor,
        mach: float | torch.Tensor,
        *,
        precomputed_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        return_balance: bool = False,
    ) -> PanelOutlet | tuple[PanelOutlet, torch.Tensor]:
        if precomputed_geom is None:
            geom_feat, global_cond, _, _ = build_geometry_features(
                geom, alpha_deg, mach, reynolds=1e6, feature_version=self.feature_version
            )
        else:
            geom_feat, global_cond, _, _ = precomputed_geom
        inviscid_cond = global_cond[:, : self.inviscid_cond_dim]
        cond_exp = inviscid_cond[:, None, :].expand(-1, geom_feat.shape[1], -1)
        x_raw = torch.cat((geom_feat, cond_exp), dim=-1)
        x = (x_raw - self.in_mean.to(x_raw)) / self.in_std.to(x_raw).clamp_min(1e-6)

        valid_f = geom.valid.to(dtype=x.dtype).unsqueeze(-1)
        hidden = (self.preprocess(x) + self.placeholder.to(x)) * valid_f
        edge_geom = (
            precompute_k3_edge_geom(geom, None, include_normal_dot=self.include_normal_dot)
            if self.use_local_k3
            else None
        )
        balances = []
        for block in self.blocks:
            if return_balance:
                hidden, bal = block(
                    hidden, geom, global_cond=inviscid_cond, edge_geom=edge_geom, return_balance=True
                )
                balances.append(bal)
            else:
                hidden = block(
                    hidden, geom, global_cond=inviscid_cond, edge_geom=edge_geom, return_balance=False
                )

        raw_out = self.head(hidden) * self.out_std.to(hidden) + self.out_mean.to(hidden)
        valid_2d = geom.valid.to(dtype=hidden.dtype)
        cp = raw_out[..., 0] * valid_2d
        u_raw = raw_out[..., 1:4]
        u_tan = (u_raw - (u_raw * geom.normals).sum(dim=-1, keepdim=True) * geom.normals) * valid_f
        phi_out: torch.Tensor | None = None
        if self.predict_phi:
            phi_raw = raw_out[..., 4] * valid_2d
            w_a = (geom.areas * valid_2d).clamp_min(0.0)
            phi_mean = (phi_raw * w_a).sum(dim=1, keepdim=True) / w_a.sum(dim=1, keepdim=True).clamp_min(1e-12)
            phi_out = (phi_raw - phi_mean) * valid_2d
        outlet = PanelOutlet(cp=cp, u_e=u_tan, phi=phi_out)
        if return_balance:
            return outlet, sum(balances) / len(balances)
        return outlet


class AphynityCorrectionNet(nn.Module):
    """Shared APHYNITY residual correction head F_a -> (delta_cp, delta_cf).

    Supports controlled backbone ablation:
      - ``backbone="no_token"`` (Arm A): pure No-Token Transolver + PGML mid-layer skip.
      - ``backbone="hybrid_k3"`` (Arm B): No-Token Transolver + fixed K=3 surface-edge residual.

    Output head is zero-initialized so epoch 0 reduces identically to pure physics F_p.
    """

    def __init__(
        self,
        *,
        backbone: str = "hybrid_k3",
        width: int = 96,
        heads: int = 4,
        layers: int = 2,
        slices: tuple[int, ...] | int = (16, 8),
        ffn_ratio: int = 2,
        edge_width: int | None = None,
        include_normal_dot: bool = False,
        dropout: float = 0.0,
        cf_output_scale: float = 0.01,
        head_mode: str = "kirchhoff",
        correct_mode: str = "both",
        feature_version: str = "v2",
        suction_saturation: bool = False,
    ) -> None:
        super().__init__()
        if backbone not in ("no_token", "hybrid_k3"):
            raise ValueError(f"Unsupported backbone {backbone!r}; expected 'no_token' or 'hybrid_k3'")
        if head_mode not in ("kirchhoff", "additive"):
            raise ValueError(f"Unsupported head_mode {head_mode!r}; expected 'kirchhoff' or 'additive'")
        if correct_mode not in ("both", "cf_only", "cp_only"):
            raise ValueError(f"Unsupported correct_mode {correct_mode!r}; expected 'both', 'cf_only', or 'cp_only'")
        slice_list = [slices] * layers if isinstance(slices, int) else list(slices)
        if len(slice_list) != layers:
            raise ValueError("slices length must match layers")
        self.backbone = backbone
        self.include_normal_dot = bool(include_normal_dot)
        self.cf_output_scale = float(cf_output_scale)
        self.head_mode = str(head_mode)
        self.correct_mode = str(correct_mode)
        self.feature_version = str(feature_version).lower()
        self.suction_saturation = bool(suction_saturation)
        geom_dim, phys_dim, cond_dim = feature_dims(self.feature_version)
        self.intrinsic_cf = self.feature_version in ("v3", "v4")
        local_heads = (heads // 2) if self.feature_version == "v4" else 0
        self.config = dict(
            backbone=backbone, width=int(width), heads=int(heads), layers=int(layers),
            slices=list(slice_list), ffn_ratio=int(ffn_ratio), edge_width=edge_width,
            include_normal_dot=self.include_normal_dot,
            dropout=float(dropout), cf_output_scale=self.cf_output_scale,
            head_mode=self.head_mode, correct_mode=self.correct_mode,
            feature_version=self.feature_version,
            suction_saturation=self.suction_saturation,
        )

        in_dim = geom_dim + phys_dim + cond_dim
        self.preprocess = nn.Sequential(
            nn.Linear(in_dim, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.placeholder = nn.Parameter(torch.zeros(width))
        use_k3 = backbone == "hybrid_k3"
        self.blocks = nn.ModuleList(
            [
                SurfaceOperatorBlock(
                    width, heads, s, width * ffn_ratio,
                    dropout=dropout,
                    use_local_k3=use_k3,
                    edge_width=edge_width,
                    include_normal_dot=self.include_normal_dot,
                    phys_skip_dim=phys_dim,
                    cond_dim=(cond_dim if self.feature_version in ("v3", "v4") else 0),
                    component_local_heads=local_heads,
                )
                for s in slice_list
            ]
        )
        self.out_norm = nn.LayerNorm(width)
        # v2: 5 ch (alpha_cp, beta_cp, dcf_x, dcf_y, dcf_z)
        # v3: 4 ch (alpha_cp, beta_cp, dcf_s1, dcf_t2) in intrinsic Drela tangent frame
        out_ch = 4 if self.intrinsic_cf else 5
        self.out_head = nn.Linear(width, out_ch)

        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("phys_mean", torch.zeros(phys_dim))
        self.register_buffer("phys_std", torch.ones(phys_dim))

        _init_linear_weights(self)
        # Hard zero initialization so training starts at exact physical baseline F_a == 0.
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def effective_cp_base(
        self,
        derived: DerivedPanelFeatures,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return effective panel Cp baseline (smoothly suction-saturated when enabled)."""
        if not self.suction_saturation:
            base = derived.cp_panel
        else:
            m_idx = feature_mach_index(self.feature_version)
            mach_b = derived.global_cond[:, m_idx]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        if valid is not None:
            base = base * valid.to(dtype=base.dtype)
        return base

    def forward(
        self,
        geom: SurfaceGeometry,
        derived: DerivedPanelFeatures,
        *,
        return_balance: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond_exp = derived.global_cond[:, None, :].expand(-1, derived.geom_features.shape[1], -1)
        x_raw = torch.cat((derived.geom_features, derived.phys_features, cond_exp), dim=-1)
        x = (x_raw - self.in_mean.to(x_raw)) / self.in_std.to(x_raw).clamp_min(1e-6)
        phys_norm = (
            (derived.phys_features - self.phys_mean.to(derived.phys_features))
            / self.phys_std.to(derived.phys_features).clamp_min(1e-6)
        )

        valid_f = geom.valid.to(dtype=x.dtype).unsqueeze(-1)
        hidden = (self.preprocess(x) + self.placeholder.to(x)) * valid_f
        edge_geom = (
            precompute_k3_edge_geom(geom, derived.cp_panel, include_normal_dot=self.include_normal_dot)
            if self.backbone == "hybrid_k3"
            else None
        )
        balances = []
        for block in self.blocks:
            if return_balance:
                hidden, bal = block(
                    hidden, geom,
                    phys_features=phys_norm,
                    global_cond=derived.global_cond,
                    cp_panel=derived.cp_panel,
                    edge_geom=edge_geom,
                    return_balance=True,
                )
                balances.append(bal)
            else:
                hidden = block(
                    hidden, geom,
                    phys_features=phys_norm,
                    global_cond=derived.global_cond,
                    cp_panel=derived.cp_panel,
                    edge_geom=edge_geom,
                    return_balance=False,
                )

        raw = self.out_head(self.out_norm(hidden))
        valid_2d = geom.valid.to(dtype=hidden.dtype)
        if self.correct_mode == "cf_only":
            delta_cp = torch.zeros_like(derived.cp_panel)
        elif self.head_mode == "additive":
            delta_cp = raw[..., 1] * valid_2d
        else:
            alpha_cp = torch.tanh(raw[..., 0])
            beta_cp = raw[..., 1]
            cp_base = self.effective_cp_base(derived)
            delta_cp = (alpha_cp * cp_base + beta_cp) * valid_2d

        if self.correct_mode == "cp_only":
            delta_cf = torch.zeros_like(derived.cf_base)
        elif self.intrinsic_cf:
            if derived.s1_hat is None or derived.t2_hat is None:
                raise ValueError("Intrinsic 2-channel Cf head (v3) requires Drela tangent frame (s1_hat, t2_hat)")
            dcf_s1 = raw[..., 2:3] * self.cf_output_scale
            dcf_t2 = raw[..., 3:4] * self.cf_output_scale
            delta_cf = (dcf_s1 * derived.s1_hat + dcf_t2 * derived.t2_hat) * valid_f
        else:
            dcf_raw = raw[..., 2:5] * self.cf_output_scale
            # Enforce strict wall tangency on skin-friction correction.
            delta_cf = project_tangential(dcf_raw, geom.normals) * valid_f
        if return_balance:
            return delta_cp, delta_cf, sum(balances) / len(balances)
        return delta_cp, delta_cf


def pool_direct_trust_summary(
    geom_features: torch.Tensor,
    global_cond: torch.Tensor,
    areas: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Area-weighted mean + std geometry summary concatenated with flow conditions for DirectAeroNet OOD."""
    dtype = geom_features.dtype
    w = areas * valid.to(dtype=dtype)
    wn = (w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)).unsqueeze(-1)
    mean = (geom_features * wn).sum(dim=1)
    var = ((geom_features - mean.unsqueeze(1)).square() * wn).sum(dim=1)
    std = torch.sqrt(var.clamp_min(1e-8))
    return torch.cat((mean, std, global_cond), dim=-1)


class DirectAeroNet(nn.Module):
    """Single-network direct aerodynamic predictor (shared by Route A baseline & Route D2 student).

    Reuses the exact same ``SurfaceOperatorBlock`` (No-Token Physics-Slice + optional K=3
    crease-aware edge residual) as ``PanelSurrogateNet`` and ``AphynityCorrectionNet``,
    predicting surface ``(cp, tangential cf)`` directly from geometry + ``(alpha, M, Re)``
    and outputting the same dictionary contract as ``HybridAeroModel``.
    """

    def __init__(
        self,
        *,
        width: int = 92,
        heads: int = 4,
        layers: int = 2,
        slices: tuple[int, ...] | int = (16, 8),
        ffn_ratio: int = 2,
        dropout: float = 0.0,
        use_local_k3: bool = True,
        edge_width: int | None = 24,
        include_normal_dot: bool = True,
        shock_threshold: float = 0.95,
        feature_version: str = "v2",
    ) -> None:
        super().__init__()
        slice_list = [slices] * layers if isinstance(slices, int) else list(slices)
        if len(slice_list) != layers:
            raise ValueError("slices length must match layers")
        self.use_local_k3 = bool(use_local_k3)
        self.include_normal_dot = bool(include_normal_dot)
        self.shock_threshold = float(shock_threshold)
        self.feature_version = str(feature_version).lower()
        geom_dim, _, cond_dim = feature_dims(self.feature_version)
        self.config = dict(
            width=int(width),
            heads=int(heads),
            layers=int(layers),
            slices=list(slice_list),
            ffn_ratio=int(ffn_ratio),
            dropout=float(dropout),
            use_local_k3=self.use_local_k3,
            edge_width=edge_width,
            include_normal_dot=self.include_normal_dot,
            shock_threshold=self.shock_threshold,
            feature_version=self.feature_version,
        )
        in_dim = geom_dim + cond_dim
        self.preprocess = nn.Sequential(
            nn.Linear(in_dim, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.placeholder = nn.Parameter(torch.zeros(width))
        self.blocks = nn.ModuleList(
            [
                SurfaceOperatorBlock(
                    width,
                    heads,
                    s,
                    width * ffn_ratio,
                    dropout=dropout,
                    use_local_k3=self.use_local_k3,
                    edge_width=edge_width,
                    include_normal_dot=self.include_normal_dot,
                    phys_skip_dim=0,
                    cond_dim=(cond_dim if self.feature_version in ("v3", "v4") else 0),
                )
                for s in slice_list
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("out_mean", torch.zeros(4))
        self.register_buffer("out_std", torch.ones(4))
        self.trust_monitor = MahalanobisTrustMonitor(2 * geom_dim + cond_dim)
        _init_linear_weights(self)

    def effective_cp_base(
        self,
        derived: DerivedPanelFeatures,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return effective panel Cp baseline (smoothly suction-saturated when enabled)."""
        if not self.suction_saturation:
            base = derived.cp_panel
        else:
            m_idx = feature_mach_index(self.feature_version)
            mach_b = derived.global_cond[:, m_idx]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        if valid is not None:
            base = base * valid.to(dtype=base.dtype)
        return base

    def forward(
        self,
        geom: SurfaceGeometry,
        alpha_deg: float | torch.Tensor,
        mach: float | torch.Tensor,
        reynolds: float | torch.Tensor,
        *,
        symmetry_factor: float | torch.Tensor | None = None,
        return_balance: bool = False,
    ) -> dict[str, object]:
        geom_feat, global_cond, _, _ = build_geometry_features(
            geom, alpha_deg, mach, reynolds, feature_version=self.feature_version
        )
        cond_exp = global_cond[:, None, :].expand(-1, geom_feat.shape[1], -1)
        x_raw = torch.cat((geom_feat, cond_exp), dim=-1)
        x = (x_raw - self.in_mean.to(x_raw)) / self.in_std.to(x_raw).clamp_min(1e-6)

        valid_2d = geom.valid.to(dtype=x.dtype)
        valid_f = valid_2d.unsqueeze(-1)
        hidden = (self.preprocess(x) + self.placeholder.to(x)) * valid_f
        edge_geom = (
            precompute_k3_edge_geom(geom, None, include_normal_dot=self.include_normal_dot)
            if self.use_local_k3
            else None
        )
        balances = []
        for block in self.blocks:
            if return_balance:
                hidden, bal = block(
                    hidden, geom, global_cond=global_cond, edge_geom=edge_geom, return_balance=True
                )
                balances.append(bal)
            else:
                hidden = block(
                    hidden, geom, global_cond=global_cond, edge_geom=edge_geom, return_balance=False
                )

        raw_out = self.head(hidden) * self.out_std.to(hidden) + self.out_mean.to(hidden)
        cp_hat = raw_out[..., 0] * valid_2d
        cf_hat = project_tangential(raw_out[..., 1:4], geom.normals) * valid_f
        loads_dict = integrate_surface_loads(
            cp_hat, cf_hat, geom, alpha_deg, symmetry_factor=symmetry_factor
        )

        m_idx = feature_mach_index(self.feature_version)
        m_loc_hat = local_isentropic_mach(cp_hat, global_cond[:, m_idx])
        guards = shock_onset_guard(
            m_loc_hat, geom.valid, areas=geom.areas, threshold=self.shock_threshold
        )
        if bool(self.trust_monitor.fitted):
            summary = pool_direct_trust_summary(geom_feat, global_cond, geom.areas, geom.valid)
            guards.update(self.trust_monitor(summary))
            guards["trust_monitor_calibrated"] = True
            guards["trust_monitor_source"] = "direct"
        else:
            guards["trust_monitor_calibrated"] = False
            guards["trust_monitor_source"] = "uncalibrated_direct"

        out: dict[str, object] = {
            "mode": "direct",
            "cp": cp_hat,
            "cf": cf_hat,
            "delta_cp": torch.zeros_like(cp_hat),
            "delta_cf": torch.zeros_like(cf_hat),
            "loads": loads_dict["loads"],
            "CL": loads_dict["CL"],
            "CD": loads_dict["CD"],
            "CM_y": loads_dict["CM_y"],
            "CD_pressure": loads_dict["CD_pressure"],
            "CD_friction": loads_dict["CD_friction"],
            "guards": guards,
        }
        if return_balance:
            out["slice_balance"] = sum(balances) / len(balances)
        return out


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
