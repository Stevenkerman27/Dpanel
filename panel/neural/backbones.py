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
    DerivedPanelFeatures,
    PanelOutlet,
    SurfaceGeometry,
    _gather_neighbors,
    _mirror_self_edge_mask,
    _reflect_y_on_mask,
    build_geometry_features,
    feature_dims,
    gothert_pullback_outlet,
    gothert_transform_surface_geometry,
    feature_mach_index,
    karman_tsien_cp,
    local_isentropic_mach,
    saturate_panel_cp,
)
from .guards import DEFAULT_SHOCK_MACH_THRESHOLD, MahalanobisTrustMonitor, shock_onset_guard
from .sensors import integrate_surface_loads, project_tangential


def fit_masked_zscore(
    sum_vec: torch.Tensor,
    sq_vec: torch.Tensor,
    count: int,
    *,
    zero_std_tol: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked z-score ``(mean, std)`` from streaming sums.

    Channels with ``std < zero_std_tol`` (e.g. structurally zero cross-wake channels on
    single-wing training subsets) are left unscaled (``mean=0, std=1``) so zero-shot
    multi-wing inputs never blow up by ``1 / 1e-6``.
    """
    denom = max(int(count), 1)
    mean_raw = sum_vec / denom
    var_raw = (sq_vec / denom - mean_raw.square()).clamp_min(0.0)
    std_raw = torch.sqrt(var_raw)
    is_zero = std_raw < float(zero_std_tol)
    mean = torch.where(is_zero, torch.zeros_like(mean_raw), mean_raw)
    std = torch.where(is_zero, torch.ones_like(std_raw), std_raw)
    return mean, std


class NoTokenPhysicsSlice(nn.Module):
    """Area-weighted Physics-Slice global mixing without token-to-token self-attention."""

    def __init__(
        self,
        width: int,
        heads: int,
        slices: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(width, heads, slices) < 1 or width % heads != 0:
            raise ValueError("Invalid NoTokenPhysicsSlice dimensions")
        self.width = int(width)
        self.heads = int(heads)
        self.slices = int(slices)
        self.head_width = self.width // self.heads
        self.dropout = float(dropout)

        self.in_project = nn.Linear(self.width, 2 * self.width)
        self.assignment = nn.Linear(self.head_width, self.slices)
        self.log_temperature = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(0.5)))
        self.token_map = nn.Linear(self.head_width, self.head_width)
        self.output = nn.Linear(self.width, self.width)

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

    def forward(
        self,
        hidden: torch.Tensor,
        areas: torch.Tensor,
        valid: torch.Tensor,
        *,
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
        projected = torch.einsum("bhmd,chd->bhmc", states, out_w).reshape(
            batch, self.heads * self.slices, self.width
        )
        w_deslice = weights.permute(0, 2, 1, 3).reshape(batch, n_pts, self.heads * self.slices)
        out = torch.bmm(w_deslice, projected) + self.output.bias

        out = F.dropout(out, self.dropout, self.training) * valid_f.unsqueeze(-1)
        if return_balance:
            return out, self._slice_balance(weights, valid)
        return out


def precompute_k3_edge_geom(
    geom: SurfaceGeometry,
    cp_panel: torch.Tensor | None = None,
    *,
    include_normal_dot: bool = False,
    s1_hat: torch.Tensor | None = None,
    t2_hat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Precompute layer-invariant K=3 relative geometry & Cp-jump tensor ``[B, N, 3, D_e]``.

    Channel layout:
      - ``dx`` (3): dimensionless neighbor displacement ``(c_nbr - c) / L_ref``, or when
        ``(s1_hat, t2_hat)`` are supplied, Drela intrinsic projections
        ``(ds1, dt2 * outboard, dn)`` separating upstream (``<0``) vs downstream (``>0``)
        boundary-layer neighbors with mirror and dihedral invariance;
      - ``dcp`` (1): compressed ``asinh(cp_nbr - cp)`` (zero if ``cp_panel is None``);
      - ``cos_n`` (1, optional when ``include_normal_dot=True``): ``n_i · n_nbr`` so the
        edge filter can distinguish smooth wing patches (``~+1``) from sharp TE (``~-1``)
        and 90° wingtip rim (``~0``) creases;
      - ``edge_curv`` (1, optional when ``include_normal_dot=True``): signed
        ``asinh((dx · (n_nbr - n_i)) / ||dx||)`` separating convex lips/LE (``>0``)
        from concave junctions/fillets (``<0``).
    """
    is_mir = _mirror_self_edge_mask(geom.neighbors, geom.neighbor_mask)
    c_nbr = _reflect_y_on_mask(_gather_neighbors(geom.centers, geom.neighbors), is_mir)
    inv_l = (1.0 / geom.ref_length.clamp_min(1e-12))[:, None, None, None]
    dx = (c_nbr - geom.centers.unsqueeze(2)) * inv_l  # [B, N, 3, 3]
    if s1_hat is not None and t2_hat is not None:
        valid_f = geom.valid.to(dtype=dx.dtype)
        w_area = geom.areas * valid_f
        area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)
        y_rel = geom.centers[..., 1]
        y_half = torch.sqrt(((w_area * y_rel.square()).sum(dim=1, keepdim=True) / area_sum) + 1e-6) * 2.0
        outboard = torch.tanh(y_rel / (0.05 * y_half).clamp_min(1e-4))
        ds1 = (dx * s1_hat.unsqueeze(2)).sum(dim=-1, keepdim=True)
        dt2 = (dx * t2_hat.unsqueeze(2)).sum(dim=-1, keepdim=True) * outboard[:, :, None, None]
        dn_proj = (dx * geom.normals.unsqueeze(2)).sum(dim=-1, keepdim=True)
        rel_disp = torch.cat((ds1, dt2, dn_proj), dim=-1)
    else:
        rel_disp = dx
    if cp_panel is None:
        dcp = dx.new_zeros(dx.shape[:-1] + (1,))
    else:
        cp_nbr = _gather_neighbors(cp_panel, geom.neighbors)
        dcp = torch.asinh(cp_nbr - cp_panel.unsqueeze(2)).unsqueeze(-1)
    if include_normal_dot:
        n_nbr = _reflect_y_on_mask(_gather_neighbors(geom.normals, geom.neighbors), is_mir)
        cos_n = (geom.normals.unsqueeze(2) * n_nbr).sum(dim=-1, keepdim=True)
        dn = n_nbr - geom.normals.unsqueeze(2)
        dx_norm = torch.sqrt((dx * dx).sum(dim=-1, keepdim=True) + 1e-8)
        edge_curv = torch.asinh((dx * dn).sum(dim=-1, keepdim=True) / dx_norm)
        return torch.cat((rel_disp, dcp, cos_n, edge_curv), dim=-1)
    return torch.cat((rel_disp, dcp), dim=-1)


class LocalK3EdgeResidual(nn.Module):
    """Fixed-width K=3 closed-triangle multi-hop anisotropic edge residual (dense gather, zero CSR).

    Factorizes edge conditioning on ``(dx, [dCp], [n_i·n_j, edge_curv])`` into multiplicative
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
        k3_hops: int = 1,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.edge_width = int(edge_width if edge_width is not None else max(16, width // 3))
        self.include_cp_diff = bool(include_cp_diff)
        self.include_normal_dot = bool(include_normal_dot)
        self.k3_hops = max(1, int(k3_hops))
        geom_in = 3 + (1 if self.include_cp_diff else 0) + (2 if self.include_normal_dot else 0)

        self.proj_in = nn.Linear(self.width, self.edge_width)
        self.geom_filter = nn.Linear(geom_in, 2 * self.edge_width)
        self.node_act = nn.SiLU()
        if self.k3_hops >= 2:
            self.geom_filter2 = nn.Linear(geom_in, 2 * self.edge_width)
            self.hop2_act = nn.SiLU()
        else:
            self.geom_filter2 = None
            self.hop2_act = None
        self.proj_out = nn.Linear(self.edge_width, self.width)
        self.gate = nn.Parameter(torch.full((1, 1, self.width), 0.1))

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
            eg = edge_geom[..., :6]
        elif self.include_cp_diff:
            eg = edge_geom[..., :4]
        elif self.include_normal_dot:
            eg = torch.cat((edge_geom[..., :3], edge_geom[..., 4:6]), dim=-1)
        else:
            eg = edge_geom[..., :3]
        filt = self.geom_filter(eg)
        scale, bias = filt.chunk(2, dim=-1)
        msg = dz * (1.0 + scale) + bias

        mask_f = geom.neighbor_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        count = mask_f.sum(dim=2).clamp_min(1.0)
        agg = self.node_act((msg * mask_f).sum(dim=2) / count)
        if self.k3_hops >= 2 and self.geom_filter2 is not None and self.hop2_act is not None:
            s2, b2 = self.geom_filter2(eg).chunk(2, dim=-1)
            for _ in range(self.k3_hops - 1):
                h_nbr = _gather_neighbors(agg, geom.neighbors)
                dh = h_nbr - agg.unsqueeze(2)
                m2 = dh * (1.0 + s2) + b2
                agg = agg + 0.5 * self.hop2_act((m2 * mask_f).sum(dim=2) / count)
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
        k3_hops: int = 1,
        phys_skip_dim: int = 0,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.slice_op = NoTokenPhysicsSlice(width, heads, slices, dropout=dropout)
        self.local_k3 = (
            LocalK3EdgeResidual(
                width,
                edge_width=edge_width,
                include_cp_diff=(phys_skip_dim > 0),
                include_normal_dot=include_normal_dot,
                k3_hops=k3_hops,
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
                normed, geom.areas, geom.valid, return_balance=True
            )
        else:
            delta_global = self.slice_op(
                normed, geom.areas, geom.valid, return_balance=False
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


class SurfaceOperatorTrunk(nn.Module):
    """Shared No-Token Physics-Slice + optional K=3 surface-operator trunk.

    Owns ``preprocess``, ``placeholder``, ``blocks``, ``in_mean``, and ``in_std`` so
    ``PanelSurrogateNet``, ``AphynityCorrectionNet``, and ``DirectAeroNet`` share one
    DRY encoding path while keeping identical ``state_dict`` keys for existing checkpoints.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        width: int,
        heads: int,
        slice_list: list[int],
        ffn_ratio: int = 2,
        dropout: float = 0.0,
        use_local_k3: bool = False,
        edge_width: int | None = None,
        include_normal_dot: bool = False,
        k3_hops: int = 1,
        phys_skip_dim: int = 0,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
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
                    use_local_k3=use_local_k3,
                    edge_width=edge_width,
                    include_normal_dot=include_normal_dot,
                    k3_hops=k3_hops,
                    phys_skip_dim=phys_skip_dim,
                    cond_dim=cond_dim,
                )
                for s in slice_list
            ]
        )
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))

    def encode_trunk(
        self,
        x_raw: torch.Tensor,
        geom: SurfaceGeometry,
        *,
        phys_features: torch.Tensor | None = None,
        global_cond: torch.Tensor | None = None,
        cp_panel: torch.Tensor | None = None,
        use_k3: bool = False,
        include_normal_dot: bool = False,
        s1_hat: torch.Tensor | None = None,
        t2_hat: torch.Tensor | None = None,
        return_balance: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = (x_raw - self.in_mean.to(x_raw)) / self.in_std.to(x_raw).clamp_min(1e-6)
        valid_f = geom.valid.to(dtype=x.dtype).unsqueeze(-1)
        hidden = (self.preprocess(x) + self.placeholder.to(x)) * valid_f
        edge_geom = (
            precompute_k3_edge_geom(
                geom,
                cp_panel,
                include_normal_dot=include_normal_dot,
                s1_hat=s1_hat,
                t2_hat=t2_hat,
            )
            if use_k3
            else None
        )
        balances = []
        for block in self.blocks:
            if return_balance:
                hidden, bal = block(
                    hidden,
                    geom,
                    phys_features=phys_features,
                    global_cond=global_cond,
                    cp_panel=cp_panel,
                    edge_geom=edge_geom,
                    return_balance=True,
                )
                balances.append(bal)
            else:
                hidden = block(
                    hidden,
                    geom,
                    phys_features=phys_features,
                    global_cond=global_cond,
                    cp_panel=cp_panel,
                    edge_geom=edge_geom,
                    return_balance=False,
                )
        bal_mean = (sum(balances) / len(balances)) if (return_balance and balances) else None
        return hidden, bal_mean


class PanelSurrogateNet(SurfaceOperatorTrunk):
    """Fast No-Token Transolver panel surrogate F_hat_p -> PanelOutlet(cp, u_e[, phi]).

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
        use_local_k3: bool = True,
        edge_width: int | None = None,
        include_normal_dot: bool = True,
        k3_hops: int = 2,
        feature_version: str = "v5",
        gothert_wrapper: bool = False,
        incompressible_prior: bool = False,
    ) -> None:
        slice_list = [slices] * layers if isinstance(slices, int) else list(slices)
        if len(slice_list) != layers:
            raise ValueError("slices length must match layers")
        fv = str(feature_version).lower()
        gw = bool(gothert_wrapper)
        ip = bool(incompressible_prior)
        if gw and ip:
            raise ValueError("gothert_wrapper and incompressible_prior are mutually exclusive")
        geom_dim, _, _ = feature_dims(fv)
        inviscid_cond_dim = 1 if (gw or ip) else 2
        in_dim = geom_dim + inviscid_cond_dim
        super().__init__(
            in_dim=in_dim,
            width=width,
            heads=heads,
            slice_list=slice_list,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
            use_local_k3=bool(use_local_k3),
            edge_width=edge_width,
            include_normal_dot=bool(include_normal_dot),
            k3_hops=int(k3_hops),
            phys_skip_dim=0,
            cond_dim=inviscid_cond_dim,
        )
        self.use_local_k3 = bool(use_local_k3)
        self.include_normal_dot = bool(include_normal_dot)
        self.k3_hops = max(1, int(k3_hops))
        self.feature_version = fv
        self.gothert_wrapper = gw
        self.incompressible_prior = ip
        self.inviscid_cond_dim = inviscid_cond_dim
        self.predict_phi = True
        self.out_channels = 5
        cfg: dict[str, object] = dict(
            width=int(width), heads=int(heads), layers=int(layers),
            slices=list(slice_list), ffn_ratio=int(ffn_ratio), dropout=float(dropout),
            use_local_k3=self.use_local_k3, edge_width=edge_width,
            include_normal_dot=self.include_normal_dot,
            k3_hops=self.k3_hops,
            feature_version=self.feature_version,
        )
        if self.gothert_wrapper:
            cfg["gothert_wrapper"] = True
        if self.incompressible_prior:
            cfg["incompressible_prior"] = True
        self.config = cfg
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.out_channels))
        self.register_buffer("out_mean", torch.zeros(self.out_channels))
        self.register_buffer("out_std", torch.ones(self.out_channels))
        _init_linear_weights(self)

    def build_surrogate_inputs(
        self,
        geom: SurfaceGeometry,
        alpha_deg: float | torch.Tensor,
        mach: float | torch.Tensor,
        *,
        precomputed_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[SurfaceGeometry, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare trunk geometry and inviscid condition inputs (applying Göthert contraction when wrapped)."""
        if self.gothert_wrapper:
            geom_g, alpha_g_deg, beta = gothert_transform_surface_geometry(geom, alpha_deg, mach)
            geom_feat_g, global_cond_g, _, _ = build_geometry_features(
                geom_g, alpha_g_deg, torch.zeros_like(alpha_g_deg), reynolds=1e6, feature_version=self.feature_version
            )
            return geom_g, geom_feat_g, global_cond_g[:, :1], alpha_g_deg, beta

        if precomputed_geom is None:
            geom_feat, global_cond, _, _ = build_geometry_features(
                geom, alpha_deg, mach, reynolds=1e6, feature_version=self.feature_version
            )
        else:
            geom_feat, global_cond, _, _ = precomputed_geom
        inviscid_cond = global_cond[:, : self.inviscid_cond_dim]
        bsz = geom.centers.shape[0]
        dtype, device = geom.centers.dtype, geom.centers.device
        a_t = (
            alpha_deg.to(dtype=dtype, device=device)
            if torch.is_tensor(alpha_deg)
            else torch.full((bsz,), float(alpha_deg), dtype=dtype, device=device)
        )
        if a_t.ndim == 0:
            a_t = a_t.expand(bsz)
        ones = torch.ones((bsz,), dtype=dtype, device=device)
        return geom, geom_feat, inviscid_cond, a_t, ones

    def forward(
        self,
        geom: SurfaceGeometry,
        alpha_deg: float | torch.Tensor,
        mach: float | torch.Tensor,
        *,
        precomputed_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        return_balance: bool = False,
    ) -> PanelOutlet | tuple[PanelOutlet, torch.Tensor]:
        work_geom, geom_feat, inviscid_cond, alpha_g_deg, beta = self.build_surrogate_inputs(
            geom, alpha_deg, mach, precomputed_geom=precomputed_geom
        )
        cond_exp = inviscid_cond[:, None, :].expand(-1, geom_feat.shape[1], -1)
        x_raw = torch.cat((geom_feat, cond_exp), dim=-1)
        hidden, bal_mean = self.encode_trunk(
            x_raw,
            work_geom,
            global_cond=inviscid_cond,
            use_k3=self.use_local_k3,
            include_normal_dot=self.include_normal_dot,
            return_balance=return_balance,
        )

        raw_out = self.head(hidden) * self.out_std.to(hidden) + self.out_mean.to(hidden)
        valid_2d = work_geom.valid.to(dtype=hidden.dtype)
        valid_f = valid_2d.unsqueeze(-1)
        cp = raw_out[..., 0] * valid_2d
        u_raw = raw_out[..., 1:4]
        u_tan = (u_raw - (u_raw * work_geom.normals).sum(dim=-1, keepdim=True) * work_geom.normals) * valid_f
        phi_out: torch.Tensor | None = None
        if self.predict_phi:
            phi_raw = raw_out[..., 4] * valid_2d
            w_a = (work_geom.areas * valid_2d).clamp_min(0.0)
            phi_mean = (phi_raw * w_a).sum(dim=1, keepdim=True) / w_a.sum(dim=1, keepdim=True).clamp_min(1e-12)
            phi_out = (phi_raw - phi_mean) * valid_2d
        outlet = PanelOutlet(cp=cp, u_e=u_tan, phi=phi_out)
        if self.gothert_wrapper:
            outlet = gothert_pullback_outlet(outlet, geom, alpha_deg, alpha_g_deg, beta)
        if return_balance:
            return outlet, bal_mean
        return outlet


class AphynityCorrectionNet(SurfaceOperatorTrunk):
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
        k3_hops: int = 1,
        intrinsic_edge_frame: bool = False,
        dropout: float = 0.0,
        cf_output_scale: float = 0.01,
        head_mode: str = "kirchhoff",
        correct_mode: str = "both",
        feature_version: str = "v5",
        suction_saturation: bool = False,
        karman_tsien_base: bool = False,
    ) -> None:
        if backbone not in ("no_token", "hybrid_k3"):
            raise ValueError(f"Unsupported backbone {backbone!r}; expected 'no_token' or 'hybrid_k3'")
        if head_mode not in ("kirchhoff", "additive"):
            raise ValueError(f"Unsupported head_mode {head_mode!r}; expected 'kirchhoff' or 'additive'")
        if correct_mode not in ("both", "cf_only", "cp_only"):
            raise ValueError(f"Unsupported correct_mode {correct_mode!r}; expected 'both', 'cf_only', or 'cp_only'")
        slice_list = [slices] * layers if isinstance(slices, int) else list(slices)
        if len(slice_list) != layers:
            raise ValueError("slices length must match layers")
        fv = str(feature_version).lower()
        geom_dim, phys_dim, cond_dim = feature_dims(fv)
        in_dim = geom_dim + phys_dim + cond_dim
        super().__init__(
            in_dim=in_dim,
            width=width,
            heads=heads,
            slice_list=slice_list,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
            use_local_k3=(backbone == "hybrid_k3"),
            edge_width=edge_width,
            include_normal_dot=bool(include_normal_dot),
            k3_hops=int(k3_hops),
            phys_skip_dim=phys_dim,
            cond_dim=cond_dim,
        )
        self.backbone = backbone
        self.include_normal_dot = bool(include_normal_dot)
        self.k3_hops = max(1, int(k3_hops))
        self.intrinsic_edge_frame = bool(intrinsic_edge_frame)
        self.cf_output_scale = float(cf_output_scale)
        self.head_mode = str(head_mode)
        self.correct_mode = str(correct_mode)
        self.feature_version = fv
        self.suction_saturation = bool(suction_saturation)
        self.karman_tsien_base = bool(karman_tsien_base)
        self.intrinsic_cf = True
        cfg: dict[str, object] = dict(
            backbone=backbone, width=int(width), heads=int(heads), layers=int(layers),
            slices=list(slice_list), ffn_ratio=int(ffn_ratio), edge_width=edge_width,
            include_normal_dot=self.include_normal_dot,
            dropout=float(dropout), cf_output_scale=self.cf_output_scale,
            head_mode=self.head_mode, correct_mode=self.correct_mode,
            feature_version=self.feature_version,
            suction_saturation=self.suction_saturation,
        )
        if self.k3_hops != 1:
            cfg["k3_hops"] = self.k3_hops
        if self.intrinsic_edge_frame:
            cfg["intrinsic_edge_frame"] = True
        if self.karman_tsien_base:
            cfg["karman_tsien_base"] = True
        self.config = cfg

        self.out_norm = nn.LayerNorm(width)
        # v2: 5 ch (alpha_cp, beta_cp, dcf_x, dcf_y, dcf_z)
        # v3/v4: 4 ch (alpha_cp, beta_cp, dcf_s1, dcf_t2) in intrinsic Drela tangent frame
        out_ch = 4 if self.intrinsic_cf else 5
        self.out_head = nn.Linear(width, out_ch)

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
        """Return effective panel Cp baseline (optional Karman-Tsien scaling & suction saturation)."""
        m_idx = feature_mach_index(self.feature_version)
        mach_b = derived.global_cond[:, m_idx]
        base = karman_tsien_cp(derived.cp_panel, mach_b) if self.karman_tsien_base else derived.cp_panel
        if self.suction_saturation:
            base = saturate_panel_cp(base, mach_b)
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
        phys_norm = (
            (derived.phys_features - self.phys_mean.to(derived.phys_features))
            / self.phys_std.to(derived.phys_features).clamp_min(1e-6)
        )
        if self.intrinsic_edge_frame and (derived.s1_hat is None or derived.t2_hat is None):
            raise ValueError("intrinsic_edge_frame=True requires Drela tangent frame (s1_hat, t2_hat)")
        hidden, bal_mean = self.encode_trunk(
            x_raw,
            geom,
            phys_features=phys_norm,
            global_cond=derived.global_cond,
            cp_panel=derived.cp_panel,
            use_k3=(self.backbone == "hybrid_k3"),
            include_normal_dot=self.include_normal_dot,
            s1_hat=derived.s1_hat if self.intrinsic_edge_frame else None,
            t2_hat=derived.t2_hat if self.intrinsic_edge_frame else None,
            return_balance=return_balance,
        )

        raw = self.out_head(self.out_norm(hidden))
        valid_2d = geom.valid.to(dtype=hidden.dtype)
        valid_f = valid_2d.unsqueeze(-1)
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
                raise ValueError("Intrinsic 2-channel Cf head (v3/v4) requires Drela tangent frame (s1_hat, t2_hat)")
            dcf_s1 = raw[..., 2:3] * self.cf_output_scale
            dcf_t2 = raw[..., 3:4] * self.cf_output_scale
            delta_cf = (dcf_s1 * derived.s1_hat + dcf_t2 * derived.t2_hat) * valid_f
        else:
            dcf_raw = raw[..., 2:5] * self.cf_output_scale
            # Enforce strict wall tangency on skin-friction correction.
            delta_cf = project_tangential(dcf_raw, geom.normals) * valid_f
        if return_balance:
            return delta_cp, delta_cf, bal_mean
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


class DirectAeroNet(SurfaceOperatorTrunk):
    """Single-network direct aerodynamic predictor (shared by Route A baseline & Route D2 student).

    Reuses ``SurfaceOperatorTrunk`` (No-Token Physics-Slice + optional K=3 crease-aware
    edge residual) as ``PanelSurrogateNet`` and ``AphynityCorrectionNet``, predicting
    surface ``(cp, tangential cf)`` directly from geometry + ``(alpha, M, Re)`` and
    outputting the same dictionary contract as ``HybridAeroModel``.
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
        shock_threshold: float = DEFAULT_SHOCK_MACH_THRESHOLD,
        feature_version: str = "v5",
    ) -> None:
        slice_list = [slices] * layers if isinstance(slices, int) else list(slices)
        if len(slice_list) != layers:
            raise ValueError("slices length must match layers")
        fv = str(feature_version).lower()
        geom_dim, _, cond_dim = feature_dims(fv)
        in_dim = geom_dim + cond_dim
        super().__init__(
            in_dim=in_dim,
            width=width,
            heads=heads,
            slice_list=slice_list,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
            use_local_k3=bool(use_local_k3),
            edge_width=edge_width,
            include_normal_dot=bool(include_normal_dot),
            phys_skip_dim=0,
            cond_dim=cond_dim,
        )
        self.use_local_k3 = bool(use_local_k3)
        self.include_normal_dot = bool(include_normal_dot)
        self.shock_threshold = float(shock_threshold)
        self.feature_version = fv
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
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        self.register_buffer("out_mean", torch.zeros(4))
        self.register_buffer("out_std", torch.ones(4))
        self.trust_monitor = MahalanobisTrustMonitor(2 * geom_dim + cond_dim)
        _init_linear_weights(self)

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
        hidden, bal_mean = self.encode_trunk(
            x_raw,
            geom,
            global_cond=global_cond,
            use_k3=self.use_local_k3,
            include_normal_dot=self.include_normal_dot,
            return_balance=return_balance,
        )

        valid_2d = geom.valid.to(dtype=hidden.dtype)
        valid_f = valid_2d.unsqueeze(-1)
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
            out["slice_balance"] = bal_mean
        return out


def transfer_surrogate_trunk_to_correction(
    corr: AphynityCorrectionNet,
    surr_state: dict[str, torch.Tensor],
    surr_config: dict[str, object],
) -> dict[str, object]:
    """Surgically initialize ``AphynityCorrectionNet``'s geometry trunk from ``PanelSurrogateNet``.

    Copies only shape-matched pretrained geometry weights and their exact input z-score stats
    (``in_mean[:geom_dim], in_std[:geom_dim]``), zeroing physics/condition input columns and
    keeping ``out_head == 0`` so epoch 0 remains identically equal to pure physics (``F_a == 0``).
    Call AFTER ``_fit_normalizers_and_trust`` so transferred ``preprocess.0.weight[:, :geom_dim]``
    sees its matching pretrained normalization distribution.
    """
    for field in ("width", "heads", "layers", "slices", "feature_version"):
        if corr.config.get(field) != surr_config.get(field):
            raise ValueError(
                f"Surrogate->correction trunk mismatch on {field}: "
                f"corr={corr.config.get(field)!r} vs surr={surr_config.get(field)!r}"
            )
    geom_dim, _, _ = feature_dims(str(corr.feature_version))
    corr_params = dict(corr.named_parameters())
    transferred_param_names: list[str] = []
    transferred_params = 0

    def _copy_tensor(name: str, dst: torch.Tensor, src: torch.Tensor) -> None:
        nonlocal transferred_params
        if dst.shape != src.shape:
            raise ValueError(f"Shape mismatch transferring {name}: dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
        dst.copy_(src.to(dtype=dst.dtype, device=dst.device))
        if name in corr_params:
            transferred_param_names.append(name)
            transferred_params += int(dst.numel())

    def _copy_k3_filter(name: str, dst_w: torch.Tensor, src_w: torch.Tensor, copy_ndot: bool) -> None:
        nonlocal transferred_params
        dst_w.zero_()
        dst_w[:, :3].copy_(src_w[:, :3].to(dtype=dst_w.dtype, device=dst_w.device))
        n_copied = int(dst_w[:, :3].numel())
        if copy_ndot:
            dst_w[:, 4:6].copy_(src_w[:, 3:5].to(dtype=dst_w.dtype, device=dst_w.device))
            n_copied += int(dst_w[:, 4:6].numel())
        transferred_param_names.append(name)
        transferred_params += n_copied

    with torch.no_grad():
        _copy_tensor("placeholder", corr.placeholder, surr_state["placeholder"])
        p0_w = corr.preprocess[0].weight
        p0_w.zero_()
        p0_w[:, :geom_dim].copy_(
            surr_state["preprocess.0.weight"][:, :geom_dim].to(dtype=p0_w.dtype, device=p0_w.device)
        )
        transferred_param_names.append("preprocess.0.weight")
        transferred_params += int(p0_w[:, :geom_dim].numel())
        _copy_tensor("preprocess.0.bias", corr.preprocess[0].bias, surr_state["preprocess.0.bias"])
        _copy_tensor("preprocess.2.weight", corr.preprocess[2].weight, surr_state["preprocess.2.weight"])
        _copy_tensor("preprocess.2.bias", corr.preprocess[2].bias, surr_state["preprocess.2.bias"])

        corr.in_mean[:geom_dim].copy_(surr_state["in_mean"][:geom_dim].to(corr.in_mean))
        corr.in_std[:geom_dim].copy_(surr_state["in_std"][:geom_dim].to(corr.in_std))

        k3_copied_blocks = 0
        copy_k3 = (
            corr.backbone == "hybrid_k3"
            and bool(surr_config.get("use_local_k3", False))
            and not corr.intrinsic_edge_frame
            and corr.config.get("edge_width") == surr_config.get("edge_width")
        )
        copy_ndot = bool(corr.include_normal_dot and surr_config.get("include_normal_dot", False))

        corr_state_map = dict(corr.named_parameters())
        for b_idx, block in enumerate(corr.blocks):
            pfx = f"blocks.{b_idx}."
            for sub in (
                "norm1.weight", "norm1.bias",
                "slice_op.log_temperature",
                "slice_op.in_project.weight", "slice_op.in_project.bias",
                "slice_op.assignment.weight", "slice_op.assignment.bias",
                "slice_op.token_map.weight", "slice_op.token_map.bias",
                "slice_op.output.weight", "slice_op.output.bias",
                "norm2.weight", "norm2.bias",
                "ffn.0.weight", "ffn.0.bias",
                "ffn.2.weight", "ffn.2.bias",
            ):
                k = pfx + sub
                if k in surr_state and k in corr_state_map:
                    _copy_tensor(k, corr_state_map[k], surr_state[k])

            if copy_k3 and block.local_k3 is not None:
                k3_copied_blocks += 1
                for sub in (
                    "local_k3.proj_in.weight", "local_k3.proj_in.bias",
                    "local_k3.proj_out.weight", "local_k3.proj_out.bias",
                    "local_k3.gate",
                    "local_k3.geom_filter.bias",
                ):
                    k = pfx + sub
                    if k in surr_state and k in corr_state_map:
                        _copy_tensor(k, corr_state_map[k], surr_state[k])
                gf1_k = pfx + "local_k3.geom_filter.weight"
                if gf1_k in surr_state and gf1_k in corr_state_map:
                    _copy_k3_filter(gf1_k, corr_state_map[gf1_k], surr_state[gf1_k], copy_ndot)
                gf2_k = pfx + "local_k3.geom_filter2.weight"
                if gf2_k in surr_state and gf2_k in corr_state_map:
                    _copy_k3_filter(gf2_k, corr_state_map[gf2_k], surr_state[gf2_k], copy_ndot)
                    b2_k = pfx + "local_k3.geom_filter2.bias"
                    if b2_k in surr_state and b2_k in corr_state_map:
                        _copy_tensor(b2_k, corr_state_map[b2_k], surr_state[b2_k])

        nn.init.zeros_(corr.out_head.weight)
        nn.init.zeros_(corr.out_head.bias)

    return {
        "transferred_param_names": transferred_param_names,
        "transferred_tensors": len(transferred_param_names),
        "transferred_params": int(transferred_params),
        "total_corr_params": count_parameters(corr),
        "k3_copied_blocks": int(k3_copied_blocks),
        "k3_copied_normal_dot": bool(copy_k3 and copy_ndot),
    }


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
