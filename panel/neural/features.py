"""Physical geometry features, K=3 surface adjacency, and 4-channel panel outlet derivation.

All runtime feature derivations are pure PyTorch, batch-first ``[B, N, ...]``,
translation- and scale-invariant, free of mesh-discretization shortcuts (no raw
panel widths or area fractions), and smoothly differentiable w.r.t. surface
vertex coordinates ``xyz`` and the 4-channel panel outlet ``(Cp_panel, u_e)``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F

GAMMA_AIR = 1.4
GEOM_FEATURE_DIM = 10
PHYS_FEATURE_DIM = 15
GLOBAL_COND_DIM = 5


@dataclass
class SurfaceGeometry:
    """Batched closed-surface triangle mesh geometry and K=3 adjacency."""

    centers: torch.Tensor        # [B, N, 3]
    normals: torch.Tensor        # [B, N, 3] outward unit normals
    areas: torch.Tensor          # [B, N]
    neighbors: torch.Tensor      # [B, N, 3] int64 edge-sharing neighbor face indices
    neighbor_mask: torch.Tensor  # [B, N, 3] bool (True where neighbor exists)
    valid: torch.Tensor          # [B, N] bool
    ref_area: torch.Tensor       # [B]
    ref_chord: torch.Tensor      # [B]
    ref_length: torch.Tensor     # [B] canonical scale length (default ref_chord)
    ref_point: torch.Tensor      # [B, 3] moment reference origin
    component_id: torch.Tensor | None = None  # [B, N] optional int64 connected-component id per face


@dataclass
class PanelOutlet:
    """Minimal 4-channel swappable physical contract between F_p / F_hat_p and F_a."""

    cp: torch.Tensor   # [B, N] physical compressible inviscid Cp
    u_e: torch.Tensor  # [B, N, 3] physical dimensionless tangential velocity U_e / U_inf


@dataclass
class DerivedPanelFeatures:
    """Shared analytical feature bundle consumed identically by Exact and Fast modes."""

    geom_features: torch.Tensor   # [B, N, 10] pure physical geometry features
    phys_features: torch.Tensor   # [B, N, 15] panel-derived physics features
    global_cond: torch.Tensor     # [B, 5] (sin a, cos a, M, beta, log10 Re)
    cp_panel: torch.Tensor        # [B, N]
    u_e_tan: torch.Tensor         # [B, N, 3] strictly tangential u_e
    grad_cp: torch.Tensor         # [B, N, 3] dimensionless L_ref * grad_s(Cp_panel)
    m_loc: torch.Tensor           # [B, N] local isentropic Mach number
    re_x: torch.Tensor            # [B, N] approximate streamwise local Reynolds number
    cf_base: torch.Tensor         # [B, N, 3] analytical flat-plate skin friction baseline
    max_local_mach: torch.Tensor  # [B] max M_loc over valid faces


def face_neighbors_k3(faces: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic fixed-width K=3 edge-sharing face adjacency for a triangle mesh.

    For any closed manifold triangle mesh every face has 3 neighbors and
    ``neighbor_mask`` is all True. On open boundary edges the neighbor index falls
    back to the face itself with ``neighbor_mask = False`` so gathers stay safe.
    """
    faces_np = np.asarray(faces.detach().cpu().numpy() if torch.is_tensor(faces) else faces, dtype=np.int64)
    if faces_np.ndim != 2 or faces_np.shape[1] != 3:
        raise ValueError(f"Expected faces of shape [N, 3], got {tuple(faces_np.shape)}")
    n_faces = int(faces_np.shape[0])
    neighbors = np.repeat(np.arange(n_faces, dtype=np.int64)[:, None], 3, axis=1)
    mask = np.zeros((n_faces, 3), dtype=bool)
    if n_faces == 0:
        return torch.from_numpy(neighbors), torch.from_numpy(mask)

    # Undirected edge table: edge slot e connects vertices (e, (e+1)%3).
    edge_map: dict[tuple[int, int], tuple[int, int]] = {}
    for f_idx in range(n_faces):
        v0, v1, v2 = int(faces_np[f_idx, 0]), int(faces_np[f_idx, 1]), int(faces_np[f_idx, 2])
        for slot, (a, b) in enumerate(((v0, v1), (v1, v2), (v2, v0))):
            key = (a, b) if a < b else (b, a)
            other = edge_map.get(key)
            if other is None:
                edge_map[key] = (f_idx, slot)
            else:
                o_face, o_slot = other
                neighbors[f_idx, slot] = o_face
                mask[f_idx, slot] = True
                neighbors[o_face, o_slot] = f_idx
                mask[o_face, o_slot] = True
    return torch.from_numpy(neighbors), torch.from_numpy(mask)


def face_connected_components(
    neighbors: np.ndarray | torch.Tensor,
    neighbor_mask: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Label edge-connected surface components ``[N]`` in ``0..C-1`` (for multi-wing Re_x isolation)."""
    nbr = np.asarray(neighbors.detach().cpu().numpy() if torch.is_tensor(neighbors) else neighbors, dtype=np.int64)
    mask = np.asarray(
        neighbor_mask.detach().cpu().numpy() if torch.is_tensor(neighbor_mask) else neighbor_mask, dtype=bool
    )
    n_faces = int(nbr.shape[0])
    comp = np.full(n_faces, -1, dtype=np.int64)
    cid = 0
    for start in range(n_faces):
        if comp[start] >= 0:
            continue
        stack = [start]
        comp[start] = cid
        while stack:
            u = stack.pop()
            for slot in range(nbr.shape[1]):
                if not mask[u, slot]:
                    continue
                v = int(nbr[u, slot])
                if comp[v] < 0:
                    comp[v] = cid
                    stack.append(v)
        cid += 1
    return torch.from_numpy(comp)


def _as_batch_1d(value: float | torch.Tensor, batch: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        t = value.to(dtype=dtype, device=device)
        if t.ndim == 0:
            return t.expand(batch)
        if t.shape == (batch,):
            return t
        raise ValueError(f"Expected scalar or shape ({batch},), got {tuple(t.shape)}")
    return torch.full((batch,), float(value), dtype=dtype, device=device)


def surface_geometry_from_xyz(
    xyz: torch.Tensor,
    faces: torch.Tensor,
    *,
    neighbors: torch.Tensor | None = None,
    neighbor_mask: torch.Tensor | None = None,
    ref_area: float | torch.Tensor = 1.0,
    ref_chord: float | torch.Tensor = 1.0,
    ref_length: float | torch.Tensor | None = None,
    ref_point: torch.Tensor | tuple[float, float, float] = (0.0, 0.0, 0.0),
    valid: torch.Tensor | None = None,
    component_id: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> SurfaceGeometry:
    """Compute smoothly differentiable batched triangle geometry from vertices ``xyz``.

    Accepts unbatched ``xyz [V, 3]`` or batched ``xyz [B, V, 3]`` sharing
    connectivity ``faces [N, 3]`` (or batched ``faces [B, N, 3]``).
    """
    unbatched = xyz.ndim == 2
    xyz_b = xyz.unsqueeze(0) if unbatched else xyz
    if xyz_b.ndim != 3 or xyz_b.shape[-1] != 3:
        raise ValueError(f"Expected xyz [V, 3] or [B, V, 3], got {tuple(xyz.shape)}")
    batch, _, _ = xyz_b.shape
    dtype, device = xyz_b.dtype, xyz_b.device

    faces_t = faces.to(dtype=torch.long, device=device) if torch.is_tensor(faces) else torch.as_tensor(faces, dtype=torch.long, device=device)
    if faces_t.ndim == 2:
        tris = xyz_b[:, faces_t]  # [B, N, 3, 3]
        n_faces = faces_t.shape[0]
        if neighbors is None or neighbor_mask is None:
            nbr_1, mask_1 = face_neighbors_k3(faces_t)
            neighbors_b = nbr_1.to(device=device).unsqueeze(0).expand(batch, -1, -1).contiguous()
            mask_b = mask_1.to(device=device).unsqueeze(0).expand(batch, -1, -1).contiguous()
        else:
            neighbors_b = neighbors.to(dtype=torch.long, device=device)
            mask_b = neighbor_mask.to(dtype=torch.bool, device=device)
            if neighbors_b.ndim == 2:
                neighbors_b = neighbors_b.unsqueeze(0).expand(batch, -1, -1).contiguous()
                mask_b = mask_b.unsqueeze(0).expand(batch, -1, -1).contiguous()
    elif faces_t.ndim == 3 and faces_t.shape[0] == batch:
        n_faces = faces_t.shape[1]
        b_idx = torch.arange(batch, device=device)[:, None, None]
        tris = xyz_b[b_idx, faces_t]  # [B, N, 3, 3]
        if neighbors is None or neighbor_mask is None:
            nbrs, masks = zip(*(face_neighbors_k3(faces_t[b]) for b in range(batch)))
            neighbors_b = torch.stack(nbrs, dim=0).to(device=device)
            mask_b = torch.stack(masks, dim=0).to(device=device)
        else:
            neighbors_b = neighbors.to(dtype=torch.long, device=device)
            mask_b = neighbor_mask.to(dtype=torch.bool, device=device)
    else:
        raise ValueError(f"Incompatible faces shape {tuple(faces_t.shape)} for batch={batch}")

    v0, v1, v2 = tris[:, :, 0], tris[:, :, 1], tris[:, :, 2]
    centers = (v0 + v1 + v2) / 3.0
    cross = torch.cross(v1 - v0, v2 - v0, dim=-1)
    norm_cross = torch.sqrt((cross * cross).sum(dim=-1) + eps * eps)
    areas = 0.5 * norm_cross
    normals = cross / norm_cross.unsqueeze(-1)

    if valid is None:
        valid_b = torch.ones((batch, n_faces), dtype=torch.bool, device=device)
    else:
        valid_b = valid.to(dtype=torch.bool, device=device)
        if valid_b.ndim == 1:
            valid_b = valid_b.unsqueeze(0).expand(batch, -1)

    ref_area_b = _as_batch_1d(ref_area, batch, dtype=dtype, device=device)
    ref_chord_b = _as_batch_1d(ref_chord, batch, dtype=dtype, device=device)
    ref_len_b = ref_chord_b if ref_length is None else _as_batch_1d(ref_length, batch, dtype=dtype, device=device)

    ref_pt_t = (
        ref_point.to(dtype=dtype, device=device)
        if torch.is_tensor(ref_point)
        else torch.as_tensor(ref_point, dtype=dtype, device=device)
    )
    if ref_pt_t.ndim == 1:
        if ref_pt_t.shape != (3,):
            raise ValueError(f"Expected ref_point of shape (3,), got {tuple(ref_pt_t.shape)}")
        ref_pt_b = ref_pt_t.unsqueeze(0).expand(batch, 3).contiguous()
    elif ref_pt_t.shape == (batch, 3):
        ref_pt_b = ref_pt_t
    else:
        raise ValueError(f"Expected ref_point of shape (3,) or ({batch}, 3), got {tuple(ref_pt_t.shape)}")

    # Mask out invalid neighbor links cleanly.
    nbr_valid = torch.gather(valid_b, 1, neighbors_b.reshape(batch, -1)).reshape(batch, n_faces, 3)
    mask_b = mask_b & valid_b.unsqueeze(-1) & nbr_valid

    comp_b: torch.Tensor | None = None
    if component_id is not None:
        comp_b = component_id.to(dtype=torch.long, device=device)
        if comp_b.ndim == 1:
            comp_b = comp_b.unsqueeze(0).expand(batch, -1).contiguous()

    return SurfaceGeometry(
        centers=centers,
        normals=normals,
        areas=areas,
        neighbors=neighbors_b,
        neighbor_mask=mask_b,
        valid=valid_b,
        ref_area=ref_area_b,
        ref_chord=ref_chord_b,
        ref_length=ref_len_b,
        ref_point=ref_pt_b,
        component_id=comp_b,
    )


def _gather_neighbors(tensor: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    """Gather ``[B, N, ...]`` values at ``neighbors [B, N, K]`` -> ``[B, N, K, ...]``."""
    batch, n_faces, k = neighbors.shape
    flat_idx = neighbors.reshape(batch, n_faces * k)
    if tensor.ndim == 2:
        return torch.gather(tensor, 1, flat_idx).reshape(batch, n_faces, k)
    if tensor.ndim == 3:
        channels = tensor.shape[-1]
        idx = flat_idx.unsqueeze(-1).expand(-1, -1, channels)
        return torch.gather(tensor, 1, idx).reshape(batch, n_faces, k, channels)
    raise ValueError(f"Expected 2D or 3D tensor, got {tuple(tensor.shape)}")


def _solve_3x3_spd(mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Closed-form analytic solve for batched 3x3 linear systems ``mat @ x = rhs``."""
    a00, a01, a02 = mat[..., 0, 0], mat[..., 0, 1], mat[..., 0, 2]
    a10, a11, a12 = mat[..., 1, 0], mat[..., 1, 1], mat[..., 1, 2]
    a20, a21, a22 = mat[..., 2, 0], mat[..., 2, 1], mat[..., 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / det.clamp_min(1e-24)
    b0, b1, b2 = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    x0 = (c00 * b0 + c10 * b1 + c20 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c21 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return torch.stack((x0, x1, x2), dim=-1)


def surface_gradient_k3(
    field: torch.Tensor,
    centers: torch.Tensor,
    normals: torch.Tensor,
    neighbors: torch.Tensor,
    neighbor_mask: torch.Tensor,
    ref_length: torch.Tensor,
    *,
    reg: float = 1e-4,
    crease_decouple: bool = True,
) -> torch.Tensor:
    """Dimensionless surface tangential gradient ``L_ref * grad_s(field)`` on K=3 adjacency.

    Strictly translation- and scale-invariant, analytically tangential
    (``grad · n = 0``), C^1-smooth w.r.t. ``field`` and ``centers``, and crease-decoupled
    across sharp trailing edges (``n_i · n_j ~ -1``) and 90° wingtip rims (``n_i · n_j ~ 0``).
    """
    nbr_centers = _gather_neighbors(centers, neighbors)  # [B, N, 3, 3]
    nbr_field = _gather_neighbors(field, neighbors)      # [B, N, 3]

    inv_l = (1.0 / ref_length.clamp_min(1e-12))[:, None, None, None]
    d_vec = (nbr_centers - centers.unsqueeze(2)) * inv_l  # [B, N, 3, 3]
    n_exp = normals.unsqueeze(2)                          # [B, N, 1, 3]
    t_vec = d_vec - (d_vec * n_exp).sum(dim=-1, keepdim=True) * n_exp
    t_norm2 = (t_vec * t_vec).sum(dim=-1)                 # [B, N, 3]

    mask_f = neighbor_mask.to(dtype=centers.dtype)
    if crease_decouple:
        nbr_normals = _gather_neighbors(normals, neighbors)  # [B, N, 3, 3]
        cos_n = (n_exp * nbr_normals).sum(dim=-1).clamp_min(0.0)
        mask_f = mask_f * (cos_n * cos_n)
    weights = mask_f / (t_norm2 + 1e-6)                   # [B, N, 3]
    df = nbr_field - field.unsqueeze(2)                   # [B, N, 3]

    # Regularized SPD 3x3 normal equation with + n n^T enforcing g · n = 0.
    eye = torch.eye(3, dtype=centers.dtype, device=centers.device).view(1, 1, 3, 3)
    nn_outer = normals.unsqueeze(-1) * normals.unsqueeze(-2)
    gram = torch.einsum("bnk,bnki,bnkj->bnij", weights, t_vec, t_vec) + nn_outer + reg * eye
    rhs = torch.einsum("bnk,bnk,bnki->bni", weights, df, t_vec)
    grad = _solve_3x3_spd(gram, rhs)
    # Remove any tiny numerical normal leak.
    return grad - (grad * normals).sum(dim=-1, keepdim=True) * normals


def local_isentropic_mach(
    cp: torch.Tensor,
    mach: torch.Tensor,
    *,
    gamma: float = GAMMA_AIR,
    p_ratio_min: float = 0.05,
    sqrt_eps: float = 1e-8,
) -> torch.Tensor:
    """Isentropic local Mach number ``M_loc(Cp, M_inf)`` with NaN-free smooth autograd."""
    m = mach[:, None] if mach.ndim == 1 else mach
    m2 = m * m
    p_raw = 1.0 + 0.5 * gamma * m2 * cp
    # Smooth lower floor prevents negative pressure ratio at extreme suction peaks.
    p_ratio = p_ratio_min + F.softplus((p_raw - p_ratio_min) / p_ratio_min) * p_ratio_min
    gm1 = gamma - 1.0
    total_factor = 1.0 + 0.5 * gm1 * m2
    # (p0 / p)^((gamma-1)/gamma) = p_ratio^(-(gamma-1)/gamma) * (1 + (gamma-1)/2 * M^2)
    m_loc2 = (2.0 / gm1) * (total_factor * torch.pow(p_ratio, -gm1 / gamma) - 1.0)
    active = (m > 0.0) & (m_loc2 > 0.0)
    safe_m2 = torch.where(active, m_loc2, torch.zeros_like(m_loc2))
    m_loc = torch.sqrt(safe_m2 + sqrt_eps * sqrt_eps) - sqrt_eps
    return torch.where(active, m_loc.clamp_min(0.0), torch.zeros_like(m_loc))


def approximate_streamwise_reynolds(
    centers: torch.Tensor,
    areas: torch.Tensor,
    valid: torch.Tensor,
    alpha_deg: torch.Tensor,
    reynolds: torch.Tensor,
    ref_length: torch.Tensor,
    *,
    component_id: torch.Tensor | None = None,
    span_bins: int = 32,
    bin_sigma: float = 0.06,
    softmin_temp: float = 0.02,
    s_min: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth O(N) translation- and scale-invariant streamwise running length and Re_x.

    Uses ``span_bins`` soft Gaussian spanwise stations to track the local leading edge
    on swept wings and BWB configurations while remaining C^inf differentiable w.r.t.
    ``centers``. When ``component_id`` identifies multiple disconnected bodies (e.g.
    tandem wings or wing + tail), each component computes its own leading edge so rear
    surfaces never inherit a front wing's running length.
    """
    dtype, device = centers.dtype, centers.device
    rad = torch.deg2rad(alpha_deg)
    u_inf = torch.stack((torch.cos(rad), torch.zeros_like(rad), torch.sin(rad)), dim=-1)  # [B, 3]
    inv_l = 1.0 / ref_length.clamp_min(1e-12)
    xi = torch.einsum("bni,bi->bn", centers, u_inf) * inv_l[:, None]  # [B, N]
    y = centers[..., 1]
    bin_centers = torch.linspace(-0.5, 0.5, span_bins, dtype=dtype, device=device).view(1, 1, span_bins)

    def _run_subset(sub_valid: torch.Tensor) -> torch.Tensor:
        sv_f = sub_valid.to(dtype=dtype)
        w_area = areas * sv_f
        area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)

        y_mean = (w_area * y).sum(dim=1, keepdim=True) / area_sum
        y_rel = (y - y_mean) * inv_l[:, None]
        y_std = torch.sqrt(((w_area * (y_rel * y_rel)).sum(dim=1, keepdim=True) / area_sum) + 1e-6)
        eta = torch.tanh(y_rel / (2.5 * y_std)) * 0.5

        dist2 = (eta.unsqueeze(-1) - bin_centers).square()
        bin_w = torch.softmax(-dist2 / (2.0 * bin_sigma * bin_sigma), dim=-1)  # [B, N, M]

        xi_shift = (w_area * xi).sum(dim=1, keepdim=True) / area_sum
        xi_centered = xi - xi_shift
        scaled = -xi_centered / softmin_temp
        scaled_max = scaled.masked_fill(~sub_valid, -1e9).max(dim=1, keepdim=True).values
        # Guard empty component slice in mixed batches.
        has_any = sub_valid.any(dim=1, keepdim=True)
        scaled_max = torch.where(has_any, scaled_max, torch.zeros_like(scaled_max))
        exp_term = torch.exp((scaled - scaled_max).clamp(min=-60.0, max=60.0)) * w_area

        num = torch.einsum("bnm,bn->bm", bin_w, exp_term).clamp_min(1e-30)
        den = torch.einsum("bnm,bn->bm", bin_w, w_area).clamp_min(1e-30)
        xi_le_bins = xi_shift - softmin_temp * (torch.log(num / den) + scaled_max)
        return torch.einsum("bnm,bm->bn", bin_w, xi_le_bins)

    if component_id is None:
        xi_le_face = _run_subset(valid)
    else:
        n_comp = int(component_id.masked_fill(~valid, 0).max().item()) + 1 if bool(valid.any()) else 1
        if n_comp <= 1:
            xi_le_face = _run_subset(valid)
        else:
            xi_le_face = torch.zeros_like(xi)
            for cid in range(n_comp):
                cmask = valid & (component_id == cid)
                xi_le_c = _run_subset(cmask)
                xi_le_face = torch.where(cmask, xi_le_c, xi_le_face)

    valid_f = valid.to(dtype=dtype)
    tau_s = 0.01
    s_tilde = F.softplus((xi - xi_le_face) / tau_s) * tau_s + s_min
    s_tilde = s_tilde * valid_f + s_min * (1.0 - valid_f)
    re_x = reynolds[:, None] * s_tilde
    return s_tilde, re_x


def flat_plate_cf_base(
    u_e: torch.Tensor,
    normals: torch.Tensor,
    re_x: torch.Tensor,
    *,
    re_min: float = 1e4,
    vel_eps: float = 1e-4,
) -> torch.Tensor:
    """Zero-cost analytical turbulent flat-plate skin-friction baseline aligned with ``u_e``."""
    u_tan = u_e - (u_e * normals).sum(dim=-1, keepdim=True) * normals
    u_mag = torch.sqrt((u_tan * u_tan).sum(dim=-1, keepdim=True) + vel_eps * vel_eps)
    u_hat = u_tan / u_mag
    re_eff = torch.sqrt(re_x * re_x + re_min * re_min)
    cf_mag = 0.058 * torch.pow(re_eff, -0.2)
    return cf_mag.unsqueeze(-1) * u_hat


def _local_curvature_k3(
    centers: torch.Tensor,
    normals: torch.Tensor,
    neighbors: torch.Tensor,
    neighbor_mask: torch.Tensor,
    ref_length: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translation- and scale-invariant mean signed & unsigned normal curvature proxies."""
    nbr_centers = _gather_neighbors(centers, neighbors)
    nbr_normals = _gather_neighbors(normals, neighbors)
    inv_l = (1.0 / ref_length.clamp_min(1e-12))[:, None, None, None]
    d_vec = (nbr_centers - centers.unsqueeze(2)) * inv_l
    dn = nbr_normals - normals.unsqueeze(2)
    d2 = (d_vec * d_vec).sum(dim=-1) + 1e-6

    mask_f = neighbor_mask.to(dtype=centers.dtype)
    denom = mask_f.sum(dim=-1).clamp_min(1.0)
    signed_k = ((dn * d_vec).sum(dim=-1) / d2 * mask_f).sum(dim=-1) / denom
    unsigned_k = (torch.sqrt((dn * dn).sum(dim=-1) / d2 + 1e-6) * mask_f).sum(dim=-1) / denom
    # Soft compression prevents extreme sharp-TE dihedral spikes from dominating features.
    return torch.asinh(signed_k), torch.asinh(unsigned_k)


def build_geometry_features(
    geom: SurfaceGeometry,
    alpha_deg: float | torch.Tensor,
    mach: float | torch.Tensor,
    reynolds: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure physical geometry features ``[B, N, 10]``, global condition ``[B, 5]``, ``s_tilde``, ``re_x``."""
    batch = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    alpha_b = _as_batch_1d(alpha_deg, batch, dtype=dtype, device=device)
    mach_b = _as_batch_1d(mach, batch, dtype=dtype, device=device)
    re_b = _as_batch_1d(reynolds, batch, dtype=dtype, device=device)

    valid_f = geom.valid.to(dtype=dtype)
    w_area = geom.areas * valid_f
    area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)
    centroid = (w_area.unsqueeze(-1) * geom.centers).sum(dim=1, keepdim=True) / area_sum.unsqueeze(-1)
    x_norm = (geom.centers - centroid) / geom.ref_length.clamp_min(1e-12)[:, None, None]

    k_signed, k_unsigned = _local_curvature_k3(
        geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length
    )
    rad = torch.deg2rad(alpha_b)
    u_inf = torch.stack((torch.cos(rad), torch.zeros_like(rad), torch.sin(rad)), dim=-1)
    n_dot_u = torch.einsum("bni,bi->bn", geom.normals, u_inf)

    s_tilde, re_x = approximate_streamwise_reynolds(
        geom.centers, geom.areas, geom.valid, alpha_b, re_b, geom.ref_length,
        component_id=geom.component_id,
    )
    geom_feat = torch.cat(
        (
            x_norm,                    # 3
            geom.normals,              # 3
            k_signed.unsqueeze(-1),    # 1
            k_unsigned.unsqueeze(-1),  # 1
            n_dot_u.unsqueeze(-1),     # 1
            torch.log1p(s_tilde).unsqueeze(-1),  # 1
        ),
        dim=-1,
    )
    geom_feat = geom_feat * valid_f.unsqueeze(-1)

    beta = torch.sqrt((1.0 - mach_b * mach_b).clamp_min(1e-6))
    log_re = torch.log10(re_b.clamp_min(1.0))
    global_cond = torch.stack((torch.sin(rad), torch.cos(rad), mach_b, beta, log_re), dim=-1)
    return geom_feat, global_cond, s_tilde, re_x


def build_derived_features(
    geom: SurfaceGeometry,
    outlet: PanelOutlet,
    alpha_deg: float | torch.Tensor,
    mach: float | torch.Tensor,
    reynolds: float | torch.Tensor,
    *,
    precomputed_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> DerivedPanelFeatures:
    """Derive all dimensionless physics features identically from Exact or Fast 4ch PanelOutlet."""
    batch = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    mach_b = _as_batch_1d(mach, batch, dtype=dtype, device=device)

    if precomputed_geom is None:
        geom_feat, global_cond, _, re_x = build_geometry_features(geom, alpha_deg, mach, reynolds)
    else:
        geom_feat, global_cond, _, re_x = precomputed_geom
    valid_f = geom.valid.to(dtype=dtype)

    # Strictly tangential u_e.
    u_e_tan = outlet.u_e - (outlet.u_e * geom.normals).sum(dim=-1, keepdim=True) * geom.normals
    u_mag = torch.sqrt((u_e_tan * u_e_tan).sum(dim=-1) + 1e-8)
    u_hat = u_e_tan / u_mag.unsqueeze(-1)

    grad_cp = surface_gradient_k3(
        outlet.cp, geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length
    )
    dcp_ds = (grad_cp * u_hat).sum(dim=-1)
    m_loc = local_isentropic_mach(outlet.cp, mach_b)
    cf_base = flat_plate_cf_base(u_e_tan, geom.normals, re_x)
    cf_base = cf_base * valid_f.unsqueeze(-1)
    cf_mag = torch.sqrt((cf_base * cf_base).sum(dim=-1) + 1e-12)

    phys_feat = torch.cat(
        (
            torch.asinh(outlet.cp).unsqueeze(-1),     # 1 (smoothly compresses LE suction spikes)
            u_e_tan,                                  # 3
            u_mag.unsqueeze(-1),                      # 1
            torch.asinh(grad_cp),                     # 3 (compressed extreme LE spikes)
            torch.asinh(dcp_ds).unsqueeze(-1),        # 1
            m_loc.unsqueeze(-1),                      # 1
            torch.log10(re_x.clamp_min(1.0)).unsqueeze(-1),  # 1
            cf_base * 100.0,                          # 3 (O(1) scaling for Cf ~ 1e-3..1e-2)
            (cf_mag * 100.0).unsqueeze(-1),           # 1
        ),
        dim=-1,
    )
    phys_feat = phys_feat * valid_f.unsqueeze(-1)
    max_local_mach = m_loc.masked_fill(~geom.valid, 0.0).max(dim=1).values

    return DerivedPanelFeatures(
        geom_features=geom_feat,
        phys_features=phys_feat,
        global_cond=global_cond,
        cp_panel=outlet.cp * valid_f,
        u_e_tan=u_e_tan * valid_f.unsqueeze(-1),
        grad_cp=grad_cp * valid_f.unsqueeze(-1),
        m_loc=m_loc * valid_f,
        re_x=re_x,
        cf_base=cf_base,
        max_local_mach=max_local_mach,
    )
