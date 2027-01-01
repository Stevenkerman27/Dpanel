"""Physical geometry features, K=3 surface adjacency, and 4-channel panel outlet derivation.

All runtime feature derivations are pure PyTorch, batch-first ``[B, N, ...]``,
translation- and scale-invariant, free of mesh-discretization shortcuts (no raw
panel widths or area fractions), and smoothly differentiable w.r.t. surface
vertex coordinates ``xyz`` and the 4-channel panel outlet ``(Cp_panel, u_e)``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import torch
from torch.nn import functional as F

from ..compressibility import GAMMA_AIR, static_pressure_ratio

FEATURE_SCHEMA_V5 = "dpanel_p3_features_v5"
GEOM_FEATURE_DIM_V5 = 20
PHYS_FEATURE_DIM_V5 = 15
GLOBAL_COND_DIM_V5 = 3


def feature_dims(feature_version: str = "v5") -> tuple[int, int, int]:
    """Return ``(geom_dim, phys_dim, cond_dim)`` for the sole active ``feature_version='v5'``."""
    fv = str(feature_version).lower()
    if fv == "v5":
        return GEOM_FEATURE_DIM_V5, PHYS_FEATURE_DIM_V5, GLOBAL_COND_DIM_V5
    raise ValueError(f"Unsupported feature_version {feature_version!r}; only 'v5' is supported")


def feature_mach_index(feature_version: str = "v5") -> int:
    """Index of freestream Mach inside ``global_cond`` (zero sideslip slot in v5)."""
    feature_dims(feature_version)
    return 1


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
    symmetry_factor: torch.Tensor | None = None  # [B] 2.0 for y>=0 half-model, 1.0 for full-model
    # Static trailing-edge segment topology (used by features_v4)
    te_top_face: torch.Tensor | None = None   # [B, M_te, 2] upper faces of incident TE edges
    te_bot_face: torch.Tensor | None = None   # [B, M_te, 2] paired lower faces; repeat a lone edge
    te_pos_a: torch.Tensor | None = None      # [B, M_te, 3] segment start (3D)
    te_pos_b: torch.Tensor | None = None      # [B, M_te, 3] segment end (3D)
    te_comp_id: torch.Tensor | None = None    # [B, M_te] int64 owner component id
    te_valid: torch.Tensor | None = None      # [B, M_te] bool valid segment mask
    # Optional Conway (1995) actuator-disk slipstream fields (used by features_v5)
    disk_vel: torch.Tensor | None = None      # [B, N, 3] dimensionless v_disk / U_inf
    disk_dcp0: torch.Tensor | None = None     # [B, N] dimensionless Bernoulli dCp0


@dataclass
class PanelOutlet:
    """Swappable physical contract between F_p / F_hat_p and F_a (4ch v2/v3, 5ch v4 with phi)."""

    cp: torch.Tensor               # [B, N] physical compressible inviscid Cp
    u_e: torch.Tensor              # [B, N, 3] physical dimensionless tangential velocity U_e / U_inf
    phi: torch.Tensor | None = None  # [B, N] zero-mean dimensionless perturbation potential (v4)


@dataclass
class DerivedPanelFeatures:
    """Shared analytical feature bundle consumed identically by Exact and Fast modes."""

    geom_features: torch.Tensor   # [B, N, D_geom] pure physical geometry features
    phys_features: torch.Tensor   # [B, N, D_phys] panel-derived physics features
    global_cond: torch.Tensor     # [B, D_cond] v2: (sin a, cos a, M, beta, log10 Re); v3/v4: (sin a, M, log10 Re - 6.5)
    cp_panel: torch.Tensor        # [B, N]
    u_e_tan: torch.Tensor         # [B, N, 3] strictly tangential u_e
    grad_cp: torch.Tensor         # [B, N, 3] dimensionless L_ref * grad_s(Cp_panel)
    m_loc: torch.Tensor           # [B, N] local isentropic Mach number
    re_x: torch.Tensor            # [B, N] approximate streamwise local Reynolds number
    cf_base: torch.Tensor         # [B, N, 3] analytical flat-plate skin friction baseline
    max_local_mach: torch.Tensor  # [B] max M_loc over valid faces
    s1_hat: torch.Tensor | None = None  # [B, N, 3] Drela streamwise unit tangent (v3/v4)
    t2_hat: torch.Tensor | None = None  # [B, N, 3] Drela crossflow unit tangent (v3/v4)
    phi_panel: torch.Tensor | None = None  # [B, N] gauge-fixed dimensionless perturbation potential (v4)
    feature_version: str = "v5"


def face_neighbors_k3(
    faces: np.ndarray | torch.Tensor,
    xyz: np.ndarray | torch.Tensor | None = None,
    *,
    symmetry_y0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic fixed-width K=3 edge-sharing face adjacency for a triangle mesh.

    For any closed manifold triangle mesh every face has 3 neighbors and
    ``neighbor_mask`` is all True. On ``y >= 0`` half-models (when ``xyz`` is supplied
    and ``symmetry_y0=True``), edges lying on the ``y = 0`` symmetry plane link to the
    face itself with ``neighbor_mask = True`` (mirror self-neighbor, reflected across
    ``y -> -y`` in gradient/curvature/edge operators). True open non-symmetry boundary
    edges fall back to self with ``neighbor_mask = False``.
    """
    faces_np = np.asarray(faces.detach().cpu().numpy() if torch.is_tensor(faces) else faces, dtype=np.int64)
    if faces_np.ndim != 2 or faces_np.shape[1] != 3:
        raise ValueError(f"Expected faces of shape [N, 3], got {tuple(faces_np.shape)}")
    n_faces = int(faces_np.shape[0])
    neighbors = np.repeat(np.arange(n_faces, dtype=np.int64)[:, None], 3, axis=1)
    mask = np.zeros((n_faces, 3), dtype=bool)
    if n_faces == 0:
        return torch.from_numpy(neighbors), torch.from_numpy(mask)

    xyz_np = None
    y0_tol = 0.0
    if xyz is not None and symmetry_y0:
        xyz_np = np.asarray(xyz.detach().cpu().numpy() if torch.is_tensor(xyz) else xyz, dtype=np.float64)
        if xyz_np.ndim == 2 and len(xyz_np) > 0:
            scale = max(float(np.ptp(xyz_np, axis=0).max()), 1.0)
            if float(xyz_np[:, 1].min()) >= -1e-4 * scale:
                y0_tol = 1e-5 * scale
            else:
                xyz_np = None
        else:
            xyz_np = None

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

    if xyz_np is not None:
        for (a, b), (f_idx, slot) in edge_map.items():
            if not mask[f_idx, slot]:
                if abs(float(xyz_np[a, 1])) <= y0_tol and abs(float(xyz_np[b, 1])) <= y0_tol:
                    neighbors[f_idx, slot] = f_idx
                    mask[f_idx, slot] = True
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


def sanitize_aero_component_id(
    component_id: np.ndarray | torch.Tensor,
    neighbors: np.ndarray | torch.Tensor,
    neighbor_mask: np.ndarray | torch.Tensor,
    xyz: np.ndarray | torch.Tensor,
    faces: np.ndarray | torch.Tensor,
    *,
    min_micro_faces: int = 32,
    min_convex_cap_faces: int = 100,
) -> torch.Tensor:
    """Coalesce crease-pocket micro-fragments and unite opposite skins of sharp-LE/TE lifting surfaces.

    Raw 40-deg dihedral ``smooth_patches`` splits TE/junction bevel triangles into dozens of
    1..25-face pockets (exploding per-component section loops and corrupting local chord/Re_x)
    and splits sharp-LE wings (e.g. Double-Delta) into separate upper/lower skin IDs. This
    topological sanitizer:
      1. Leaves small synthetic test meshes (``N < 100``) and disconnected shells untouched;
      2. Absorbs ``< min_micro_faces`` pockets into their best normal-aligned edge neighbor;
      3. Absorbs ``< min_convex_cap_faces`` convex endcaps (wingtip/base caps) while preserving
         concave-rooted lifting surfaces (horizontal/vertical tails);
      4. Unites opposite upper/lower skins meeting predominantly across sharp convex LE/TE folds.
    """
    out_dev = component_id.device if torch.is_tensor(component_id) else torch.device("cpu")
    cid = (
        component_id.detach().cpu().to(torch.long).reshape(-1).clone()
        if torch.is_tensor(component_id)
        else torch.as_tensor(component_id, dtype=torch.long).reshape(-1).clone()
    )
    f_t = faces.detach().cpu().to(torch.long) if torch.is_tensor(faces) else torch.as_tensor(faces, dtype=torch.long)
    n_f = int(f_t.shape[0])
    if n_f < 100 or int(cid.numel()) != n_f:
        return cid.to(out_dev)
    if torch.unique(cid).numel() <= 1:
        return torch.zeros_like(cid, device=out_dev)

    x_t = xyz.detach().cpu().to(torch.float32) if torch.is_tensor(xyz) else torch.as_tensor(xyz, dtype=torch.float32)
    nbr = (
        neighbors.detach().cpu().to(torch.long)
        if torch.is_tensor(neighbors)
        else torch.as_tensor(neighbors, dtype=torch.long)
    )
    nmask = (
        neighbor_mask.detach().cpu().to(torch.bool)
        if torch.is_tensor(neighbor_mask)
        else torch.as_tensor(neighbor_mask, dtype=torch.bool)
    )
    v0, v1, v2 = x_t[f_t[:, 0]], x_t[f_t[:, 1]], x_t[f_t[:, 2]]
    ctr = (v0 + v1 + v2) * (1.0 / 3.0)
    cross = torch.cross(v1 - v0, v2 - v0, dim=-1)
    area = 0.5 * cross.norm(dim=-1).clamp_min(1e-12)
    nrm = cross / (2.0 * area.unsqueeze(-1))
    idx_f = torch.arange(n_f, dtype=torch.long)

    for min_f, require_convex in ((int(min_micro_faces), False), (int(min_convex_cap_faces), True)):
        for _ in range(128):
            vals, cnts = torch.unique(cid, return_counts=True)
            if vals.numel() <= 1:
                break
            sz = {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist())}
            small = [v for v, c in sz.items() if c < min_f]
            if not small:
                break
            merged = False
            for sc in sorted(small, key=lambda k: sz[k]):
                m = cid == sc
                best_t: int | None = None
                best_w = -1e9
                conv_sum: dict[int, float] = {}
                for slot in range(nbr.shape[1]):
                    em = m & nmask[:, slot] & (nbr[:, slot] != idx_f)
                    if not bool(em.any()):
                        continue
                    nb_f = nbr[em, slot]
                    nb_c = cid[nb_f]
                    diff = nb_c != sc
                    if not bool(diff.any()):
                        continue
                    sf = em.nonzero(as_tuple=False).squeeze(-1)[diff]
                    df = nb_f[diff]
                    dc = nb_c[diff]
                    dots = (nrm[sf] * nrm[df]).sum(dim=-1) + 1.1
                    cv = ((ctr[df] - ctr[sf]) * (nrm[sf] - nrm[df])).sum(dim=-1)
                    for tc in torch.unique(dc).tolist():
                        tci = int(tc)
                        conv_sum[tci] = conv_sum.get(tci, 0.0) + float(cv[dc == tc].sum().item())
                        score = float(dots[dc == tc].sum().item()) + (10.0 if sz[tci] >= min_f else 0.0)
                        if score > best_w:
                            best_w = score
                            best_t = tci
                if best_t is not None and (not require_convex or conv_sum.get(best_t, 1.0) <= 0.0):
                    cid[m] = best_t
                    merged = True
                    break
            if not merged:
                break

    for _ in range(16):
        vals = [int(v) for v in torch.unique(cid).tolist()]
        if len(vals) <= 1:
            break
        mean_n: dict[int, torch.Tensor] = {}
        for v in vals:
            mv = cid == v
            wn = (nrm[mv] * area[mv].unsqueeze(-1)).sum(dim=0)
            mean_n[v] = wn / wn.norm().clamp_min(1e-12)
        merged = False
        for v in vals:
            mv = cid == v
            shared_cv: dict[int, list[float]] = {}
            for slot in range(nbr.shape[1]):
                em = mv & nmask[:, slot] & (nbr[:, slot] != idx_f)
                if not bool(em.any()):
                    continue
                nb_f = nbr[em, slot]
                nb_c = cid[nb_f]
                diff = nb_c != v
                if not bool(diff.any()):
                    continue
                sf = em.nonzero(as_tuple=False).squeeze(-1)[diff]
                df = nb_f[diff]
                dc = nb_c[diff]
                cv = ((ctr[df] - ctr[sf]) * (nrm[sf] - nrm[df])).sum(dim=-1)
                for tc in torch.unique(dc).tolist():
                    tci = int(tc)
                    if tci > v:
                        shared_cv.setdefault(tci, []).extend(cv[dc == tc].tolist())
            for tci, cvs in shared_cv.items():
                if (
                    len(cvs) >= 6
                    and (sum(1 for c in cvs if c < 0.0) / float(len(cvs))) > 0.75
                    and float((mean_n[v] * mean_n[tci]).sum().item()) < -0.45
                ):
                    cid[cid == tci] = v
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break

    uniq = torch.unique(cid, sorted=True)
    remap = torch.zeros(int(uniq.max().item()) + 1, dtype=torch.long)
    remap[uniq] = torch.arange(int(uniq.numel()), dtype=torch.long)
    return remap[cid].to(out_dev)


def _as_batch_1d(value: float | torch.Tensor, batch: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        t = value.to(dtype=dtype, device=device)
        if t.ndim == 0:
            return t.expand(batch)
        if t.shape == (batch,):
            return t
        raise ValueError(f"Expected scalar or shape ({batch},), got {tuple(t.shape)}")
    return torch.full((batch,), float(value), dtype=dtype, device=device)


def resolve_symmetry_factor(
    coords: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    half_model: bool | None = None,
    symmetry: bool = True,
    symmetry_factor: float | torch.Tensor | None = None,
    ref_length: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Resolve and validate per-batch mirror symmetry factor (2.0 for y>=0 half-models, 1.0 for full).

    Validates explicit ``symmetry_factor > 1.5`` or ``half_model=True`` against actual ``y``
    coordinates so a bilateral full-span mesh can never be accidentally doubled.
    """
    if coords.ndim == 2:
        c_b = coords.unsqueeze(0)
    elif coords.ndim == 3:
        c_b = coords
    else:
        raise ValueError(f"Expected coords [N, 3] or [B, N, 3], got {tuple(coords.shape)}")
    batch, n_pts, _ = c_b.shape
    dtype, device = c_b.dtype, c_b.device
    ref_len_b = _as_batch_1d(ref_length, batch, dtype=dtype, device=device)

    if valid is None:
        valid_b = torch.ones((batch, n_pts), dtype=torch.bool, device=device)
    else:
        valid_b = valid.to(dtype=torch.bool, device=device)
        if valid_b.ndim == 1:
            valid_b = valid_b.unsqueeze(0).expand(batch, -1)

    has_any = valid_b.any(dim=1)
    if n_pts > 0:
        y_c = c_b[..., 1]
        y_min = y_c.masked_fill(~valid_b, float("inf")).min(dim=1).values
        y_max = y_c.masked_fill(~valid_b, float("-inf")).max(dim=1).values
    else:
        y_min = torch.zeros((batch,), dtype=dtype, device=device)
        y_max = torch.zeros((batch,), dtype=dtype, device=device)

    if symmetry_factor is not None:
        sym_b = _as_batch_1d(symmetry_factor, batch, dtype=dtype, device=device)
        bad = has_any & (sym_b > 1.5) & (y_min < -1e-3 * ref_len_b)
        if bool(bad.any()):
            raise ValueError("symmetry_factor > 1.5 requires a y >= 0 half-domain mesh")
        return sym_b

    if half_model is not None:
        val = 2.0 if (bool(half_model) and bool(symmetry)) else 1.0
        sym_b = torch.full((batch,), val, dtype=dtype, device=device)
        bad = has_any & (sym_b > 1.5) & (y_min < -1e-3 * ref_len_b)
        if bool(bad.any()):
            raise ValueError("half_model=True with symmetry=True requires a y >= 0 half-domain mesh")
        return sym_b

    if n_pts > 0:
        is_half = has_any & (y_min >= -1e-4 * ref_len_b) & (y_max > 1e-3 * ref_len_b)
        return torch.where(is_half, torch.full((batch,), 2.0, dtype=dtype, device=device), torch.ones((batch,), dtype=dtype, device=device))
    return torch.ones((batch,), dtype=dtype, device=device)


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
    symmetry_factor: float | torch.Tensor | None = None,
    te_top_face: torch.Tensor | None = None,
    te_bot_face: torch.Tensor | None = None,
    te_pos_a: torch.Tensor | None = None,
    te_pos_b: torch.Tensor | None = None,
    te_comp_id: torch.Tensor | None = None,
    te_valid: torch.Tensor | None = None,
    disk_vel: torch.Tensor | None = None,
    disk_dcp0: torch.Tensor | None = None,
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
            nbr_1, mask_1 = face_neighbors_k3(faces_t, xyz_b[0])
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
            nbrs, masks = zip(*(face_neighbors_k3(faces_t[b], xyz_b[b]) for b in range(batch)))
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

    sym_b = resolve_symmetry_factor(
        centers,
        valid_b,
        symmetry_factor=symmetry_factor,
        ref_length=ref_len_b,
    ).to(dtype=ref_area_b.dtype, device=device)

    def _opt_te(t: torch.Tensor | None, expected_ndim_1b: int, target_dtype: torch.dtype) -> torch.Tensor | None:
        if t is None:
            return None
        out = t.to(device=device, dtype=target_dtype)
        if out.ndim == expected_ndim_1b - 1:
            out = out.unsqueeze(0).expand(batch, *out.shape).contiguous()
        return out

    # A legacy seam has one face per station, with the same rank as te_valid.
    bank_rank = 3 if te_top_face is not None and te_valid is not None and te_top_face.ndim > te_valid.ndim else 2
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
        symmetry_factor=sym_b,
        te_top_face=_opt_te(te_top_face, bank_rank, torch.long),
        te_bot_face=_opt_te(te_bot_face, bank_rank, torch.long),
        te_pos_a=_opt_te(te_pos_a, 3, dtype),
        te_pos_b=_opt_te(te_pos_b, 3, dtype),
        te_comp_id=_opt_te(te_comp_id, 2, torch.long),
        te_valid=_opt_te(te_valid, 2, torch.bool),
        disk_vel=_opt_te(disk_vel, 3, dtype),
        disk_dcp0=_opt_te(disk_dcp0, 2, dtype),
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


def _mirror_self_edge_mask(neighbors: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
    """True ``[B, N, K]`` on ``y = 0`` symmetry-seam edges pointing back to the face itself."""
    idx_self = torch.arange(neighbors.shape[1], device=neighbors.device, dtype=neighbors.dtype).view(1, -1, 1)
    return neighbor_mask & (neighbors == idx_self)


def _reflect_y_on_mask(vec3: torch.Tensor, mask_bnk: torch.Tensor) -> torch.Tensor:
    """Reflect ``y`` component (``vec3[..., 1] -> -vec3[..., 1]``) where ``mask_bnk`` is True."""
    if not bool(mask_bnk.any()):
        return vec3
    y_flip = torch.where(mask_bnk, -vec3[..., 1], vec3[..., 1])
    return torch.stack((vec3[..., 0], y_flip, vec3[..., 2]), dim=-1)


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
    mirror_sign: float = 1.0,
) -> torch.Tensor:
    """Dimensionless surface tangential gradient ``L_ref * grad_s(field)`` on K=3 adjacency.

    Strictly translation- and scale-invariant, analytically tangential
    (``grad · n = 0``), C^1-smooth w.r.t. ``field`` and ``centers``, and crease-decoupled
    across sharp trailing edges (``n_i · n_j ~ -1``) and 90° wingtip rims (``n_i · n_j ~ 0``).
    Pass ``mirror_sign=-1.0`` for the y-component of a symmetric vector field on y>=0 half-models.
    """
    is_mir = _mirror_self_edge_mask(neighbors, neighbor_mask)
    nbr_centers = _reflect_y_on_mask(_gather_neighbors(centers, neighbors), is_mir)  # [B, N, 3, 3]
    nbr_field = _gather_neighbors(field, neighbors)      # [B, N, 3]
    if mirror_sign != 1.0 and bool(is_mir.any()):
        nbr_field = torch.where(is_mir, float(mirror_sign) * nbr_field, nbr_field)

    inv_l = (1.0 / ref_length.clamp_min(1e-12))[:, None, None, None]
    d_vec = (nbr_centers - centers.unsqueeze(2)) * inv_l  # [B, N, 3, 3]
    n_exp = normals.unsqueeze(2)                          # [B, N, 1, 3]
    t_vec = d_vec - (d_vec * n_exp).sum(dim=-1, keepdim=True) * n_exp
    t_norm2 = (t_vec * t_vec).sum(dim=-1)                 # [B, N, 3]

    mask_f = neighbor_mask.to(dtype=centers.dtype)
    if crease_decouple:
        nbr_normals = _reflect_y_on_mask(_gather_neighbors(normals, neighbors), is_mir)  # [B, N, 3, 3]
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
    p_raw = static_pressure_ratio(cp, m, gamma=gamma)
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


def karman_tsien_cp(
    cp_incomp: torch.Tensor,
    mach: float | torch.Tensor,
    *,
    beta_min: float = 0.20,
) -> torch.Tensor:
    """Pole-free C^inf monotonic Karman-Tsien subsonic compressibility scaling from M=0 Cp.

    Exact identity at M=0; matches textbook Cp0 / (beta + 0.5 * M^2 / (1 + beta) * Cp0)
    throughout attached subsonic flow (M_loc < 1) while smoothly bounding the denominator
    above 0.5 * beta on sharp-LE inviscid suction singularities so sign flips cannot occur.
    """
    m_b = _as_batch_1d(mach, cp_incomp.shape[0], dtype=cp_incomp.dtype, device=cp_incomp.device)
    m = m_b[:, None]
    m2 = m * m
    beta = torch.sqrt((1.0 - m2).clamp_min(float(beta_min) * float(beta_min)))
    lam = 0.5 * m2 / (1.0 + beta)
    t = lam * cp_incomp
    floor = 0.5 * beta
    tau = 0.08 * beta
    t_safe = -floor + tau * (
        F.softplus((t + floor) / tau) - F.softplus(floor / tau) + floor / tau
    )
    denom = beta + t_safe
    return cp_incomp / denom


def saturate_panel_cp(
    cp_panel: torch.Tensor,
    mach: float | torch.Tensor,
    *,
    gamma: float = GAMMA_AIR,
    p_ratio_min: float = 0.05,
    cp_incomp_floor: float = -12.0,
    cp_stag_cap: float = 2.5,
    knee_frac: float = 0.04,
    stag_knee: float = 0.15,
) -> torch.Tensor:
    """Smooth C^inf physical vacuum & subsonic suction saturation for Kirchhoff Cp base.

    Prevents unphysical inviscid sharp-leading-edge suction spikes (e.g. ``|Cp| ~ 265..469``
    on sharp double-delta wings at high alpha) from leaking through the multiplicative
    Kirchhoff head while remaining near-identity (< 1e-3 error) on attached subsonic flows.
    """
    m_b = _as_batch_1d(mach, cp_panel.shape[0], dtype=cp_panel.dtype, device=cp_panel.device)
    m = m_b[:, None]
    b_vac = 2.0 * (1.0 - float(p_ratio_min)) / (float(gamma) * (m * m + 1e-4))
    a_inc = abs(float(cp_incomp_floor))
    tau_m = 0.5
    c_cap = a_inc - tau_m * F.softplus((a_inc - b_vac) / tau_m)
    tau_lo = (float(knee_frac) * c_cap).clamp(min=0.10, max=0.50)
    tau_hi = float(stag_knee)
    cp_lo = -c_cap + tau_lo * F.softplus((cp_panel + c_cap) / tau_lo)
    cp_sat = float(cp_stag_cap) - tau_hi * F.softplus((float(cp_stag_cap) - cp_lo) / tau_hi)
    return cp_sat


def approximate_streamwise_reynolds(
    centers: torch.Tensor,
    areas: torch.Tensor,
    valid: torch.Tensor,
    alpha_deg: torch.Tensor,
    reynolds: torch.Tensor,
    ref_length: torch.Tensor,
    *,
    component_id: torch.Tensor | None = None,
    symmetry_factor: torch.Tensor | None = None,
    neighbors: torch.Tensor | None = None,
    neighbor_mask: torch.Tensor | None = None,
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
        has_any = sub_valid.any(dim=1, keepdim=True)

        y_mean_raw = (w_area * y).sum(dim=1, keepdim=True) / area_sum
        if symmetry_factor is not None:
            if neighbors is not None and neighbor_mask is not None:
                mir_f = _mirror_self_edge_mask(neighbors, neighbor_mask).any(dim=-1)
                touches_y0 = (mir_f & sub_valid).any(dim=1, keepdim=True)
            else:
                y_min_sub = y.masked_fill(~sub_valid, 1e9).min(dim=1, keepdim=True).values
                touches_y0 = y_min_sub <= 0.12 * ref_length[:, None]
            crosses_y0 = ((symmetry_factor > 1.5)[:, None]) & has_any & touches_y0
            y_mean = torch.where(crosses_y0, torch.zeros_like(y_mean_raw), y_mean_raw)
        else:
            crosses_y0 = torch.zeros((centers.shape[0], 1), dtype=torch.bool, device=device)
            y_mean = y_mean_raw
        y_rel = (y - y_mean) * inv_l[:, None]
        y_std = torch.sqrt(((w_area * (y_rel * y_rel)).sum(dim=1, keepdim=True) / area_sum) + 1e-6)
        eta = torch.tanh(y_rel / (2.5 * y_std)) * 0.5

        dist2 = (eta.unsqueeze(-1) - bin_centers).square()
        bin_w = torch.softmax(-dist2 / (2.0 * bin_sigma * bin_sigma), dim=-1)  # [B, N, M]
        bin_w_agg = torch.where(crosses_y0.unsqueeze(-1), bin_w + bin_w.flip(-1), bin_w)

        xi_shift = (w_area * xi).sum(dim=1, keepdim=True) / area_sum
        xi_centered = xi - xi_shift
        scaled = -xi_centered / softmin_temp
        scaled_max = scaled.masked_fill(~sub_valid, -1e9).max(dim=1, keepdim=True).values
        # Guard empty component slice in mixed batches.
        scaled_max = torch.where(has_any, scaled_max, torch.zeros_like(scaled_max))
        exp_term = torch.exp((scaled - scaled_max).clamp(min=-60.0, max=60.0)) * w_area

        num = torch.einsum("bnm,bn->bm", bin_w_agg, exp_term).clamp_min(1e-30)
        den = torch.einsum("bnm,bn->bm", bin_w_agg, w_area).clamp_min(1e-30)
        xi_le_bins = xi_shift - softmin_temp * (torch.log(num / den) + scaled_max)
        return torch.einsum("bnm,bm->bn", bin_w, xi_le_bins)

    if component_id is None:
        xi_le_face = _run_subset(valid)
    else:
        uniq_cids = torch.unique(component_id[valid]).tolist() if bool(valid.any()) else []
        if len(uniq_cids) <= 1:
            xi_le_face = _run_subset(valid)
        else:
            xi_le_face = torch.zeros_like(xi)
            for cid in uniq_cids:
                cmask = valid & (component_id == int(cid))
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


def _spanwise_section_stats_v3(
    centers: torch.Tensor,
    areas: torch.Tensor,
    valid: torch.Tensor,
    alpha_deg: torch.Tensor,
    ref_length: torch.Tensor,
    *,
    normals: torch.Tensor | None = None,
    component_id: torch.Tensor | None = None,
    symmetry_factor: torch.Tensor | None = None,
    neighbors: torch.Tensor | None = None,
    neighbor_mask: torch.Tensor | None = None,
    span_bins: int = 32,
    bin_sigma: float = 0.06,
    soft_temp: float = 0.02,
    tc_chord_bins: int = 16,
    tc_span_bins: int = 12,
) -> dict[str, torch.Tensor]:
    """Smooth O(N) wind-axis spanwise section geometry invariants for ``features_v3``."""
    dtype, device = centers.dtype, centers.device
    batch, n_faces, _ = centers.shape
    rad = torch.deg2rad(alpha_deg)
    ca, sa = torch.cos(rad), torch.sin(rad)
    u_inf = torch.stack((ca, torch.zeros_like(rad), sa), dim=-1)   # [B, 3]
    w_inf = torch.stack((-sa, torch.zeros_like(rad), ca), dim=-1)  # [B, 3]
    inv_l = 1.0 / ref_length.clamp_min(1e-12)

    xi = torch.einsum("bni,bi->bn", centers, u_inf) * inv_l[:, None]
    zeta = torch.einsum("bni,bi->bn", centers, w_inf) * inv_l[:, None]
    y = centers[..., 1]
    bin_centers = torch.linspace(-0.5, 0.5, span_bins, dtype=dtype, device=device)

    def _run_subset(sub_valid: torch.Tensor) -> tuple[torch.Tensor, ...]:
        sv_f = sub_valid.to(dtype=dtype)
        w_area = areas * sv_f
        area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)
        has_any = sub_valid.any(dim=1, keepdim=True)

        if normals is not None:
            ny2 = (w_area * normals[..., 1].square()).sum(dim=1, keepdim=True) / area_sum
            nz2 = (w_area * normals[..., 2].square()).sum(dim=1, keepdim=True) / area_sum
            is_vert = has_any & (ny2 > 2.5 * nz2)
        else:
            is_vert = torch.zeros((batch, 1), dtype=torch.bool, device=device)

        s_span = torch.where(is_vert, zeta * ref_length[:, None], y)
        s_thick = torch.where(is_vert, y * inv_l[:, None], zeta)

        y_mean_raw = (w_area * s_span).sum(dim=1, keepdim=True) / area_sum
        if symmetry_factor is not None:
            if neighbors is not None and neighbor_mask is not None:
                mir_f = _mirror_self_edge_mask(neighbors, neighbor_mask).any(dim=-1)
                touches_y0 = (mir_f & sub_valid).any(dim=1, keepdim=True)
            else:
                y_min_sub = y.masked_fill(~sub_valid, 1e9).min(dim=1, keepdim=True).values
                touches_y0 = y_min_sub <= 0.12 * ref_length[:, None]
            crosses_y0 = ((symmetry_factor > 1.5)[:, None]) & (~is_vert) & has_any & touches_y0
            y_mean = torch.where(crosses_y0, torch.zeros_like(y_mean_raw), y_mean_raw)
        else:
            crosses_y0 = torch.zeros((batch, 1), dtype=torch.bool, device=device)
            y_mean = y_mean_raw
        y_rel = (s_span - y_mean) * inv_l[:, None]
        y_std = torch.sqrt(((w_area * (y_rel * y_rel)).sum(dim=1, keepdim=True) / area_sum) + 1e-6)
        eta = torch.tanh(y_rel / (2.5 * y_std)) * 0.5  # [-0.5, 0.5]

        dist2 = (eta.unsqueeze(-1) - bin_centers.view(1, 1, span_bins)).square()
        bin_w = torch.softmax(-dist2 / (2.0 * bin_sigma * bin_sigma), dim=-1)  # [B, N, M]
        bin_w_agg = torch.where(crosses_y0.unsqueeze(-1), bin_w + bin_w.flip(-1), bin_w)
        bin_w_anti = torch.where(crosses_y0.unsqueeze(-1), bin_w - bin_w.flip(-1), bin_w)

        xi_mean = (w_area * xi).sum(dim=1, keepdim=True) / area_sum
        xi_c = xi - xi_mean
        zeta_mean = (w_area * s_thick).sum(dim=1, keepdim=True) / area_sum
        zeta_c = s_thick - zeta_mean

        # Local LE (softmin) and TE (softmax) in wind-axis streamwise coordinate.
        sc_min = (-xi_c / soft_temp).masked_fill(~sub_valid, -1e9)
        sc_min_max = torch.where(has_any, sc_min.max(dim=1, keepdim=True).values, torch.zeros_like(xi_mean))
        e_min = torch.exp((sc_min - sc_min_max).clamp(min=-60.0, max=60.0)) * w_area
        den_b = torch.einsum("bnm,bn->bm", bin_w_agg, w_area).clamp_min(1e-30)
        xi_le_b = xi_mean - soft_temp * (torch.log(torch.einsum("bnm,bn->bm", bin_w_agg, e_min).clamp_min(1e-30) / den_b) + sc_min_max)

        sc_max = (xi_c / soft_temp).masked_fill(~sub_valid, -1e9)
        sc_max_max = torch.where(has_any, sc_max.max(dim=1, keepdim=True).values, torch.zeros_like(xi_mean))
        e_max = torch.exp((sc_max - sc_max_max).clamp(min=-60.0, max=60.0)) * w_area
        xi_te_b = xi_mean + soft_temp * (torch.log(torch.einsum("bnm,bn->bm", bin_w_agg, e_max).clamp_min(1e-30) / den_b) + sc_max_max)

        # Local LE sweep cos(Lambda_LE) = (1 + (d xi_le / d y_bar)^2)^(-1/2).
        y_b = torch.einsum("bnm,bn->bm", bin_w_anti, y_rel * w_area) / den_b
        dxi_le = torch.zeros_like(xi_le_b)
        dy_b = torch.ones_like(y_b)
        if span_bins >= 3:
            dxi_le[:, 1:-1] = xi_le_b[:, 2:] - xi_le_b[:, :-2]
            dy_b[:, 1:-1] = y_b[:, 2:] - y_b[:, :-2]
            dxi_le[:, 0] = xi_le_b[:, 1] - xi_le_b[:, 0]
            dy_b[:, 0] = y_b[:, 1] - y_b[:, 0]
            dxi_le[:, -1] = xi_le_b[:, -1] - xi_le_b[:, -2]
            dy_b[:, -1] = y_b[:, -1] - y_b[:, -2]
        tan_le2 = (dxi_le * dxi_le) / (dy_b * dy_b + 1e-4)
        cos_lam_b = 1.0 / torch.sqrt(1.0 + tan_le2)

        xi_le_f = torch.einsum("bnm,bm->bn", bin_w, xi_le_b)
        xi_te_f = torch.einsum("bnm,bm->bn", bin_w, xi_te_b)
        cos_lam_f = torch.einsum("bnm,bm->bn", bin_w, cos_lam_b)
        dx_le_f = xi_le_f - xi_mean
        c_loc_f = F.softplus((xi_te_f - xi_le_f - 0.05) / 0.02) * 0.02 + 0.05

        # Smoothly clamped chordwise fraction xi_hat in [0, 1].
        xi_hat_raw = (xi - xi_le_f) / c_loc_f
        xi_hat_lo = F.softplus(xi_hat_raw / 0.03) * 0.03
        xi_hat_f = 1.0 - F.softplus((1.0 - xi_hat_lo) / 0.03) * 0.03

        # O(N * 192) opposite-skin local thickness & camber-plane height in wind axes.
        g_xi = torch.linspace(0.0, 1.0, tc_chord_bins, dtype=dtype, device=device)
        g_eta = torch.linspace(-0.5, 0.5, tc_span_bins, dtype=dtype, device=device)
        gx_w = torch.softmax(-(xi_hat_f.unsqueeze(-1) - g_xi.view(1, 1, tc_chord_bins)).square() / (2.0 * 0.08 * 0.08), dim=-1)
        ge_w = torch.softmax(-(eta.unsqueeze(-1) - g_eta.view(1, 1, tc_span_bins)).square() / (2.0 * 0.10 * 0.10), dim=-1)
        ge_w_agg = torch.where(crosses_y0.unsqueeze(-1), ge_w + ge_w.flip(-1), ge_w)
        grid_w = (gx_w.unsqueeze(-1) * ge_w.unsqueeze(-2)).reshape(batch, n_faces, tc_chord_bins * tc_span_bins)
        grid_w_agg = (gx_w.unsqueeze(-1) * ge_w_agg.unsqueeze(-2)).reshape(batch, n_faces, tc_chord_bins * tc_span_bins)

        tz = 0.015
        z_max_s = (zeta_c / tz).masked_fill(~sub_valid, -1e9)
        z_max_m = torch.where(has_any, z_max_s.max(dim=1, keepdim=True).values, torch.zeros_like(zeta_mean))
        ez_max = torch.exp((z_max_s - z_max_m).clamp(min=-60.0, max=60.0)) * w_area
        z_den = torch.einsum("bng,bn->bg", grid_w_agg, w_area).clamp_min(1e-30)
        z_up_g = zeta_mean + tz * (torch.log(torch.einsum("bng,bn->bg", grid_w_agg, ez_max).clamp_min(1e-30) / z_den) + z_max_m)

        z_min_s = (-zeta_c / tz).masked_fill(~sub_valid, -1e9)
        z_min_m = torch.where(has_any, z_min_s.max(dim=1, keepdim=True).values, torch.zeros_like(zeta_mean))
        ez_min = torch.exp((z_min_s - z_min_m).clamp(min=-60.0, max=60.0)) * w_area
        z_lo_g = zeta_mean - tz * (torch.log(torch.einsum("bng,bn->bg", grid_w_agg, ez_min).clamp_min(1e-30) / z_den) + z_min_m)

        z_up_f = torch.einsum("bng,bg->bn", grid_w, z_up_g)
        z_lo_f = torch.einsum("bng,bg->bn", grid_w, z_lo_g)
        tau_f = F.softplus((z_up_f - z_lo_f) / 0.01) * 0.01
        tc_loc_f = (tau_f / c_loc_f).clamp(max=1.5)
        z_mid_f = 0.5 * (z_up_f + z_lo_f) - zeta_mean
        zeta_rel_layer_f = torch.tanh((s_thick - 0.5 * (z_up_f + z_lo_f)) / (0.5 * tau_f + 1e-3))
        if normals is not None:
            is_vert_f = is_vert.expand(batch, n_faces)
            skin_n_f = torch.where(is_vert_f, normals[..., 1], normals[..., 2])
            crosses_f = crosses_y0.expand(batch, n_faces).to(dtype=dtype)
        else:
            is_vert_f = torch.zeros((batch, n_faces), dtype=dtype, device=device)
            skin_n_f = torch.zeros((batch, n_faces), dtype=dtype, device=device)
            crosses_f = crosses_y0.expand(batch, n_faces).to(dtype=dtype)
        return (
            xi_le_f, xi_te_f, dx_le_f, y_rel, z_mid_f, xi_hat_f, c_loc_f, tc_loc_f, cos_lam_f, eta, xi,
            is_vert_f.to(dtype=dtype), skin_n_f, crosses_f, zeta_rel_layer_f,
        )

    if component_id is None:
        out_t = _run_subset(valid)
    else:
        uniq_cids = torch.unique(component_id[valid]).tolist() if bool(valid.any()) else []
        if len(uniq_cids) <= 1:
            out_t = _run_subset(valid)
        else:
            acc = [torch.zeros((batch, n_faces), dtype=dtype, device=device) for _ in range(15)]
            for cid in uniq_cids:
                cmask = valid & (component_id == int(cid))
                sub_t = _run_subset(cmask)
                for k_i in range(15):
                    acc[k_i] = torch.where(cmask, sub_t[k_i], acc[k_i])
            out_t = tuple(acc)

    names = (
        "xi_le", "xi_te", "dx_le", "y_rel", "z_mid", "xi_hat", "c_loc", "tc_loc", "cos_lam_le", "eta", "xi",
        "is_vert", "skin_normal", "crosses_y0", "zeta_rel_layer",
    )
    res = {k: v for k, v in zip(names, out_t)}
    # Padding belongs to no component. Give log(chord) and x/chord a neutral
    # denominator before arithmetic: multiplying a later NaN by a mask is too late.
    res["c_loc"] = res["c_loc"].masked_fill(~valid, 1.0)
    # Whole-configuration dimensionless wind-axis coordinates (translation/scale invariant,
    # y=0 mirror-symmetric, preserving full 3D manifold separability across stacked shells/parts).
    w_glob = areas * valid.to(dtype=dtype)
    w_glob_sum = w_glob.sum(dim=1, keepdim=True).clamp_min(1e-12)
    xi_glob_mean = (w_glob * res["xi"]).sum(dim=1, keepdim=True) / w_glob_sum
    zeta_glob_mean = (w_glob * zeta).sum(dim=1, keepdim=True) / w_glob_sum
    if symmetry_factor is not None:
        if neighbors is not None and neighbor_mask is not None:
            mir_g = _mirror_self_edge_mask(neighbors, neighbor_mask).any(dim=-1)
            touches_y0_g = (mir_g & valid).any(dim=1, keepdim=True)
        else:
            y_min_g = y.masked_fill(~valid, 1e9).min(dim=1, keepdim=True).values
            touches_y0_g = y_min_g <= 0.12 * ref_length[:, None]
        half_y0_g = ((symmetry_factor > 1.5)[:, None]) & valid.any(dim=1, keepdim=True) & touches_y0_g
    else:
        half_y0_g = torch.zeros((batch, 1), dtype=torch.bool, device=device)
    y_glob_mean_raw = (w_glob * y).sum(dim=1, keepdim=True) / w_glob_sum
    y_glob_mean = torch.where(half_y0_g, torch.zeros_like(y_glob_mean_raw), y_glob_mean_raw)
    res["dx_mid"] = 0.5 * (res["xi_le"] + res["xi_te"]) - xi_glob_mean
    res["xi_glob"] = res["xi"] - xi_glob_mean
    res["eta_glob"] = (y - y_glob_mean) * inv_l[:, None]
    res["zeta_glob"] = zeta - zeta_glob_mean
    res["u_inf"] = u_inf
    res["w_inf"] = w_inf
    return res


def _drela_tangent_frame(
    u_e_tan: torch.Tensor,
    normals: torch.Tensor,
    u_inf: torch.Tensor,
    *,
    eps_u: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-free C^inf orthonormal surface tangent frame ``(s1_hat, t2_hat)`` with ``t2 = n x s1``."""
    e_y = u_inf.new_zeros((u_inf.shape[0], 3))
    e_y[:, 1] = 1.0
    u_e_b = u_inf.unsqueeze(1)
    e_y_b = e_y.unsqueeze(1)
    a1 = u_e_b - (u_e_b * normals).sum(dim=-1, keepdim=True) * normals
    a2 = e_y_b - (e_y_b * normals).sum(dim=-1, keepdim=True) * normals
    a1_n2 = (a1 * a1).sum(dim=-1, keepdim=True)
    # Zero-cancellation unit tangent fallback everywhere on S^2.
    fb_raw = torch.where(a1_n2 >= 0.25, a1, a2)
    f_hat = fb_raw / torch.sqrt((fb_raw * fb_raw).sum(dim=-1, keepdim=True) + 1e-16)

    u_n2 = (u_e_tan * u_e_tan).sum(dim=-1, keepdim=True)
    blend = torch.exp(-u_n2 / (eps_u * eps_u))
    v1 = u_e_tan + eps_u * blend * f_hat
    s1_hat = v1 / torch.sqrt((v1 * v1).sum(dim=-1, keepdim=True) + 1e-16)
    t2_hat = torch.cross(normals, s1_hat, dim=-1)
    t2_hat = t2_hat / torch.sqrt((t2_hat * t2_hat).sum(dim=-1, keepdim=True) + 1e-16)
    return s1_hat, t2_hat


def _curvature_v3_k3(
    centers: torch.Tensor,
    normals: torch.Tensor,
    neighbors: torch.Tensor,
    neighbor_mask: torch.Tensor,
    ref_length: torch.Tensor,
    s1_hat: torch.Tensor | None = None,
    t2_hat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crease-decoupled mean curvature, mesh-invariant dihedral indicator, and directional anisotropy."""
    is_mir = _mirror_self_edge_mask(neighbors, neighbor_mask)
    nbr_centers = _reflect_y_on_mask(_gather_neighbors(centers, neighbors), is_mir)
    nbr_normals = _reflect_y_on_mask(_gather_neighbors(normals, neighbors), is_mir)
    inv_l = (1.0 / ref_length.clamp_min(1e-12))[:, None, None, None]
    d_vec = (nbr_centers - centers.unsqueeze(2)) * inv_l  # [B, N, 3, 3]
    dn = nbr_normals - normals.unsqueeze(2)
    n_dot = (normals.unsqueeze(2) * nbr_normals).sum(dim=-1)  # [B, N, 3]

    mask_f = neighbor_mask.to(dtype=centers.dtype)
    cos_pos = n_dot.clamp_min(0.0)
    w_smooth = mask_f * (cos_pos * cos_pos)
    denom = w_smooth.sum(dim=-1).clamp_min(1e-6)
    d2 = (d_vec * d_vec).sum(dim=-1) + 1e-5
    signed_k = ((dn * d_vec).sum(dim=-1) / d2 * w_smooth).sum(dim=-1) / denom
    kappa_h = torch.asinh(signed_k)

    # Mesh-size-invariant dihedral crease indicator in [0, 2] (0=flat, 1=90 deg rim, 2=sharp TE).
    crease_raw = (1.0 - n_dot).clamp_min(0.0)
    crease_logits = torch.where(neighbor_mask, crease_raw / 0.1, torch.full_like(crease_raw, -1e9))
    has_nbr = neighbor_mask.any(dim=-1, keepdim=True)
    w_cr = torch.softmax(crease_logits, dim=-1)
    psi_crease = torch.where(has_nbr.squeeze(-1), (w_cr * crease_raw * mask_f).sum(dim=-1), torch.zeros_like(kappa_h))

    if s1_hat is None or t2_hat is None:
        return kappa_h, psi_crease, torch.zeros_like(kappa_h)

    ds1 = (d_vec * s1_hat.unsqueeze(2)).sum(dim=-1)
    ds2 = (d_vec * t2_hat.unsqueeze(2)).sum(dim=-1)
    dn1 = (dn * s1_hat.unsqueeze(2)).sum(dim=-1)
    dn2 = (dn * t2_hat.unsqueeze(2)).sum(dim=-1)
    k_s1 = (w_smooth * ds1 * dn1).sum(dim=-1) / ((w_smooth * ds1 * ds1).sum(dim=-1) + 1e-5)
    k_s2 = (w_smooth * ds2 * dn2).sum(dim=-1) / ((w_smooth * ds2 * ds2).sum(dim=-1) + 1e-5)
    kappa_aniso = torch.asinh(0.5 * (k_s1 - k_s2))
    return kappa_h, psi_crease, kappa_aniso


def _local_curvature_k3(
    centers: torch.Tensor,
    normals: torch.Tensor,
    neighbors: torch.Tensor,
    neighbor_mask: torch.Tensor,
    ref_length: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translation- and scale-invariant mean signed & unsigned normal curvature proxies."""
    is_mir = _mirror_self_edge_mask(neighbors, neighbor_mask)
    nbr_centers = _reflect_y_on_mask(_gather_neighbors(centers, neighbors), is_mir)
    nbr_normals = _reflect_y_on_mask(_gather_neighbors(normals, neighbors), is_mir)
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


def attach_actuator_disk_fields(
    geom: SurfaceGeometry,
    disks,
    alpha_deg: float | torch.Tensor,
    *,
    inflows=None,
    param_overrides=None,
    triangles: torch.Tensor | None = None,
) -> SurfaceGeometry:
    """Attach differentiable Conway (1995) ``(disk_vel, disk_dcp0)`` fields to ``geom`` (for ``features_v5``).

    Accepts either a shared sequence of ``ActuatorDisk``/mapping specs applied to every batch
    entry or a per-batch sequence of length ``B``. Evaluates strictly in FP64 so autograd
    flows cleanly w.r.t. ``geom.centers``, ``alpha_deg``, and ``param_overrides``.
    """
    from collections.abc import Mapping, Sequence
    from ..actuator_disk import ActuatorDisk, coerce_disks, disk_wall_field, evaluate_disk_field

    batch, n_faces, _ = geom.centers.shape
    dtype, device = geom.centers.dtype, geom.centers.device
    if triangles is not None and triangles.shape != (batch, n_faces, 3, 3):
        raise ValueError("Expected physical triangles [B, N, 3, 3]")
    alpha_b = _as_batch_1d(alpha_deg, batch, dtype=torch.float64, device=device)

    is_per_batch = (
        isinstance(disks, Sequence)
        and not isinstance(disks, (str, bytes, Mapping, ActuatorDisk))
        and len(disks) == batch
        and (
            batch == 0
            or isinstance(disks[0], (list, tuple))
            and (len(disks[0]) == 0 or isinstance(disks[0][0], (ActuatorDisk, Mapping)))
        )
    )
    if is_per_batch:
        batch_disks = [coerce_disks(d_b) for d_b in disks]
    else:
        shared = coerce_disks(disks)
        batch_disks = [shared for _ in range(batch)]

    if all(len(d_b) == 0 for d_b in batch_disks):
        return replace(geom, disk_vel=None, disk_dcp0=None)

    vel_list: list[torch.Tensor] = []
    dcp0_list: list[torch.Tensor] = []
    for b in range(batch):
        d_b = batch_disks[b]
        if not d_b:
            vel_list.append(torch.zeros((n_faces, 3), dtype=torch.float64, device=device))
            dcp0_list.append(torch.zeros((n_faces,), dtype=torch.float64, device=device))
            continue
        rad_b = torch.deg2rad(alpha_b[b])
        u_inf_b = torch.stack((torch.cos(rad_b), rad_b.new_zeros(()), torch.sin(rad_b)))
        is_half_b = bool(geom.symmetry_factor is not None and float(geom.symmetry_factor[b].item()) > 1.5)
        inf_b = inflows[b] if (inflows is not None and is_per_batch) else inflows
        ov_b = param_overrides[b] if (param_overrides is not None and is_per_batch) else param_overrides
        evaluate = evaluate_disk_field if triangles is None else disk_wall_field
        v_b, dp_b = evaluate(
            d_b,
            (geom.centers[b] if triangles is None else triangles[b]).to(device=device, dtype=torch.float64),
            u_inf_b,
            symmetry=is_half_b,
            inflows=inf_b,
            param_overrides=ov_b,
        )
        vel_list.append(v_b)
        dcp0_list.append(dp_b)

    valid_2d = geom.valid.to(dtype=dtype, device=device)
    disk_vel = torch.stack(vel_list, dim=0).to(dtype=dtype, device=device) * valid_2d.unsqueeze(-1)
    disk_dcp0 = torch.stack(dcp0_list, dim=0).to(dtype=dtype, device=device) * valid_2d
    return replace(geom, disk_vel=disk_vel, disk_dcp0=disk_dcp0)


def _derive_conway_disk_features_v5(
    geom: SurfaceGeometry,
    st: dict[str, torch.Tensor],
    valid_f: torch.Tensor,
) -> torch.Tensor:
    """Compute 4 intrinsic mirror-symmetric Conway actuator-disk channels ``[B, N, 4]`` for ``features_v5``.

    Channels (zero-exact when no disks are active, zero collinearity with ``v4`` phys channels):
      0. ``asinh((v_disk · n) / 0.10)`` — normal transpiration velocity
      1. ``asinh((v_disk · e_s) / 0.15)`` — streamwise blowing velocity
      2. ``asinh(((v_disk · e_t) * outboard) / 0.10)`` — mirror-symmetric crossflow swirl
      3. ``asinh(dCp0_disk / 0.25)`` — Bernoulli slipstream total-pressure jump
    """
    bsz, n_faces, _ = geom.centers.shape
    dtype, device = geom.centers.dtype, geom.centers.device
    if geom.disk_vel is None and geom.disk_dcp0 is None:
        return geom.centers.new_zeros((bsz, n_faces, 4))

    vd = (
        geom.disk_vel.to(dtype=dtype, device=device)
        if geom.disk_vel is not None
        else torch.zeros((bsz, n_faces, 3), dtype=dtype, device=device)
    )
    dcp0 = (
        geom.disk_dcp0.to(dtype=dtype, device=device)
        if geom.disk_dcp0 is not None
        else torch.zeros((bsz, n_faces), dtype=dtype, device=device)
    )
    u_inf = st["u_inf"]
    u_tan = u_inf[:, None, :] - (u_inf[:, None, :] * geom.normals).sum(dim=-1, keepdim=True) * geom.normals
    e_s = u_tan / torch.sqrt((u_tan * u_tan).sum(dim=-1, keepdim=True) + 1e-6)
    e_t = torch.cross(geom.normals, e_s, dim=-1)

    w_area = geom.areas * valid_f
    area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)
    y_rel = st["y_rel"]
    y_half = torch.sqrt(((w_area * y_rel.square()).sum(dim=1, keepdim=True) / area_sum) + 1e-6) * 2.0
    outboard = torch.tanh(y_rel / (0.05 * y_half).clamp_min(1e-4))

    v_n = torch.asinh((vd * geom.normals).sum(dim=-1) / 0.10)
    v_s = torch.asinh((vd * e_s).sum(dim=-1) / 0.15)
    v_t = torch.asinh(((vd * e_t).sum(dim=-1) * outboard) / 0.10)
    dp0_f = torch.asinh(dcp0 / 0.25)
    return torch.stack((v_n, v_s, v_t, dp0_f), dim=-1) * valid_f.unsqueeze(-1)


def build_geometry_features(
    geom: SurfaceGeometry,
    alpha_deg: float | torch.Tensor,
    mach: float | torch.Tensor,
    reynolds: float | torch.Tensor,
    *,
    feature_version: str = "v5",
    return_section_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
    """Pure physical geometry features, global condition, ``s_tilde``, and ``re_x`` (v5 only)."""
    feature_dims(feature_version)
    batch = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    alpha_b = _as_batch_1d(alpha_deg, batch, dtype=dtype, device=device)
    mach_b = _as_batch_1d(mach, batch, dtype=dtype, device=device)
    re_b = _as_batch_1d(reynolds, batch, dtype=dtype, device=device)
    rad = torch.deg2rad(alpha_b)
    valid_f = geom.valid.to(dtype=dtype)

    st = _spanwise_section_stats_v3(
        geom.centers, geom.areas, geom.valid, alpha_b, geom.ref_length,
        normals=geom.normals,
        component_id=geom.component_id,
        symmetry_factor=geom.symmetry_factor,
        neighbors=geom.neighbors,
        neighbor_mask=geom.neighbor_mask,
    )
    kappa_h, psi_crease, _ = _curvature_v3_k3(
        geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length
    )
    feat_parts = [
        st["dx_mid"].unsqueeze(-1),         # 1 (whole-config mid-chord longitudinal offset)
        st["y_rel"].unsqueeze(-1),          # 1
        st["z_mid"].unsqueeze(-1),          # 1 (camber-plane height, orthogonal to n_z)
        geom.normals,                       # 3
        st["xi_hat"].unsqueeze(-1),         # 1
        torch.log(st["c_loc"]).unsqueeze(-1),  # 1
        st["tc_loc"].unsqueeze(-1),         # 1
        st["cos_lam_le"].unsqueeze(-1),     # 1
        kappa_h.unsqueeze(-1),              # 1 (crease-decoupled mean curvature)
        psi_crease.unsqueeze(-1),           # 1 (mesh-size-invariant dihedral indicator)
        _derive_conway_disk_features_v5(geom, st, valid_f),  # +4 Conway disk channels (12..15)
        st["xi_glob"].unsqueeze(-1),        # 16: whole-config streamwise wind-axis position
        st["eta_glob"].unsqueeze(-1),       # 17: whole-config spanwise position
        st["zeta_glob"].unsqueeze(-1),      # 18: whole-config vertical wind-axis position
        st["zeta_rel_layer"].unsqueeze(-1), # 19: signed relative layer offset within local thickness envelope
    ]
    geom_feat = torch.cat(feat_parts, dim=-1) * valid_f.unsqueeze(-1)
    # Zero sideslip slot: strictly (sin alpha, Mach, log10(Re) - 6.5).
    global_cond = torch.stack((torch.sin(rad), mach_b, torch.log10(re_b.clamp_min(1.0)) - 6.5), dim=-1)
    s_tilde = F.softplus((st["xi"] - st["xi_le"]) / 0.01) * 0.01 + 1e-3
    s_tilde = s_tilde * valid_f + 1e-3 * (1.0 - valid_f)
    re_x = re_b[:, None] * s_tilde
    if return_section_stats:
        return geom_feat, global_cond, s_tilde, re_x, st
    return geom_feat, global_cond, s_tilde, re_x


def build_derived_features(
    geom: SurfaceGeometry,
    outlet: PanelOutlet,
    alpha_deg: float | torch.Tensor,
    mach: float | torch.Tensor,
    reynolds: float | torch.Tensor,
    *,
    precomputed_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    section_stats: dict[str, torch.Tensor] | None = None,
    feature_version: str = "v5",
) -> DerivedPanelFeatures:
    """Derive all dimensionless physics features identically from Exact or Fast 5ch PanelOutlet (v5 only)."""
    feature_dims(feature_version)
    batch = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    alpha_b = _as_batch_1d(alpha_deg, batch, dtype=dtype, device=device)
    mach_b = _as_batch_1d(mach, batch, dtype=dtype, device=device)
    re_b = _as_batch_1d(reynolds, batch, dtype=dtype, device=device)
    fv = "v5"

    st_reuse = section_stats
    if precomputed_geom is None:
        if st_reuse is None:
            geom_feat, global_cond, _, re_x, st_reuse = build_geometry_features(
                geom, alpha_deg, mach, reynolds, feature_version=fv, return_section_stats=True
            )
        else:
            geom_feat, global_cond, _, re_x = build_geometry_features(
                geom, alpha_deg, mach, reynolds, feature_version=fv
            )
    else:
        geom_feat, global_cond, _, re_x = precomputed_geom
    valid_f = geom.valid.to(dtype=dtype)

    # Strictly tangential u_e.
    u_e_tan = outlet.u_e - (outlet.u_e * geom.normals).sum(dim=-1, keepdim=True) * geom.normals
    u_mag = torch.sqrt((u_e_tan * u_e_tan).sum(dim=-1) + 1e-8)

    grad_cp = surface_gradient_k3(
        outlet.cp, geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length
    )
    cp_for_mach = (
        outlet.cp - geom.disk_dcp0.to(dtype=dtype, device=device)
        if geom.disk_dcp0 is not None
        else outlet.cp
    )
    m_loc = local_isentropic_mach(cp_for_mach, mach_b)
    max_local_mach = m_loc.masked_fill(~geom.valid, 0.0).max(dim=1).values

    if True:
        st = (
            st_reuse
            if st_reuse is not None
            else _spanwise_section_stats_v3(
                geom.centers, geom.areas, geom.valid, alpha_b, geom.ref_length,
                normals=geom.normals,
                component_id=geom.component_id,
                symmetry_factor=geom.symmetry_factor,
                neighbors=geom.neighbors,
                neighbor_mask=geom.neighbor_mask,
            )
        )
        s1_hat, t2_hat = _drela_tangent_frame(u_e_tan, geom.normals, st["u_inf"])
        _, _, kappa_aniso = _curvature_v3_k3(
            geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length,
            s1_hat=s1_hat, t2_hat=t2_hat,
        )
        # Mirror-symmetric outboard crossflow sign factor (dimensionless y_rel).
        w_area = geom.areas * valid_f
        area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)
        y_rel = st["y_rel"]
        y_half = torch.sqrt(((w_area * y_rel.square()).sum(dim=1, keepdim=True) / area_sum) + 1e-6) * 2.0
        outboard = torch.tanh(y_rel / (0.05 * y_half).clamp_min(1e-4))
        y_mean = torch.zeros_like(area_sum)

        u_e_out = (u_e_tan[..., 1] / torch.sqrt((u_e_tan * u_e_tan).sum(dim=-1) + 1e-6)) * outboard
        dcp_s1 = (grad_cp * s1_hat).sum(dim=-1)
        dcp_t2 = (grad_cp * t2_hat).sum(dim=-1) * outboard

        # Component-partitioned stagnation-attachment running length Re_s & same-skin suction-peak recovery.
        span_bins = 24
        b_ctrs = torch.linspace(-0.5, 0.5, span_bins, dtype=dtype, device=device).view(1, 1, span_bins)
        bin_w_all = torch.softmax(-(st["eta"].unsqueeze(-1) - b_ctrs).square() / (2.0 * 0.08 * 0.08), dim=-1)
        skin_n_all = st["skin_normal"] if "skin_normal" in st else geom.normals[..., 2]
        w_up_all = torch.sigmoid(skin_n_all / 0.15)
        w_lo_all = 1.0 - w_up_all
        stag_score_all = (outlet.cp - 2.0 * st["xi_hat"]) / 0.25
        pk_sc_all = u_mag / 0.15
        y_all = geom.centers[..., 1]
        mir_all = (
            _mirror_self_edge_mask(geom.neighbors, geom.neighbor_mask).any(dim=-1)
            if (geom.neighbors is not None and geom.neighbor_mask is not None)
            else None
        )

        def _stag_peak_subset(sub_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sv_f = sub_valid.to(dtype=dtype)
            wa_sub = geom.areas * sv_f
            has_any_s = sub_valid.any(dim=1, keepdim=True)
            if geom.symmetry_factor is not None:
                is_vert_s = (
                    ((st["is_vert"] * sv_f).sum(dim=1, keepdim=True) / sv_f.sum(dim=1, keepdim=True).clamp_min(1.0)) > 0.5
                    if "is_vert" in st
                    else torch.zeros((batch, 1), dtype=torch.bool, device=device)
                )
                if mir_all is not None:
                    touches_y0 = (mir_all & sub_valid).any(dim=1, keepdim=True)
                else:
                    y_min_sub = y_all.masked_fill(~sub_valid, 1e9).min(dim=1, keepdim=True).values
                    touches_y0 = y_min_sub <= 0.12 * geom.ref_length[:, None]
                crosses_s = ((geom.symmetry_factor > 1.5)[:, None]) & (~is_vert_s) & has_any_s & touches_y0
                bw_agg = torch.where(crosses_s.unsqueeze(-1), bin_w_all + bin_w_all.flip(-1), bin_w_all)
            else:
                bw_agg = bin_w_all

            stag_sc = stag_score_all.masked_fill(~sub_valid, -1e9)
            stag_max = torch.where(has_any_s, stag_sc.max(dim=1, keepdim=True).values, torch.zeros_like(y_mean))
            w_stag = torch.exp((stag_sc - stag_max).clamp(min=-60.0, max=60.0)) * wa_sub
            xi_stag_b = torch.einsum("bnm,bn->bm", bw_agg, w_stag * st["xi"]) / torch.einsum("bnm,bn->bm", bw_agg, w_stag).clamp_min(1e-30)
            xi_stag_s = torch.einsum("bnm,bm->bn", bin_w_all, xi_stag_b)

            u_peak_parts = []
            xi_m_parts = []
            for sk_w in (w_up_all, w_lo_all):
                wa_s = wa_sub * sk_w
                pk_sc = pk_sc_all.masked_fill(~sub_valid, -1e9)
                pk_m = torch.where(has_any_s, pk_sc.max(dim=1, keepdim=True).values, torch.zeros_like(y_mean))
                ew = torch.exp((pk_sc - pk_m).clamp(min=-60.0, max=60.0)) * wa_s
                ew_den = torch.einsum("bnm,bn->bm", bw_agg, ew).clamp_min(1e-30)
                u_pk_b = torch.einsum("bnm,bn->bm", bw_agg, ew * u_mag) / ew_den
                xm_b = torch.einsum("bnm,bn->bm", bw_agg, ew * st["xi_hat"]) / ew_den
                u_peak_parts.append(torch.einsum("bnm,bm->bn", bin_w_all, u_pk_b))
                xi_m_parts.append(torch.einsum("bnm,bm->bn", bin_w_all, xm_b))
            u_peak_s = w_up_all * u_peak_parts[0] + w_lo_all * u_peak_parts[1]
            xi_m_s = w_up_all * xi_m_parts[0] + w_lo_all * xi_m_parts[1]
            return xi_stag_s, u_peak_s, xi_m_s

        if geom.component_id is None:
            xi_stag_f, u_peak, xi_m = _stag_peak_subset(geom.valid)
        else:
            uniq_cids_p = torch.unique(geom.component_id[geom.valid]).tolist() if bool(geom.valid.any()) else []
            if len(uniq_cids_p) <= 1:
                xi_stag_f, u_peak, xi_m = _stag_peak_subset(geom.valid)
            else:
                xi_stag_f = torch.zeros_like(st["xi"])
                u_peak = torch.zeros_like(u_mag)
                xi_m = torch.zeros_like(st["xi_hat"])
                for cid in uniq_cids_p:
                    cmask = geom.valid & (geom.component_id == int(cid))
                    xs_c, up_c, xm_c = _stag_peak_subset(cmask)
                    xi_stag_f = torch.where(cmask, xs_c, xi_stag_f)
                    u_peak = torch.where(cmask, up_c, u_peak)
                    xi_m = torch.where(cmask, xm_c, xi_m)

        s_attach = torch.sqrt((st["xi"] - xi_stag_f).square() + 0.01 * 0.01) + 1e-3
        re_s = re_b[:, None] * s_attach

        down_gate = torch.sigmoid((st["xi_hat"] - xi_m) / 0.05)
        cp_rec_raw = 1.0 - (u_mag * u_mag) / (u_peak * u_peak + 1e-4)
        cp_rec_lo = F.softplus(cp_rec_raw / 0.05) * 0.05
        cp_rec = (1.0 - F.softplus((1.0 - cp_rec_lo) / 0.05) * 0.05) * down_gate

        dxi_rec = F.softplus((st["xi_hat"] - xi_m) / 0.03) * 0.03 + 1e-3
        g_adv = F.softplus(dcp_s1 / 0.25) * 0.25
        re_factor = torch.pow((re_s * 1e-6).clamp_min(1e-3), -0.1)
        stratford = cp_rec * torch.sqrt(dxi_rec * g_adv + 1e-8) * re_factor

        cf_base = flat_plate_cf_base(u_e_tan, geom.normals, re_s) * valid_f.unsqueeze(-1)
        psi_sonic = F.softplus((m_loc - 0.55) / 0.08) * 0.08
        xi_stag_raw = (xi_stag_f - st["xi_le"]) / st["c_loc"]
        xi_stag_hat = 0.5 + 0.7 * torch.tanh((xi_stag_raw - 0.5) / 0.7)
        phys_feat = torch.stack(
            (
                torch.asinh(outlet.cp),                      # 1
                u_e_out,                                     # 2 mirror-symmetric crossflow ratio
                torch.asinh(dcp_s1),                         # 3 streamwise dCp/ds1
                torch.asinh(dcp_t2),                         # 4 mirror-symmetric crossflow dCp/dt2
                psi_sonic,                                   # 5 supercritical compressibility ramp (orthogonal to Mach)
                xi_stag_hat,                                 # 6 smooth dimensionless attachment-line shift
                cp_rec,                                      # 7 canonical pressure recovery factor
                torch.asinh(stratford / 0.35),               # 8 Stratford separation index
                kappa_aniso,                                 # 9 curvature anisotropy (orthogonal to kappa_H)
            ),
            dim=-1,
        )
        phys_feat = phys_feat * valid_f.unsqueeze(-1)
        w_area_g = (geom.areas * valid_f).clamp_min(0.0)
        a_tot_g = w_area_g.sum(dim=1, keepdim=True).clamp_min(1e-12)
        if outlet.phi is not None:
            phi_raw = outlet.phi.to(dtype=dtype, device=device) * valid_f
            phi_mean = (phi_raw * w_area_g).sum(dim=1, keepdim=True) / a_tot_g
            phi_out = (phi_raw - phi_mean) * valid_f
        else:
            phi_out = torch.zeros_like(outlet.cp)
        v4_extra = _derive_wake_causal_features_v4(
            geom, phi_out, s1_hat, st, valid_f
        )
        phys_feat = torch.cat((phys_feat, v4_extra), dim=-1) * valid_f.unsqueeze(-1)
        return DerivedPanelFeatures(
            geom_features=geom_feat,
            phys_features=phys_feat,
            global_cond=global_cond,
            cp_panel=outlet.cp * valid_f,
            u_e_tan=u_e_tan * valid_f.unsqueeze(-1),
            grad_cp=grad_cp * valid_f.unsqueeze(-1),
            m_loc=m_loc * valid_f,
            re_x=re_s,
            cf_base=cf_base,
            max_local_mach=max_local_mach,
            s1_hat=s1_hat * valid_f.unsqueeze(-1),
            t2_hat=t2_hat * valid_f.unsqueeze(-1),
            phi_panel=phi_out,
            feature_version=fv,
        )


def _rosenhead_ray_vel(
    pts: torch.Tensor,       # [B, Q, 3] normalized by L_ref
    origins: torch.Tensor,   # [B, R, 3] normalized by L_ref
    dirs: torch.Tensor,      # [B, R, 3] unit vectors
    gamma: torch.Tensor,     # [B, R] dimensionless Gamma / (U_inf * L_ref)
    core: torch.Tensor,      # [B, R] dimensionless core radius r_c / L_ref
    *,
    chunk: int = 512,
) -> torch.Tensor:
    """Batched C^inf regularized Rosenhead-Moore semi-infinite vortex-ray Biot-Savart velocity."""
    bsz, n_q, _ = pts.shape
    out = pts.new_zeros((bsz, n_q, 3))
    if n_q == 0 or origins.shape[1] == 0:
        return out
    c2 = (core * core).clamp_min(1e-8).unsqueeze(1)  # [B, 1, R]
    inv_4pi = 1.0 / (4.0 * math.pi)
    d_exp = dirs.unsqueeze(1)     # [B, 1, R, 3]
    g_exp = gamma.unsqueeze(1)    # [B, 1, R]
    for s0 in range(0, n_q, chunk):
        s1 = min(n_q, s0 + chunk)
        r = pts[:, s0:s1, None, :] - origins.unsqueeze(1)  # [B, C, R, 3]
        z = (r * d_exp).sum(dim=-1)                        # [B, C, R]
        r_perp = r - z.unsqueeze(-1) * d_exp
        r2_perp = (r_perp * r_perp).sum(dim=-1)
        denom = r2_perp + c2
        r_mag = torch.sqrt(r2_perp + z * z + c2)
        factor = (inv_4pi * g_exp) * (1.0 + z / r_mag) / denom
        out[:, s0:s1] = (torch.cross(d_exp.expand_as(r_perp), r_perp, dim=-1) * factor.unsqueeze(-1)).sum(dim=2)
    return out


def trailing_edge_jump(geom: SurfaceGeometry, phi: torch.Tensor) -> torch.Tensor:
    """Estimate one potential jump per station from its incident edge traces."""
    top, bot, valid = geom.te_top_face, geom.te_bot_face, geom.te_valid
    if top is None or bot is None or valid is None:
        raise ValueError("Missing trailing-edge face pairs")
    if top.shape != bot.shape or top.shape[:2] != valid.shape or top.ndim not in (2, 3):
        raise ValueError("Inconsistent trailing-edge face pairs")

    def sample(indices):
        return phi.gather(1, indices.flatten(1)).reshape_as(indices)

    jump = sample(top) - sample(bot)
    if jump.ndim == 3:
        jump = jump.mean(dim=-1)
    return jump.masked_fill(~valid, 0.)


def _derive_wake_causal_features_v4(
    geom: SurfaceGeometry,
    phi_panel: torch.Tensor,
    s1_hat: torch.Tensor,
    st: dict[str, torch.Tensor],
    valid_f: torch.Tensor,
) -> torch.Tensor:
    """Compute the 6 concise causal wake & streamline features appended in ``features_v5``.

    Channels returned ``[B, N, 6]`` (phys indices 9..14):
      0. ``asinh(phi_panel)`` — dimensionless zero-mean perturbation potential
      1. ``asinh(w_wake_cross_n / 0.10)`` — normal wash from OTHER components' fixed wakes (0 on single wing)
      2. ``asinh(du_wake_deflect_n / 0.05)`` — 1-step ballistic free-wake normal-wash increment (all lifting geoms)
      3. ``asinh(0.25 * L_ref * div_s(s1_hat))`` — Drela IBL3 streamline convergence/divergence
      4. ``asinh(uhlman_acc / 0.08)`` — Uhlman rotational Bernoulli total-head jump along deflected cross-wake corridor (0 on single wing)
      5. ``asinh(wake_q_acc / 0.25)`` — Schlichting viscous wake dynamic-pressure deficit shadow along deflected cross-wake corridor (0 on single wing)
    """
    bsz, n_faces, _ = geom.centers.shape
    dtype, device = geom.centers.dtype, geom.centers.device
    inv_l = 1.0 / geom.ref_length.clamp_min(1e-12)
    x_norm = geom.centers * inv_l[:, None, None]

    # 0. Perturbation potential
    phi_f = torch.asinh(phi_panel)

    # 3. Streamline surface divergence div_s(s1_hat) = d_x s1_x + d_y s1_y + d_z s1_z (y-mirror odd for s1_y)
    gsx = surface_gradient_k3(s1_hat[..., 0], geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length)
    gsy = surface_gradient_k3(s1_hat[..., 1], geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length, mirror_sign=-1.0)
    gsz = surface_gradient_k3(s1_hat[..., 2], geom.centers, geom.normals, geom.neighbors, geom.neighbor_mask, geom.ref_length)
    div_s1 = torch.asinh(0.25 * (gsx[..., 0] + gsy[..., 1] + gsz[..., 2]))

    w_cross_n = torch.zeros((bsz, n_faces), dtype=dtype, device=device)
    du_defl_n = torch.zeros((bsz, n_faces), dtype=dtype, device=device)
    psi_uhlman = torch.zeros((bsz, n_faces), dtype=dtype, device=device)
    psi_wake_q = torch.zeros((bsz, n_faces), dtype=dtype, device=device)

    has_te = (
        geom.te_top_face is not None
        and geom.te_bot_face is not None
        and geom.te_pos_a is not None
        and geom.te_pos_b is not None
        and geom.te_comp_id is not None
        and geom.te_valid is not None
        and geom.te_valid.shape[1] > 0
        and bool(geom.te_valid.any())
    )
    if has_te:
        te_v = geom.te_valid.to(dtype=torch.bool, device=device)
        te_v_f = te_v.to(dtype=dtype)
        gamma_te = trailing_edge_jump(geom, phi_panel)

        pos_a = geom.te_pos_a.to(dtype=dtype, device=device) * inv_l[:, None, None]
        pos_b = geom.te_pos_b.to(dtype=dtype, device=device) * inv_l[:, None, None]
        pos_m = 0.5 * (pos_a + pos_b)
        te_cid = geom.te_comp_id.to(dtype=torch.long, device=device)
        seg_w = torch.sqrt(((pos_b - pos_a) * (pos_b - pos_a)).sum(dim=-1) + 1e-8) * te_v_f
        u_inf = st["u_inf"]  # [B, 3]
        f_cid = geom.component_id if geom.component_id is not None else torch.zeros((bsz, n_faces), dtype=torch.long, device=device)
        sym_half = (geom.symmetry_factor > 1.5) if geom.symmetry_factor is not None else torch.zeros((bsz,), dtype=torch.bool, device=device)
        mir_sgn = torch.tensor([1.0, -1.0, 1.0], dtype=dtype, device=device)

        # 1-2. 1-step ballistic free-wake shift (self+cross on ALL lifting geometries),
        #      plus cross-component fixed wake normal wash (0 on single wing).
        for b in range(bsz):
            if not bool(te_v[b].any()):
                continue
            te_mask_all = te_v[b]
            pa_b = pos_a[b, te_mask_all]
            pb_b = pos_b[b, te_mask_all]
            pm_b = pos_m[b, te_mask_all]
            gt_b = gamma_te[b, te_mask_all]
            cid_b = te_cid[b, te_mask_all]
            sw_b = seg_w[b, te_mask_all]
            u_b = u_inf[b]
            n_te = pa_b.shape[0]
            if n_te == 0:
                continue

            if bool(sym_half[b].item()):
                # Restore y=0-straddling strips clamped by extract_mesh_wake_seam_meta into a single
                # full-span symmetric strip [pb*mir, pb] (avoiding halved rc_b and off-centerline probing),
                # and mirror off-centerline strips [pa, pb] once as [pb*mir, pa*mir].
                on_a0 = (pa_b[:, 1].abs() <= 1e-6) & (pb_b[:, 1].abs() > 1e-6)
                on_b0 = (pb_b[:, 1].abs() <= 1e-6) & (pa_b[:, 1].abs() > 1e-6)
                pa_pos = torch.where(on_a0.unsqueeze(-1), pb_b * mir_sgn, pa_b)
                pb_pos = torch.where(on_b0.unsqueeze(-1), pa_b * mir_sgn, pb_b)
                off = ~(on_a0 | on_b0)
                if bool(off.any()):
                    pa_full = torch.cat((pa_pos, pb_b[off] * mir_sgn), dim=0)
                    pb_full = torch.cat((pb_pos, pa_b[off] * mir_sgn), dim=0)
                    gt_full = torch.cat((gt_b, gt_b[off]), dim=0)
                    cid_full = torch.cat((cid_b, cid_b[off]), dim=0)
                else:
                    pa_full, pb_full, gt_full, cid_full = pa_pos, pb_pos, gt_b, cid_b
            else:
                pa_full, pb_full, gt_full, cid_full = pa_b, pb_b, gt_b, cid_b

            pm_full = 0.5 * (pa_full + pb_full)
            sw_full = torch.sqrt(((pb_full - pa_full) * (pb_full - pa_full)).sum(dim=-1) + 1e-8)
            n_te_full = pa_full.shape[0]

            # Regularized vortex core scaled smoothly by local TE strip width and ref_length
            rc_full = (0.04 + 0.65 * sw_full).clamp(min=0.04, max=0.20)
            # Assemble trailing rays from every strip endpoint (+gamma at b, -gamma at a)
            o_all = torch.cat((pb_full, pa_full), dim=0)     # [2M, 3]
            g_all = torch.cat((gt_full, -gt_full), dim=0)    # [2M]
            r_all = torch.cat((rc_full, rc_full), dim=0)
            cid_all = torch.cat((cid_full, cid_full), dim=0)
            df_all = u_b.unsqueeze(0).expand(2 * n_te_full, 3)

            probe_pts = pm_full + 0.35 * u_b.unsqueeze(0)
            v_ind_probe = _rosenhead_ray_vel(
                probe_pts.unsqueeze(0), o_all.unsqueeze(0), df_all.unsqueeze(0),
                g_all.unsqueeze(0), (r_all * 1.5).unsqueeze(0),
            )[0]
            v_raw_m = u_b.unsqueeze(0) + v_ind_probe
            # Clamp stream direction smoothly so ballistic rays always convect downstream
            v_x = F.softplus((v_raw_m[:, 0] - 0.35) / 0.15) * 0.15 + 0.35
            v_def = torch.stack((v_x, v_raw_m[:, 1], v_raw_m[:, 2]), dim=-1)
            d_def_m = v_def / torch.sqrt((v_def * v_def).sum(dim=-1, keepdim=True) + 1e-8)
            dd_all = torch.cat((d_def_m, d_def_m), dim=0)

            # Self+cross 1-step ballistic free-wake normal-wash increment (active on ALL geometries)
            all_valid_m = geom.valid[b]
            if bool(all_valid_m.any()):
                pts_all = x_norm[b, all_valid_m].unsqueeze(0)
                nrm_all = geom.normals[b, all_valid_m]
                r_sc_all = (r_all * 1.25).unsqueeze(0)
                v_fix_all = _rosenhead_ray_vel(
                    pts_all, o_all.unsqueeze(0), df_all.unsqueeze(0), g_all.unsqueeze(0), r_sc_all
                )[0]
                v_def_all = _rosenhead_ray_vel(
                    pts_all, o_all.unsqueeze(0), dd_all.unsqueeze(0), g_all.unsqueeze(0), r_sc_all
                )[0]
                du_defl_n[b, all_valid_m] = torch.asinh((((v_def_all - v_fix_all) * nrm_all).sum(dim=-1)) / 0.05)

            unique_te_cids = torch.unique(cid_all)
            if unique_te_cids.numel() <= 1:
                continue

            # Determine if geom.component_id cleanly partitions the distinct lifting-surface wakes
            # (e.g. disconnected multi-wing meshes where each TE surface maps to a disjoint set of face_cids).
            te_top_b = geom.te_top_face[b, te_mask_all]
            te_bot_b = geom.te_bot_face[b, te_mask_all]
            surf_f_sets: dict[int, set[int]] = {}
            disjoint_comp_partition = True
            for u_tc in unique_te_cids.tolist():
                m_tc = cid_b == int(u_tc)
                if not bool(m_tc.any()):
                    disjoint_comp_partition = False
                    break
                f_ids_tc = torch.cat((te_top_b[m_tc].reshape(-1), te_bot_b[m_tc].reshape(-1)), dim=0)
                c_vals = set(int(v) for v in torch.unique(f_cid[b, f_ids_tc]).tolist())
                if len(c_vals) != 1 or any(bool(c_vals & prev_s) for prev_s in surf_f_sets.values()):
                    disjoint_comp_partition = False
                    break
                surf_f_sets[int(u_tc)] = c_vals
            if disjoint_comp_partition:
                all_f_cids = set(int(v) for v in torch.unique(f_cid[b][all_valid_m]).tolist())
                if set().union(*surf_f_sets.values()) != all_f_cids:
                    disjoint_comp_partition = False

            if disjoint_comp_partition:
                face_cids = torch.unique(f_cid[b][all_valid_m])
                for t_cid_t in face_cids.tolist():
                    owner_te = [tc for tc, cset in surf_f_sets.items() if int(t_cid_t) in cset]
                    f_mask = geom.valid[b] & (f_cid[b] == t_cid_t)
                    other_r = (cid_all != owner_te[0]) if len(owner_te) == 1 else torch.ones_like(cid_all, dtype=torch.bool)
                    if not bool(f_mask.any()) or not bool(other_r.any()):
                        continue
                    pts_f = x_norm[b, f_mask].unsqueeze(0)   # [1, Q, 3]
                    nrm_f = geom.normals[b, f_mask]          # [Q, 3]
                    v_fix = _rosenhead_ray_vel(
                        pts_f,
                        o_all[other_r].unsqueeze(0),
                        df_all[other_r].unsqueeze(0),
                        g_all[other_r].unsqueeze(0),
                        r_all[other_r].unsqueeze(0),
                    )[0]
                    w_cross_n[b, f_mask] = torch.asinh(((v_fix * nrm_f).sum(dim=-1)) / 0.10)
            elif bool(all_valid_m.any()):
                # Boolean-fused multi-wing aircraft (or smooth-patch component labels):
                # evaluate C^inf causal downstream cross-wake wash per lifting-surface wake group.
                pts_q = x_norm[b, all_valid_m]               # [Q, 3]
                nrm_q = geom.normals[b, all_valid_m]         # [Q, 3]
                v_cross_sum = torch.zeros_like(pts_q)
                tau_min = 0.015
                for u_tc in unique_te_cids.tolist():
                    r_m = cid_all == int(u_tc)
                    s_m = cid_full == int(u_tc)
                    if not bool(r_m.any()) or not bool(s_m.any()):
                        continue
                    v_g = _rosenhead_ray_vel(
                        pts_q.unsqueeze(0),
                        o_all[r_m].unsqueeze(0),
                        df_all[r_m].unsqueeze(0),
                        g_all[r_m].unsqueeze(0),
                        r_all[r_m].unsqueeze(0),
                    )[0]                                     # [Q, 3]
                    pm_g = pm_full[s_m]                      # [M_g, 3]
                    sw_g = sw_full[s_m]                      # [M_g]
                    dyz2 = (
                        (pts_q[:, None, 1] - pm_g[None, :, 1]).square()
                        + 0.35 * (pts_q[:, None, 2] - pm_g[None, :, 2]).square()
                    )
                    w_sp = torch.softmax(-dyz2 / (0.14 * 0.14), dim=1)
                    x_te_ref = w_sp @ pm_g                   # [Q, 3]
                    z_down = ((pts_q - x_te_ref) * u_b.unsqueeze(0)).sum(dim=-1)
                    d3_sq = ((pts_q[:, None, :] - pm_g[None, :, :]) ** 2).sum(dim=-1)
                    # Smooth C^inf softmin squared 3D distance to source TE chain
                    d_min2 = (-tau_min * torch.logsumexp(-d3_sq / tau_min, dim=1)).clamp_min(0.0)
                    r_excl = (1.35 * sw_g.mean()).clamp(min=0.04, max=0.22)
                    gate_down = torch.sigmoid((z_down - 0.06) / 0.02)
                    gate_nonself = 1.0 - torch.exp(-((d_min2 / (r_excl * r_excl)) ** 2))
                    gate_g = gate_down * gate_nonself
                    v_cross_sum = v_cross_sum + gate_g.unsqueeze(-1) * v_g
                w_cross_n[b, all_valid_m] = torch.asinh(((v_cross_sum * nrm_q).sum(dim=-1)) / 0.10)

            # 4-5. C^inf steady deflected cross-wake corridor ribbons (Uhlman rotational head + Schlichting viscous q-shadow)
            if bool(all_valid_m.any()):
                e_span_full = pb_full - pa_full
                t_hat_full = e_span_full / sw_full.unsqueeze(-1)
                n_sheet_raw = torch.cross(d_def_m, t_hat_full, dim=-1)
                n_sheet_full = n_sheet_raw / torch.sqrt((n_sheet_raw * n_sheet_raw).sum(dim=-1, keepdim=True) + 1e-8)

                pts_c = x_norm[b, all_valid_m]
                f_cid_c = f_cid[b, all_valid_m]
                uhlman_acc = pts_c.new_zeros((pts_c.shape[0],))
                wake_q_acc = pts_c.new_zeros((pts_c.shape[0],))
                tau_min_u = 0.015

                def _smooth_box(val: torch.Tensor, lo: float, hi: float, tau_b: float = 0.008) -> torch.Tensor:
                    v_lo = lo + tau_b * F.softplus((val - lo) / tau_b)
                    return hi - tau_b * F.softplus((hi - v_lo) / tau_b)

                for u_tc in unique_te_cids.tolist():
                    s_m = cid_full == int(u_tc)
                    if not bool(s_m.any()):
                        continue
                    pm_g = pm_full[s_m]
                    sw_g = sw_full[s_m]
                    gt_g = gt_full[s_m]
                    t_g = t_hat_full[s_m]
                    d_g = d_def_m[s_m]
                    ns_g = n_sheet_full[s_m]

                    if disjoint_comp_partition and int(u_tc) in surf_f_sets:
                        own_fcids = surf_f_sets[int(u_tc)]
                        not_own = torch.ones((pts_c.shape[0],), dtype=dtype, device=device)
                        for ofc in own_fcids:
                            not_own = not_own * (f_cid_c != int(ofc)).to(dtype=dtype)
                        gate_nonself = not_own
                    else:
                        d3_sq = ((pts_c[:, None, :] - pm_g[None, :, :]) ** 2).sum(dim=-1)
                        d_min2 = (-tau_min_u * torch.logsumexp(-d3_sq / tau_min_u, dim=1)).clamp_min(0.0)
                        r_excl = _smooth_box(1.35 * sw_g.mean(), 0.04, 0.22)
                        gate_nonself = 1.0 - torch.exp(-((d_min2 / (r_excl * r_excl)) ** 2))

                    rel_c = pts_c[:, None, :] - pm_g[None, :, :]
                    z_par = (rel_c * d_g[None, :, :]).sum(dim=-1)
                    eta = (rel_c * t_g[None, :, :]).sum(dim=-1)
                    eta_abs = torch.sqrt(eta * eta + 1e-6)
                    d_eta = 0.015 * F.softplus((eta_abs - 0.5 * sw_g[None, :]) / 0.015)
                    h_n = (rel_c * ns_g[None, :, :]).sum(dim=-1)
                    d_perp2 = h_n * h_n + d_eta * d_eta

                    gate_down = torch.sigmoid((z_par - 0.08) / 0.015)
                    z_pos = 0.05 * F.softplus(z_par / 0.05)

                    sig_u = _smooth_box(0.75 * sw_g, 0.06, 0.22)
                    kern_u = (sw_g * (gt_g * gt_g))[None, :] / (d_perp2 + (sig_u * sig_u)[None, :])
                    uhlman_g = (gate_down * kern_u).sum(dim=1)

                    sig_v2 = (0.045 * 0.045) + 0.015 * z_pos
                    kern_q = (sw_g[None, :] / torch.sqrt(z_pos + 0.12)) * torch.exp(-d_perp2 / (2.0 * sig_v2))
                    wake_q_g = (gate_down * kern_q).sum(dim=1)

                    uhlman_acc = uhlman_acc + gate_nonself * uhlman_g
                    wake_q_acc = wake_q_acc + gate_nonself * wake_q_g

                psi_uhlman[b, all_valid_m] = torch.asinh(uhlman_acc / 0.08)
                psi_wake_q[b, all_valid_m] = torch.asinh(wake_q_acc / 0.25)

    out = torch.stack((phi_f, w_cross_n, du_defl_n, div_s1, psi_uhlman, psi_wake_q), dim=-1)
    return out * valid_f.unsqueeze(-1)


def extract_mesh_wake_seam_meta(
    pmesh,
    xyz_half: np.ndarray,
    faces_half: np.ndarray,
    comp_id_half: np.ndarray | None,
    *,
    local_support: bool = False,
) -> dict[str, torch.Tensor]:
    """Extract static TE pairs; optionally bound each strip by its actual bank edges.

    Local support is an audit variant for automatic meshes with paired
    banks. It leaves the wall solution untouched and does not extrapolate a
    station over a smooth wall contact or a tip. Legacy structured groups
    have no incident edge pairs and retain their existing sampling.
    """
    x_h = np.asarray(xyz_half, dtype=np.float64)
    f_h = np.asarray(faces_half, dtype=np.int64)
    n_f_half = len(f_h)
    c_id = (
        np.asarray(comp_id_half, dtype=np.int64).reshape(-1)
        if comp_id_half is not None
        else np.zeros((n_f_half,), dtype=np.int64)
    )
    if len(c_id) < n_f_half:
        c_id = np.zeros((n_f_half,), dtype=np.int64)
    c_ref = float(getattr(pmesh, "reference_chord", 1.0))
    is_half = bool(getattr(pmesh, "half_model", False) and getattr(pmesh, "n_half_faces", None) is not None)
    tol_y = 1e-5 * max(float(np.ptp(x_h, axis=0).max()) if len(x_h) else 1.0, 1.0)

    # Build full-to-half face index map so mirrored TE faces map cleanly back to half indices
    full_ctrs = pmesh.xyz[pmesh.faces].mean(axis=1)
    half_ctrs = x_h[f_h].mean(axis=1)
    from scipy.spatial import cKDTree
    half_tree = cKDTree(half_ctrs) if n_f_half > 0 else None

    def _map_face(f_idx_full: int) -> int:
        if not is_half or f_idx_full < n_f_half:
            return int(min(max(f_idx_full, 0), max(n_f_half - 1, 0)))
        p_m = full_ctrs[f_idx_full].copy()
        p_m[1] = abs(p_m[1])
        _, idx_m = half_tree.query(p_m, k=1)
        return int(idx_m)

    te_top: list[tuple[int, int]] = []
    te_bot: list[tuple[int, int]] = []
    te_pa: list[np.ndarray] = []
    te_pb: list[np.ndarray] = []
    te_raw_fcid: list[int] = []
    te_raw_sid: list[int] = []

    raw_groups = list(getattr(pmesh, "groups", ()) or ())
    group_surf_ids = list(range(len(raw_groups)))
    if getattr(pmesh, "symmetry", False) and len(raw_groups) >= 2:
        pair_tol = max(10.0 * tol_y, 1e-3 * max(c_ref, 1e-6))
        for i_g in range(len(raw_groups)):
            pts_i = np.asarray(raw_groups[i_g].te_xyz, dtype=np.float64)
            if len(pts_i) == 0:
                continue
            for j_g in range(i_g + 1, len(raw_groups)):
                pts_j = np.asarray(raw_groups[j_g].te_xyz, dtype=np.float64)
                if len(pts_j) == len(pts_i) and np.allclose(
                    pts_i * np.array([1.0, -1.0, 1.0]), pts_j[::-1], atol=pair_tol, rtol=0.0
                ):
                    group_surf_ids[j_g] = group_surf_ids[i_g]

    for g_idx, g in enumerate(raw_groups):
        if len(g.te_xyz) == 0:
            continue
        s_id_cur = int(group_surf_ids[g_idx])
        te_pts = np.asarray(g.te_xyz, dtype=np.float64)
        n_st = len(te_pts)
        use_local = local_support and g.te_face_pairs is not None
        if use_local:
            if g.wake_wall_indices is None or g.wake_attachment_nodes is None:
                raise ValueError("Local TE support requires ordered wall attachments")
            chain = g.wake_wall_indices[g.wake_attachment_nodes]
            chain_pos = {int(v): i for i, v in enumerate(chain)}
            # Smooth links belong to the solver's wall connection, not to the
            # shedding source. Includes links with no interior contact station.
            cuts = {i for first, length in (g.wall_contact_intervals or ())
                    for i in range(first, first + length)}
        # Keep strictly positive-y half TE stations (y >= -tol_y) for half-model representation
        for m in range(n_st):
            pm = te_pts[m]
            if is_half and pm[1] < -tol_y:
                continue
            if g.te_face_pairs is not None:
                top_fs, bot_fs = g.te_face_pairs[m]
                if len(top_fs) == 0 or len(bot_fs) == 0:
                    continue
                # The banks are independently sorted by face number. Match
                # actual edges before folding mirrored faces into the half mesh.
                pairs = []
                for upper in top_fs:
                    for lower in bot_fs:
                        edge = set(pmesh.faces[upper]).intersection(pmesh.faces[lower])
                        if len(edge) == 2:
                            mid = pmesh.xyz[list(edge)].mean(axis=0)
                            pairs.append((tuple(mid), int(upper), int(lower), edge))
                # At a tip one triangle may support both incident edges.
                if (len(pairs) not in (1, 2) or {p[1] for p in pairs} != set(top_fs)
                        or {p[2] for p in pairs} != set(bot_fs)):
                    raise ValueError("Trailing-edge banks do not form matching wall edges")
                pairs.sort(key=lambda item: item[0])
                f_t, f_b = map(_map_face, pairs[0][1:3])
                f_t2, f_b2 = map(_map_face, pairs[-1][1:3])
            elif hasattr(pmesh, "face_bank") and hasattr(pmesh, "dof_face") and m < len(g.te_pairs):
                up_d, dn_d = int(g.te_pairs[m, 0]), int(g.te_pairs[m, 1])
                f_ids_g = np.asarray(g.face_ids, dtype=np.int64)
                found_tb = []
                for bnk, dof_k in ((1, up_d), (-1, dn_d)):
                    cand = f_ids_g[(pmesh.face_bank[f_ids_g] == bnk) & np.any(pmesh.dof_face[f_ids_g] == dof_k, axis=1)]
                    if len(cand) == 0:
                        found_tb = []
                        break
                    metric = 4.0 * (full_ctrs[cand, 0] - pm[0]) ** 2 + (full_ctrs[cand, 1] - pm[1]) ** 2
                    found_tb.append(int(cand[int(np.argmin(metric))]))
                if len(found_tb) != 2:
                    continue
                f_t = _map_face(found_tb[0])
                f_b = _map_face(found_tb[1])
                f_t2, f_b2 = f_t, f_b
            else:
                continue
            if use_local:
                pa = pb = pm
                for mid, _, _, edge in pairs:
                    if not edge <= chain_pos.keys():
                        raise ValueError("Trailing-edge bank pair is outside the wake attachment chain")
                    left, right = sorted(edge, key=chain_pos.__getitem__)
                    if chain_pos[right] != chain_pos[left]+1:
                        raise ValueError("Trailing-edge bank pair is not a wake attachment edge")
                    if chain_pos[left] in cuts:
                        continue
                    # A station contributes half of each of its real incident
                    # sharp edges. A missing side has no geometric support.
                    if np.array_equal(pmesh.xyz[right], pm):
                        pa = np.asarray(mid)
                    elif np.array_equal(pmesh.xyz[left], pm):
                        pb = np.asarray(mid)
                    else:
                        raise ValueError("Trailing-edge bank pair does not contain its station")
                if np.array_equal(pa, pb):
                    continue
            elif m == 0 and n_st >= 2:
                pa = pm - 0.5 * (te_pts[1] - pm)
                pb = 0.5 * (pm + te_pts[1])
            elif m == n_st - 1 and n_st >= 2:
                pa = 0.5 * (te_pts[m - 1] + pm)
                pb = pm + 0.5 * (pm - te_pts[m - 1])
            elif n_st >= 3:
                pa = 0.5 * (te_pts[m - 1] + pm)
                pb = 0.5 * (pm + te_pts[m + 1])
            else:
                pa = pm + np.array([0.0, -0.05 * c_ref, 0.0])
                pb = pm + np.array([0.0, +0.05 * c_ref, 0.0])
            # Clamp half-model y=0 straddling segments to y >= 0 (mirror adds y <= 0 twin)
            if is_half:
                if pa[1] < 0.0 and pb[1] <= 0.0:
                    continue
                if pa[1] < 0.0:
                    t0 = -pa[1] / max(pb[1] - pa[1], 1e-12)
                    pa = pa + t0 * (pb - pa)
                elif pb[1] < 0.0:
                    t0 = -pb[1] / max(pa[1] - pb[1], 1e-12)
                    pb = pb + t0 * (pa - pb)
                if use_local and np.array_equal(pa, pb):
                    continue
            te_top.append((f_t, f_t2))
            te_bot.append((f_b, f_b2))
            te_pa.append(pa)
            te_pb.append(pb)
            te_raw_fcid.append(int(c_id[f_t]))
            te_raw_sid.append(s_id_cur)

    if te_top:
        uniq_sids = sorted(set(te_raw_sid))
        sid_to_compact = {s: idx for idx, s in enumerate(uniq_sids)}
        te_cid = [sid_to_compact[s_v] for s_v in te_raw_sid]
        return {
            "te_top_face": torch.tensor(te_top, dtype=torch.long),
            "te_bot_face": torch.tensor(te_bot, dtype=torch.long),
            "te_pos_a": torch.from_numpy(np.asarray(te_pa, dtype=np.float32)),
            "te_pos_b": torch.from_numpy(np.asarray(te_pb, dtype=np.float32)),
            "te_comp_id": torch.tensor(te_cid, dtype=torch.long),
            "te_valid": torch.ones((len(te_top),), dtype=torch.bool),
        }
    return {
        "te_top_face": torch.zeros((0, 2), dtype=torch.long),
        "te_bot_face": torch.zeros((0, 2), dtype=torch.long),
        "te_pos_a": torch.zeros((0, 3), dtype=torch.float32),
        "te_pos_b": torch.zeros((0, 3), dtype=torch.float32),
        "te_comp_id": torch.zeros((0,), dtype=torch.long),
        "te_valid": torch.zeros((0,), dtype=torch.bool),
    }


def gothert_transform_surface_geometry(
    geom: SurfaceGeometry,
    alpha_deg: float | torch.Tensor,
    mach: float | torch.Tensor,
) -> tuple[SurfaceGeometry, torch.Tensor, torch.Tensor]:
    """Differentiable 3D Göthert coordinate contraction ``(x', y', z') = (x, beta*y, beta*z)``.

    Matches ``panel.compressibility.gothert_transform_mesh`` and ``gothert_alpha_deg`` exactly
    while remaining C^inf differentiable w.r.t. vertex positions, ``alpha_deg``, and ``mach``.
    Returns ``(geom_g, alpha_g_deg, beta)``.
    """
    bsz = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    m = _as_batch_1d(mach, bsz, dtype=dtype, device=device)
    a_deg = _as_batch_1d(alpha_deg, bsz, dtype=dtype, device=device)
    beta = torch.sqrt((1.0 - m * m).clamp_min(1e-6))
    s = torch.stack((torch.ones_like(beta), beta, beta), dim=-1)  # [B, 3]

    # Exact cofactor transform for area-weighted normals under diag(1, beta, beta):
    #   (A' n') = (beta^2 n_x, beta n_y, beta n_z) * A.
    n = geom.normals
    an_vec = geom.areas.unsqueeze(-1) * torch.stack(
        (
            (beta * beta)[:, None] * n[..., 0],
            beta[:, None] * n[..., 1],
            beta[:, None] * n[..., 2],
        ),
        dim=-1,
    )
    areas_g_raw = torch.linalg.norm(an_vec, dim=-1)
    valid_2d = geom.valid
    normals_g = torch.where(
        valid_2d.unsqueeze(-1),
        an_vec / areas_g_raw.clamp_min(1e-30).unsqueeze(-1),
        n,
    )
    areas_g = torch.where(valid_2d, areas_g_raw, torch.zeros_like(areas_g_raw))

    centers_g = geom.centers * s[:, None, :]
    ref_area_g = geom.ref_area * beta
    ref_point_g = geom.ref_point * s
    te_pos_a_g = (geom.te_pos_a * s[:, None, :]) if geom.te_pos_a is not None else None
    te_pos_b_g = (geom.te_pos_b * s[:, None, :]) if geom.te_pos_b is not None else None
    b2 = beta * beta
    v_scale = torch.stack((b2, beta, beta), dim=-1)
    disk_vel_g = (geom.disk_vel * v_scale[:, None, :]) if geom.disk_vel is not None else None
    disk_dcp0_g = (geom.disk_dcp0 * b2[:, None]) if geom.disk_dcp0 is not None else None

    alpha_g_deg = torch.rad2deg(torch.atan(beta * torch.tan(torch.deg2rad(a_deg))))
    geom_g = SurfaceGeometry(
        centers=centers_g,
        normals=normals_g,
        areas=areas_g,
        neighbors=geom.neighbors,
        neighbor_mask=geom.neighbor_mask,
        valid=geom.valid,
        ref_area=ref_area_g,
        ref_chord=geom.ref_chord,
        ref_length=geom.ref_length,
        ref_point=ref_point_g,
        component_id=geom.component_id,
        symmetry_factor=geom.symmetry_factor,
        te_top_face=geom.te_top_face,
        te_bot_face=geom.te_bot_face,
        te_pos_a=te_pos_a_g,
        te_pos_b=te_pos_b_g,
        te_comp_id=geom.te_comp_id,
        te_valid=geom.te_valid,
        disk_vel=disk_vel_g,
        disk_dcp0=disk_dcp0_g,
    )
    return geom_g, alpha_g_deg, beta


def gothert_pullback_outlet(
    outlet_g: PanelOutlet,
    phys_geom: SurfaceGeometry,
    alpha_deg: float | torch.Tensor,
    alpha_g_deg: torch.Tensor,
    beta: torch.Tensor,
) -> PanelOutlet:
    """Pull an incompressible Göthert-space ``PanelOutlet`` back to physical compressible space.

    Matches ``panel.compressibility.apply_gothert_loads`` and
    ``panel.neural.exact_bridge._gothert_velocity_to_physical`` exactly.
    """
    bsz = phys_geom.centers.shape[0]
    dtype, device = outlet_g.cp.dtype, outlet_g.cp.device
    valid_2d = phys_geom.valid.to(dtype=dtype)
    valid_f = valid_2d.unsqueeze(-1)
    beta_t = beta.to(dtype=dtype, device=device)
    ag_rad = torch.deg2rad(alpha_g_deg.to(dtype=dtype, device=device))
    a_rad = torch.deg2rad(_as_batch_1d(alpha_deg, bsz, dtype=dtype, device=device))

    inv_b = 1.0 / beta_t
    inv_b2 = inv_b * inv_b
    cp_phys = (outlet_g.cp * inv_b2[:, None]) * valid_2d

    u_inf_phys = torch.stack((torch.cos(a_rad), torch.zeros_like(a_rad), torch.sin(a_rad)), dim=-1)
    u_inf_g = torch.stack((torch.cos(ag_rad), torch.zeros_like(ag_rad), torch.sin(ag_rad)), dim=-1)
    u_scale = torch.stack((inv_b2, inv_b, inv_b), dim=-1)
    u_phys_raw = u_inf_phys[:, None, :] + (outlet_g.u_e - u_inf_g[:, None, :]) * u_scale[:, None, :]
    n_phys = phys_geom.normals.to(dtype=dtype)
    u_e_phys = (u_phys_raw - (u_phys_raw * n_phys).sum(dim=-1, keepdim=True) * n_phys) * valid_f

    phi_phys: torch.Tensor | None = None
    if outlet_g.phi is not None:
        phi_raw = (outlet_g.phi * inv_b2[:, None]) * valid_2d
        w_a = (phys_geom.areas.to(dtype=dtype) * valid_2d).clamp_min(0.0)
        phi_mean = (phi_raw * w_a).sum(dim=1, keepdim=True) / w_a.sum(dim=1, keepdim=True).clamp_min(1e-12)
        phi_phys = (phi_raw - phi_mean) * valid_2d

    return PanelOutlet(cp=cp_phys, u_e=u_e_phys, phi=phi_phys)
