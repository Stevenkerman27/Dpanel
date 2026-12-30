"""Track 1 short near-TE resolved wake collar + mesh-free semi-infinite diffused closure.

Architecture (Option A):
  1. Physical wake geometry on every structured ``LiftingGroup`` in Track 1
     (``wake_collision_mode="soft_core_w1"``) retains ONLY 1 short near-TE resolved
     P1 analytic doublet collar row (``~0.18 c`` on physical ``sharp_te``, ``~0.055 c``
     across smooth fuselage ``root_bridge`` carryover cuts). No multi-row downstream
     wake mesh slices through aft wings, tails, or fuselages.
  2. Downstream of the collar edge ``p1`` (``s in [0, +inf)`` along ``+e_x``), Helmholtz
     vortex conservation (``div(omega) = 0``) is closed strip-by-strip via a smooth
     C^2 collision weight ``w_hit in [0, 1]``:
       - Clean unobstructed strips (``w_hit == 0``): virtual analytic P1 potential
         far-closure quad ``[p1, p1 + far_dx * e_x]`` assembled directly into ``W``,
         reproducing exact potential-flow ``CL``, ``CD_pressure``, ``CDi``, and ``Cp``
         to machine precision with 3x fewer wake triangles.
       - Grazing / colliding strips (``w_hit in (0, 1]``, ``w_hit == 1`` for
         ``d_ray <= 0.08 c`` or interior ``|winding| > 0.22``): exact Stokes-consistent
         semi-infinite diffused vortex-sheet velocity basis ``V_wall [N_faces, 3, N_gamma]``
         (tight junction core ``sigma_junc`` cancelling ``p1``, obstacle-inflated diffused
         core ``sigma_far`` up to ``0.16 c`` downstream) coupled linearly via Green's
         single-layer boundary source:

             A mu + (W_collar + W_pot_far + S_weak(V_wall . n)) Gamma = b_inf,
             u_tan = grad_s(mu) + V_tan Gamma.

Pure PyTorch FP64 in assembly/solve/adjoint; zero extra nonlinear iterations, single
polar factorization across incidences, exact y=0 mirror symmetry, and exact implicit
shape gradients dJ/dX.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

import numpy as np
import torch

from .actuator_disk import _single_layer_block

DTYPE = torch.float64

# 4 equal-area symmetric subtriangle centroids (1-to-4 medial subdivision, mirror invariant).
_MEDIAL_4_BARY = (
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
)

# 4-point Gauss-Legendre nodes and weights on [0, 1] for strip shed-vorticity integration.
_GL4_X = (0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262)
_GL4_W = (0.17392742256872692, 0.3260725774312731, 0.3260725774312731, 0.17392742256872692)

# Exact S_3-symmetric 7-point degree-5 Dunavant rule (retained for finite-triangle Stokes helper).
_SQ15 = math.sqrt(15.0)
_B1 = (6.0 - _SQ15) / 21.0
_A1 = 1.0 - 2.0 * _B1
_W1 = (155.0 - _SQ15) / 1200.0
_B2 = (6.0 + _SQ15) / 21.0
_A2 = 1.0 - 2.0 * _B2
_W2 = (155.0 + _SQ15) / 1200.0
_DUNAVANT_7_BARY = (
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (_A1, _B1, _B1),
    (_B1, _A1, _B1),
    (_B1, _B1, _A1),
    (_A2, _B2, _B2),
    (_B2, _A2, _B2),
    (_B2, _B2, _A2),
)
_DUNAVANT_7_WEIGHTS = (0.225, _W1, _W1, _W1, _W2, _W2, _W2)


@dataclass(frozen=True)
class W1WakePartition:
    """Frozen 1-row near-TE collar + semi-infinite exact/fuzzy closure metadata."""

    soft_wake_mask: np.ndarray          # bool [N_collar_faces] (True where downstream ray w_hit > 0.25)
    clean_wake_mask: np.ndarray         # bool [N_collar_faces] (all True on 1-row collar)
    p1_node_a: np.ndarray               # int64 [N_strips] global wake-node id of grid[1, :-1]
    p1_node_b: np.ndarray               # int64 [N_strips] global wake-node id of grid[1, 1:]
    use_bd: np.ndarray                  # bool [N_strips] quad split parity
    far_dx: np.ndarray                  # float64 [N_strips] virtual potential downstream extent x_end - x_p1
    w_hit: np.ndarray                   # float64 [N_strips] in [0, 1] smooth C^2 collision weight
    sigma_junc_ratio: np.ndarray        # float64 [N_strips] tight junction core / c_num at p1
    s_buf_ratio: np.ndarray             # float64 [N_strips] transition buffer length / c_num
    sigma_node_a_ratio: np.ndarray      # float64 [N_strips] shared node-a far core / c_num
    sigma_node_b_ratio: np.ndarray      # float64 [N_strips] shared node-b far core / c_num
    sigma_far_ratio: np.ndarray         # float64 [N_strips] strip interior diffused core / c_num
    core_ratio: float = 0.045
    shield_ratio: float = 0.14
    n_soft_faces: int = 0               # 2 * count(w_hit > 1e-12)
    n_pot_strips: int = 0               # count(1 - w_hit > 1e-12)
    group_strip_counts: tuple[int, ...] = ()
    group_soft_counts: tuple[int, ...] = ()
    orig_wake_panels: int = 6
    orig_wake_end_x: tuple[np.ndarray | None, ...] = ()
    orig_use_bd: tuple[np.ndarray | None, ...] = ()


def get_w1_partition(mesh) -> W1WakePartition | None:
    """Return active ``W1WakePartition`` if ``mesh`` uses the 1-row collar + semi-infinite closure."""
    part = getattr(mesh, "w1_partition", None)
    if isinstance(part, W1WakePartition) and (len(part.p1_node_a) > 0 or part.n_soft_faces > 0):
        return part
    return None


def subset_w1_partition(mesh, kept_group_indices: Sequence[int]) -> W1WakePartition | None:
    """Slice ``mesh.w1_partition`` when ``solve_active_wakes`` prunes inactive candidate groups."""
    part = get_w1_partition(mesh)
    if part is None:
        return None
    kept_set = [int(i) for i in kept_group_indices]
    if not kept_set:
        return None
    old_groups = mesh.groups
    if len(part.group_strip_counts) != len(old_groups):
        return None

    old_node_offs = np.cumsum([0] + [len(g.wake_xyz) for g in old_groups])
    old_face_offs = np.cumsum([0] + [len(g.wake_faces) for g in old_groups])
    old_strip_offs = np.cumsum([0] + list(part.group_strip_counts))

    new_soft_masks = []
    new_clean_masks = []
    p1a_l, p1b_l, ubd_l, fdx_l, wh_l = [], [], [], [], []
    sj_l, sb_l, sna_l, snb_l, sf_l = [], [], [], [], []
    g_sc, g_softc = [], []
    orig_end_l, orig_ubd_l = [], []
    new_node_off = 0

    for gi in kept_set:
        g = old_groups[gi]
        f0, f1 = int(old_face_offs[gi]), int(old_face_offs[gi + 1])
        s0, s1 = int(old_strip_offs[gi]), int(old_strip_offs[gi + 1])
        shift = new_node_off - int(old_node_offs[gi])
        new_node_off += len(g.wake_xyz)

        new_soft_masks.append(part.soft_wake_mask[f0:f1])
        new_clean_masks.append(part.clean_wake_mask[f0:f1])
        g_sc.append(s1 - s0)
        wh_slice = part.w_hit[s0:s1]
        g_softc.append(2 * int(np.count_nonzero(wh_slice > 1e-12)))
        if s1 > s0:
            p1a_l.append(part.p1_node_a[s0:s1] + shift)
            p1b_l.append(part.p1_node_b[s0:s1] + shift)
            ubd_l.append(part.use_bd[s0:s1])
            fdx_l.append(part.far_dx[s0:s1])
            wh_l.append(wh_slice)
            sj_l.append(part.sigma_junc_ratio[s0:s1])
            sb_l.append(part.s_buf_ratio[s0:s1])
            sna_l.append(part.sigma_node_a_ratio[s0:s1])
            snb_l.append(part.sigma_node_b_ratio[s0:s1])
            sf_l.append(part.sigma_far_ratio[s0:s1])
        if gi < len(part.orig_wake_end_x):
            orig_end_l.append(part.orig_wake_end_x[gi])
            orig_ubd_l.append(part.orig_use_bd[gi])

    if not p1a_l:
        return None
    wh_all = np.concatenate(wh_l)
    return W1WakePartition(
        soft_wake_mask=np.concatenate(new_soft_masks),
        clean_wake_mask=np.concatenate(new_clean_masks),
        p1_node_a=np.concatenate(p1a_l),
        p1_node_b=np.concatenate(p1b_l),
        use_bd=np.concatenate(ubd_l),
        far_dx=np.concatenate(fdx_l),
        w_hit=wh_all,
        sigma_junc_ratio=np.concatenate(sj_l),
        s_buf_ratio=np.concatenate(sb_l),
        sigma_node_a_ratio=np.concatenate(sna_l),
        sigma_node_b_ratio=np.concatenate(snb_l),
        sigma_far_ratio=np.concatenate(sf_l),
        core_ratio=part.core_ratio,
        shield_ratio=part.shield_ratio,
        n_soft_faces=2 * int(np.count_nonzero(wh_all > 1e-12)),
        n_pot_strips=int(np.count_nonzero((1.0 - wh_all) > 1e-12)),
        group_strip_counts=tuple(g_sc),
        group_soft_counts=tuple(g_softc),
        orig_wake_panels=part.orig_wake_panels,
        orig_wake_end_x=tuple(orig_end_l),
        orig_use_bd=tuple(orig_ubd_l),
    )


def extrude_w1_collar_strands(mesh, *, wake_panels: int | None = None):
    """Preserve the exact 1-row W1 near-TE collar [row 0 -> row 1] and extrude independent downstream filament nodes."""
    from .p1_filament_free_wake import structured_wake

    part = get_w1_partition(mesh)
    if part is None:
        mesh = prepare_w1_fixed_wake(mesh)
        part = get_w1_partition(mesh)
    if part is None:
        return replace(mesh, wake_collision_mode="straight", w1_partition=None)

    default_wp = int(part.orig_wake_panels) if int(part.orig_wake_panels) >= 2 else 6
    wp = max(int(wake_panels if wake_panels is not None else default_wp), 2)
    if len(part.orig_wake_end_x) != len(mesh.groups):
        return replace(mesh, wake_collision_mode="straight", w1_partition=None)

    rebuilt_groups = []
    for gi, g in enumerate(mesh.groups):
        end_x = part.orig_wake_end_x[gi]
        use_bd_0 = part.orig_use_bd[gi]
        if end_x is None or use_bd_0 is None:
            rebuilt_groups.append(g)
            continue
        grid = structured_wake(g)
        r0 = grid[0]
        r1 = grid[1]
        n_cols = len(r0)
        p0 = np.asarray(g.wake_xyz[r0], dtype=np.float64)
        p1 = np.asarray(g.wake_xyz[r1], dtype=np.float64)
        dx_rem = np.maximum(np.asarray(end_x, dtype=np.float64) - p1[:, 0], 0.25 * float(mesh.numerical_chord))
        n_far = wp - 1
        s_grid = np.linspace(0.0, 1.0, n_far + 1)[1:]
        rows_xyz = [p0, p1]
        for s_val in s_grid:
            row_p = p1.copy()
            row_p[:, 0] = p1[:, 0] + (s_val ** 1.35) * dx_rem
            rows_xyz.append(row_p)
        w_xyz = np.vstack(rows_xyz)
        g_hat_0 = np.asarray(g.gamma_hat[r0], dtype=np.float64)
        g_hat = np.tile(g_hat_0, (wp + 1, 1))
        wwi = None if g.wake_wall_indices is None else np.tile(np.asarray(g.wake_wall_indices[r0], dtype=np.int64), wp + 1)
        mst = None if g.material_station is None else np.tile(np.asarray(g.material_station[r0], dtype=np.float64), wp + 1)

        node_grid = np.arange((wp + 1) * n_cols, dtype=np.int64).reshape(wp + 1, n_cols)
        is_periodic = (n_cols >= 3 and len(g.wake_faces) == 2 * (len(grid) - 1) * n_cols)
        n_strips_r = n_cols if is_periodic else (n_cols - 1)
        ng_wrap = np.column_stack((node_grid, node_grid[:, :1])) if is_periodic else node_grid
        a_r, b_r = ng_wrap[:-1], ng_wrap[1:]
        qa, qb, qc, qd = a_r[:, :-1], b_r[:, :-1], b_r[:, 1:], a_r[:, 1:]
        ubd_mat = np.broadcast_to(np.asarray(use_bd_0, dtype=bool)[None, :], (wp, n_strips_r))
        f1 = np.where(ubd_mat[:, :, None], np.stack((qa, qb, qd), -1), np.stack((qa, qb, qc), -1))
        f2 = np.where(ubd_mat[:, :, None], np.stack((qb, qc, qd), -1), np.stack((qa, qc, qd), -1))
        w_faces = np.stack((f1.reshape(-1, 3), f2.reshape(-1, 3)), axis=1).reshape(-1, 3)

        rebuilt_groups.append(
            replace(
                g,
                wake_xyz=w_xyz,
                wake_faces=w_faces,
                gamma_hat=g_hat,
                wake_wall_indices=wwi,
                material_station=mst,
                wake_attachment_nodes=np.arange(n_cols, dtype=np.int64),
            )
        )
    return replace(mesh, groups=tuple(rebuilt_groups), wake_collision_mode="straight", w1_partition=None)


def restore_multirow_wake_for_free_wake(mesh):
    """Re-extrude the original multi-row structured wake grid before Track 2 free-wake solves."""
    from .p1_filament_free_wake import structured_wake

    part = getattr(mesh, "w1_partition", None)
    if not isinstance(part, W1WakePartition):
        return mesh
    wp = int(part.orig_wake_panels)
    if wp <= 1 or len(part.orig_wake_end_x) != len(mesh.groups):
        return replace(mesh, wake_collision_mode="straight", w1_partition=None)

    rebuilt_groups = []
    for gi, g in enumerate(mesh.groups):
        end_x = part.orig_wake_end_x[gi]
        use_bd_0 = part.orig_use_bd[gi]
        if end_x is None or use_bd_0 is None:
            rebuilt_groups.append(g)
            continue
        grid = structured_wake(g)
        r0 = grid[0]
        n_cols = len(r0)
        p0 = np.asarray(g.wake_xyz[r0], dtype=np.float64)
        total_dx = np.maximum(np.asarray(end_x, dtype=np.float64) - p0[:, 0], 1e-6)
        s_grid = np.linspace(0.0, 1.0, wp + 1)
        rows_xyz = [p0]
        for s_val in s_grid[1:]:
            row_p = p0.copy()
            row_p[:, 0] = p0[:, 0] + (s_val * s_val) * total_dx
            rows_xyz.append(row_p)
        w_xyz = np.vstack(rows_xyz)
        g_hat_0 = np.asarray(g.gamma_hat[r0], dtype=np.float64)
        g_hat = np.tile(g_hat_0, (wp + 1, 1))
        wwi = None if g.wake_wall_indices is None else np.tile(np.asarray(g.wake_wall_indices[r0], dtype=np.int64), wp + 1)
        mst = None if g.material_station is None else np.tile(np.asarray(g.material_station[r0], dtype=np.float64), wp + 1)

        node_grid = np.arange((wp + 1) * n_cols, dtype=np.int64).reshape(wp + 1, n_cols)
        is_periodic = (n_cols >= 3 and len(g.wake_faces) == 2 * (len(grid) - 1) * n_cols)
        n_strips_r = n_cols if is_periodic else (n_cols - 1)
        ng_wrap = np.column_stack((node_grid, node_grid[:, :1])) if is_periodic else node_grid
        a_r, b_r = ng_wrap[:-1], ng_wrap[1:]
        qa, qb, qc, qd = a_r[:, :-1], b_r[:, :-1], b_r[:, 1:], a_r[:, 1:]
        ubd_mat = np.broadcast_to(np.asarray(use_bd_0, dtype=bool)[None, :], (wp, n_strips_r))
        f1 = np.where(ubd_mat[:, :, None], np.stack((qa, qb, qd), -1), np.stack((qa, qb, qc), -1))
        f2 = np.where(ubd_mat[:, :, None], np.stack((qb, qc, qd), -1), np.stack((qa, qc, qd), -1))
        w_faces = np.stack((f1.reshape(-1, 3), f2.reshape(-1, 3)), axis=1).reshape(-1, 3)

        rebuilt_groups.append(
            replace(
                g,
                wake_xyz=w_xyz,
                wake_faces=w_faces,
                gamma_hat=g_hat,
                wake_wall_indices=wwi,
                material_station=mst,
                wake_attachment_nodes=np.arange(n_cols, dtype=np.int64),
            )
        )
    return replace(mesh, groups=tuple(rebuilt_groups), wake_collision_mode="straight", w1_partition=None)


def prepare_w1_fixed_wake(
    mesh,
    *,
    collar_ratio: float = 0.18,
    bridge_collar_ratio: float = 0.055,
    r_inner_ratio: float = 0.08,
    r_outer_ratio: float = 0.18,
    r_shield_ratio: float = 0.14,
    core_ratio: float = 0.045,
    hit_core_ratio: float = 0.115,
):
    """Collapse every structured group to a 1-row near-TE collar and freeze far-closure weights."""
    from scipy.spatial import cKDTree

    from .p1_filament_free_wake import structured_wake
    from .p1_symmetry import mirror_indices
    from .universal_mesher import _closest_points_on_triangles, _solid_angle_winding_number

    if not getattr(mesh, "groups", ()):
        return replace(mesh, wake_collision_mode="soft_core_w1", w1_partition=None)

    c_num = max(float(mesh.numerical_chord), 1e-9)
    tol_sym = 1e-7 * c_num

    wall_x = np.asarray(mesh.xyz, dtype=np.float64)
    wall_f = np.asarray(mesh.faces, dtype=np.int64)
    wall_tris = wall_x[wall_f]
    wall_cr = np.cross(wall_tris[:, 1] - wall_tris[:, 0], wall_tris[:, 2] - wall_tris[:, 0])
    wall_ctrs = wall_tris.mean(axis=1)
    wall_tree = cKDTree(wall_ctrs)

    v_nrm = np.zeros_like(wall_x)
    for k in range(3):
        np.add.at(v_nrm, wall_f[:, k], wall_cr)
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-30)
    if mesh.symmetry:
        try:
            w_part_sym = mirror_indices(wall_x, tol_sym)
            v_nrm = 0.5 * (v_nrm + v_nrm[w_part_sym] * np.array([1.0, -1.0, 1.0]))
            v_nrm[np.abs(wall_x[:, 1]) <= tol_sym, 1] = 0.0
            v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-30)
        except ValueError:
            pass

    v_to_f: list[set[int]] = [set() for _ in range(len(wall_x))]
    for fi, tri_v in enumerate(wall_f):
        v_to_f[int(tri_v[0])].add(fi)
        v_to_f[int(tri_v[1])].add(fi)
        v_to_f[int(tri_v[2])].add(fi)

    new_groups = []
    soft_masks_per_group: list[np.ndarray] = []
    clean_masks_per_group: list[np.ndarray] = []
    p1a_list, p1b_list, ubd_list, fdx_list, wh_list = [], [], [], [], []
    sj_list, sb_list, sna_list, snb_list, sf_list = [], [], [], [], []
    g_strip_counts: list[int] = []
    g_soft_counts: list[int] = []
    orig_end_list: list[np.ndarray | None] = []
    orig_ubd_list: list[np.ndarray | None] = []
    max_orig_wp = 1
    wake_node_offset = 0

    for g in mesh.groups:
        try:
            grid = structured_wake(g)
        except ValueError:
            # Unstructured legacy fixture: keep 100% clean analytic wake untouched.
            n_wf = len(g.wake_faces)
            new_groups.append(g)
            soft_masks_per_group.append(np.zeros(n_wf, dtype=bool))
            clean_masks_per_group.append(np.ones(n_wf, dtype=bool))
            g_strip_counts.append(0)
            g_soft_counts.append(0)
            orig_end_list.append(None)
            orig_ubd_list.append(None)
            wake_node_offset += len(g.wake_xyz)
            continue

        w_xyz_in = np.asarray(g.wake_xyz, dtype=np.float64)
        w_faces_in = np.asarray(g.wake_faces, dtype=np.int64)
        g_hat_in = np.asarray(g.gamma_hat, dtype=np.float64)
        wwi_in = None if g.wake_wall_indices is None else np.asarray(g.wake_wall_indices, dtype=np.int64)
        mst_in = None if g.material_station is None else np.asarray(g.material_station, dtype=np.float64)
        n_rows, n_cols = grid.shape
        max_orig_wp = max(max_orig_wp, n_rows - 1)
        is_periodic = (n_cols >= 3 and len(w_faces_in) == 2 * (n_rows - 1) * n_cols)
        n_strips = n_cols if is_periodic else (n_cols - 1)

        r0 = grid[0]
        p0 = w_xyz_in[r0].copy()
        p_end = w_xyz_in[grid[-1]].copy()
        orig_len = np.maximum(p_end[:, 0] - p0[:, 0], 0.5 * c_num)
        old_use_bd = w_faces_in.reshape(n_rows - 1, n_strips, 2, 3)[0, :, 0, 2] == (np.roll(r0, -1) if is_periodic else r0[1:])
        orig_end_list.append(p_end[:, 0].copy())
        orig_ubd_list.append(old_use_bd.copy())

        att_wall_v = (
            wwi_in[r0]
            if wwi_in is not None
            else cKDTree(wall_x).query(p0, k=1)[1].astype(np.int64)
        )

        bridge_node = np.zeros(n_cols, dtype=bool)
        for fst, ln in (g.wall_contact_intervals or ()):
            bridge_node[fst + 1 : fst + ln] = True

        # Target 1-row collar length: preserve original near-TE row-0 step when <= collar_ratio * c_num
        # (e.g. 0.111 c on default 6-panel s^2 wake, matching frozen-wake TE shape derivatives bit-for-bit),
        # capped at collar_ratio * c_num (~0.18 c) on sharp_te and ~0.055 c across fuselage root_bridge.
        s1_in = np.maximum(w_xyz_in[grid[1], 0] - p0[:, 0], 0.02 * c_num)
        sharp_step = np.minimum(s1_in, np.minimum(float(collar_ratio) * c_num, 0.35 * orig_len))
        br_step = np.minimum(float(bridge_collar_ratio) * c_num, sharp_step)
        step_arr = np.where(bridge_node, br_step, sharp_step).astype(np.float64)
        if np.any(bridge_node):
            for _ in range(3):
                if n_cols >= 3:
                    step_arr[1:-1] = 0.25 * step_arr[:-2] + 0.50 * step_arr[1:-1] + 0.25 * step_arr[2:]

        # Outward z-lift on bridge interior nodes using EACH node's own local outward vertical normal
        # so overhanging side-belly fuselage stations never lift inward into the solid.
        dz_lift = np.zeros(n_cols, dtype=np.float64)
        for fst, ln in (g.wall_contact_intervals or ()):
            if ln <= 1:
                continue
            mean_nz = float(np.mean(v_nrm[att_wall_v[fst + 1 : fst + ln], 2]))
            fallback_sgn = 1.0 if mean_nz >= -1e-6 else -1.0
            for k_i in range(1, ln):
                j_idx = fst + k_i
                taper = min(1.0, float(min(k_i, ln - k_i)) / 2.0)
                loc_nz = float(v_nrm[int(att_wall_v[j_idx]), 2])
                if abs(loc_nz) >= 0.15:
                    sgn_w = float(np.clip(loc_nz / 0.35, -1.0, 1.0))
                else:
                    sgn_w = 0.25 * fallback_sgn
                dz_lift[j_idx] = sgn_w * taper * min(0.30 * float(step_arr[j_idx]), 0.018 * c_num)

        p1 = p0.copy()
        p1[:, 0] = p0[:, 0] + step_arr
        p1[:, 2] = p0[:, 2] + dz_lift

        is_span_mirror = False
        if mesh.symmetry and n_cols >= 2:
            p0_mir = p0[::-1] * np.array([1.0, -1.0, 1.0])
            if np.allclose(p0, p0_mir, atol=1e-4 * c_num, rtol=0.0):
                is_span_mirror = True
                p1 = 0.5 * (p1 + p1[::-1] * np.array([1.0, -1.0, 1.0]))
                p1[np.abs(p0[:, 1]) <= tol_sym, 1] = 0.0

        # Shorten collar smoothly only when a non-self wall face obstructs the forward ray tube.
        non_br_v = [int(v) for v in att_wall_v[~bridge_node]]
        te_1r_f = set().union(*(v_to_f[vk] for vk in non_br_v)) if non_br_v else set()
        te_1r_v = set(wall_f[list(te_1r_f)].ravel().tolist()) if te_1r_f else set()
        sharp_te_2r = set().union(*(v_to_f[vk] for vk in te_1r_v)) if te_1r_v else set()

        k_near = min(16, len(wall_f))
        _, near_r0 = wall_tree.query(0.5 * (p0 + p1), k=k_near)
        if k_near == 1:
            near_r0 = near_r0[:, None]
        shortened = False
        new_steps = step_arr.copy()
        for j_c in range(n_cols):
            v0_id = int(att_wall_v[j_c])
            f_1r = v_to_f[v0_id]
            v_1r = set(wall_f[list(f_1r)].ravel().tolist()) if f_1r else {v0_id}
            f_2r = set().union(*(v_to_f[v_k] for v_k in v_1r))
            v_2r = set(wall_f[list(f_2r)].ravel().tolist()) if f_2r else v_1r
            f_3r = set().union(*(v_to_f[v_k] for v_k in v_2r))
            excl_fs = f_3r | sharp_te_2r
            cand_fs = [int(fi) for fi in near_r0[j_c] if int(fi) not in excl_fs]
            if not cand_fs:
                continue
            u_vec = p1[j_c] - p0[j_c]
            cur_l = float(np.linalg.norm(u_vec))
            if cur_l <= 0.018 * c_num:
                continue
            u_hat = u_vec / cur_l
            pts_q = p0[j_c][None, :] + np.array([[0.40], [0.70], [1.00]], dtype=np.float64) * u_vec[None, :]
            cp_q, _ = _closest_points_on_triangles(
                np.repeat(pts_q, len(cand_fs), axis=0),
                wall_tris[np.tile(cand_fs, 3)],
            )
            cp_q = cp_q.reshape(3, len(cand_fs), 3)
            rel = cp_q - p0[j_c][None, None, :]
            s_par = np.einsum("qfi,i->qf", rel, u_hat)
            s_clip = np.clip(s_par, 0.0, cur_l)
            d_perp = np.linalg.norm(rel - s_clip[:, :, None] * u_hat[None, None, :], axis=2)
            r_tube = min(0.20 * cur_l, 0.025 * c_num)
            hit_m = (s_par > max(0.015 * c_num, 0.18 * cur_l)) & (d_perp < r_tube)
            if not np.any(hit_m):
                continue
            s_min = float(s_par[hit_m].min())
            cand_l = max(0.018 * c_num, min(cur_l, 0.40 * s_min))
            if cand_l < 0.95 * cur_l:
                new_steps[j_c] = cand_l
                shortened = True
        if shortened:
            for _ in range(2):
                if n_cols >= 3:
                    mid_s = np.minimum(new_steps[1:-1], 0.5 * (new_steps[:-2] + new_steps[2:]) * 1.15)
                    new_steps[1:-1] = 0.6 * mid_s + 0.2 * (new_steps[:-2] + new_steps[2:])
            p1 = p0.copy()
            p1[:, 0] = p0[:, 0] + new_steps
            p1[:, 2] = p0[:, 2] + dz_lift * (new_steps / np.maximum(step_arr, 1e-12))
            if is_span_mirror:
                p1 = 0.5 * (p1 + p1[::-1] * np.array([1.0, -1.0, 1.0]))
                p1[np.abs(p0[:, 1]) <= tol_sym, 1] = 0.0

        # Construct the 1-row near-TE resolved collar group (2 * n_cols nodes, 2 * n_strips faces).
        if is_periodic:
            qa = np.arange(0, n_cols, dtype=np.int64)
            qb = np.arange(n_cols, 2 * n_cols, dtype=np.int64)
            qc = n_cols + np.roll(qa, -1)
            qd = np.roll(qa, -1)
        else:
            qa = np.arange(0, n_cols - 1, dtype=np.int64)
            qb = np.arange(n_cols, 2 * n_cols - 1, dtype=np.int64)
            qc = np.arange(n_cols + 1, 2 * n_cols, dtype=np.int64)
            qd = np.arange(1, n_cols, dtype=np.int64)
        f1 = np.where(old_use_bd[:, None], np.stack((qa, qb, qd), -1), np.stack((qa, qb, qc), -1))
        f2 = np.where(old_use_bd[:, None], np.stack((qb, qc, qd), -1), np.stack((qa, qc, qd), -1))
        w_faces_1 = np.stack((f1, f2), axis=1).reshape(-1, 3)
        w_xyz_1 = np.vstack((p0, p1))
        g_hat_0 = g_hat_in[r0]
        g_hat_1 = np.vstack((g_hat_0, g_hat_0))
        wwi_1 = None if wwi_in is None else np.concatenate((wwi_in[r0], wwi_in[r0]))
        mst_1 = None if mst_in is None else np.concatenate((mst_in[r0], mst_in[r0]))

        g_1row = replace(
            g,
            wake_xyz=w_xyz_1,
            wake_faces=w_faces_1,
            gamma_hat=g_hat_1,
            wake_wall_indices=wwi_1,
            material_station=mst_1,
            wake_attachment_nodes=np.arange(n_cols, dtype=np.int64),
        )
        new_groups.append(g_1row)

        # Probe downstream ray corridor s in [0.05 c, max(6 c, orig_len)] for body proximity / penetration.
        all_att_v = set(int(v) for v in att_wall_v.tolist())
        att_f_1r = set().union(*(v_to_f[v] for v in all_att_v)) if all_att_v else set()
        att_arr = np.zeros(len(wall_f), dtype=bool)
        if att_f_1r:
            att_arr[list(att_f_1r)] = True

        p1_b = np.roll(p1, -1, axis=0) if is_periodic else p1[1:]
        p1_a = p1 if is_periodic else p1[:-1]
        p_end_b = np.roll(p_end, -1, axis=0) if is_periodic else p_end[1:]
        p_end_a = p_end if is_periodic else p_end[:-1]
        mids = 0.5 * (p1_a + p1_b)
        s_max_probe = max(6.0 * c_num, float(np.max(orig_len)))
        s_probes = np.geomspace(0.05 * c_num, s_max_probe, 18)
        probe_pts = mids[:, None, :] + s_probes[None, :, None] * np.array([[[1.0, 0.0, 0.0]]])
        flat_pr = probe_pts.reshape(-1, 3)
        k_q = min(10, len(wall_f))
        _, near_ids = wall_tree.query(flat_pr, k=k_q)
        if k_q == 1:
            near_ids = near_ids[:, None]
        cp_all, _ = _closest_points_on_triangles(
            np.repeat(flat_pr, k_q, axis=0),
            wall_tris[near_ids.ravel()],
        )
        d_all = np.linalg.norm(cp_all.reshape(len(flat_pr), k_q, 3) - flat_pr[:, None, :], axis=2)
        if att_f_1r:
            d_all = np.where(att_arr[near_ids], np.inf, d_all)
        min_d_strip = d_all.min(axis=1).reshape(n_strips, len(s_probes)).min(axis=1)
        wn_pr = np.abs(_solid_angle_winding_number(flat_pr, wall_x, wall_f)).reshape(n_strips, len(s_probes)).max(axis=1)
        min_d_strip = np.where(wn_pr > 0.22, 0.0, min_d_strip)

        if is_span_mirror and not is_periodic:
            min_d_strip = np.minimum(min_d_strip, min_d_strip[::-1])

        r_in = float(r_inner_ratio) * c_num
        r_out = max(float(r_outer_ratio) * c_num, r_in + 1e-6 * c_num)
        u_raw = np.clip((r_out - min_d_strip) / (r_out - r_in), 0.0, 1.0)
        w_hit = u_raw * u_raw * u_raw * (10.0 + u_raw * (-15.0 + 6.0 * u_raw))

        r_sh = float(r_shield_ratio) * c_num
        hit_g = np.exp(-((min_d_strip / max(r_sh, 1e-9)) ** 2))
        strip_sub_r = 0.25 * np.linalg.norm(p1_b - p1_a, axis=1) / c_num
        sig_far_r = np.maximum(float(core_ratio) + float(hit_core_ratio) * hit_g, 0.75 * strip_sub_r)
        if is_periodic:
            sig_node_a_r = 0.5 * (sig_far_r + np.roll(sig_far_r, 1))
            sig_node_b_r = 0.5 * (sig_far_r + np.roll(sig_far_r, -1))
        else:
            sig_node_r = np.empty(n_cols, dtype=np.float64)
            sig_node_r[0] = sig_far_r[0]
            sig_node_r[-1] = sig_far_r[-1]
            if n_cols > 2:
                sig_node_r[1:-1] = 0.5 * (sig_far_r[:-1] + sig_far_r[1:])
            sig_node_a_r = sig_node_r[:-1]
            sig_node_b_r = sig_node_r[1:]
        s_buf_r = np.minimum(0.18, 0.45 * np.maximum(min_d_strip / c_num, 0.02))
        sig_j_r = np.full(n_strips, 2e-4, dtype=np.float64)

        far_dx_g = np.maximum(
            0.5 * ((p_end_a[:, 0] - p1_a[:, 0]) + (p_end_b[:, 0] - p1_b[:, 0])),
            0.25 * c_num,
        )
        if is_span_mirror and not is_periodic:
            far_dx_g = 0.5 * (far_dx_g + far_dx_g[::-1])

        p1a_ids = wake_node_offset + qb
        p1b_ids = wake_node_offset + qc
        wake_node_offset += 2 * n_cols

        p1a_list.append(p1a_ids)
        p1b_list.append(p1b_ids)
        ubd_list.append(old_use_bd)
        fdx_list.append(far_dx_g)
        wh_list.append(w_hit)
        sj_list.append(sig_j_r)
        sb_list.append(s_buf_r)
        sna_list.append(sig_node_a_r)
        snb_list.append(sig_node_b_r)
        sf_list.append(sig_far_r)
        g_strip_counts.append(n_strips)
        g_soft_counts.append(2 * int(np.count_nonzero(w_hit > 1e-12)))

        soft_collar_tri = np.repeat(w_hit > 0.25, 2)
        soft_masks_per_group.append(soft_collar_tri)
        clean_masks_per_group.append(np.ones(2 * n_strips, dtype=bool))

    # Enforce exact mirror symmetry across separate Left/Right off-center wake groups when mesh.symmetry is True.
    if len(new_groups) >= 2 and mesh.symmetry:
        for i_g in range(len(new_groups)):
            for j_g in range(i_g + 1, len(new_groups)):
                if g_strip_counts[i_g] == 0 or g_strip_counts[i_g] != g_strip_counts[j_g]:
                    continue
                ga, gb = new_groups[i_g], new_groups[j_g]
                if len(ga.te_xyz) == len(gb.te_xyz) and np.allclose(
                    ga.te_xyz * np.array([1.0, -1.0, 1.0]), gb.te_xyz[::-1], atol=1e-4 * c_num
                ):
                    wh_comb = np.maximum(wh_list[i_g], wh_list[j_g][::-1])
                    wh_list[i_g] = wh_comb.copy()
                    wh_list[j_g] = wh_comb[::-1].copy()
                    sf_comb = np.maximum(sf_list[i_g], sf_list[j_g][::-1])
                    sf_list[i_g] = sf_comb.copy()
                    sf_list[j_g] = sf_comb[::-1].copy()
                    sb_comb = np.minimum(sb_list[i_g], sb_list[j_g][::-1])
                    sb_list[i_g] = sb_comb.copy()
                    sb_list[j_g] = sb_comb[::-1].copy()
                    for idx_pair in (i_g, j_g):
                        sfr = sf_list[idx_pair]
                        snr = np.empty(len(sfr) + 1, dtype=np.float64)
                        snr[0], snr[-1] = sfr[0], sfr[-1]
                        if len(sfr) > 1:
                            snr[1:-1] = 0.5 * (sfr[:-1] + sfr[1:])
                        sna_list[idx_pair] = snr[:-1]
                        snb_list[idx_pair] = snr[1:]
                        g_soft_counts[idx_pair] = 2 * int(np.count_nonzero(wh_list[idx_pair] > 1e-12))
                        soft_masks_per_group[idx_pair] = np.repeat(wh_list[idx_pair] > 0.25, 2)

    if not p1a_list:
        return replace(mesh, groups=tuple(new_groups), wake_collision_mode="soft_core_w1", w1_partition=None)

    wh_all = np.concatenate(wh_list)
    part = W1WakePartition(
        soft_wake_mask=np.concatenate(soft_masks_per_group),
        clean_wake_mask=np.concatenate(clean_masks_per_group),
        p1_node_a=np.concatenate(p1a_list),
        p1_node_b=np.concatenate(p1b_list),
        use_bd=np.concatenate(ubd_list),
        far_dx=np.concatenate(fdx_list),
        w_hit=wh_all,
        sigma_junc_ratio=np.concatenate(sj_list),
        s_buf_ratio=np.concatenate(sb_list),
        sigma_node_a_ratio=np.concatenate(sna_list),
        sigma_node_b_ratio=np.concatenate(snb_list),
        sigma_far_ratio=np.concatenate(sf_list),
        core_ratio=float(core_ratio),
        shield_ratio=float(r_shield_ratio),
        n_soft_faces=2 * int(np.count_nonzero(wh_all > 1e-12)),
        n_pot_strips=int(np.count_nonzero((1.0 - wh_all) > 1e-12)),
        group_strip_counts=tuple(g_strip_counts),
        group_soft_counts=tuple(g_soft_counts),
        orig_wake_panels=int(max_orig_wp),
        orig_wake_end_x=tuple(orig_end_list),
        orig_use_bd=tuple(orig_ubd_list),
    )
    return replace(mesh, groups=tuple(new_groups), wake_collision_mode="soft_core_w1", w1_partition=part)


def build_w1_virtual_pot_wake_torch(
    part: W1WakePartition,
    wake_xyz_t: torch.Tensor,    # [N_wake_nodes, 3]
    basis_t: torch.Tensor,       # [N_wake_nodes, N_gamma_eff]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build differentiable virtual analytic potential far-closure triangles for clean strips."""
    pot_mask_np = (1.0 - part.w_hit) > 1e-12
    if not bool(np.any(pot_mask_np)):
        return None
    dev = wake_xyz_t.device
    dt = wake_xyz_t.dtype
    pm = torch.as_tensor(pot_mask_np, dtype=torch.bool, device=dev)
    ida = torch.as_tensor(part.p1_node_a, dtype=torch.long, device=dev)[pm]
    idb = torch.as_tensor(part.p1_node_b, dtype=torch.long, device=dev)[pm]
    ubd = torch.as_tensor(part.use_bd, dtype=torch.bool, device=dev)[pm]
    fdx = torch.as_tensor(part.far_dx, dtype=dt, device=dev)[pm]
    w_pot = torch.as_tensor(1.0 - part.w_hit, dtype=dt, device=dev)[pm][:, None]

    qa = wake_xyz_t[ida]
    qd = wake_xyz_t[idb]
    ex_shift = torch.stack((fdx, torch.zeros_like(fdx), torch.zeros_like(fdx)), dim=-1)
    qb = qa + ex_shift
    qc = qd + ex_shift

    ha = w_pot * basis_t[ida]
    hb = w_pot * basis_t[idb]

    t1 = torch.where(ubd[:, None, None], torch.stack((qa, qb, qd), dim=1), torch.stack((qa, qb, qc), dim=1))
    t2 = torch.where(ubd[:, None, None], torch.stack((qb, qc, qd), dim=1), torch.stack((qa, qc, qd), dim=1))
    b1 = torch.where(ubd[:, None, None], torch.stack((ha, ha, hb), dim=1), torch.stack((ha, ha, hb), dim=1))
    b2 = torch.where(ubd[:, None, None], torch.stack((ha, hb, hb), dim=1), torch.stack((ha, hb, hb), dim=1))

    pot_tris = torch.stack((t1, t2), dim=1).reshape(-1, 3, 3)
    pot_basis = torch.stack((b1, b2), dim=1).reshape(-1, basis_t.shape[1])
    m_pot = int(pot_tris.shape[0])
    pot_dofs = torch.arange(3 * m_pot, dtype=torch.long, device=dev).reshape(m_pot, 3)
    return pot_tris, pot_dofs, pot_basis


def _linear_vortex_segment_basis_torch(
    p_a: torch.Tensor,           # [S, 3]
    p_b: torch.Tensor,           # [S, 3]
    h_a: torch.Tensor,           # [S, G]
    h_b: torch.Tensor,           # [S, G]
    x_sub: torch.Tensor,         # [Q, 3]
    sigma: torch.Tensor,         # [S]
    *,
    sign: float = 1.0,
) -> torch.Tensor:
    """Exact Rosenhead-regularized linear-strength vortex segment velocity basis [Q, 3, G]."""
    inv_4pi = float(sign) / (4.0 * math.pi)
    n_q = int(x_sub.shape[0])
    n_g = int(h_a.shape[1])
    d = p_b - p_a
    L2 = (d * d).sum(dim=-1).clamp_min(1e-30)
    c2 = (sigma * sigma)[None, :]
    ra = x_sub[:, None, :] - p_a[None, :, :]
    rb = x_sub[:, None, :] - p_b[None, :, :]
    Ra = torch.sqrt((ra * ra).sum(dim=-1) + c2)
    Rb = torch.sqrt((rb * rb).sum(dim=-1) + c2)
    cross_dr = torch.linalg.cross(d[None, :, :].expand_as(ra), ra, dim=-1)
    cr2 = (cross_dr * cross_dr).sum(dim=-1)
    delta2 = cr2 + L2[None, :] * c2
    ra_d = (ra * d[None, :, :]).sum(dim=-1)
    rb_d = (rb * d[None, :, :]).sum(dim=-1)
    I0 = (ra_d / Ra - rb_d / Rb) / delta2
    J1 = ((1.0 / Ra - 1.0 / Rb) + ra_d * I0) / L2[None, :]
    J0 = I0 - J1
    v_q = x_sub.new_zeros((n_q, 3, n_g))
    for ax in range(3):
        c_ax = inv_4pi * cross_dr[:, :, ax]
        v_q[:, ax, :] = (c_ax * J0) @ h_a + (c_ax * J1) @ h_b
    return v_q


def _semi_infinite_fuzzy_block_eval(
    p1_a: torch.Tensor,          # [S, 3]
    p1_b: torch.Tensor,          # [S, 3]
    h_a: torch.Tensor,           # [S, G]
    h_b: torch.Tensor,           # [S, G]
    x_sub: torch.Tensor,         # [Q, 3]
    sigma_junc: torch.Tensor,    # [S]
    s_buf: torch.Tensor,         # [S]
    sigma_node_a: torch.Tensor,  # [S]
    sigma_node_b: torch.Tensor,  # [S]
    sigma_far: torch.Tensor,     # [S]
) -> torch.Tensor:
    """Self-contained per-strip Stokes Biot-Savart velocity [Q, 3, G] for semi-infinite P1 strips."""
    inv_4pi = 1.0 / (4.0 * math.pi)
    v_q = _linear_vortex_segment_basis_torch(p1_a, p1_b, h_a, h_b, x_sub, sigma_junc, sign=1.0)

    def _add_ray(
        origins: torch.Tensor,
        strengths: torch.Tensor,
        sb: torch.Tensor,
        sig_b: torch.Tensor,
        sig_f: torch.Tensor,
    ) -> None:
        r0 = x_sub[:, None, :] - origins[None, :, :]
        x0, ry, rz = r0[:, :, 0], r0[:, :, 1], r0[:, :, 2]
        rp2 = ry * ry + rz * rz
        x1 = x0 - sb[None, :]
        cb2_l = (sig_b * sig_b)[None, :]
        cf2_l = (sig_f * sig_f)[None, :]
        R0_b = torch.sqrt(rp2 + x0 * x0 + cb2_l)
        R1_b = torch.sqrt(rp2 + x1 * x1 + cb2_l)
        fac_b = inv_4pi * (x0 / R0_b - x1 / R1_b) / (rp2 + cb2_l)
        R1_f = torch.sqrt(rp2 + x1 * x1 + cf2_l)
        fac_f = inv_4pi * (1.0 + x1 / R1_f) / (rp2 + cf2_l)
        fac = fac_b + fac_f
        v_q[:, 1, :] = v_q[:, 1, :] + ((-rz) * fac) @ strengths
        v_q[:, 2, :] = v_q[:, 2, :] + ((+ry) * fac) @ strengths

    _add_ray(p1_a, -h_a, s_buf, sigma_junc, sigma_node_a)
    _add_ray(p1_b, +h_b, s_buf, sigma_junc, sigma_node_b)

    dh_raw = -(h_b - h_a)
    for tm, wm in zip(_GL4_X, _GL4_W):
        sig_t = (1.0 - tm) * sigma_node_a + tm * sigma_node_b
        sig_f_m = torch.maximum(sigma_far, sig_t)
        _add_ray((1.0 - tm) * p1_a + tm * p1_b, wm * dh_raw, s_buf, sigma_junc, sig_f_m)

    return v_q


def eval_w1_far_velocity_torch(
    part: W1WakePartition,
    c_num: float,
    wake_xyz_t: torch.Tensor,    # [N_wake_nodes, 3]
    basis_full_t: torch.Tensor,  # [N_wake_nodes, N_gamma_full]
    wall_tris_t: torch.Tensor,   # [N_wall, 3, 3]
    *,
    source_chunk: int = 128,
    target_face_chunk: int = 256,
    checkpoint_blocks: bool = True,
) -> torch.Tensor | None:
    """Evaluate 4-subtriangle-averaged semi-infinite diffused wake velocity [N_wall, 3, N_gamma]."""
    fuz_mask_np = part.w_hit > 1e-12
    if not bool(np.any(fuz_mask_np)):
        return None
    dev = wall_tris_t.device
    dt = wall_tris_t.dtype
    n_wall = int(wall_tris_t.shape[0])
    n_gamma = int(basis_full_t.shape[1])
    out = torch.zeros((n_wall, 3, n_gamma), dtype=dt, device=dev)
    if n_wall == 0 or n_gamma == 0:
        return out

    fm = torch.as_tensor(fuz_mask_np, dtype=torch.bool, device=dev)
    ida = torch.as_tensor(part.p1_node_a, dtype=torch.long, device=dev)[fm]
    idb = torch.as_tensor(part.p1_node_b, dtype=torch.long, device=dev)[fm]
    w_fuz = torch.as_tensor(part.w_hit, dtype=dt, device=dev)[fm][:, None]

    p1_a = wake_xyz_t[ida]
    p1_b = wake_xyz_t[idb]
    ha_full = w_fuz * basis_full_t[ida]
    hb_full = w_fuz * basis_full_t[idb]

    scale = float(c_num)
    sj = torch.as_tensor(part.sigma_junc_ratio, dtype=dt, device=dev)[fm] * scale
    sb = torch.as_tensor(part.s_buf_ratio, dtype=dt, device=dev)[fm] * scale
    sna = torch.as_tensor(part.sigma_node_a_ratio, dtype=dt, device=dev)[fm] * scale
    snb = torch.as_tensor(part.sigma_node_b_ratio, dtype=dt, device=dev)[fm] * scale
    sf = torch.as_tensor(part.sigma_far_ratio, dtype=dt, device=dev)[fm] * scale

    use_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (wake_xyz_t, basis_full_t, wall_tris_t)
    )
    if not use_grad:
        col_mag = torch.maximum(ha_full.abs().amax(dim=0), hb_full.abs().amax(dim=0))
        act_cols = torch.nonzero(col_mag > 1e-15, as_tuple=False).reshape(-1)
        if act_cols.numel() == 0:
            return out
        ha_act = ha_full[:, act_cols]
        hb_act = hb_full[:, act_cols]
        eff_sc = max(source_chunk, 256)
        eff_tc = max(target_face_chunk, 512)
    else:
        act_cols = None
        ha_act = ha_full
        hb_act = hb_full
        eff_sc = source_chunk
        eff_tc = target_face_chunk

    n_src = int(p1_a.shape[0])
    g_act = int(ha_act.shape[1])
    bary4 = wall_tris_t.new_tensor(_MEDIAL_4_BARY)

    for f0 in range(0, n_wall, eff_tc):
        f1 = min(n_wall, f0 + eff_tc)
        pts_4 = torch.einsum("mk,fkd->fmd", bary4, wall_tris_t[f0:f1]).reshape(-1, 3)
        acc_block = torch.zeros((len(pts_4), 3, g_act), dtype=dt, device=dev)
        for s0 in range(0, n_src, eff_sc):
            s1 = min(n_src, s0 + eff_sc)
            args = (
                p1_a[s0:s1], p1_b[s0:s1], ha_act[s0:s1], hb_act[s0:s1], pts_4,
                sj[s0:s1], sb[s0:s1], sna[s0:s1], snb[s0:s1], sf[s0:s1],
            )
            if use_grad and checkpoint_blocks:
                part_v = torch.utils.checkpoint.checkpoint(
                    _semi_infinite_fuzzy_block_eval, *args, use_reentrant=False,
                )
            else:
                part_v = _semi_infinite_fuzzy_block_eval(*args)
            acc_block = acc_block + part_v
        face_avg = acc_block.reshape(f1 - f0, 4, 3, g_act).mean(dim=1)
        if act_cols is not None:
            out[f0:f1, :, act_cols] = face_avg
        else:
            out[f0:f1] = face_avg
    return out


def _soft_block_eval(
    t_sub: torch.Tensor,      # [S, 3, 3]
    h_sub: torch.Tensor,      # [S, 3, G]
    x_sub: torch.Tensor,      # [Q, 3]
    r_core: torch.Tensor,     # scalar tensor
) -> torch.Tensor:
    """Stokes-consistent finite-core P1 doublet velocity [Q, 3, G] for finite wake triangles."""
    c2 = r_core * r_core
    inv_4pi = 1.0 / (4.0 * math.pi)

    e1 = t_sub[:, 1] - t_sub[:, 0]
    e2 = t_sub[:, 2] - t_sub[:, 0]
    raw = torch.linalg.cross(e1, e2)
    area2 = torch.linalg.vector_norm(raw, dim=1).clamp_min(1e-30)
    normal = raw / area2[:, None]
    g1 = torch.linalg.cross(e2, normal) / area2[:, None]
    g2 = torch.linalg.cross(normal, e1) / area2[:, None]
    G_tri = torch.stack((-g1 - g2, g1, g2), dim=1)
    grad_h = torch.einsum("skd,skg->sdg", G_tri, h_sub)
    omega = torch.linalg.cross(normal[:, :, None].expand_as(grad_h), grad_h, dim=1)

    bary_q = t_sub.new_tensor(_DUNAVANT_7_BARY)
    wq = t_sub.new_tensor(_DUNAVANT_7_WEIGHTS)
    y_quad = torch.einsum("mk,skd->smd", bary_q, t_sub)
    w_area = (0.5 * area2)[:, None] * wq[None, :]

    rx = x_sub[:, None, None, :] - y_quad[None, :, :, :]
    r2 = (rx * rx).sum(dim=-1) + c2
    inv_r3 = inv_4pi * w_area[None, :, :] / (r2 * torch.sqrt(r2))
    ker_sheet = (rx * inv_r3.unsqueeze(-1)).sum(dim=2)
    v_sheet = torch.stack(
        (
            torch.einsum("sg,qs->qg", omega[:, 1, :], ker_sheet[:, :, 2])
            - torch.einsum("sg,qs->qg", omega[:, 2, :], ker_sheet[:, :, 1]),
            torch.einsum("sg,qs->qg", omega[:, 2, :], ker_sheet[:, :, 0])
            - torch.einsum("sg,qs->qg", omega[:, 0, :], ker_sheet[:, :, 2]),
            torch.einsum("sg,qs->qg", omega[:, 0, :], ker_sheet[:, :, 1])
            - torch.einsum("sg,qs->qg", omega[:, 1, :], ker_sheet[:, :, 0]),
        ),
        dim=1,
    )

    v_edge = torch.zeros_like(v_sheet)
    for k0, k1 in ((0, 1), (1, 2), (2, 0)):
        pa = t_sub[:, k0]
        pb = t_sub[:, k1]
        ha = h_sub[:, k0, :]
        hb = h_sub[:, k1, :]
        d = pb - pa
        L2 = (d * d).sum(dim=-1).clamp_min(1e-30)

        ra = x_sub[:, None, :] - pa[None, :, :]
        rb = x_sub[:, None, :] - pb[None, :, :]
        Ra = torch.sqrt((ra * ra).sum(dim=-1) + c2)
        Rb = torch.sqrt((rb * rb).sum(dim=-1) + c2)

        cross_dr = torch.linalg.cross(d[None, :, :].expand_as(ra), ra, dim=-1)
        cr2 = (cross_dr * cross_dr).sum(dim=-1)
        delta2 = cr2 + L2[None, :] * c2

        ra_d = (ra * d[None, :, :]).sum(dim=-1)
        rb_d = (rb * d[None, :, :]).sum(dim=-1)
        I0 = (ra_d / Ra - rb_d / Rb) / delta2
        J1 = ((1.0 / Ra - 1.0 / Rb) + ra_d * I0) / L2[None, :]
        J0 = I0 - J1

        for ax in range(3):
            c_ax = (-inv_4pi) * cross_dr[:, :, ax]
            v_edge[:, ax, :] = (
                v_edge[:, ax, :]
                + (c_ax * J0) @ ha
                + (c_ax * J1) @ hb
            )

    return v_sheet + v_edge


def soft_wake_wall_velocity_torch(
    soft_tris: torch.Tensor,     # [M_soft, 3, 3]
    soft_basis: torch.Tensor,    # [M_soft, 3, N_gamma]
    wall_tris: torch.Tensor,     # [N_wall, 3, 3]
    r_core: float | torch.Tensor,
    *,
    source_chunk: int = 128,
    target_face_chunk: int = 256,
    checkpoint_blocks: bool = True,
) -> torch.Tensor:
    """Evaluate 4-subtriangle-averaged finite-core wake velocity basis [N_wall, 3, N_gamma]."""
    dev = wall_tris.device
    dt = wall_tris.dtype
    n_wall = int(wall_tris.shape[0])
    n_soft = int(soft_tris.shape[0])
    n_gamma = int(soft_basis.shape[2])
    out = torch.zeros((n_wall, 3, n_gamma), dtype=dt, device=dev)
    if n_wall == 0 or n_soft == 0 or n_gamma == 0:
        return out

    rc_t = r_core if torch.is_tensor(r_core) else torch.tensor(float(r_core), dtype=dt, device=dev)
    bary4 = wall_tris.new_tensor(_MEDIAL_4_BARY)
    use_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (soft_tris, soft_basis, wall_tris)
    )

    if not use_grad:
        act_cols = torch.nonzero(soft_basis.abs().amax(dim=(0, 1)) > 1e-15, as_tuple=False).reshape(-1)
        if act_cols.numel() == 0:
            return out
        h_act = soft_basis[:, :, act_cols]
        eff_sc = max(source_chunk, 256)
        eff_tc = max(target_face_chunk, 512)
    else:
        act_cols = None
        h_act = soft_basis
        eff_sc = source_chunk
        eff_tc = target_face_chunk

    g_act = int(h_act.shape[2])
    for f0 in range(0, n_wall, eff_tc):
        f1 = min(n_wall, f0 + eff_tc)
        pts_4 = torch.einsum("mk,fkd->fmd", bary4, wall_tris[f0:f1]).reshape(-1, 3)
        acc_block = torch.zeros((len(pts_4), 3, g_act), dtype=dt, device=dev)
        for s0 in range(0, n_soft, eff_sc):
            s1 = min(n_soft, s0 + eff_sc)
            if use_grad and checkpoint_blocks:
                part = torch.utils.checkpoint.checkpoint(
                    _soft_block_eval, soft_tris[s0:s1], h_act[s0:s1], pts_4, rc_t,
                    use_reentrant=False,
                )
            else:
                part = _soft_block_eval(soft_tris[s0:s1], h_act[s0:s1], pts_4, rc_t)
            acc_block = acc_block + part
        face_avg = acc_block.reshape(f1 - f0, 4, 3, g_act).mean(dim=1)
        if act_cols is not None:
            out[f0:f1, :, act_cols] = face_avg
        else:
            out[f0:f1] = face_avg
    return out


def batched_weak_source_vjp(
    triangles: torch.Tensor,     # [N_src, 3, 3]
    sigma_mat: torch.Tensor,     # [N_src, N_cols]
    points: torch.Tensor,        # [N_tgt, N_q, 3]
    test_weights: torch.Tensor,  # [N_tgt, N_q, 3]
    target_dofs: torch.Tensor,   # [N_tgt, 3]
    matrix_grads: torch.Tensor,  # [K, ndof, N_cols]
    *,
    self_faces: bool = True,
    target_face_offset: int = 0,
    face_chunk: int = 128,
    target_chunk: int = 512,
    device=None,
    _use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weak_source_matrix_torch VJPs for K RHS matrices in a single tile sweep.

    Returns ``(d_tri [K, N_src, 3, 3], d_sigma [K, N_src, N_cols], d_pts [K, N_tgt, N_q, 3], d_wts [K, N_tgt, N_q, 3])``.
    """
    dev = triangles.device if device is None else torch.device(device)
    tri = triangles.detach().to(device=dev, dtype=DTYPE)
    sig = sigma_mat.detach().to(device=dev, dtype=DTYPE)
    pts = points.detach().to(device=dev, dtype=DTYPE)
    wts = test_weights.detach().to(device=dev, dtype=DTYPE)
    tdofs = target_dofs.to(device=dev, dtype=torch.long)
    mg = matrix_grads.detach().to(device=dev, dtype=DTYPE)

    k_rhs = int(mg.shape[0])
    ntarget, nq = int(pts.shape[0]), int(pts.shape[1])
    nsource, ncols = int(sig.shape[0]), int(sig.shape[1])

    if k_rhs == 0 or ntarget == 0 or nsource == 0 or ncols == 0:
        d_tri = torch.zeros((k_rhs, nsource, 3, 3), dtype=DTYPE, device=dev)
        d_sig = torch.zeros((k_rhs, nsource, ncols), dtype=DTYPE, device=dev)
        d_pts = torch.zeros((k_rhs, ntarget, nq, 3), dtype=DTYPE, device=dev)
        d_wts = torch.zeros((k_rhs, ntarget, nq, 3), dtype=DTYPE, device=dev)
        return (
            d_tri.to(device=triangles.device),
            d_sig.to(device=sigma_mat.device),
            d_pts.to(device=points.device),
            d_wts.to(device=test_weights.device),
        )

    if _use_triton and dev.type == "cuda" and tri.dtype == torch.float64 and nq <= 25:
        from .p1_assembly_torch import _source_invariants_torch
        from .p1_triton_kernels import triton_available, triton_weak_source_bwd
        if triton_available(dev):
            tri_grads, sig_grads, pts_grads, wts_grads = [], [], [], []
            with torch.enable_grad():
                tri_leaf = tri.detach().requires_grad_(True)
                inv = _source_invariants_torch(tri_leaf, check=False)
                inv_det = tuple(t.detach() for t in inv)
                for k in range(k_rhs):
                    d_t_dir, d_n, d_ll, d_out, d_sig_k, d_pts_k, d_wts_k = triton_weak_source_bwd(
                        inv_det, sig, pts, wts, tdofs, mg[k],
                        self_faces=bool(self_faces),
                        target_face_offset=int(target_face_offset),
                    )
                    (d_tri_inv,) = torch.autograd.grad(
                        (inv[1], inv[4], inv[5]), (tri_leaf,), (d_n, d_ll, d_out),
                        retain_graph=(k < k_rhs - 1),
                    )
                    tri_grads.append((d_t_dir + d_tri_inv).to(device=triangles.device))
                    sig_grads.append(d_sig_k.to(device=sigma_mat.device))
                    pts_grads.append(d_pts_k.to(device=points.device))
                    wts_grads.append(d_wts_k.to(device=test_weights.device))
            return (
                torch.stack(tri_grads, dim=0),
                torch.stack(sig_grads, dim=0),
                torch.stack(pts_grads, dim=0),
                torch.stack(wts_grads, dim=0),
            )

    d_tri = torch.zeros((k_rhs, nsource, 3, 3), dtype=DTYPE, device=dev)
    d_sig = torch.zeros((k_rhs, nsource, ncols), dtype=DTYPE, device=dev)
    d_pts = torch.zeros((k_rhs, ntarget, nq, 3), dtype=DTYPE, device=dev)
    d_wts = torch.zeros((k_rhs, ntarget, nq, 3), dtype=DTYPE, device=dev)

    eff_fc = max(int(face_chunk), 128) if dev.type == "cuda" else max(nsource, 1)
    eff_tc = max(int(target_chunk), 256) if dev.type == "cuda" else max(ntarget, 1)
    src_ids = torch.arange(nsource, dtype=torch.long, device=dev)

    with torch.enable_grad():
        for t0 in range(0, ntarget, eff_tc):
            t1 = min(ntarget, t0 + eff_tc)
            nf = t1 - t0
            pts_flat_det = pts[t0:t1].reshape(-1, 3)
            wts_sub = wts[t0:t1]
            td_sub = tdofs[t0:t1]
            m_td = mg.index_select(1, td_sub.reshape(-1)).reshape(k_rhs, nf, 3, ncols)
            psi_chunk = torch.einsum("fqc,kfcg->kfqg", wts_sub, m_td).reshape(k_rhs, nf * nq, ncols)
            if self_faces:
                t_face_ids = torch.arange(
                    target_face_offset + t0, target_face_offset + t1,
                    dtype=torch.long, device=dev,
                ).repeat_interleave(nq)
            else:
                t_face_ids = None
            phi_flat = torch.zeros((nf * nq, ncols), dtype=DTYPE, device=dev)
            p_acc = torch.zeros((k_rhs, nf * nq, 3), dtype=DTYPE, device=dev)
            for s0 in range(0, nsource, eff_fc):
                s1 = min(nsource, s0 + eff_fc)
                mask = (t_face_ids[:, None] == src_ids[None, s0:s1]) if self_faces else None
                block_tri = tri[s0:s1].detach().requires_grad_(True)
                pts_leaf = pts_flat_det.detach().requires_grad_(True)
                G_blk = _single_layer_block(block_tri, pts_leaf, mask)
                G_det = G_blk.detach()
                sig_sub = sig[s0:s1]
                phi_flat.addmm_(G_det, sig_sub)
                d_sig[:, s0:s1, :].add_(torch.einsum("ps,kpg->ksg", G_det, psi_chunk))
                seeds_G = torch.matmul(psi_chunk, sig_sub.t())
                for k in range(k_rhs):
                    dt_k, dx_k = torch.autograd.grad(
                        G_blk, (block_tri, pts_leaf),
                        grad_outputs=seeds_G[k],
                        retain_graph=(k < k_rhs - 1),
                    )
                    d_tri[k, s0:s1].add_(dt_k)
                    p_acc[k].add_(dx_k)
            d_pts[:, t0:t1] = p_acc.reshape(k_rhs, nf, nq, 3)
            d_wts[:, t0:t1] = torch.einsum("fqg,kfcg->kfqc", phi_flat.reshape(nf, nq, ncols), m_td)

    return (
        d_tri.to(device=triangles.device),
        d_sig.to(device=sigma_mat.device),
        d_pts.to(device=points.device),
        d_wts.to(device=test_weights.device),
    )


class _CachedWeakSource(torch.autograd.Function):
    """Reuse preassembled W_soft in forward and evaluate exact tiled VJP in backward."""

    @staticmethod
    def forward(
        ctx,
        cached_matrix: torch.Tensor,
        tri: torch.Tensor,
        sig: torch.Tensor,
        pts: torch.Tensor,
        wts: torch.Tensor,
        tdofs: torch.Tensor,
        self_faces: bool,
        target_face_offset: int,
        face_chunk: int,
        target_chunk: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(tri, sig, pts, wts, tdofs)
        ctx.self_faces = bool(self_faces)
        ctx.target_face_offset = int(target_face_offset)
        ctx.face_chunk = int(face_chunk)
        ctx.target_chunk = int(target_chunk)
        return cached_matrix.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tri, sig, pts, wts, tdofs = ctx.saved_tensors
        d_tri, d_sig, d_pts, d_wts = batched_weak_source_vjp(
            tri,
            sig,
            pts,
            wts,
            tdofs,
            grad_out.unsqueeze(0),
            self_faces=ctx.self_faces,
            target_face_offset=ctx.target_face_offset,
            face_chunk=ctx.face_chunk,
            target_chunk=ctx.target_chunk,
            device=tri.device,
        )
        return (None, d_tri[0], d_sig[0], d_pts[0], d_wts[0], None, None, None, None, None)


def weak_source_matrix_torch(
    triangles: torch.Tensor,     # [N_src, 3, 3]
    sigma_mat: torch.Tensor,     # [N_src, N_cols]
    points: torch.Tensor,        # [N_tgt, N_q, 3]
    test_weights: torch.Tensor,  # [N_tgt, N_q, 3]
    target_dofs: torch.Tensor,   # [N_tgt, 3]
    ndof: int,
    *,
    self_faces: bool = True,
    target_face_offset: int = 0,
    face_chunk: int = 64,
    target_chunk: int = 512,
    device=None,
    checkpoint_blocks: bool = True,
    cached_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-column weak P1 single-layer source operator S_weak(sigma_mat) -> [ndof, N_cols]."""
    tri = torch.as_tensor(triangles, dtype=DTYPE, device=device)
    sig = torch.as_tensor(sigma_mat, dtype=DTYPE, device=tri.device)
    pts = torch.as_tensor(points, dtype=DTYPE, device=tri.device)
    wts = torch.as_tensor(test_weights, dtype=DTYPE, device=tri.device)
    tdofs = torch.as_tensor(target_dofs, dtype=torch.long, device=tri.device)
    ntarget, nq = pts.shape[:2]
    nsource, ncols = sig.shape
    if cached_matrix is not None:
        mat = _CachedWeakSource.apply(
            cached_matrix.to(device=tri.device, dtype=DTYPE),
            tri,
            sig,
            pts,
            wts,
            tdofs,
            bool(self_faces),
            int(target_face_offset),
            int(face_chunk),
            int(target_chunk),
        )
        return mat.to(device=points.device)
    out = torch.zeros((ndof, ncols), dtype=DTYPE, device=tri.device)
    if ntarget == 0 or nsource == 0 or ncols == 0:
        return out

    use_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (tri, sig, pts, wts)
    )
    if not use_grad:
        act_rows = torch.nonzero(sig.abs().amax(dim=1) > 1e-15, as_tuple=False).reshape(-1)
        act_cols = torch.nonzero(sig.abs().amax(dim=0) > 1e-15, as_tuple=False).reshape(-1)
        if act_rows.numel() == 0 or act_cols.numel() == 0:
            return out
        tri_active = tri[act_rows]
        sig_active = sig[act_rows][:, act_cols]
        src_ids_active = act_rows
        eff_fc = max(face_chunk, 256)
        eff_tc = max(target_chunk, 1024)
    else:
        act_cols = None
        tri_active = tri
        sig_active = sig
        src_ids_active = torch.arange(nsource, dtype=torch.long, device=tri.device)
        eff_fc = face_chunk
        eff_tc = target_chunk

    n_act = int(tri_active.shape[0])
    c_act = int(sig_active.shape[1])
    out_act = torch.zeros((ndof, c_act), dtype=DTYPE, device=tri.device)

    def _chunk_pot_mat(t_sub, x_sub, s_sub, mask_sub):
        return _single_layer_block(t_sub, x_sub, mask_sub) @ s_sub

    from contextlib import nullcontext
    with (nullcontext() if use_grad else torch.no_grad()):
        for f0 in range(0, ntarget, eff_tc):
            f1 = min(ntarget, f0 + eff_tc)
            x_flat = pts[f0:f1].reshape(-1, 3)
            phi_flat = torch.zeros((len(x_flat), c_act), dtype=DTYPE, device=tri.device)
            if self_faces:
                t_face_ids = torch.arange(
                    target_face_offset + f0, target_face_offset + f1,
                    dtype=torch.long, device=tri.device,
                ).repeat_interleave(nq)
            else:
                t_face_ids = None
            for s0 in range(0, n_act, eff_fc):
                s1 = min(n_act, s0 + eff_fc)
                mask = (t_face_ids[:, None] == src_ids_active[None, s0:s1]) if self_faces else None
                if use_grad and checkpoint_blocks:
                    phi_chunk = torch.utils.checkpoint.checkpoint(
                        _chunk_pot_mat, tri_active[s0:s1], x_flat, sig_active[s0:s1], mask,
                        use_reentrant=False,
                    )
                else:
                    phi_chunk = _chunk_pot_mat(tri_active[s0:s1], x_flat, sig_active[s0:s1], mask)
                phi_flat = phi_flat + phi_chunk
            phi = phi_flat.reshape(f1 - f0, nq, c_act)
            contrib = torch.einsum("fqk,fqc->fkc", wts[f0:f1], phi).reshape(-1, c_act)
            idx_exp = tdofs[f0:f1].reshape(-1, 1).expand(-1, c_act)
            out_act = out_act.scatter_add(0, idx_exp, contrib)

    if act_cols is not None:
        out[:, act_cols] = out_act
        return out
    return out_act


def _const_filament_or_ray_basis_eval(
    seg_a: torch.Tensor,         # [S, 3]
    seg_b: torch.Tensor,         # [S, 3] (unit dir when is_ray=True)
    basis: torch.Tensor,         # [S, G]
    sigma: torch.Tensor,         # [S]
    x_sub: torch.Tensor,         # [Q, 3]
    *,
    is_ray: bool = False,
) -> torch.Tensor:
    """Rosenhead-Moore constant-strength finite filament or semi-infinite ray basis [Q, 3, G]."""
    inv_4pi = 1.0 / (4.0 * math.pi)
    if is_ray:
        t = seg_b / torch.linalg.vector_norm(seg_b, dim=-1, keepdim=True).clamp_min(1e-30)
        length = None
    else:
        diff = seg_b - seg_a
        length = torch.linalg.vector_norm(diff, dim=-1).clamp_min(1e-30)
        t = diff / length[:, None]
    r = x_sub[:, None, :] - seg_a[None, :, :]
    z = (r * t[None, :, :]).sum(dim=-1)
    rho = r - z[:, :, None] * t[None, :, :]
    d = (rho * rho).sum(dim=-1) + (sigma * sigma)[None, :]
    if is_ray:
        w = (1.0 + z * torch.rsqrt(d + z * z)) / d
    else:
        zm = z - length[None, :]
        w = (z * torch.rsqrt(d + z * z) - zm * torch.rsqrt(d + zm * zm)) / d
    cr = torch.linalg.cross(t[None, :, :].expand_as(rho), rho, dim=-1) * (inv_4pi * w)[:, :, None]
    out = x_sub.new_zeros((int(x_sub.shape[0]), 3, int(basis.shape[1])))
    for ax in range(3):
        out[:, ax, :] = cr[:, :, ax] @ basis
    return out


def potential_diaphragm_strip_mask(group, n_cols: int | None = None) -> np.ndarray:
    """Return boolean mask over spanwise strips kept as static analytic fuselage internal diaphragms.

    Marks ``wall_contact_intervals`` plus 1 adjacent wing-fuselage junction strip on each side
    (when at least 2 outer physical strips exist) so Green's exterior identity keeps the fuselage
    cut closed inside ``Omega_int`` while leaving outer lifting-wing wakes free to deform.
    """
    if n_cols is None:
        att = getattr(group, "wake_attachment_nodes", None)
        n_cols = 0 if att is None else len(att)
    n_strips = max(int(n_cols) - 1, 0)
    diaph = np.zeros(n_strips, dtype=bool)
    if n_strips == 0:
        return diaph
    for first, length in (getattr(group, "wall_contact_intervals", None) or ()):
        f0 = int(first)
        end = f0 + int(length)
        i0 = max(0, f0 - (1 if f0 >= 2 else 0))
        i1 = min(n_strips, end + (1 if end <= n_strips - 2 else 0))
        if i1 > i0:
            diaph[i0:i1] = True
    return diaph


def active_wake_strand_mask(group, n_cols: int | None = None) -> np.ndarray:
    """Return boolean mask over structured wake columns that touch at least one free physical strip.

    Wing-fuselage junction nodes touch one physical strip and stay True (preserving the
    wing-root vortex), whereas strictly interior smooth-wall diaphragm stations have zero free
    shed vorticity and return False.
    """
    if n_cols is None:
        att = getattr(group, "wake_attachment_nodes", None)
        n_cols = 0 if att is None else len(att)
    nc = int(n_cols)
    if nc <= 1:
        return np.ones(max(nc, 0), dtype=bool)
    is_phys_strip = ~potential_diaphragm_strip_mask(group, nc)
    active = np.zeros(nc, dtype=bool)
    active[:-1] |= is_phys_strip
    active[1:] |= is_phys_strip
    return active


def eval_far_strand_velocity_basis_torch(
    full_mesh,
    split_map: dict[str, int],
    grids: dict[str, np.ndarray],
    u_dir: np.ndarray,
    *,
    core_radius: float,
    diffusion_phys: float,
    local_chords: dict[str, np.ndarray] | None = None,
    wall_data=None,
    base_clearance: float = 0.0,
    attached_masks: dict[str, np.ndarray] | None = None,
    inter_group_core_scale: float = 1.0,
    impingement_core_scale: float = 1.0,
    query_wall_distance_fn=None,
    gpu_wall=None,
    device: str | torch.device = "cpu",
    source_chunk: int = 256,
    target_face_chunk: int = 512,
    frozen_w1_collar: bool = False,
) -> tuple[torch.Tensor | None, dict]:
    """Assemble Stokes-consistent 4-subtriangle-averaged wall velocity basis [N_wall, 3, N_gamma_full]
    for independent meshless node-streamline far wakes (k >= k_nw), plus Uhlman segment metadata."""
    dev = torch.device(device)
    wall_tris_np = np.asarray(full_mesh.xyz, dtype=np.float64)[np.asarray(full_mesh.faces, dtype=np.int64)]
    n_wall = int(len(wall_tris_np))
    ng_full = sum(int(g.gamma_hat.shape[1]) for g in full_mesh.groups)
    if n_wall == 0 or ng_full == 0:
        return None, {}

    u_dir_arr = np.asarray(u_dir, dtype=np.float64).reshape(3)
    c_num = float(full_mesh.numerical_chord)
    shift_br = 24.0 * c_num * np.array([1.0, 0.0, 0.0], dtype=np.float64)
    face_owners = np.asarray(full_mesh.face_group, dtype=np.int64)
    col_off = 0
    mid_off = 0
    group_entries = []
    uhl_a_l, uhl_b_l, uhl_bas_l, uhl_rc_l, uhl_mid_idx_l = [], [], [], [], []

    for g_idx, g in enumerate(full_mesh.groups):
        ng_g = int(g.gamma_hat.shape[1])
        gr = grids[g.name]
        n_rows, n_cols = gr.shape
        n_mids_g = (n_rows - 1) * n_cols
        k_nw = int(split_map[g.name])
        if k_nw >= n_rows - 1 or ng_g == 0:
            col_off += ng_g
            mid_off += n_mids_g
            continue

        xyz = np.asarray(g.wake_xyz, dtype=np.float64)[gr]  # [n_rows, n_cols, 3]
        h_loc = np.asarray(g.gamma_hat, dtype=np.float64)[gr[0]]  # [n_cols, ng_g]
        H_g = np.zeros((n_cols, ng_full), dtype=np.float64)
        H_g[:, col_off : col_off + ng_g] = h_loc
        col_off += ng_g

        # Collar orientation sign: +1 if (r0->r1) x (c->c+1) aligns with wake_faces[0] normal.
        f0 = g.wake_faces[0]
        col_n = np.cross(
            np.asarray(g.wake_xyz[f0[1]], dtype=np.float64) - np.asarray(g.wake_xyz[f0[0]], dtype=np.float64),
            np.asarray(g.wake_xyz[f0[2]], dtype=np.float64) - np.asarray(g.wake_xyz[f0[0]], dtype=np.float64),
        )
        grid_n = np.cross(xyz[1, 0] - xyz[0, 0], xyz[0, 1] - xyz[0, 0])
        sgn = 1.0 if float(np.dot(col_n, grid_n)) >= 0.0 else -1.0

        # Arc-length along each independent node streamline: relative to k_nw for frozen W1 collar,
        # or from TE (row 0) for moving-sheet hybrid modes (obstacle_adaptive / fixed_rows).
        seg_ds = np.linalg.norm(np.diff(xyz, axis=0), axis=2)  # [n_rows - 1, n_cols]
        s_nodes = np.vstack((np.zeros((1, n_cols), dtype=np.float64), np.cumsum(seg_ds, axis=0)))
        s_rel = (s_nodes[k_nw:] - s_nodes[k_nw : k_nw + 1]) if frozen_w1_collar else s_nodes[k_nw:]
        chord = c_num if local_chords is None else np.asarray(local_chords[g.name], dtype=np.float64)
        r0_nodes = np.broadcast_to(float(core_radius) * chord, (n_cols,)).astype(np.float64)

        H_mid = 0.5 * (H_g[:-1] + H_g[1:])  # [n_cols - 1, ng_full]
        if frozen_w1_collar:
            diaph = potential_diaphragm_strip_mask(g, n_cols)
        else:
            diaph = np.zeros(max(n_cols - 1, 0), dtype=bool)
        is_phys = ~diaph
        H_phys = sgn * np.where(is_phys[:, None], H_mid, 0.0)
        H_br = sgn * np.where(diaph[:, None], H_mid, 0.0)

        # 1) Junction cancellation segments along [xyz[k_nw, j] -> xyz[k_nw, j+1]] on physical strips
        ja = xyz[k_nw, :-1][is_phys]
        jb = xyz[k_nw, 1:][is_phys]
        jbas = H_phys[is_phys]
        if frozen_w1_collar:
            jrc = np.full(len(ja), 2e-4 * c_num, dtype=np.float64)
            junc_count = int(len(ja))
        else:
            r0_junc = 0.5 * (r0_nodes[:-1] + r0_nodes[1:])[is_phys]
            s_junc = 0.5 * (s_nodes[k_nw, :-1] + s_nodes[k_nw, 1:])[is_phys]
            jrc = np.sqrt(np.square(r0_junc) + float(diffusion_phys) * s_junc)
            junc_count = 0

        # 2) Analytic fuselage diaphragm edge-cancellation segments along [xyz[k_nw, br] -> xyz[k_nw, br] + 24c e_x]
        G_br = np.zeros((n_cols, ng_full), dtype=np.float64)
        if np.any(diaph):
            G_br[0] = -H_br[0]
            if n_cols > 2:
                G_br[1:-1] = H_br[:-1] - H_br[1:]
            G_br[-1] += H_br[-1]
        br_nodes = np.flatnonzero(np.linalg.norm(G_br, axis=1) > 1e-14)
        if len(br_nodes) > 0:
            ba = xyz[k_nw, br_nodes]
            bb = ba + shift_br[None, :]
            bbas = -G_br[br_nodes]
            brc = r0_nodes[br_nodes]
        else:
            ba = np.empty((0, 3), dtype=np.float64)
            bb = np.empty((0, 3), dtype=np.float64)
            bbas = np.empty((0, ng_full), dtype=np.float64)
            brc = np.empty((0,), dtype=np.float64)

        # 3) Independent node-streamline trailing polyline segments [xyz[k, j] -> xyz[k+1, j]], k >= k_nw
        #    (ZERO spanwise interpolation across j and j+1 so obstacle bifurcation never cuts solid interiors!)
        G_phys = np.zeros((n_cols, ng_full), dtype=np.float64)
        if np.any(is_phys):
            G_phys[0] = -H_phys[0]
            if n_cols > 2:
                G_phys[1:-1] = H_phys[:-1] - H_phys[1:]
            G_phys[-1] += H_phys[-1]
        G_tot = G_phys + G_br
        act_strands = active_wake_strand_mask(g, n_cols) if frozen_w1_collar else np.ones(n_cols, dtype=bool)
        if len(br_nodes) > 0:
            act_strands = act_strands.copy()
            act_strands[br_nodes] = True

        n_far_rows = (n_rows - 1) - k_nw
        act_idx = np.flatnonzero(act_strands)
        if len(act_idx) > 0:
            fin_a = xyz[k_nw:-1, act_idx].reshape(-1, 3)
            fin_b = xyz[k_nw + 1 :, act_idx].reshape(-1, 3)
            fin_bas = np.tile(G_tot[act_idx], (n_far_rows, 1))
            s_fin_mid = (0.5 * (s_rel[:-1, act_idx] + s_rel[1:, act_idx])).reshape(-1)
            rc_fin = np.sqrt(np.square(np.tile(r0_nodes[act_idx], n_far_rows)) + float(diffusion_phys) * s_fin_mid)
            mid_grid = mid_off + (np.arange(k_nw, n_rows - 1)[:, None] * n_cols + act_idx[None, :])
            mid_indices = mid_grid.reshape(-1).astype(np.int64)
        else:
            fin_a = np.empty((0, 3), dtype=np.float64)
            fin_b = np.empty((0, 3), dtype=np.float64)
            fin_bas = np.empty((0, ng_full), dtype=np.float64)
            rc_fin = np.empty((0,), dtype=np.float64)
            mid_indices = np.empty((0,), dtype=np.int64)

        if (
            wall_data is not None
            and query_wall_distance_fn is not None
            and base_clearance > 0.0
            and impingement_core_scale > 1.0
            and len(fin_a) > 0
        ):
            imp_margin = 2.5 * float(base_clearance)
            imp_floor = float(impingement_core_scale) * float(base_clearance)
            mids_fin = 0.5 * (fin_a + fin_b)
            exc_m = None if attached_masks is None else attached_masks.get(g.name)
            act_imp, _, _, _ = query_wall_distance_fn(
                mids_fin, wall_data, imp_margin, excluded_mask=exc_m, gpu_wall=gpu_wall, mask_key=g.name
            )
            if np.any(act_imp):
                rc_fin = rc_fin.copy()
                rc_fin[act_imp] = np.maximum(rc_fin[act_imp], imp_floor)

        mid_off += n_mids_g

        # 4) Semi-infinite far rays from xyz[-1, :] along u_dir (active vortex-bearing strands only)
        if len(act_idx) > 0:
            ray_a = xyz[-1, act_idx]
            ray_d = np.broadcast_to(u_dir_arr, (len(act_idx), 3)).copy()
            ray_bas = G_tot[act_idx]
            rc_ray = np.sqrt(np.square(r0_nodes[act_idx]) + float(diffusion_phys) * s_rel[-1, act_idx])
        else:
            ray_a = np.empty((0, 3), dtype=np.float64)
            ray_d = np.empty((0, 3), dtype=np.float64)
            ray_bas = np.empty((0, ng_full), dtype=np.float64)
            rc_ray = np.empty((0,), dtype=np.float64)

        seg_a_all = np.vstack((ja, ba, fin_a))
        seg_b_all = np.vstack((jb, bb, fin_b))
        seg_bas_all = np.vstack((jbas, bbas, fin_bas))
        seg_rc_all = np.concatenate((jrc, brc, rc_fin))

        group_entries.append((
            g_idx,
            junc_count,
            torch.as_tensor(seg_a_all, dtype=DTYPE, device=dev),
            torch.as_tensor(seg_b_all, dtype=DTYPE, device=dev),
            torch.as_tensor(seg_bas_all, dtype=DTYPE, device=dev),
            torch.as_tensor(seg_rc_all, dtype=DTYPE, device=dev),
            torch.as_tensor(ray_a, dtype=DTYPE, device=dev),
            torch.as_tensor(ray_d, dtype=DTYPE, device=dev),
            torch.as_tensor(ray_bas, dtype=DTYPE, device=dev),
            torch.as_tensor(rc_ray, dtype=DTYPE, device=dev),
        ))
        if len(fin_a) > 0:
            uhl_a_l.append(fin_a)
            uhl_b_l.append(fin_b)
            uhl_bas_l.append(fin_bas)
            uhl_rc_l.append(rc_fin)
            uhl_mid_idx_l.append(mid_indices)

    if not group_entries:
        return None, {}

    wall_tris_t = torch.as_tensor(wall_tris_np, dtype=DTYPE, device=dev)
    bary4 = wall_tris_t.new_tensor(_MEDIAL_4_BARY)
    v_wall = torch.zeros((n_wall, 3, ng_full), dtype=DTYPE, device=dev)

    with torch.no_grad():
        for (g_idx, junc_count, sa, sb, sbas, src, ra, rd, rbas, rrc) in group_entries:
            act_c = torch.nonzero(
                torch.maximum(sbas.abs().amax(dim=0), rbas.abs().amax(dim=0)) > 1e-15,
                as_tuple=False,
            ).reshape(-1)
            if act_c.numel() == 0:
                continue
            sbas_c = sbas[:, act_c]
            rbas_c = rbas[:, act_c]
            own_faces = np.flatnonzero(face_owners == g_idx)
            cross_faces = np.flatnonzero(face_owners != g_idx)
            subsets = []
            if len(own_faces) > 0:
                subsets.append((own_faces, 1.0))
            if len(cross_faces) > 0:
                subsets.append((cross_faces, float(inter_group_core_scale)))
            for f_ids_np, c_scale in subsets:
                f_ids_t = torch.as_tensor(f_ids_np, dtype=torch.long, device=dev)
                if c_scale == 1.0:
                    src_eff = src
                    rrc_eff = rrc
                else:
                    src_eff = src.clone()
                    if junc_count < int(src_eff.numel()):
                        src_eff[junc_count:] = src_eff[junc_count:] * c_scale
                    rrc_eff = rrc * c_scale
                for t0 in range(0, len(f_ids_np), target_face_chunk):
                    t1 = min(len(f_ids_np), t0 + target_face_chunk)
                    sub_f = f_ids_t[t0:t1]
                    pts_4 = torch.einsum("mk,fkd->fmd", bary4, wall_tris_t[sub_f]).reshape(-1, 3)
                    acc = torch.zeros((len(pts_4), 3, int(act_c.numel())), dtype=DTYPE, device=dev)
                    for s0 in range(0, int(sa.shape[0]), source_chunk):
                        s1 = min(int(sa.shape[0]), s0 + source_chunk)
                        acc = acc + _const_filament_or_ray_basis_eval(
                            sa[s0:s1], sb[s0:s1], sbas_c[s0:s1], src_eff[s0:s1], pts_4, is_ray=False
                        )
                    for s0 in range(0, int(ra.shape[0]), source_chunk):
                        s1 = min(int(ra.shape[0]), s0 + source_chunk)
                        acc = acc + _const_filament_or_ray_basis_eval(
                            ra[s0:s1], rd[s0:s1], rbas_c[s0:s1], rrc_eff[s0:s1], pts_4, is_ray=True
                        )
                    face_avg = acc.reshape(t1 - t0, 4, 3, int(act_c.numel())).mean(dim=1)
                    cur_blk = v_wall.index_select(0, sub_f)
                    cur_blk[:, :, act_c] += face_avg
                    v_wall.index_copy_(0, sub_f, cur_blk)

    strand_meta = {}
    if uhl_a_l:
        strand_meta = {
            "seg_a": np.vstack(uhl_a_l),
            "seg_b": np.vstack(uhl_b_l),
            "seg_basis": np.vstack(uhl_bas_l),
            "seg_core": np.concatenate(uhl_rc_l),
            "mid_indices": np.concatenate(uhl_mid_idx_l),
        }
    return v_wall, strand_meta


def couple_rotational_wake_basis_to_ops(
    base_ops: dict,
    mesh,
    v_wall_full: torch.Tensor,   # [N_wall, 3, N_gamma_full]
    *,
    order: int = 3,
    assembly_device: str | torch.device = "cpu",
) -> dict:
    """Couple a rotational wake velocity basis into Galerkin wall operators (shared by Track 1 W1 & Track 2).

    Adds S_weak(V_wall . n) into ``W`` and tangential ``V_tan`` into ``K`` / ``w1_v_tan_*`` without
    mutating ``base_ops['W']`` or ``base_ops['K']`` in place.
    """
    from .actuator_disk import duffy_rule_torch
    from .p1_assembly_torch import cuda_assembly_chunks

    asm_dev = torch.device(assembly_device)
    ms = base_ops["mesh"]
    out = dict(base_ops)
    k_base = base_ops.get("_K_base")
    if k_base is None:
        k_base = base_ops["K"].copy()
        base_ops["_K_base"] = k_base

    with torch.no_grad():
        vw = v_wall_full.to(device=asm_dev, dtype=DTYPE)
        normals_t = torch.as_tensor(ms.normals, dtype=DTYPE, device=asm_dev)
        sigma_full = (vw * normals_t[:, :, None]).sum(dim=1)
        v_tan_full = vw - normals_t[:, :, None] * sigma_full[:, None, :]

        dofs = np.asarray(mesh.dof_face, dtype=np.int64)
        tris = ms.triangles
        areas = ms.areas
        nm = int(mesh.ndof_mu)
        targets = None
        if "symmetry" in base_ops:
            index, G_sym = base_ops["symmetry"]
            nm = int(index.max() + 1)
            G_t = torch.as_tensor(G_sym, dtype=DTYPE, device=asm_dev)
            sigma_eff = sigma_full @ G_t
            v_tan_eff = torch.einsum("fig,ge->fie", v_tan_full, G_t)
            right = ms.centers[:, 1] > 0.0
            order_ids = np.r_[np.flatnonzero(right), np.flatnonzero(~right)]
            targets = int(right.sum())
            dofs = index[dofs[order_ids]]
            tris = tris[order_ids]
            areas = 2.0 * ms.areas[order_ids]
            sigma_ord = sigma_eff[torch.as_tensor(order_ids, dtype=torch.long, device=asm_dev)]
        else:
            v_tan_eff = v_tan_full
            sigma_ord = sigma_full

        s_cache = base_ops.setdefault("_S_wall_cache", {})
        s_key = (str(asm_dev), int(order), nm, int(len(tris)))
        S_wall = s_cache.get(s_key)
        if S_wall is None:
            tris_ord_t = torch.as_tensor(tris, dtype=DTYPE, device=asm_dev)
            n_tgt = len(tris) if targets is None else int(targets)
            n_src = int(tris_ord_t.shape[0])
            bary_t, qw_t = duffy_rule_torch(int(order), asm_dev)
            nq = int(qw_t.numel())
            areas_tgt_t = torch.as_tensor(areas[:n_tgt], dtype=DTYPE, device=asm_dev)
            pts_t = torch.einsum("qk,fkj->fqj", bary_t, tris_ord_t[:n_tgt])
            wts_t = (2.0 * areas_tgt_t[:, None] * qw_t[None, :])[:, :, None] * bary_t[None, :, :]
            tdofs_t = torch.as_tensor(dofs[:n_tgt], dtype=torch.long, device=asm_dev)
            fc, tc = cuda_assembly_chunks(asm_dev, for_grad=False)
            eff_fc = max(int(fc), 256)
            eff_tc = max(int(tc), 1024)
            S_wall = torch.zeros((nm, n_src), dtype=DTYPE, device=asm_dev)
            src_ids = torch.arange(n_src, dtype=torch.long, device=asm_dev)
            for f0 in range(0, n_tgt, eff_tc):
                f1 = min(n_tgt, f0 + eff_tc)
                x_flat = pts_t[f0:f1].reshape(-1, 3)
                t_face_ids = torch.arange(f0, f1, dtype=torch.long, device=asm_dev).repeat_interleave(nq)
                w_sub = wts_t[f0:f1]
                td_sub = tdofs_t[f0:f1].reshape(-1)
                for s0 in range(0, n_src, eff_fc):
                    s1 = min(n_src, s0 + eff_fc)
                    mask = t_face_ids[:, None] == src_ids[None, s0:s1]
                    G_blk = _single_layer_block(tris_ord_t[s0:s1], x_flat, mask).reshape(f1 - f0, nq, s1 - s0)
                    contrib = torch.einsum("fqk,fqs->fks", w_sub, G_blk).reshape(-1, s1 - s0)
                    S_wall[:, s0:s1].index_add_(0, td_sub, contrib)
            s_cache[s_key] = S_wall
        W_soft_t = S_wall @ sigma_ord

    out["W"] = base_ops["W"] + W_soft_t.cpu().numpy()
    prev_cuda = base_ops.get("_cuda_ops")
    if prev_cuda is not None and "W" in prev_cuda:
        new_cuda = dict(prev_cuda)
        new_cuda["W"] = prev_cuda["W"] + W_soft_t.to(device=prev_cuda["W"].device)
        out["_cuda_ops"] = new_cuda

    v_eff_np = v_tan_eff.cpu().numpy()
    K_upd = k_base.copy()
    row_s = 0
    for grp_pairs in base_ops["te_face_pairs"]:
        for top_f, bot_f in grp_pairs:
            top_a = np.asarray(top_f, dtype=int)
            bot_a = np.asarray(bot_f, dtype=int)
            if len(top_a):
                K_upd[row_s, nm:] += v_eff_np[top_a, 0, :].mean(axis=0)
            if len(bot_a):
                K_upd[row_s, nm:] -= v_eff_np[bot_a, 0, :].mean(axis=0)
            row_s += 1
    out["_K_base"] = k_base
    out["K"] = K_upd
    out["w1_v_tan_full"] = v_tan_full
    out["w1_v_tan_eff"] = v_tan_eff
    tok_ctr = int(base_ops.get("_rot_wake_seq", 0)) + 1
    base_ops["_rot_wake_seq"] = tok_ctr
    out["_rot_wake_token"] = tok_ctr
    return out


def solve_uhlman_wall_cp_jump_torch(
    static_ops: dict,
    mesh,
    strand_meta: dict,
    gamma_eff: np.ndarray | torch.Tensor,
    seg_velocities: np.ndarray | torch.Tensor,
    *,
    order: int = 3,
    device: str | torch.device = "cpu",
    source_chunk: int = 512,
    target_face_chunk: int = 512,
) -> np.ndarray:
    """Solve Uhlman's rotational Bernoulli Poisson BIE D^-[H] = int (omega x U).grad_y G dV
    by reusing static_ops['A'] projected onto continuous folded geometric vertices."""
    from .actuator_disk import duffy_rule_torch

    n_wall = len(mesh.faces)
    if not strand_meta or len(strand_meta.get("seg_a", ())) == 0 or n_wall == 0:
        return np.zeros(n_wall, dtype=np.float64)

    dev = torch.device(device)
    gam_np = (
        gamma_eff.detach().cpu().numpy()
        if torch.is_tensor(gamma_eff)
        else np.asarray(gamma_eff, dtype=np.float64)
    ).reshape(-1)
    n_g_full = int(np.asarray(strand_meta["seg_basis"]).shape[1])
    if "symmetry" in static_ops and len(gam_np) != n_g_full:
        _, G_sym = static_ops["symmetry"]
        gam_full = np.asarray(G_sym, dtype=np.float64) @ gam_np
    else:
        gam_full = gam_np

    seg_gam = np.asarray(strand_meta["seg_basis"], dtype=np.float64) @ gam_full
    vel_np = (
        seg_velocities.detach().cpu().numpy()
        if torch.is_tensor(seg_velocities)
        else np.asarray(seg_velocities, dtype=np.float64)
    )
    seg_a_np = np.asarray(strand_meta["seg_a"], dtype=np.float64)
    seg_b_np = np.asarray(strand_meta["seg_b"], dtype=np.float64)
    seg_rc_np = np.asarray(strand_meta["seg_core"], dtype=np.float64)

    diff_np = seg_b_np - seg_a_np
    len_np = np.maximum(np.linalg.norm(diff_np, axis=1), 1e-30)
    t_np = diff_np / len_np[:, None]
    # Lamb cross vector Gamma_e * (t_e x U_e); vanishes identically when filament aligns with local U_e!
    lamb_np = seg_gam[:, None] * np.cross(t_np, vel_np)
    act = np.linalg.norm(lamb_np, axis=1) > 1e-13
    if not np.any(act):
        return np.zeros(n_wall, dtype=np.float64)

    ms = static_ops["mesh"]
    uhl_cache = static_ops.get("_uhlman_cache")
    dev_key = str(dev)
    if uhl_cache is None or uhl_cache.get("device") != dev_key:
        dofs_all = np.asarray(mesh.dof_face, dtype=np.int64)
        faces_all = np.asarray(mesh.faces, dtype=np.int64)
        xyz_all = np.asarray(mesh.xyz, dtype=np.float64)
        if "symmetry" in static_ops:
            sym_idx, _ = static_ops["symmetry"]
            nm = int(sym_idx.max() + 1)
            right = ms.centers[:, 1] > 0.0
            order_ids = np.r_[np.flatnonzero(right), np.flatnonzero(~right)]
            n_tgt = int(right.sum())
            tdofs = sym_idx[dofs_all[order_ids[:n_tgt]]]
            tris_tgt = ms.triangles[order_ids[:n_tgt]]
            areas_tgt = 2.0 * ms.areas[order_ids[:n_tgt]]
            dof_red_for_face = sym_idx[dofs_all]
        else:
            sym_idx = None
            nm = int(mesh.ndof_mu)
            n_tgt = len(ms.triangles)
            tdofs = dofs_all
            tris_tgt = ms.triangles
            areas_tgt = ms.areas
            dof_red_for_face = dofs_all

        # Unite split TE/cut DOFs at identical folded 3D coordinates (x, |y|, z) so H is continuous across cuts
        dof_xyz = np.zeros((nm, 3), dtype=np.float64)
        for f_i in range(len(faces_all)):
            for c_i in range(3):
                r_id = int(dof_red_for_face[f_i, c_i])
                pt = xyz_all[faces_all[f_i, c_i]]
                dof_xyz[r_id] = (pt[0], abs(pt[1]) if sym_idx is not None else pt[1], pt[2])
        tol_v = 1e-8 * max(float(mesh.numerical_chord), 1.0)
        q_xyz = np.round(dof_xyz / tol_v).astype(np.int64)
        _, _, dof_to_cvert = np.unique(q_xyz, axis=0, return_index=True, return_inverse=True)
        dof_to_cvert = dof_to_cvert.reshape(-1)
        n_cv = int(dof_to_cvert.max() + 1)

        A_np = np.asarray(static_ops["A"], dtype=np.float64)
        # Contract A_c = P^T A P via index accumulation
        tmp_cols = np.zeros((nm, n_cv), dtype=np.float64)
        np.add.at(tmp_cols.T, dof_to_cvert, A_np.T)
        A_c_np = np.zeros((n_cv, n_cv), dtype=np.float64)
        np.add.at(A_c_np, dof_to_cvert, tmp_cols)

        A_c_t = torch.as_tensor(A_c_np, dtype=DTYPE, device=dev)
        lu_fac, lu_piv = torch.linalg.lu_factor(A_c_t)
        uhl_cache = {
            "device": dev_key,
            "nm": nm,
            "n_cv": n_cv,
            "tris_tgt": torch.as_tensor(tris_tgt, dtype=DTYPE, device=dev),
            "areas_tgt": torch.as_tensor(areas_tgt, dtype=DTYPE, device=dev),
            "tdofs": torch.as_tensor(tdofs, dtype=torch.long, device=dev),
            "dof_to_cvert_t": torch.as_tensor(dof_to_cvert, dtype=torch.long, device=dev),
            "face_cverts": dof_to_cvert[dof_red_for_face],
            "lu_fac": lu_fac,
            "lu_piv": lu_piv,
        }
        static_ops["_uhlman_cache"] = uhl_cache

    with torch.no_grad():
        sa = torch.as_tensor(seg_a_np[act], dtype=DTYPE, device=dev)
        ta = torch.as_tensor(t_np[act], dtype=DTYPE, device=dev)
        la = torch.as_tensor(len_np[act], dtype=DTYPE, device=dev)
        rca2 = torch.square(torch.as_tensor(seg_rc_np[act], dtype=DTYPE, device=dev))
        lmb = torch.as_tensor(lamb_np[act], dtype=DTYPE, device=dev)

        bary_t, qw_t = duffy_rule_torch(int(order), dev)
        tris_tgt = uhl_cache["tris_tgt"]
        areas_tgt = uhl_cache["areas_tgt"]
        tdofs = uhl_cache["tdofs"]
        n_tgt = int(tris_tgt.shape[0])
        nq = int(qw_t.numel())
        inv_4pi = 1.0 / (4.0 * math.pi)
        r_mu = torch.zeros((int(uhl_cache["nm"]),), dtype=DTYPE, device=dev)

        for f0 in range(0, n_tgt, target_face_chunk):
            f1 = min(n_tgt, f0 + target_face_chunk)
            pts_f = torch.einsum("qk,fkd->fqd", bary_t, tris_tgt[f0:f1])
            pts_flat = pts_f.reshape(-1, 3)
            psi_flat = torch.zeros((len(pts_flat),), dtype=DTYPE, device=dev)
            for s0 in range(0, int(sa.shape[0]), source_chunk):
                s1 = min(int(sa.shape[0]), s0 + source_chunk)
                r_vec = pts_flat[:, None, :] - sa[None, s0:s1, :]
                z = (r_vec * ta[None, s0:s1, :]).sum(dim=-1)
                rho = r_vec - z[:, :, None] * ta[None, s0:s1, :]
                d = (rho * rho).sum(dim=-1) + rca2[None, s0:s1]
                zm = z - la[None, s0:s1]
                w = (z * torch.rsqrt(d + z * z) - zm * torch.rsqrt(d + zm * zm)) / d
                dot_lr = (r_vec * lmb[None, s0:s1, :]).sum(dim=-1)
                psi_flat = psi_flat + inv_4pi * (dot_lr * w).sum(dim=1)
            wts_f = (2.0 * areas_tgt[f0:f1, None] * qw_t[None, :])[:, :, None] * bary_t[None, :, :]
            contrib = torch.einsum("fqk,fq->fk", wts_f, psi_flat.reshape(f1 - f0, nq)).reshape(-1)
            r_mu.index_add_(0, tdofs[f0:f1].reshape(-1), contrib)

        r_cv = torch.zeros((int(uhl_cache["n_cv"]),), dtype=DTYPE, device=dev)
        r_cv.index_add_(0, uhl_cache["dof_to_cvert_t"], r_mu)
        h_cv = torch.linalg.lu_solve(uhl_cache["lu_fac"], uhl_cache["lu_piv"], r_cv[:, None])[:, 0].cpu().numpy()

    h_face = h_cv[uhl_cache["face_cverts"]].mean(axis=1)
    return 2.0 * h_face
