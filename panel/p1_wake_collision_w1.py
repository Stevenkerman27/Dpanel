"""Option W1 collision-softened fixed-wake coupling (Stokes finite-core + Green single-layer).

Splits Track 1 fixed wakes without iterative geometric deflection:
  - Near-TE row 0 (and all non-colliding wake strips) stay in the exact analytic P1
    doublet matrix ``W_clean``, preserving exact Kutta potential jumps and Trefftz ``CDi``.
  - Downstream wake cells (``row >= 1``) that intersect, enter, or graze within
    ``r_shield`` of solid walls are evaluated via an exact Stokes-consistent
    Rosenhead/Plummer finite-core velocity basis ``V_wall [N_faces, 3, N_gamma]``
    and coupled linearly into the Dirichlet internal-potential system via Green's
    single-layer source operator:

        A mu + (W_clean + S_weak(V_wall . n)) Gamma = b_inf,
        u_tan = grad_s(mu) + V_tan Gamma.

Pure PyTorch FP64 in assembly/solve/adjoint; zero extra nonlinear iterations, single
polar factorization across incidences, exact y=0 mirror symmetry, and C^inf smooth
under shape perturbations.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import torch

from .actuator_disk import _single_layer_block

DTYPE = torch.float64

# 4 equal-area symmetric subtriangle centroids (1-to-4 medial subdivision, mirror invariant) for wall target averaging.
_MEDIAL_4_BARY = (
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
)

# Exact S_3-symmetric 7-point degree-5 Dunavant rule on the wake source triangle.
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
    """Frozen clean/soft wake triangle partition attached to a physical ``MultiLiftingMesh``."""

    soft_wake_mask: np.ndarray          # bool [N_wake_faces_total]
    clean_wake_mask: np.ndarray         # bool [N_wake_faces_total]
    core_ratio: float = 0.065
    shield_ratio: float = 0.12
    n_soft_faces: int = 0
    group_soft_counts: tuple[int, ...] = ()


def get_w1_partition(mesh) -> W1WakePartition | None:
    """Return active ``W1WakePartition`` if ``mesh`` has any soft-coupled wake faces."""
    part = getattr(mesh, "w1_partition", None)
    if isinstance(part, W1WakePartition) and part.n_soft_faces > 0:
        return part
    return None


def prepare_w1_fixed_wake(
    mesh,
    *,
    r_shield_ratio: float = 0.12,
    core_ratio: float = 0.065,
):
    """Build a collision-free row-0 collar and freeze the clean/soft partition in O(F log F)."""
    from scipy.spatial import cKDTree

    from .p1_filament_free_wake import structured_wake
    from .p1_symmetry import mirror_indices
    from .universal_mesher import _closest_points_on_triangles, _solid_angle_winding_number

    if not getattr(mesh, "groups", ()):
        return replace(mesh, wake_collision_mode="soft_core_w1", w1_partition=None)

    c_num = max(float(mesh.numerical_chord), 1e-9)
    r_shield = float(r_shield_ratio) * c_num
    tol_sym = 1e-7 * c_num

    wall_x = np.asarray(mesh.xyz, dtype=np.float64)
    wall_f = np.asarray(mesh.faces, dtype=np.int64)
    wall_tris = wall_x[wall_f]
    wall_cr = np.cross(wall_tris[:, 1] - wall_tris[:, 0], wall_tris[:, 2] - wall_tris[:, 0])
    wall_a2 = np.linalg.norm(wall_cr, axis=1)
    wall_nrm = wall_cr / np.maximum(wall_a2[:, None], 1e-30)
    wall_ctrs = wall_tris.mean(axis=1)
    wall_tree = cKDTree(wall_ctrs)

    # Outward area-weighted vertex normal on the wall for lifting smooth fuselage bridge row 1.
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

    new_groups = []
    soft_masks_per_group: list[np.ndarray] = []
    soft_counts: list[int] = []

    for g in mesh.groups:
        try:
            grid = structured_wake(g)
        except ValueError:
            # Unstructured legacy fixture: keep 100% clean analytic wake.
            m_false = np.zeros(len(g.wake_faces), dtype=bool)
            new_groups.append(g)
            soft_masks_per_group.append(m_false)
            soft_counts.append(0)
            continue

        w_xyz = np.asarray(g.wake_xyz, dtype=np.float64).copy()
        w_faces = np.asarray(g.wake_faces, dtype=np.int64)
        g_hat = np.asarray(g.gamma_hat, dtype=np.float64)
        wwi = None if g.wake_wall_indices is None else np.asarray(g.wake_wall_indices, dtype=np.int64)
        m_stat = None if g.material_station is None else np.asarray(g.material_station, dtype=np.float64)
        n_rows, n_cols = grid.shape

        # If caller requested wake_panels == 1 (n_rows == 2), insert an explicit near-TE row 1
        # at s_1 = min(0.08 * c_num, 0.20 * L_wake) so row 0 is always a short near-TE collar.
        if n_rows == 2:
            p0_line = w_xyz[grid[0]]
            p1_line = w_xyz[grid[1]]
            seg_vec = p1_line - p0_line
            seg_len = np.maximum(np.linalg.norm(seg_vec, axis=1), 1e-12)
            frac = np.minimum(0.20, (0.08 * c_num) / seg_len)[:, None]
            pmid = p0_line + frac * seg_vec
            r0_ids, r2_ids = grid[0], grid[1]
            w_xyz = np.vstack((p0_line, pmid, p1_line))
            g_hat = np.vstack((g_hat[r0_ids], g_hat[r0_ids], g_hat[r2_ids]))
            if wwi is not None:
                wwi = np.concatenate((wwi[r0_ids], wwi[r0_ids], wwi[r2_ids]))
            if m_stat is not None:
                m_stat = np.concatenate((m_stat[r0_ids], m_stat[r0_ids], m_stat[r2_ids]))
            old_use_bd = w_faces.reshape(1, n_cols - 1, 2, 3)[0, :, 0, 2] == r0_ids[1:]
            grid = np.arange(3 * n_cols, dtype=np.int64).reshape(3, n_cols)
            n_rows = 3
            # Rebuild 2-row structured wake_faces preserving column diagonal parity
            new_cells = np.empty((2, n_cols - 1, 2, 3), dtype=np.int64)
            for r_sub in range(2):
                a_r, b_r = grid[r_sub], grid[r_sub + 1]
                qa, qb, qc, qd = a_r[:-1], b_r[:-1], b_r[1:], a_r[1:]
                f1 = np.where(old_use_bd[:, None], np.stack((qa, qb, qd), -1), np.stack((qa, qb, qc), -1))
                f2 = np.where(old_use_bd[:, None], np.stack((qb, qc, qd), -1), np.stack((qa, qc, qd), -1))
                new_cells[r_sub, :, 0, :] = f1
                new_cells[r_sub, :, 1, :] = f2
            w_faces = new_cells.reshape(-1, 3)
            g = replace(
                g,
                wake_xyz=w_xyz,
                wake_faces=w_faces,
                gamma_hat=g_hat,
                wake_wall_indices=wwi,
                material_station=m_stat,
                wake_attachment_nodes=np.arange(n_cols, dtype=np.int64),
            )

        # Build 2-ring wall exclusion mask around each attachment column for row-0/row-1 clearance.
        att_wall_v = (
            wwi[grid[0]]
            if wwi is not None
            else cKDTree(wall_x).query(w_xyz[grid[0]], k=1)[1].astype(np.int64)
        )
        v_to_f: list[set[int]] = [set() for _ in range(len(wall_x))]
        for fi, tri_v in enumerate(wall_f):
            v_to_f[int(tri_v[0])].add(fi)
            v_to_f[int(tri_v[1])].add(fi)
            v_to_f[int(tri_v[2])].add(fi)

        bridge_node = np.zeros(n_cols, dtype=bool)
        bridge_col = np.zeros(n_cols - 1, dtype=bool)
        for fst, ln in (g.wall_contact_intervals or ()):
            bridge_node[fst + 1 : fst + ln] = True
            bridge_col[fst : fst + ln] = True

        # Ensure row 1 sits cleanly outside fuselage bridge walls and upstream of close obstacles
        # WITHOUT ever shifting y laterally (lateral y shifts fold row-0 quads across wing-root stations!).
        p0 = w_xyz[grid[0]]
        p1_orig = w_xyz[grid[1]]
        d01 = p1_orig - p0
        s1_len = np.linalg.norm(d01, axis=1)
        med_s1 = float(np.median(s1_len)) if len(s1_len) else 0.06 * c_num
        base_step = min(0.06 * c_num, med_s1) if np.any(bridge_node) else med_s1

        step_arr = np.minimum(s1_len, base_step if np.any(bridge_node) else s1_len).astype(np.float64)
        dz_lift = np.zeros(n_cols, dtype=np.float64)
        for fst, ln in (g.wall_contact_intervals or ()):
            if ln <= 1:
                continue
            iv_slice = slice(fst + 1, fst + ln)
            mean_nz = float(np.mean(v_nrm[att_wall_v[iv_slice], 2]))
            sgn_z = 1.0 if mean_nz >= -1e-6 else -1.0
            for k_i in range(1, ln):
                j_idx = fst + k_i
                taper = min(1.0, float(min(k_i, ln - k_i)) / 2.0)
                dz_lift[j_idx] = sgn_z * taper * min(0.30 * float(step_arr[j_idx]), 0.018 * c_num)

        dir_unit = d01 / np.maximum(s1_len[:, None], 1e-12)
        p1 = p0 + step_arr[:, None] * dir_unit
        p1[:, 1] = p0[:, 1]
        p1[:, 2] = p1[:, 2] + dz_lift

        # Symmetrize row 1 identically across mirror columns if mesh.symmetry
        is_span_mirror = False
        if mesh.symmetry and n_cols >= 2:
            p0_mir = p0[::-1] * np.array([1.0, -1.0, 1.0])
            if np.allclose(p0, p0_mir, atol=1e-4 * c_num, rtol=0.0):
                is_span_mirror = True
                p1 = 0.5 * (p1 + p1[::-1] * np.array([1.0, -1.0, 1.0]))
                p1[np.abs(p0[:, 1]) <= tol_sym, 1] = 0.0

        # Check if any non-2-ring wall face sits closer than 0.45 * |p1 - p0| along row 0; shorten smoothly if needed.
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
            cand_fs = [int(fi) for fi in near_r0[j_c] if int(fi) not in f_2r]
            if not cand_fs:
                continue
            pts_q = np.stack((0.5 * (p0[j_c] + p1[j_c]), p1[j_c]), axis=0)
            cp_q, _ = _closest_points_on_triangles(
                np.repeat(pts_q, len(cand_fs), axis=0),
                wall_tris[np.tile(cand_fs, 2)],
            )
            cp_q = cp_q.reshape(2, len(cand_fs), 3)
            d_min = float(np.min(np.linalg.norm(cp_q - pts_q[:, None, :], axis=2)))
            cur_l = float(step_arr[j_c])
            if d_min < 0.45 * cur_l and cur_l > 0.018 * c_num:
                cand_l = max(0.018 * c_num, min(cur_l, 0.40 * float(np.linalg.norm(cp_q.reshape(-1, 3) - p0[j_c], axis=1).min())))
                if cand_l < 0.95 * cur_l:
                    new_steps[j_c] = cand_l
                    shortened = True
        if shortened:
            # 2-pass neighbor smoothing so adjacent row-0 columns never jump >2x
            for _ in range(2):
                if n_cols >= 3:
                    mid_s = np.minimum(new_steps[1:-1], 0.5 * (new_steps[:-2] + new_steps[2:]) * 1.15)
                    new_steps[1:-1] = 0.6 * mid_s + 0.2 * (new_steps[:-2] + new_steps[2:])
            p1 = p0 + new_steps[:, None] * dir_unit
            p1[:, 1] = p0[:, 1]
            p1[:, 2] = p1[:, 2] + dz_lift * (new_steps / np.maximum(step_arr, 1e-12))
            if is_span_mirror:
                p1 = 0.5 * (p1 + p1[::-1] * np.array([1.0, -1.0, 1.0]))
                p1[np.abs(p0[:, 1]) <= tol_sym, 1] = 0.0

        w_xyz[grid[1]] = p1
        g_up = replace(g, wake_xyz=w_xyz)

        # Classify downstream quads (row >= 1, col = 0 .. n_cols - 2) for wall collision/grazing.
        n_cell_rows = n_rows - 1
        n_cell_cols = n_cols - 1
        quad_soft = np.zeros((n_cell_rows, n_cell_cols), dtype=bool)

        if n_cell_rows >= 2:
            # Build wall group vertex set (2-ring around entire group's attachment chain) for row 1 self-clearance,
            # while testing against ALL non-1-ring walls for row >= 1.
            all_att_v = set(int(v) for v in att_wall_v.tolist())
            att_f_1r = set().union(*(v_to_f[v] for v in all_att_v)) if all_att_v else set()

            lines = w_xyz[grid]  # [n_rows, n_cols, 3]
            r_sub = lines[1:-1]  # rows 1 .. n_rows-2
            r_nxt = lines[2:]    # rows 2 .. n_rows-1
            qa = r_sub[:, :-1]
            qb = r_nxt[:, :-1]
            qc = r_nxt[:, 1:]
            qd = r_sub[:, 1:]
            # 5 sample points per downstream quad: centroid + 4 edge midpoints
            q_samples = np.stack(
                (
                    0.25 * (qa + qb + qc + qd),
                    0.5 * (qa + qb),
                    0.5 * (qb + qc),
                    0.5 * (qc + qd),
                    0.5 * (qd + qa),
                ),
                axis=2,
            )  # [R-1, C, 5, 3]
            flat_pts = q_samples.reshape(-1, 3)
            k_q = min(12, len(wall_f))
            _, near_ids = wall_tree.query(flat_pts, k=k_q)
            if k_q == 1:
                near_ids = near_ids[:, None]
            cp_all, _ = _closest_points_on_triangles(
                np.repeat(flat_pts, k_q, axis=0),
                wall_tris[near_ids.ravel()],
            )
            d_all = np.linalg.norm(cp_all.reshape(len(flat_pts), k_q, 3) - flat_pts[:, None, :], axis=2)
            if att_f_1r:
                att_arr = np.zeros(len(wall_f), dtype=bool)
                att_arr[list(att_f_1r)] = True
                d_all = np.where(att_arr[near_ids], np.inf, d_all)
            min_d_sample = d_all.min(axis=1).reshape(n_cell_rows - 1, n_cell_cols, 5)
            min_d_quad = min_d_sample.min(axis=2)  # [R-1, C]

            # Check winding number at quad centroids to catch large wake panels spanning across a fuselage/wing interior.
            q_ctrs = q_samples[:, :, 0, :].reshape(-1, 3)
            wn = np.abs(_solid_angle_winding_number(q_ctrs, wall_x, wall_f)).reshape(n_cell_rows - 1, n_cell_cols)

            # A bridge strip that grazes/enters the aft fuselage/fin or any off-bridge strip hitting within r_shield:
            thresh = np.where(bridge_col[None, :], 0.65 * r_shield, r_shield)
            hit_rc = (min_d_quad < thresh) | (wn > 0.22)

            # Contiguous suffix propagation: once a strip hits at row r >= 1, rows r .. end stay soft.
            for r_i in range(1, n_cell_rows - 1):
                hit_rc[r_i] |= hit_rc[r_i - 1]

            if is_span_mirror:
                hit_rc = hit_rc | hit_rc[:, ::-1]

            quad_soft[1:, :] = hit_rc

        tri_soft = np.repeat(quad_soft.reshape(-1), 2)
        new_groups.append(g_up)
        soft_masks_per_group.append(tri_soft)
        soft_counts.append(int(tri_soft.sum()))

    if len(mesh.groups) >= 2 and mesh.symmetry and not all(c == 0 for c in soft_counts):
        # Enforce mirror symmetry across separate mirrored Left/Right off-center wake groups if present.
        for i_g in range(len(new_groups)):
            for j_g in range(i_g + 1, len(new_groups)):
                ga, gb = new_groups[i_g], new_groups[j_g]
                if len(ga.wake_faces) == len(gb.wake_faces) and len(ga.te_xyz) == len(gb.te_xyz):
                    if np.allclose(ga.te_xyz * np.array([1.0, -1.0, 1.0]), gb.te_xyz[::-1], atol=1e-4 * c_num):
                        try:
                            gr_a = structured_wake(ga)
                            nr_a, nc_a = gr_a.shape[0] - 1, gr_a.shape[1] - 1
                            qa_m = soft_masks_per_group[i_g].reshape(nr_a, nc_a, 2)[:, :, 0]
                            qb_m = soft_masks_per_group[j_g].reshape(nr_a, nc_a, 2)[:, :, 0]
                            comb_a = qa_m | qb_m[:, ::-1]
                            comb_b = qb_m | qa_m[:, ::-1]
                            soft_masks_per_group[i_g] = np.repeat(comb_a.reshape(-1), 2)
                            soft_masks_per_group[j_g] = np.repeat(comb_b.reshape(-1), 2)
                            soft_counts[i_g] = int(soft_masks_per_group[i_g].sum())
                            soft_counts[j_g] = int(soft_masks_per_group[j_g].sum())
                        except ValueError:
                            pass

    all_soft = np.concatenate(soft_masks_per_group) if soft_masks_per_group else np.zeros(0, dtype=bool)
    n_soft = int(all_soft.sum())
    if n_soft == 0:
        return replace(mesh, groups=tuple(new_groups), wake_collision_mode="soft_core_w1", w1_partition=None)

    part = W1WakePartition(
        soft_wake_mask=all_soft,
        clean_wake_mask=~all_soft,
        core_ratio=float(core_ratio),
        shield_ratio=float(r_shield_ratio),
        n_soft_faces=n_soft,
        group_soft_counts=tuple(soft_counts),
    )
    return replace(mesh, groups=tuple(new_groups), wake_collision_mode="soft_core_w1", w1_partition=part)


def _soft_block_eval(
    t_sub: torch.Tensor,      # [S, 3, 3]
    h_sub: torch.Tensor,      # [S, 3, G]
    x_sub: torch.Tensor,      # [Q, 3]
    r_core: torch.Tensor,     # scalar tensor
) -> torch.Tensor:
    """Stokes-consistent finite-core P1 doublet velocity [Q, 3, G] for one source/target block."""
    c2 = r_core * r_core
    inv_4pi = 1.0 / (4.0 * math.pi)

    # 1. Surface sheet vorticity: omega = n x grad_T(mu) integrated over 4 symmetric subtriangles.
    e1 = t_sub[:, 1] - t_sub[:, 0]
    e2 = t_sub[:, 2] - t_sub[:, 0]
    raw = torch.linalg.cross(e1, e2)
    area2 = torch.linalg.vector_norm(raw, dim=1).clamp_min(1e-30)
    normal = raw / area2[:, None]
    g1 = torch.linalg.cross(e2, normal) / area2[:, None]
    g2 = torch.linalg.cross(normal, e1) / area2[:, None]
    G_tri = torch.stack((-g1 - g2, g1, g2), dim=1)  # [S, 3, 3] (node, xyz)
    grad_h = torch.einsum("skd,skg->sdg", G_tri, h_sub)  # [S, 3, G]
    omega = torch.linalg.cross(normal[:, :, None].expand_as(grad_h), grad_h, dim=1)  # [S, 3, G]

    bary_q = t_sub.new_tensor(_DUNAVANT_7_BARY)        # [7, 3]
    wq = t_sub.new_tensor(_DUNAVANT_7_WEIGHTS)         # [7]
    y_quad = torch.einsum("mk,skd->smd", bary_q, t_sub)  # [S, 7, 3]
    w_area = (0.5 * area2)[:, None] * wq[None, :]      # area * w_m, [S, 7]

    rx = x_sub[:, None, None, :] - y_quad[None, :, :, :]  # [Q, S, 7, 3]
    r2 = (rx * rx).sum(dim=-1) + c2  # [Q, S, 7]
    inv_r3 = inv_4pi * w_area[None, :, :] / (r2 * torch.sqrt(r2))  # [Q, S, 7]
    # Sum weighted (X - y_q) / R^3 over the 7 quadrature points first -> [Q, S, 3]
    ker_sheet = (rx * inv_r3.unsqueeze(-1)).sum(dim=2)  # [Q, S, 3]
    # omega x ker_sheet: (omega_y*k_z - omega_z*k_y, ...)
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
    )  # [Q, 3, G]

    # 2. Exact closed-form Rosenhead linear-mu boundary filaments along the 3 directed edges:
    #    v_edge = - (1 / 4pi) sum_{e=(a->b)} int_0^1 ((1-t) h_a + t h_b) (d x (X - p(t))) / R(t)^3 dt
    v_edge = torch.zeros_like(v_sheet)
    for k0, k1 in ((0, 1), (1, 2), (2, 0)):
        pa = t_sub[:, k0]            # [S, 3]
        pb = t_sub[:, k1]            # [S, 3]
        ha = h_sub[:, k0, :]         # [S, G]
        hb = h_sub[:, k1, :]         # [S, G]
        d = pb - pa                  # [S, 3]
        L2 = (d * d).sum(dim=-1).clamp_min(1e-30)  # [S]

        ra = x_sub[:, None, :] - pa[None, :, :]    # [Q, S, 3]
        rb = x_sub[:, None, :] - pb[None, :, :]    # [Q, S, 3]
        Ra = torch.sqrt((ra * ra).sum(dim=-1) + c2)  # [Q, S]
        Rb = torch.sqrt((rb * rb).sum(dim=-1) + c2)  # [Q, S]

        cross_dr = torch.linalg.cross(d[None, :, :].expand_as(ra), ra, dim=-1)  # [Q, S, 3]
        cr2 = (cross_dr * cross_dr).sum(dim=-1)
        delta2 = cr2 + L2[None, :] * c2  # [Q, S], strictly > 0

        ra_d = (ra * d[None, :, :]).sum(dim=-1)
        rb_d = (rb * d[None, :, :]).sum(dim=-1)
        I0 = (ra_d / Ra - rb_d / Rb) / delta2  # int_0^1 dt / R(t)^3
        J1 = ((1.0 / Ra - 1.0 / Rb) + ra_d * I0) / L2[None, :]  # int_0^1 t dt / R(t)^3
        J0 = I0 - J1  # int_0^1 (1 - t) dt / R(t)^3

        # Contract [Q, S] weights against ha, hb [S, G] for each spatial component of cross_dr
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
) -> torch.Tensor:
    """Multi-column weak P1 single-layer source operator S_weak(sigma_mat) -> [ndof, N_cols]."""
    tri = torch.as_tensor(triangles, dtype=DTYPE, device=device)
    sig = torch.as_tensor(sigma_mat, dtype=DTYPE, device=tri.device)
    pts = torch.as_tensor(points, dtype=DTYPE, device=tri.device)
    wts = torch.as_tensor(test_weights, dtype=DTYPE, device=tri.device)
    tdofs = torch.as_tensor(target_dofs, dtype=torch.long, device=tri.device)
    ntarget, nq = pts.shape[:2]
    nsource, ncols = sig.shape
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
