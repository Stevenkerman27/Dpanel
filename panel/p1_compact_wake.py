"""Exact coalescing of a straight P1 tail on an already admitted wake."""
from copy import copy
from dataclasses import replace

import numpy as np


def _compact_group(group, scale):
    from .p1_filament_free_wake import structured_wake

    if group.wake_attachment_nodes is None:
        return group
    try:
        grid = structured_wake(group)
    except ValueError:
        return group
    if len(grid) < 3:
        return group
    # Only fold rows of an identical translated polyline. A warped quad,
    # different material strengths, or a change of winding is not equivalent.
    edges = np.diff(group.wake_xyz[grid], axis=0)
    d = edges[-1, 0]
    tol = 64 * np.finfo(float).eps * scale
    if np.linalg.norm(d) <= tol:
        return group
    d = d / np.linalg.norm(d)
    steps = edges @ d
    straight = np.all(np.abs(edges - steps[..., None] * d) <= tol, axis=(1, 2))
    straight &= np.all(np.abs(steps - steps[:, :1]) <= tol, axis=1)
    straight &= np.all(steps > tol, axis=1)
    gamma = group.gamma_hat[grid]
    # The structured topology validator allows a small noise tolerance; here
    # require the interpolated trace DOFs themselves to agree exactly.
    straight &= np.all(gamma[:-1] == gamma[-1], axis=(1, 2))

    n = grid.shape[1]
    cells = group.wake_faces.reshape(len(grid)-1, n-1, 2, 3)
    forward = cells[:, :, 0, 1] == grid[1:, :-1]
    straight &= np.all(forward == forward[-1], axis=1)
    # The frozen-wake shape derivative moves the attachment but not the
    # next row. Keep the original first cell so that motion still decays
    # over exactly the same distance. Only coalesce the stationary tail.
    first = max(1, 1 + max(np.flatnonzero(~straight), default=-1))
    if first >= len(grid)-2:
        return group
    if np.any(np.linalg.norm(np.cross(np.diff(group.wake_xyz[grid[first]], axis=0), d), axis=1) <= tol):
        return group
    # Bound the position error on the entire tail as well as each step.
    shift = group.wake_xyz[grid[first:]] - group.wake_xyz[grid[first]]
    if np.any(np.abs(shift - (shift[:, :1] @ d)[..., None] * d) > tol):
        return group
    keep = np.r_[np.arange((first+1)*n), grid[-1]]
    end_map = np.arange(len(group.wake_xyz))
    end_map[grid[first+1]] = np.arange((first+1)*n, (first+2)*n)
    faces = end_map[group.wake_faces[:(first+1)*2*(n-1)]]
    return replace(group, wake_faces=faces, wake_xyz=group.wake_xyz[keep],
                   gamma_hat=group.gamma_hat[keep],
                   wake_wall_indices=None if group.wake_wall_indices is None else group.wake_wall_indices[keep],
                   material_station=None if group.material_station is None else group.material_station[keep])


def compact_fixed_wake(mesh):
    """Preserve the attachment, bent prefix, length and signed P1 jump.

    Call after wall-contact admission. The coalesced tail covers the same
    support and uses the same affine jump on every original strip. Keeping
    a pair of triangles per strip also works with the existing wall solver
    and load recovery without introducing a second physical kernel.
    """
    from .p1_wake_collision_w1 import W1WakePartition, get_w1_partition

    scale = max(float(mesh.numerical_chord), float(np.max(np.abs(mesh.xyz))))
    w1_part = get_w1_partition(mesh)
    if w1_part is None:
        groups = tuple(_compact_group(g, max(scale, float(np.max(np.abs(g.wake_xyz)))))
                       for g in mesh.groups)
        if all(a is b for a, b in zip(groups, mesh.groups, strict=True)):
            return mesh
        result = copy(mesh)
        object.__setattr__(result, "groups", groups)
        return result

    new_groups = []
    new_soft_masks = []
    off = 0
    for g in mesh.groups:
        n_wf = len(g.wake_faces)
        sl_soft = np.asarray(w1_part.soft_wake_mask[off : off + n_wf], dtype=bool)
        off += n_wf
        if bool(sl_soft.any()):
            new_groups.append(g)
            new_soft_masks.append(sl_soft)
        else:
            cg = _compact_group(g, max(scale, float(np.max(np.abs(g.wake_xyz)))))
            new_groups.append(cg)
            new_soft_masks.append(np.zeros(len(cg.wake_faces), dtype=bool))
    groups = tuple(new_groups)
    if all(a is b for a, b in zip(groups, mesh.groups, strict=True)):
        return mesh
    comb_soft = np.concatenate(new_soft_masks)
    new_part = W1WakePartition(
        soft_wake_mask=comb_soft,
        clean_wake_mask=~comb_soft,
        core_ratio=float(w1_part.core_ratio),
        shield_ratio=float(w1_part.shield_ratio),
        n_soft_faces=int(comb_soft.sum()),
        group_soft_counts=tuple(int(m.sum()) for m in new_soft_masks),
    )
    result = copy(mesh)
    object.__setattr__(result, "groups", groups)
    object.__setattr__(result, "w1_partition", new_part)
    return result
