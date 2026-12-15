"""Separate-bank potential-gradient recovery at matched trailing-edge points.

Area-weighted one-ring recovery is the production option. The quadratic QR fit
is an explicit research control; paired convergence rejects it on coarse grids.
Both use physical P1 DOFs without crossing the wake cut or an end cap.
"""
import torch


def matched_te_velocity_maps(mesh, xyz=None, *, device="cpu", method="area", max_rings=5):
    """Return upper/lower (station,3,wall_dof) maps and patch rank diagnostics."""
    xyz = torch.as_tensor(mesh.xyz, dtype=torch.float64, device=device) if xyz is None else xyz
    faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=xyz.device)
    dofs = torch.as_tensor(mesh.dof_face, dtype=torch.long, device=xyz.device)
    triangles = xyz[faces]
    area_vector = torch.cross(triangles[:, 1] - triangles[:, 0],
                              triangles[:, 2] - triangles[:, 0], dim=1)
    area2 = torch.linalg.vector_norm(area_vector, dim=1)
    normals = area_vector / area2[:, None]
    g1 = torch.cross(triangles[:, 2] - triangles[:, 0], normals, dim=1) / area2[:, None]
    g2 = torch.cross(normals, triangles[:, 1] - triangles[:, 0], dim=1) / area2[:, None]
    face_gradient = torch.stack((-g1 - g2, g1, g2), dim=1)
    if method not in ("area", "quadratic"):
        raise ValueError("TE recovery method must be area or quadratic")
    dof_to_geo = torch.zeros(mesh.ndof_mu, dtype=torch.long, device=xyz.device)
    dof_to_geo[dofs.reshape(-1)] = faces.reshape(-1)
    dof_xyz = xyz[dof_to_geo]
    if method == "area":
        side_rows = [[], []]
        side_faces = [[], []]
        receipt = []
        row_count = 0
        for group in mesh.groups:
            banks = [group.face_ids[mesh.face_bank[group.face_ids] == side] for side in (1, -1)]
            if group.material_station is not None:
                banks = [group.face_ids, group.face_ids]
            incident_by_bank = [{}, {}]
            for side, bank_faces in enumerate(banks):
                for face in bank_faces:
                    for dof in mesh.dof_face[face]:
                        incident_by_bank[side].setdefault(int(dof), []).append(int(face))
            for station, pair in enumerate(group.te_pairs):
                upper, lower = map(int, pair)
                for side, (bank, anchor) in enumerate(((1, upper), (-1, lower))):
                    incident = incident_by_bank[side].get(anchor, [])
                    if not incident:
                        raise ValueError("TE recovery is missing bank-specific incident faces")
                    side_rows[side].extend([row_count] * len(incident))
                    side_faces[side].extend(incident)
                    receipt.append(dict(group=group.name, station=station, bank=bank,
                                        method=method, faces=len(incident)))
                row_count += 1
        if row_count == 0:
            empty = xyz.new_zeros((0, 3, mesh.ndof_mu))
            return empty, empty, receipt
        stacked = []
        for side in range(2):
            rows_t = torch.tensor(side_rows[side], dtype=torch.long, device=xyz.device)
            faces_t = torch.tensor(side_faces[side], dtype=torch.long, device=xyz.device)
            a_inc = area2[faces_t]
            denom = xyz.new_zeros((row_count,)).index_add(0, rows_t, a_inc)
            weights = a_inc / denom[rows_t]
            contrib = weights[:, None, None] * face_gradient[faces_t]
            flat_idx = (rows_t[:, None] * mesh.ndof_mu + dofs[faces_t]).reshape(-1)
            out = xyz.new_zeros((row_count * mesh.ndof_mu, 3)).index_add(
                0, flat_idx, contrib.reshape(-1, 3)
            )
            stacked.append(out.reshape(row_count, mesh.ndof_mu, 3).transpose(1, 2))
        return stacked[0], stacked[1], receipt
    maps, receipt = [[], []], []
    for group in mesh.groups:
        banks = [group.face_ids[mesh.face_bank[group.face_ids] == side] for side in (1, -1)]
        if group.material_station is not None:
            # The split potential fan already separates the two traces,
            # even when both banks have the same sign of normal.z.
            banks = [group.face_ids, group.face_ids]
        incident_by_bank = [{}, {}]
        for side, bank_faces in enumerate(banks):
            for face in bank_faces:
                for dof in mesh.dof_face[face]:
                    incident_by_bank[side].setdefault(int(dof), []).append(int(face))
        for station, pair in enumerate(group.te_pairs):
            upper, lower = map(int, pair)
            point = dof_xyz[upper]
            for side, (bank, anchor) in enumerate(((1, upper), (-1, lower))):
                bank_faces = banks[side]
                incident = incident_by_bank[side].get(anchor, [])
                if not incident:
                    raise ValueError("TE recovery is missing bank-specific incident faces")
                if method == "area":
                    weights = area2[incident] / area2[incident].sum()
                    contribution = weights[:, None, None] * face_gradient[incident]
                    operator = xyz.new_zeros((3, mesh.ndof_mu)).index_add(
                        1, dofs[incident].reshape(-1), contribution.reshape(-1, 3).T)
                    maps[side].append(operator)
                    receipt.append(dict(group=group.name, station=station, bank=bank,
                                        method=method, faces=len(incident)))
                    continue
                # Only the quadratic fit needs a local span tangent.
                te_points = dof_xyz[torch.as_tensor(group.te_pairs[:, 0], device=xyz.device)]
                if len(te_points) < 2:
                    raise ValueError("Quadratic TE recovery needs two interior TE stations")
                left, right = max(0, station - 1), min(len(te_points) - 1, station + 1)
                span = te_points[right] - te_points[left]
                span = span / torch.linalg.vector_norm(span)
                normal = area_vector[incident].sum(dim=0)
                normal = normal / torch.linalg.vector_norm(normal)
                tangent = span - (span @ normal) * normal
                tangent = tangent / torch.linalg.vector_norm(tangent)
                chord = torch.cross(tangent, normal, dim=0)
                support = {anchor}
                for ring in range(1, max_rings + 1):
                    patch = [f for f in bank_faces if any(int(d) in support for d in mesh.dof_face[f])]
                    support.update(int(d) for f in patch for d in mesh.dof_face[f])
                    ids = torch.tensor(sorted(support), dtype=torch.long, device=xyz.device)
                    delta = dof_xyz[ids] - point
                    u, v = delta @ chord, delta @ tangent
                    hu, hv = u.abs().max(), v.abs().max()
                    if len(ids) < 6 or float(hu.detach()) <= 0 or float(hv.detach()) <= 0:
                        continue
                    u, v = u / hu, v / hv
                    design = torch.stack((torch.ones_like(u), u, v, u*u, u*v, v*v), dim=1)
                    singular = torch.linalg.svdvals(design.detach())
                    ratio = float(singular[-1] / singular[0])
                    if ratio > 1e-8:
                        break
                else:
                    raise ValueError("TE recovery patch is rank deficient after %d rings" % max_rings)
                q, r = torch.linalg.qr(design, mode="reduced")
                fit = torch.linalg.solve_triangular(r, q.T, upper=True)
                gradient = chord[:, None] * fit[1][None, :] / hu \
                    + tangent[:, None] * fit[2][None, :] / hv
                operator = xyz.new_zeros((3, mesh.ndof_mu)).index_add(1, ids, gradient)
                # Fit differences from the TE value so an arbitrary potential
                # gauge cancels before the polynomial solve.
                operator[:, anchor] = operator[:, anchor] - gradient.sum(dim=1)
                maps[side].append(operator)
                receipt.append(dict(
                    group=group.name, station=station, bank=bank, rings=ring,
                    support=len(ids), singular_ratio=ratio,
                    chord_extent=float(hu.detach()), span_extent=float(hv.detach())))
    return torch.stack(maps[0]), torch.stack(maps[1]), receipt


def matched_te_face_weights(mesh, xyz=None, *, device="cpu"):
    """Return area weights mapping per-face quantities to matched TE upper/lower stations.

    Uses the exact same bank-specific one-ring incident faces as
    ``matched_te_velocity_maps(..., method='area')``.
    Returns ``(n_stations, (rows_top, faces_top, w_top), (rows_bot, faces_bot, w_bot))``.
    """
    xyz = torch.as_tensor(mesh.xyz, dtype=torch.float64, device=device) if xyz is None else xyz
    faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=xyz.device)
    triangles = xyz[faces]
    area2 = torch.linalg.vector_norm(
        torch.cross(triangles[:, 1] - triangles[:, 0],
                    triangles[:, 2] - triangles[:, 0], dim=1),
        dim=1,
    )
    side_rows = [[], []]
    side_faces = [[], []]
    row_count = 0
    for group in mesh.groups:
        banks = [group.face_ids[mesh.face_bank[group.face_ids] == side] for side in (1, -1)]
        if group.material_station is not None:
            banks = [group.face_ids, group.face_ids]
        incident_by_bank = [{}, {}]
        for side, bank_faces in enumerate(banks):
            for face in bank_faces:
                for dof in mesh.dof_face[face]:
                    incident_by_bank[side].setdefault(int(dof), []).append(int(face))
        for pair in group.te_pairs:
            upper, lower = map(int, pair)
            for side, anchor in enumerate((upper, lower)):
                incident = incident_by_bank[side].get(anchor, [])
                if not incident:
                    raise ValueError("TE recovery is missing bank-specific incident faces")
                side_rows[side].extend([row_count] * len(incident))
                side_faces[side].extend(incident)
            row_count += 1
    out_sides = []
    for side in range(2):
        rows_t = torch.tensor(side_rows[side], dtype=torch.long, device=xyz.device)
        faces_t = torch.tensor(side_faces[side], dtype=torch.long, device=xyz.device)
        if row_count == 0:
            weights_t = xyz.new_zeros((0,))
        else:
            a_inc = area2[faces_t]
            denom = xyz.new_zeros((row_count,)).index_add(0, rows_t, a_inc)
            weights_t = a_inc / denom[rows_t]
        out_sides.append((rows_t, faces_t, weights_t))
    return row_count, out_sides[0], out_sides[1]
