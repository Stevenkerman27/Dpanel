"""One frozen refinement pass for symmetric, automatically extruded P1 walls."""
import numpy as np

from .automatic_wake import candidate_mesh
from .p1_lifting_g2 import _mesh, solve_multi
from .p1_symmetry import mirror_faces
from .p1_wake_contact import _edge_table


def recovery_indicator(mesh, mu):
    """Area-weighted P1 gradient recovery, with independent banks at cuts."""
    wall = _mesh(mesh)
    dof = mesh.dof_face
    v = np.einsum("fi,fij->fj", np.asarray(mu)[dof], wall.basis_gradients)
    sums = np.zeros((mesh.ndof_mu, 3))
    np.add.at(sums, dof, (wall.areas[:, None]*v)[:, None, :])
    weights = np.bincount(dof.ravel(), weights=np.repeat(wall.areas, 3))
    diff = (sums/weights[:, None])[dof] - v[:, None]
    return wall.areas * np.sum(diff**2, axis=(1, 2))/3.


def refine_wall(mesh, alpha=8., *, growth=.30, device="cpu"):
    """Bisect independent shared edges. Keep the input polyhedron and wake cuts."""
    if not mesh.symmetry or not 0 < growth <= 1:
        raise ValueError("Refinement needs mirror symmetry and growth in (0,1]")
    pilot = solve_multi(mesh, alpha, assembly_device=device)
    if any(g["wake_activity"] == "unresolved" for g in pilot["group_results"]):
        raise ValueError("Unresolved pilot for wall refinement")
    return bisect_wall(mesh, recovery_indicator(mesh,pilot["mu"]), growth)


def bisect_wall(mesh, scores, growth):
    """Split the highest scoring disjoint edge pairs, retaining material wakes."""
    from dataclasses import replace
    xyz = mesh.xyz
    right = xyz[mesh.faces, 1].mean(1) > 0
    faces = mesh.faces[right]
    eta = scores[right]
    cuts = set()
    for g in mesh.groups:
        line = g.wake_wall_indices[g.wake_attachment_nodes]
        cuts.update(tuple(sorted(e)) for e in zip(line[:-1], line[1:]))
    choices = []
    tri = xyz[faces]
    longest = np.max(np.linalg.norm(tri-np.roll(tri, 1, axis=1), axis=2), axis=1)
    for edge, pair in _edge_table(faces).items():
        if len(pair) != 2 or edge in cuts:
            continue
        i, j = (p[0] for p in pair)
        a, b = edge
        length = np.linalg.norm(xyz[a]-xyz[b])
        if length >= .85*max(longest[i], longest[j]):
            choices.append((eta[i]+eta[j], edge, i, j))
    marked = {}
    points = []
    for score, (a,b), i, j in sorted(choices, reverse=True):
        if len(points) >= int(growth*len(faces)/2) or score <= 0:
            break
        if i in marked or j in marked:
            continue
        marked[i] = marked[j] = (a, b, len(xyz)+len(points))
        points.append((xyz[a]+xyz[b])*.5)
    if not points:
        return mesh
    children = []
    for i, face in enumerate(faces):
        if i not in marked:
            children.append(face)
            continue
        a, b, mid = marked[i]
        c = next(v for v in face if v not in (a,b))
        if face[(list(face).index(a)+1)%3] != b:
            a,b = b,a
        children.extend(((a,mid,c), (mid,b,c)))
    x = np.vstack((xyz, points, np.asarray(points)*[1., -1., 1.]))
    groups = mesh.groups
    options = {}
    if groups:
        g = groups[0]
        dx = g.wake_xyz[:, 0]-xyz[g.wake_wall_indices, 0]
        options.update(wake_chords=dx.max()/mesh.reference_chord,
                       wake_panels=len(dx)//len(g.wake_attachment_nodes)-1,
                       frozen_groups=groups)
    result = candidate_mesh(x, mirror_faces(x, np.asarray(children)), reference_area=mesh.reference_area,
                            reference_chord=mesh.reference_chord,
                            reference_point=mesh.reference_point, **options)
    def anchors(m):
        return [g.wake_wall_indices[g.wake_attachment_nodes].tolist() for g in m.groups]
    if anchors(result) != anchors(mesh):
        raise ValueError("Local bisection changed wake attachment topology")
    return replace(result, groups=tuple(replace(g, wake_xyz=old.wake_xyz, wake_faces=old.wake_faces,
        gamma_hat=old.gamma_hat, material_station=old.material_station, wake_wall_indices=old.wake_wall_indices,
        wake_attachment_nodes=old.wake_attachment_nodes) for g,old in zip(result.groups, groups, strict=True)))
