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


def bisect_wall(mesh, scores, growth, *, return_transfer=False):
    """Split the highest scoring disjoint edge pairs, retaining material wakes."""
    from dataclasses import replace
    xyz = mesh.xyz
    right = xyz[mesh.faces, 1].mean(1) > 0
    faces = mesh.faces[right]
    if not mesh.symmetry or not 0 <= growth <= 1:
        raise ValueError("Invalid symmetry or growth")
    scores = np.asarray(scores, dtype=float)
    if scores.shape == (len(mesh.faces),):
        eta = scores[right]
    elif mesh.half_model and scores.shape == (len(faces),):
        eta = scores
    else:
        raise ValueError("Wrong refinement indicator length")
    if not np.isfinite(eta).all():
        raise ValueError("Nonfinite refinement indicator")
    if return_transfer and not mesh.half_model:
        raise ValueError("Transfer requires a positive half mesh")
    edges = []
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
        marked[i] = marked[j] = (a, b, (mesh.n_half_vertices if mesh.half_model else len(xyz))+len(points))
        edges.append((a,b))
        points.append((xyz[a]+xyz[b])*.5)
    if return_transfer:
        from scipy.sparse import csr_matrix, eye, vstack
        nv = mesh.n_half_vertices
        prolong = vstack((eye(nv), csr_matrix((np.full(2*len(edges), .5),
                          (np.repeat(np.arange(len(edges)), 2), np.asarray(edges, dtype=int).ravel())),
                          shape=(len(edges), nv))), format="csr")
    if not points:
        return (mesh, prolong, np.arange(len(faces))) if return_transfer else mesh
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
    parent = np.repeat(np.arange(len(faces)), [2 if i in marked else 1 for i in range(len(faces))])
    if mesh.half_model:
        nv = mesh.n_half_vertices
        x = np.vstack((xyz[:nv], points))
        new_faces = np.asarray(children)
        # candidate_mesh puts new +y vertices before *all* reflected vertices.
        def remap(g):
            ids = g.wake_wall_indices
            return replace(g, wake_wall_indices=np.where(ids >= nv, ids+len(points), ids))
        groups = tuple(map(remap, mesh.groups))
    else:
        x = np.vstack((xyz, points, np.asarray(points)*[1., -1., 1.]))
        new_faces = mirror_faces(x, np.asarray(children))
        groups = mesh.groups
    options = {}
    if groups:
        g = groups[0]
        dx = g.wake_xyz[:, 0]-xyz[mesh.groups[0].wake_wall_indices, 0]
        options.update(wake_chords=dx.max()/mesh.numerical_chord,
                       wake_panels=len(dx)//len(g.wake_attachment_nodes)-1,
                       frozen_groups=groups)
    result = candidate_mesh(x, new_faces, reference_area=mesh.reference_area,
                            reference_chord=mesh.reference_chord,
                            unstructured_auto_te=mesh.geometry_chord is not None,
                            reference_point=mesh.reference_point, **options)
    if result.half_model != mesh.half_model:
        raise ValueError("Local bisection changed the symmetry domain")
    def anchors(gs):
        return [g.wake_wall_indices[g.wake_attachment_nodes].tolist() for g in gs]
    if anchors(result.groups) != anchors(groups):
        raise ValueError("Local bisection changed wake attachment topology")
    comp = mesh.face_component_id
    if comp is not None:
        comp = np.asarray(comp)[np.flatnonzero(right)[parent]]
        if not mesh.half_model:
            comp = np.tile(comp, 2)
    result = replace(result, face_component_id=comp, groups=tuple(
        replace(g, wake_xyz=old.wake_xyz, wake_faces=old.wake_faces,
                gamma_hat=old.gamma_hat, material_station=old.material_station,
                wake_wall_indices=old.wake_wall_indices, wake_attachment_nodes=old.wake_attachment_nodes)
        for g, old in zip(result.groups, groups, strict=True)))
    return (result, prolong, parent) if return_transfer else result
