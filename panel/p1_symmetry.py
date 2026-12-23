"""Even wall potential and oriented wake jumps for a y=0 mirror plane."""
import numpy as np
from scipy.spatial import cKDTree


def mirror_indices(xyz, tol):
    distance, partner = cKDTree(xyz).query(xyz * [1., -1., 1.])
    if distance.max() > tol or not np.array_equal(partner[partner], np.arange(len(xyz))):
        raise ValueError("Expected matching mirror vertices about y=0")
    return partner


def mirror_faces(xyz, faces, tol=1e-10):
    """Use the positive half's triangulation and reversed winding on the left."""
    mirror = mirror_indices(xyz, tol)
    y = xyz[faces, 1]
    if np.any((y.min(1) < -tol) & (y.max(1) > tol)):
        raise ValueError("Triangulation must include the centreline")
    right = faces[y.mean(1) > tol]
    return np.vstack((right, mirror[right[:, ::-1]]))


def symmetry_maps(mesh):
    """Pair split traces by incident faces, including side swaps on fins."""
    tol = getattr(mesh, "numerical_chord", mesh.reference_chord) * 1e-9
    mirror = mirror_indices(mesh.xyz, tol)
    faces, dofs = mesh.faces, mesh.dof_face
    lookup = {tuple(sorted(f)): dict(zip(f, d)) for f, d in zip(faces, dofs)}
    partner = np.empty(mesh.ndof_mu, int)
    for f, d in zip(mirror[faces], dofs):
        reflected = lookup.get(tuple(sorted(f)))
        if reflected is None:
            raise ValueError("Symmetry requires mirrored wall triangles")
        partner[d] = [reflected[v] for v in f]
    if not np.array_equal(partner[partner], np.arange(len(partner))):
        raise ValueError("Incompatible mirror traces")
    _, index = np.unique(np.minimum(partner, np.arange(len(partner))), return_inverse=True)
    pairs = [tuple(p) for g in mesh.groups for p in g.te_pairs]
    if any(len(g.te_pairs) != g.gamma_hat.shape[1] for g in mesh.groups):
        raise ValueError("Symmetry requires one jump per active station")
    by_pair = {p: i for i, p in enumerate(pairs)}
    gamma = np.zeros((len(pairs), len(pairs)))
    size = 0
    for i, (up, down) in enumerate(pairs):
        p = partner[up], partner[down]
        j = by_pair.get(p, by_pair.get(p[::-1]))
        if j is None:
            raise ValueError("Missing mirror jump")
        if j >= i:
            gamma[i, size] = 1.
            gamma[j, size] = 1. if p in by_pair else -1.
            size += 1
    return index, gamma[:, :size]
