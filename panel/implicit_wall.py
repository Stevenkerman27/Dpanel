"""First-order motion of an exposed mesh on fixed implicit surface patches."""
import torch


def implicit_wall_xyz(xyz, patches, *, rtol=1e-7):
    """Attach design derivatives to nominal wall coordinates without moving them.

    patches contains (node_ids, phi) pairs; phi(X) is a pointwise scalar
    field per row, zero on the patch, closing over torch design parameters.
    Repeat a node on both patches of a crease. Unlisted nodes stay fixed.
    Rebuild at every design point; this is not a finite deformation map.
    """
    x = torch.as_tensor(xyz, dtype=torch.float64).detach()
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not 0 < rtol < 1:
        raise ValueError("Expected wall coordinates (N, 3) and 0 < rtol < 1")
    scale = torch.linalg.vector_norm(x.amax(0) - x.amin(0))
    indices, normals, speeds = [], [], []
    for ids, phi in patches:
        idx = torch.as_tensor(ids, device=x.device)
        if idx.numel() == 0:
            continue
        if idx.ndim != 1 or idx.dtype not in (torch.int32, torch.int64) or (
                idx.min() < 0 or idx.max() >= len(x)):
            raise ValueError("Expected valid wall node indices")
        points = x[idx].requires_grad_()
        value = phi(points)
        if value.shape != idx.shape:
            raise ValueError("Expected one implicit value per point")
        grad, = torch.autograd.grad(value.sum(), points, retain_graph=True)
        length = torch.linalg.vector_norm(grad, dim=1)
        if (not torch.isfinite(grad).all() or not torch.isfinite(value).all()
                or (length == 0).any() or (value.detach().abs() > rtol*scale*length).any()):
            raise ValueError("Wall is off the nominal surface or its normal is undefined")
        indices.append(idx.long())
        normals.append(grad / length[:, None])
        speeds.append((value.detach() - value) / length)
    if not indices:
        return x
    # At intersections solve N dx = -d_phi/|grad phi| with zero tangential drift.
    idx = torch.cat(indices)
    counts = torch.bincount(idx, minlength=len(x))
    if counts.max() > 3:
        raise ValueError("At most three independent surfaces per vertex")
    order = idx.argsort()
    start = counts.cumsum(0) - counts
    normal, speed = torch.cat(normals), torch.cat(speeds)
    for n in (1, 2, 3):
        nodes = torch.where(counts == n)[0]
        if not len(nodes):
            continue
        rows = order[start[nodes, None] + torch.arange(n, device=x.device)]
        mat = normal[rows]
        if n > 1:
            sv = torch.linalg.svdvals(mat)
            if (sv[:, -1] <= rtol * sv[:, 0]).any():
                raise ValueError("Tangent or dependent surface constraints; rebuild the active set")
            mat = torch.linalg.pinv(mat)
        else:
            mat = mat.transpose(1, 2)
        x = x.index_add(0, nodes, (mat @ speed[rows, None]).squeeze(-1))
    return x
