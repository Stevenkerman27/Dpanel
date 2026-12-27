"""Tensor assembly of the P1 wall/wake influence operators (S4 of the torch port).

This is the assembly half of the Route B port: the wall doublet operator `A`, the wake
doublet contraction `W` and the face gradient map `grad`, evaluated with torch only. The
formulas are a line-by-line transcription of `panel/p1_lifting_g1.py::_doublet_matrix`,
`_gradient_map` and `_mesh_as_kernel` (which `p1_lifting_g2.py::_mesh` duplicates); the only
changes are batching over source triangles and scattering into DOF columns with
`scatter_add_` instead of item assignment. No NumPy/NumPy-LAPACK/SciPy call is allowed in
this module: a torch process that calls into LAPACK afterwards dies with 0xC0000005
(see docs/archive/issue/ISSUE92_PHASE1_WAKE_EVALUATOR.md 6f).

The self-face correction is kept as in production: for a target that is the centroid of the
source triangle itself the row is replaced by -B/2 with B = 1/3 + (X - centroid) . G^T,
which is the principal-value limit of the doublet sheet, not a quadrature rule.
"""
from __future__ import annotations

import functools

import torch

_CUDA_CHUNK_CACHE = {}


def cuda_assembly_chunks(device, *, for_grad=False):
    """Choose VRAM-safe (face_chunk, target_chunk) for CUDA weak doublet assembly."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return 64, 512
    idx = 0 if dev.index is None else int(dev.index)
    key = (idx, bool(for_grad))
    cached = _CUDA_CHUNK_CACHE.get(key)
    if cached is not None:
        return cached
    total = int(torch.cuda.get_device_properties(idx).total_memory)
    gib = 1024 ** 3
    if for_grad:
        res = (64, 1024) if total >= 24 * gib else (64, 512)
    elif total >= 12 * gib:
        res = (128, 1024)
    else:
        res = (64, 1024)
    _CUDA_CHUNK_CACHE[key] = res
    return res


def _trapezoid(values, stations, dtype=torch.float64):
    """Trapezoidal integral of values over stations, in dtype.

    torch.trapezoid replaced the removed torch.trapz; this wrapper keeps the call site's
    (values, stations, dtype) shape and casts so a float32 input cannot silently promote.
    """
    return torch.trapezoid(torch.as_tensor(values, dtype=dtype),
                           torch.as_tensor(stations, dtype=dtype))


def _require_tensor(name, value):
    if not torch.is_tensor(value):
        raise TypeError("%s must be a torch tensor" % name)


def mesh_kernel(xyz, faces, *, device=None, dtype=torch.float64):
    """Triangle kernel of a surface mesh: centroids, normals, areas, basis gradients."""
    xyz = torch.as_tensor(xyz, dtype=dtype, device=device)
    faces = torch.as_tensor(faces, dtype=torch.long, device=device)
    tri = xyz[faces]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    raw = torch.linalg.cross(e1, e2)
    scale = torch.linalg.vector_norm(raw, dim=1)
    if bool((scale <= 0).any()):
        raise ValueError("Degenerate wing triangle")
    normal = raw / scale[:, None]
    g1 = torch.linalg.cross(e2, normal) / scale[:, None]
    g2 = torch.linalg.cross(normal, e1) / scale[:, None]
    gradients = torch.stack((-g1 - g2, g1, g2), dim=1)
    return dict(triangles=tri, centers=tri.mean(dim=1), normals=normal,
                areas=scale / 2, basis_gradients=gradients)


def _raise_doublet_errors(bad_flags):
    flags = bad_flags.detach().cpu().tolist()
    if flags[0]:
        raise ValueError("Zero-area source triangle")
    if flags[1]:
        raise ValueError("Source vertex target")
    if flags[2]:
        raise FloatingPointError("Near-singular edge geometry")


def _doublet_block(t, X, mask, bad_flags=None, check=True):
    """One source block of the doublet operator: (targets, chunk, 3) rows, pre-scatter."""
    e1 = t[:, 1] - t[:, 0]
    e2 = t[:, 2] - t[:, 0]
    raw = torch.linalg.cross(e1, e2)
    scale = torch.linalg.vector_norm(raw, dim=1)
    if check:
        if bad_flags is None:
            if bool((scale <= 0).any()):
                raise ValueError("Zero-area source triangle")
        else:
            bad_flags[0] |= (scale <= 0).any()
    normal = raw / scale[:, None]
    g1 = torch.linalg.cross(e2, normal) / scale[:, None]
    g2 = torch.linalg.cross(normal, e1) / scale[:, None]
    G = torch.stack((-g1 - g2, g1, g2), dim=1)
    ctr = t.mean(dim=1)
    # Sheet traces can have a distinct target on each source plane.
    xf = X[:, None, :] if X.ndim == 2 else X
    r = t[None, :, :, :] - xf[:, :, None, :]
    L = torch.linalg.vector_norm(r, dim=3)
    if check:
        if bad_flags is None:
            if bool((L == 0).any()):
                raise ValueError("Source vertex target")
        else:
            bad_flags[1] |= (L == 0).any()
    a, b, c = r[:, :, 0], r[:, :, 1], r[:, :, 2]
    den = (L[:, :, 0] * L[:, :, 1] * L[:, :, 2]
           + (a * b).sum(dim=2) * L[:, :, 2]
           + (b * c).sum(dim=2) * L[:, :, 0]
           + (c * a).sum(dim=2) * L[:, :, 1])
    D = -2.0 * torch.atan2((a * torch.linalg.cross(b, c)).sum(dim=2), den) / (4.0 * torch.pi)
    h = ((xf - t[None, :, 0, :]) * normal[None]).sum(dim=2)
    gd = torch.zeros_like(r[:, :, 0])
    for k, l in ((0, 1), (1, 2), (2, 0)):
        edge = t[:, l] - t[:, k]
        ll = torch.linalg.vector_norm(edge, dim=1)
        out = torch.linalg.cross(edge / ll[:, None], normal)
        rk, rl = r[:, :, k], r[:, :, l]
        dotr = (rk * rl).sum(dim=2)
        product = L[:, :, k] * L[:, :, l]
        op = dotr < 0
        cr = torch.linalg.cross(rk, rl)
        cr2 = (cr * cr).sum(dim=2)
        plus = torch.where(op, cr2 / torch.where(op, product - dotr,
                                                torch.ones_like(product)),
                           product + dotr)
        gap = 2.0 * plus / (L[:, :, k] + L[:, :, l] + ll[None])
        if check:
            if bad_flags is None:
                if bool((gap <= 0).any()):
                    raise FloatingPointError("Near-singular edge geometry")
            else:
                bad_flags[2] |= (gap <= 0).any()
        gd = gd - out[None] * torch.log1p(2.0 * ll[None] / gap)[:, :, None]
    M = (xf - ctr[None]) * D[:, :, None] + h[:, :, None] * gd / (4.0 * torch.pi)
    rows = D[:, :, None] / 3.0 + torch.einsum("tfi,fki->tfk", M, G)
    if mask is not None:
        B = 1.0 / 3.0 + torch.einsum("tfk,fik->tfi", xf - ctr[None], G)
        rows = torch.where(mask[:, :, None], -0.5 * B, rows)
    return rows


def _source_invariants_torch(t, bad_flags=None, check=True):
    """Precompute source-only triangle geometry once across all target chunks."""
    e1 = t[:, 1] - t[:, 0]
    e2 = t[:, 2] - t[:, 0]
    raw = torch.linalg.cross(e1, e2)
    scale = torch.linalg.vector_norm(raw, dim=1)
    if check:
        if bad_flags is None:
            if bool((scale <= 0).any()):
                raise ValueError("Zero-area source triangle")
        else:
            bad_flags[0] |= (scale <= 0).any()
    normal = raw / scale[:, None]
    g1 = torch.linalg.cross(e2, normal) / scale[:, None]
    g2 = torch.linalg.cross(normal, e1) / scale[:, None]
    G = torch.stack((-g1 - g2, g1, g2), dim=1)
    ctr = t.mean(dim=1)
    edges = torch.stack((t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]), dim=1)
    ll = torch.linalg.vector_norm(edges, dim=2)
    out = torch.linalg.cross(edges / ll[:, :, None], normal[:, None, :])
    return t, normal, G, ctr, ll, out


def _doublet_block_precomputed(inv, s0, s1, X, mask, bad_flags=None, check=True):
    """Inference-only doublet block reusing precomputed source invariants."""
    t_all, n_all, G_all, ctr_all, ll_all, out_all = inv
    t = t_all[s0:s1]
    normal = n_all[s0:s1]
    G = G_all[s0:s1]
    ctr = ctr_all[s0:s1]
    ll = ll_all[s0:s1]
    out = out_all[s0:s1]
    r = t[None, :, :, :] - X[:, None, None, :]
    L = torch.linalg.vector_norm(r, dim=3)
    if check:
        if bad_flags is None:
            if bool((L == 0).any()):
                raise ValueError("Source vertex target")
        else:
            bad_flags[1] |= (L == 0).any()
    a, b, c = r[:, :, 0], r[:, :, 1], r[:, :, 2]
    den = (L[:, :, 0] * L[:, :, 1] * L[:, :, 2]
           + (a * b).sum(dim=2) * L[:, :, 2]
           + (b * c).sum(dim=2) * L[:, :, 0]
           + (c * a).sum(dim=2) * L[:, :, 1])
    D = -2.0 * torch.atan2((a * torch.linalg.cross(b, c)).sum(dim=2), den) / (4.0 * torch.pi)
    h = ((X[:, None, :] - t[None, :, 0, :]) * normal[None]).sum(dim=2)
    gd = torch.zeros_like(r[:, :, 0])
    for e_idx, (k, l) in enumerate(((0, 1), (1, 2), (2, 0))):
        ll_e = ll[:, e_idx]
        out_e = out[:, e_idx]
        rk, rl = r[:, :, k], r[:, :, l]
        dotr = (rk * rl).sum(dim=2)
        product = L[:, :, k] * L[:, :, l]
        op = dotr < 0
        cr = torch.linalg.cross(rk, rl)
        cr2 = (cr * cr).sum(dim=2)
        plus = torch.where(op, cr2 / torch.where(op, product - dotr,
                                                 torch.ones_like(product)),
                           product + dotr)
        gap = 2.0 * plus / (L[:, :, k] + L[:, :, l] + ll_e[None])
        if check:
            if bad_flags is None:
                if bool((gap <= 0).any()):
                    raise FloatingPointError("Near-singular edge geometry")
            else:
                bad_flags[2] |= (gap <= 0).any()
        gd = gd - out_e[None] * torch.log1p(2.0 * ll_e[None] / gap)[:, :, None]
    M = (X[:, None, :] - ctr[None]) * D[:, :, None] + h[:, :, None] * gd / (4.0 * torch.pi)
    rows = D[:, :, None] / 3.0 + torch.einsum("tfi,fki->tfk", M, G)
    if mask is not None:
        B = 1.0 / 3.0 + torch.einsum("tfk,fik->tfi", X[:, None, :] - ctr[None], G)
        rows = torch.where(mask[:, :, None], -0.5 * B, rows)
    return rows


def _checkpointed(fn, *args):
    """Recompute one source block in backward instead of storing its graph.

    Without this each doublet_matrix call is a single checkpoint, so its backward
    recomputes every source block at once and peaks at ~15 GB on 1720 faces
    (measured).  Per block the peak is one block's intermediates.
    """
    if not torch.is_grad_enabled() or not any(
            torch.is_tensor(arg) and arg.requires_grad for arg in args):
        return fn(*args)
    return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)

def doublet_matrix(triangles, targets, *, self_faces=None, face_dofs=None, ndof=None,
                   face_chunk=64, device=None, dtype=torch.float64, checkpoint_blocks=True):
    """Analytic P1 doublet operator, batched over source triangles.

    Returns a (len(targets), ndof) tensor whose columns are scattered by face_dofs
    (default: three consecutive DOFs per triangle). Equivalent to the NumPy
    _doublet_matrix including its near-singular edge guard.
    """
    tri = torch.as_tensor(triangles, dtype=dtype, device=device)
    X = torch.as_tensor(targets, dtype=dtype, device=device)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3):
        raise ValueError("triangles must have shape (n, 3, 3)")
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("targets must have shape (m, 3)")
    n_face = int(tri.shape[0])
    n_target = int(X.shape[0])
    if face_dofs is None:
        dofs = torch.arange(3 * n_face, device=tri.device).reshape(n_face, 3)
    else:
        dofs = torch.as_tensor(face_dofs, dtype=torch.long, device=tri.device)
        if dofs.shape != (n_face, 3):
            raise ValueError("face_dofs must have shape (n, 3)")
    if ndof is None:
        ndof = int(dofs.max()) + 1
    if face_chunk < 1:
        raise ValueError("face_chunk must be positive")
    A = torch.zeros((n_target, int(ndof)), dtype=dtype, device=tri.device)
    self_index = None if self_faces is None else torch.as_tensor(
        self_faces, dtype=torch.long, device=tri.device)
    arange_all = torch.arange(n_face, device=tri.device)
    grad_needed = torch.is_grad_enabled() and any(
        t.requires_grad for t in (tri, X))
    bad_flags = None if grad_needed else torch.zeros(3, dtype=torch.bool, device=tri.device)
    for f0 in range(0, n_face, face_chunk):
        f1 = min(n_face, f0 + face_chunk)
        mask = None if self_index is None else (
            self_index[:, None] == arange_all[None, f0:f1])
        if checkpoint_blocks and grad_needed:
            rows = _checkpointed(functools.partial(_doublet_block, mask=mask), tri[f0:f1], X)
        else:
            rows = _doublet_block(tri[f0:f1], X, mask, bad_flags=bad_flags)
        block = dofs[f0:f1]
        for k in range(3):
            A.scatter_add_(1, block[:, k][None, :].expand(n_target, f1 - f0), rows[:, :, k])
    if bad_flags is not None:
        _raise_doublet_errors(bad_flags)
    return A


class _CachedWeakDoublet(torch.autograd.Function):
    """Keep the primal matrix and differentiate the unassembled blocks on demand."""

    @staticmethod
    def forward(ctx, matrix, tri, X, weights, source_dofs, target_dofs,
                target_faces, source_basis, self_faces, target_face_offset,
                face_chunk, target_chunk):
        ctx.save_for_backward(
            tri, X, weights, source_dofs, target_dofs, target_faces, source_basis
        )
        ctx.self_faces = bool(self_faces)
        ctx.target_face_offset = int(target_face_offset)
        ctx.face_chunk = face_chunk
        ctx.target_chunk = target_chunk
        return matrix

    @staticmethod
    def backward(ctx, matrix_grad):
        tri, X, weights, source_dofs, target_dofs, target_faces, source_basis = ctx.saved_tensors
        n_face, _, n_quad = weights.shape
        has_basis = bool(source_basis.numel())
        if tri.device.type == "cuda" and tri.dtype == torch.float64 and n_quad <= 25:
            from .p1_triton_kernels import triton_available, triton_weak_doublet_bwd
            if triton_available(tri.device):
                with torch.enable_grad():
                    tri_leaf = tri.detach().requires_grad_(True)
                    inv = _source_invariants_torch(tri_leaf, check=False)
                    pts_3d = X.detach().reshape(n_face, n_quad, 3)
                    wts_3d = weights.detach().transpose(1, 2)
                    d_t_dir, d_n, d_G, d_ctr, d_ll, d_out, d_pts, d_wts = triton_weak_doublet_bwd(
                        tuple(t.detach() for t in inv), pts_3d, wts_3d,
                        source_dofs, target_dofs, matrix_grad.detach(),
                        source_basis=(source_basis if has_basis else None),
                        self_faces=ctx.self_faces,
                        target_face_offset=ctx.target_face_offset,
                    )
                    (d_tri_inv,) = torch.autograd.grad(
                        inv[1:], (tri_leaf,), (d_n, d_G, d_ctr, d_ll, d_out),
                    )
                    tri_grad = d_t_dir + d_tri_inv
                return (
                    None, tri_grad, d_pts.reshape(-1, 3), d_wts.transpose(1, 2),
                    None, None, None, None, None, None, None, None,
                )
        t_chunk = max(1, int(ctx.target_chunk))
        tri_grad = None
        points_chunks = []
        weights_chunks = []
        source_faces = torch.arange(len(tri), device=tri.device)
        with torch.enable_grad():
            for t0 in range(0, n_face, t_chunk):
                t1 = min(t0 + t_chunk, n_face)
                nf = t1 - t0
                p0, p1 = t0 * n_quad, t1 * n_quad
                pts_slice = X[p0:p1].detach().requires_grad_()
                wts_slice = weights[t0:t1].detach().requires_grad_()
                td_slice = target_dofs[t0 * 3:t1 * 3]
                tf_slice = target_faces[p0:p1] if target_faces.numel() else target_faces
                seed_rows = matrix_grad.index_select(0, td_slice)
                t_parts = []
                p_acc = None
                w_acc = None
                for start in range(0, len(tri), ctx.face_chunk):
                    stop = min(start + ctx.face_chunk, len(tri))
                    block = tri[start:stop].detach().requires_grad_()
                    mask = (tf_slice[:, None] == source_faces[None, start:stop]
                            if tf_slice.numel() else None)
                    rows = _doublet_block(block, pts_slice, mask, check=False).reshape(nf, n_quad, -1)
                    local = torch.bmm(wts_slice, rows).flatten(0, 1)
                    # Gather both DOF axes, the transpose of the forward scatter.
                    sd_flat = source_dofs[start:stop].reshape(-1)
                    if has_basis:
                        seed = torch.matmul(seed_rows, source_basis.index_select(0, sd_flat).t())
                    else:
                        seed = seed_rows.index_select(1, sd_flat)
                    dt, dx, dw = torch.autograd.grad(local, (block, pts_slice, wts_slice), seed)
                    t_parts.append(dt)
                    p_acc = dx if p_acc is None else p_acc + dx
                    w_acc = dw if w_acc is None else w_acc + dw
                t_chunk_grad = torch.cat(t_parts)
                tri_grad = t_chunk_grad if tri_grad is None else tri_grad + t_chunk_grad
                points_chunks.append(p_acc)
                weights_chunks.append(w_acc)
        return (
            None, tri_grad, torch.cat(points_chunks), torch.cat(weights_chunks),
            None, None, None, None, None, None, None, None,
        )


def batched_weak_doublet_vjp(
    triangles,
    points,
    test_weights,
    source_dofs,
    target_dofs,
    matrix_grads,
    *,
    self_faces=False,
    face_chunk=64,
    target_chunk=512,
    device=None,
    target_face_offset=0,
    source_basis=None,
):
    """Compute weak_doublet_matrix VJPs for K RHS matrices in a single tile/invariant sweep.

    Returns ``(tri_grads [K, F_s, 3, 3], pts_grads [K, F_t, Q, 3], wts_grads [K, F_t, Q, 3])``.
    """
    dev = triangles.device if device is None else torch.device(device)
    tri = triangles.detach().to(device=dev)
    pts_3d = points.detach().to(device=dev)
    tw_3d = test_weights.detach().to(device=dev)
    source_dofs_t = source_dofs.to(device=dev)
    target_dofs_t = target_dofs.to(device=dev).reshape(-1)
    mg = matrix_grads.detach().to(device=dev)
    k_rhs = int(mg.shape[0])
    n_face, n_quad = pts_3d.shape[:2]
    has_basis = source_basis is not None and source_basis.numel() > 0
    basis_t = source_basis.detach().to(device=dev) if has_basis else None

    if dev.type == "cuda" and tri.dtype == torch.float64 and n_quad <= 25:
        from .p1_triton_kernels import triton_available, triton_weak_doublet_bwd
        if triton_available(dev):
            tri_grads, pts_grads, wts_grads = [], [], []
            with torch.enable_grad():
                tri_leaf = tri.detach().requires_grad_(True)
                inv = _source_invariants_torch(tri_leaf, check=False)
                inv_det = tuple(t.detach() for t in inv)
                for k in range(k_rhs):
                    d_t_dir, d_n, d_G, d_ctr, d_ll, d_out, d_pts, d_wts = triton_weak_doublet_bwd(
                        inv_det, pts_3d, tw_3d,
                        source_dofs_t, target_dofs_t, mg[k],
                        source_basis=basis_t,
                        self_faces=bool(self_faces),
                        target_face_offset=int(target_face_offset),
                    )
                    (d_tri_inv,) = torch.autograd.grad(
                        inv[1:], (tri_leaf,), (d_n, d_G, d_ctr, d_ll, d_out),
                        retain_graph=(k < k_rhs - 1),
                    )
                    tri_grads.append((d_t_dir + d_tri_inv).to(device=triangles.device))
                    pts_grads.append(d_pts.to(device=points.device))
                    wts_grads.append(d_wts.to(device=test_weights.device))
            return torch.stack(tri_grads, dim=0), torch.stack(pts_grads, dim=0), torch.stack(wts_grads, dim=0)

    # PyTorch CPU/CUDA fallback: assemble each (t_chunk, face_chunk) _doublet_block tile ONCE for all K RHS.
    X = pts_3d.reshape(-1, 3)
    weights = tw_3d.transpose(1, 2).contiguous()
    t_chunk = max(1, int(target_chunk)) if dev.type == "cuda" else max(n_face, 1)
    source_faces = torch.arange(len(tri), device=dev)
    target_faces = (
        (torch.arange(n_face, device=dev) + int(target_face_offset)).repeat_interleave(n_quad)
        if self_faces
        else target_dofs_t[:0]
    )
    tri_acc = [None] * k_rhs
    pts_chunks = [[] for _ in range(k_rhs)]
    wts_chunks = [[] for _ in range(k_rhs)]
    with torch.enable_grad():
        for t0 in range(0, n_face, t_chunk):
            t1 = min(t0 + t_chunk, n_face)
            nf = t1 - t0
            p0, p1 = t0 * n_quad, t1 * n_quad
            pts_slice = X[p0:p1].detach().requires_grad_(True)
            wts_slice = weights[t0:t1].detach().requires_grad_(True)
            td_slice = target_dofs_t[t0 * 3:t1 * 3]
            tf_slice = target_faces[p0:p1] if target_faces.numel() else target_faces
            seed_rows_all = [mg[k].index_select(0, td_slice) for k in range(k_rhs)]
            t_parts = [[] for _ in range(k_rhs)]
            p_acc = [None] * k_rhs
            w_acc = [None] * k_rhs
            for start in range(0, len(tri), face_chunk):
                stop = min(start + face_chunk, len(tri))
                block = tri[start:stop].detach().requires_grad_(True)
                mask = (
                    tf_slice[:, None] == source_faces[None, start:stop]
                    if tf_slice.numel()
                    else None
                )
                rows = _doublet_block(block, pts_slice, mask, check=False).reshape(nf, n_quad, -1)
                local = torch.bmm(wts_slice, rows).flatten(0, 1)
                sd_flat = source_dofs_t[start:stop].reshape(-1)
                b_sub = basis_t.index_select(0, sd_flat).t() if has_basis else None
                for k in range(k_rhs):
                    seed = (
                        torch.matmul(seed_rows_all[k], b_sub)
                        if has_basis
                        else seed_rows_all[k].index_select(1, sd_flat)
                    )
                    dt, dx, dw = torch.autograd.grad(
                        local, (block, pts_slice, wts_slice), seed, retain_graph=(k < k_rhs - 1)
                    )
                    t_parts[k].append(dt)
                    p_acc[k] = dx if p_acc[k] is None else (p_acc[k] + dx)
                    w_acc[k] = dw if w_acc[k] is None else (w_acc[k] + dw)
            for k in range(k_rhs):
                t_ck = torch.cat(t_parts[k], dim=0)
                tri_acc[k] = t_ck if tri_acc[k] is None else (tri_acc[k] + t_ck)
                pts_chunks[k].append(p_acc[k].reshape(nf, n_quad, 3))
                wts_chunks[k].append(w_acc[k].transpose(1, 2))
    tri_out = torch.stack([g.to(device=triangles.device) for g in tri_acc], dim=0)
    pts_out = torch.stack([torch.cat(cs, dim=0).to(device=points.device) for cs in pts_chunks], dim=0)
    wts_out = torch.stack([torch.cat(cs, dim=0).to(device=test_weights.device) for cs in wts_chunks], dim=0)
    return tri_out, pts_out, wts_out


def weak_doublet_matrix(triangles, points, test_weights, source_dofs, target_dofs,
                        source_size, target_size, *, self_faces=False,
                        face_chunk=64, target_chunk=512, checkpoint_blocks=True, device=None,
                        target_face_offset=0, cached_matrix=None, source_basis=None):
    """Integrate each source block on the target faces before scattering its DOFs.

    When `source_basis` (shape `(source_size, n_cols)`) is supplied on an inference
    call, each source block is contracted directly against `source_basis` before
    scattering into `(target_size, n_cols)`, eliminating intermediate
    `(target_size, source_size)` allocations.
    """
    tri = triangles.to(device=device)
    weights = test_weights.to(device=device).transpose(1, 2).contiguous()
    X = points.reshape(-1, 3).to(device=device)
    source_dofs = source_dofs.to(device=device)
    target_dofs = target_dofs.to(device=device).reshape(-1)
    n_face, n_quad = points.shape[:2]
    t_chunk = max(1, int(target_chunk)) if tri.device.type == "cuda" else max(n_face, 1)
    target_faces = (torch.arange(n_face, device=tri.device) + target_face_offset).repeat_interleave(n_quad)
    if cached_matrix is not None:
        basis_t = (source_basis.to(device=tri.device) if source_basis is not None
                   else tri.new_empty((0, 0)))
        matrix = _CachedWeakDoublet.apply(
            cached_matrix.to(device=tri.device), tri, X, weights, source_dofs, target_dofs,
            target_faces if self_faces else target_faces[:0], basis_t,
            bool(self_faces), int(target_face_offset), face_chunk, t_chunk)
        return matrix.to(device=points.device)
    source_faces = torch.arange(len(tri), device=tri.device)
    grad_needed = torch.is_grad_enabled() and any(
        t.requires_grad for t in (tri, X, weights))
    if not grad_needed and tri.device.type == "cuda" and tri.dtype == torch.float64 and n_quad <= 25:
        from .p1_triton_kernels import (
            triton_available, triton_weak_doublet_A, triton_weak_doublet_W,
        )
        if triton_available(tri.device):
            bad_src = torch.zeros(3, dtype=torch.bool, device=tri.device)
            inv_t = _source_invariants_torch(tri, bad_flags=bad_src)
            if bool(bad_src[0]):
                raise ValueError("Zero-area source triangle")
            pts_3d = points.to(device=tri.device)
            tw_3d = test_weights.to(device=tri.device)
            if source_basis is not None:
                mat = triton_weak_doublet_W(
                    inv_t, pts_3d, tw_3d, source_dofs,
                    source_basis.to(device=tri.device), target_dofs, target_size,
                )
            else:
                mat = triton_weak_doublet_A(
                    inv_t, pts_3d, tw_3d, source_dofs, target_dofs,
                    target_size, source_size, self_faces=self_faces,
                    target_face_offset=target_face_offset,
                )
            return mat.to(device=points.device)
    basis = None
    if source_basis is not None and not grad_needed:
        basis = source_basis.to(device=tri.device)
        matrix = tri.new_zeros((target_size, int(basis.shape[1])))
    else:
        matrix = tri.new_zeros((target_size, source_size))
    bad_flags = None if grad_needed else torch.zeros(3, dtype=torch.bool, device=tri.device)
    inv = None if grad_needed else _source_invariants_torch(tri, bad_flags=bad_flags)
    col_buf = (tri.new_empty((target_size, 3 * min(face_chunk, max(len(tri), 1))))
               if (not grad_needed and basis is None and len(tri) > 0) else None)
    for t0 in range(0, n_face, t_chunk):
        t1 = min(t0 + t_chunk, n_face)
        nf = t1 - t0
        p0, p1 = t0 * n_quad, t1 * n_quad
        X_sub = X[p0:p1]
        w_sub = weights[t0:t1]
        td_sub = target_dofs[t0 * 3:t1 * 3]
        tf_sub = target_faces[p0:p1] if self_faces else None
        for start in range(0, len(tri), face_chunk):
            stop = min(start + face_chunk, len(tri))
            mask = (tf_sub[:, None] == source_faces[None, start:stop]
                    if self_faces else None)
            if checkpoint_blocks and grad_needed:
                kernel = functools.partial(_doublet_block, mask=mask)
                rows = _checkpointed(kernel, tri[start:stop], X_sub)
            elif inv is not None:
                rows = _doublet_block_precomputed(inv, start, stop, X_sub, mask, bad_flags=bad_flags)
            else:
                rows = _doublet_block(tri[start:stop], X_sub, mask, bad_flags=bad_flags)
            local = torch.bmm(w_sub, rows.reshape(nf, n_quad, -1))
            if basis is not None:
                b_sub = basis[source_dofs[start:stop].reshape(-1)]
                contrib = torch.matmul(local.flatten(0, 1), b_sub)
                matrix.index_add_(0, td_sub, contrib)
            elif col_buf is not None:
                cols = col_buf[:, :3 * (stop - start)]
                cols.zero_()
                cols.index_add_(0, td_sub, local.flatten(0, 1))
                matrix.index_add_(1, source_dofs[start:stop].reshape(-1), cols)
            else:
                columns = tri.new_zeros((target_size, 3 * (stop - start))).index_add_(
                    0, td_sub, local.flatten(0, 1))
                matrix.index_add_(1, source_dofs[start:stop].reshape(-1), columns)
    if bad_flags is not None:
        _raise_doublet_errors(bad_flags)
    if source_basis is not None and grad_needed:
        matrix = matrix @ source_basis.to(device=tri.device)
    return matrix.to(device=points.device)


def gradient_map(faces, dof_face, basis_gradients, *, ndof=None, device=None,
                 dtype=torch.float64):
    """Face gradient operator: (n_face, 3, ndof) with mode i holding d/dx_i on face f."""
    dofs = torch.as_tensor(dof_face, dtype=torch.long, device=device)
    bg = torch.as_tensor(basis_gradients, dtype=dtype, device=device)
    n_face = int(dofs.shape[0])
    if bg.shape[:2] != (n_face, 3):
        raise ValueError("basis_gradients must have shape (n_face, 3, 3)")
    if ndof is None:
        ndof = int(dofs.max()) + 1
    elif int(ndof) < int(dofs.max()) + 1:
        raise ValueError("ndof is smaller than the largest face DOF")
    grad = torch.zeros((n_face, 3, ndof), dtype=dtype, device=bg.device)
    for k in range(3):
        grad.scatter_add_(2, dofs[:, k][:, None, None].expand(n_face, 3, 1),
                          bg[:, k][:, :, None])
    return grad


def wake_operator(wake_triangles, targets, gamma, *, mode="per_face", face_dofs=None,
                  ndof=None, face_chunk=64, device=None, dtype=torch.float64):
    """Contract the wake doublet operator with the wake strength.

    Both production solvers are nodal: G1 sums `D_j @ gamma_hat[wake_faces[j]]` over wake
    triangles with shared wake-node strengths, and G2 contracts one nodal operator per group.
    So `mode="nodal"` is the production path and `mode="per_face"` (three private DOFs per
    triangle) exists only to unit-check the per-triangle doublet call. The result is
    (len(targets), n_gamma).
    """
    gamma = torch.as_tensor(gamma, dtype=dtype, device=device)
    if gamma.ndim != 2:
        raise ValueError("gamma must have shape (dofs, n_gamma)")
    if mode == "per_face":
        tri = torch.as_tensor(wake_triangles, dtype=dtype, device=device)
        n_face = int(tri.shape[0])
        if gamma.shape[0] != 3 * n_face:
            raise ValueError("per_face wake gamma must have 3 rows per triangle")
        dofs = torch.arange(3 * n_face, device=tri.device).reshape(n_face, 3)
        A = doublet_matrix(tri, targets, face_dofs=dofs, ndof=3 * n_face,
                           face_chunk=face_chunk, dtype=dtype)
        return A @ gamma
    if mode == "nodal":
        if face_dofs is None:
            raise ValueError("nodal mode needs face_dofs")
        A = doublet_matrix(wake_triangles, targets, face_dofs=face_dofs, ndof=ndof,
                           face_chunk=face_chunk, dtype=dtype)
        return A @ gamma
    raise ValueError("mode must be 'per_face' or 'nodal'")


def loads(*, grad, mu, areas, normals, centers, reference_point, reference_area,
          reference_chord, alpha_deg, group_gamma=(), dtype=torch.float64):
    """Cp, CL, CL_gamma, CD_pressure and CM_y on tensors (S4 post-processing).

    `group_gamma` holds (values, spanwise stations) pairs: G1 passes the whole spanwise Gamma
    with zero end points, G2 passes one pair per group. CL_gamma is the sum over the pairs,
    which is how both production load functions reduce it.
    """
    velocity = torch.einsum("fij,j->fi", grad, mu)
    cp = 1.0 - (velocity ** 2).sum(dim=1)
    face_forces = -(cp * areas)[:, None] * normals
    net = face_forces.sum(dim=0)
    moment = torch.linalg.cross(centers - reference_point, face_forces).sum(dim=0)
    alpha = torch.as_tensor(alpha_deg, dtype=dtype) * torch.pi / 180.0
    U = torch.stack((torch.cos(alpha), torch.zeros_like(alpha), torch.sin(alpha)))
    lift = torch.stack((-torch.sin(alpha), torch.zeros_like(alpha), torch.cos(alpha)))
    total = torch.zeros((), dtype=dtype)
    for values, stations in group_gamma:
        total = total + _trapezoid(values, stations, dtype=dtype)
    return dict(CL=float(net @ lift / reference_area),
                CL_gamma=float(2.0 * total / reference_area),
                CD_pressure=float(net @ U / reference_area),
                CM_y=float(moment[1] / (reference_area * reference_chord)),
                cp=cp)
