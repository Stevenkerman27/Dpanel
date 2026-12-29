"""P1 Galerkin wall operator with batched target-face assembly.

The source-triangle P1 double-layer integral uses the analytic kernel.
Target test integration uses a Duffy-transformed tensor Gauss rule. Target
faces are batched so the kernel traverses source faces once per batch rather
than once per target face. The legacy centroid-collocation assembler remains
available for read-only diagnostics.
"""
from __future__ import annotations
import numpy as np
import torch

from .p1_lifting_g1 import _doublet_matrix, _mesh_as_kernel


def _duffy_rule(order):
    if not isinstance(order, int) or order < 2:
        raise ValueError("Duffy quadrature order must be an integer >= 2")
    k=torch.arange(1,order,dtype=torch.float64)
    off=k/torch.sqrt(4*k*k-1)
    jacobi=torch.diag(off,1)+torch.diag(off,-1)
    nodes,vectors=torch.linalg.eigh(jacobi)
    q=((nodes+1.)/2.).numpy()
    w=(vectors[0]**2).numpy()
    u,v=np.meshgrid(q,q,indexing="ij")
    wu,wv=np.meshgrid(w,w,indexing="ij")
    weights=(wu*wv*(1.-u)).reshape(-1)
    bary=np.stack(((1.-u)*(1.-v),u,(1.-u)*v),axis=-1).reshape(-1,3)
    return bary,weights


def p1_mass_matrix(wing):
    """Exact assembled surface P1 mass matrix using physical potential DOFs."""
    mesh=_mesh_as_kernel(wing)
    M=np.zeros((wing.ndof_mu,wing.ndof_mu))
    local=np.array([[2.,1.,1.],[1.,2.,1.],[1.,1.,2.]])
    for f,dofs in enumerate(wing.dof_face):
        M[np.ix_(dofs,dofs)]+=(mesh.areas[f]/12.)*local
    return M


def _assemble_batched(tris, dof_face, areas, centers, xyz, ndof, U,
                      bary, qweights, *, wake_tris=None, wake_dofs=None,
                      wake_basis=None, nwake=0, target_face_batch=64,
                      kernel_block=2048, wake_only=False, targets=None):
    """Shared target-batched P1 weak assembly; source integration is analytic."""
    nface=len(tris) if targets is None else targets
    nq=len(qweights)
    A=None if wake_only else np.zeros((ndof,ndof))
    n_gamma=0 if wake_basis is None else wake_basis.shape[1]
    W=np.zeros((ndof,n_gamma))
    b=None if wake_only else np.zeros((ndof,3))
    for start in range(0,nface,target_face_batch):
        stop=min(start+target_face_batch,nface)
        face_ids=np.arange(start,stop)
        points=np.einsum("qk,fkj->fqj",bary,xyz[face_ids])
        weights=2.*areas[face_ids,None]*qweights[None,:]
        flat=points.reshape(-1,3)
        self_faces=np.repeat(face_ids,nq)
        if not wake_only:
            Dw=_doublet_matrix(tris,flat,self_faces=self_faces,
                               face_dofs=dof_face,ndof=ndof,block=kernel_block)
            Dw=Dw.reshape(stop-start,nq,ndof)
        Dgamma=None
        if wake_tris is not None and n_gamma:
            Dnodes=_doublet_matrix(wake_tris,flat,face_dofs=wake_dofs,
                                   ndof=nwake,block=kernel_block)
            Dgamma=(Dnodes@wake_basis).reshape(stop-start,nq,n_gamma)
        for k in range(3):
            test_weights=weights*bary[None,:,k]
            if not wake_only:
                contrib=np.einsum("fq,fqj->fj",test_weights,Dw,optimize=True)
                np.add.at(A,dof_face[face_ids,k],contrib)
                bcontrib=-np.einsum("fq,fqj->fj",test_weights,points,optimize=True)
                np.add.at(b,dof_face[face_ids,k],bcontrib)
            if Dgamma is not None:
                gcontrib=np.einsum("fq,fqg->fg",test_weights,Dgamma,optimize=True)
                np.add.at(W,dof_face[face_ids,k],gcontrib)
    return A,W,b


def _assemble_cuda(tris, dofs, areas, ndof, bary, qweights, wake_tris,
                   wake_dofs, wake_basis, wake_only, targets=None, device="cuda",
                   quad_cache=None):
    from .p1_assembly_torch import cuda_assembly_chunks, weak_doublet_matrix
    from .p1_triton_kernels import triton_available

    with torch.inference_mode():
        use_triton = triton_available(device)
        fc, tc = cuda_assembly_chunks(device, for_grad=False)
        wake_tris_t = torch.as_tensor(wake_tris, dtype=torch.float64, device=device)
        wake_basis_t = torch.as_tensor(wake_basis, dtype=torch.float64, device=device)
        wake_dofs_t = torch.as_tensor(wake_dofs, dtype=torch.long, device=device)
        dev_key = str(torch.device(device))
        cached_quad = None
        if quad_cache is not None and quad_cache.get("device") == dev_key:
            cached_quad = quad_cache
        M_t = None
        if cached_quad is None:
            tris_t = torch.as_tensor(tris, dtype=torch.float64, device=device)
            areas_t = torch.as_tensor(areas, dtype=torch.float64, device=device)
            bary_t = torch.as_tensor(bary, dtype=torch.float64, device=device)
            qweights_t = torch.as_tensor(qweights, dtype=torch.float64, device=device)
            dofs_t = torch.as_tensor(dofs, dtype=torch.long, device=device)
            count = len(tris) if targets is None else targets
            chunk_step = max(count, 1) if use_triton else tc
            chunks = []
            for start in range(0, count, chunk_step):
                batch = slice(start, min(count, start + chunk_step))
                points = torch.einsum("qk,fkj->fqj", bary_t, tris_t[batch])
                weights = (2 * areas_t[batch, None] * qweights_t)[:, :, None] * bary_t
                chunks.append((start, points, weights, dofs_t[batch]))
            cached_quad = dict(device=dev_key, chunks=chunks)
            if not wake_only:
                sub = dofs_t[:count]
                w_m = areas_t[:count] / 12.0
                M_flat = torch.zeros(ndof * ndof, dtype=torch.float64, device=device)
                for a in range(3):
                    row_off = sub[:, a] * ndof
                    for col in range(3):
                        M_flat.index_add_(0, row_off + sub[:, col], w_m * (2.0 if a == col else 1.0))
                M_t = M_flat.reshape(ndof, ndof)
        else:
            tris_t = None
            dofs_t = None
            chunks = cached_quad["chunks"]

        A = None if wake_only else torch.zeros((ndof, ndof), dtype=torch.float64, device=device)
        W = torch.zeros((ndof, wake_basis_t.shape[1]), dtype=torch.float64, device=device)
        b = None if wake_only else torch.zeros((ndof, 3), dtype=torch.float64, device=device)
        for start, points, weights, batch_dofs in chunks:
            if not wake_only:
                A += weak_doublet_matrix(tris_t, points, weights, dofs_t, batch_dofs,
                                         ndof, ndof, self_faces=True, target_face_offset=start,
                                         face_chunk=fc, target_chunk=tc, checkpoint_blocks=False)
                b.index_add_(0, batch_dofs.flatten(), -(weights.transpose(1, 2) @ points).flatten(0, 1))
            if wake_basis_t.shape[1]:
                W += weak_doublet_matrix(wake_tris_t, points, weights, wake_dofs_t, batch_dofs,
                                         len(wake_basis_t), ndof, face_chunk=fc, target_chunk=tc,
                                         checkpoint_blocks=False, source_basis=wake_basis_t)
        cuda_ops = dict(device=dev_key, W=W)
        if not wake_only:
            cuda_ops["A"] = A
            cuda_ops["b_xyz"] = b
            if M_t is not None:
                cuda_ops["M"] = M_t
        return (None if wake_only else A.cpu().numpy(), W.cpu().numpy(),
                None if wake_only else b.cpu().numpy(),
                None if M_t is None else M_t.cpu().numpy(),
                cached_quad, cuda_ops)


def assemble_galerkin_multi(mesh, *, order=3, block=2048, target_face_batch=64,
                            static=None, assembly_device="cpu", symmetry=None):
    """Assemble the P1 weak operators, or update only W for a changed wake."""
    from .p1_lifting_g2 import _assemble_multi_geometry
    if symmetry is None:
        symmetry = mesh.symmetry
    if not isinstance(block,int) or block<1 or not isinstance(target_face_batch,int) or target_face_batch<1:
        raise ValueError("block and target_face_batch must be positive integers")
    bary,qweights=_duffy_rule(order)
    base=_assemble_multi_geometry(mesh, include_dense_grad=False) if static is None else static
    ms=base["mesh"]; tris=ms.triangles; nm=int(mesh.ndof_mu)
    ng=sum(int(g.gamma_hat.shape[1]) for g in mesh.groups)
    H=np.zeros((sum(len(g.wake_xyz) for g in mesh.groups),ng))
    wake_tris=[]; wake_dofs=[]; node_offset=0
    for g in mesh.groups:
        xyz=np.asarray(g.wake_xyz,float); faces=np.asarray(g.wake_faces,int)
        wake_tris.append(xyz[faces]); wake_dofs.append(faces+node_offset)
        H[node_offset:node_offset+len(xyz),base["slices"][g.name]]=np.asarray(g.gamma_hat,float)
        node_offset+=len(xyz)
    dofs=np.asarray(mesh.dof_face,int)
    areas, targets = ms.areas, None
    order_ids = None
    H_full = H
    if symmetry and static is None:
        from .p1_symmetry import symmetry_maps
        index, G = symmetry_maps(mesh)
        base["symmetry"] = index, G
        for name in ("J", "K"):
            op = base[name]
            reduced = np.zeros((len(op), index.max()+1))
            np.add.at(reduced.T, index, op[:, :nm].T)
            base[name] = np.hstack((reduced, op[:, nm:] @ G))
    if "symmetry" in base:
        index, G = base["symmetry"]
        nm = int(index.max()+1)
        H = H @ G
        # Both source halves contribute. Integrate only positive targets,
        # with full-area weighting to preserve the pressure objective.
        right = ms.centers[:, 1] > 0.
        order_ids = np.r_[np.flatnonzero(right), np.flatnonzero(~right)]
        targets = int(right.sum())
        dofs = index[dofs[order_ids]]
        tris = tris[order_ids]
        areas = 2.*ms.areas[order_ids]
    wake_xyz_all = np.vstack([np.asarray(g.wake_xyz, float) for g in mesh.groups]) if mesh.groups else np.empty((0, 3))
    wake_tris=np.concatenate(wake_tris) if wake_tris else np.empty((0,3,3))
    wake_dofs=np.concatenate(wake_dofs) if wake_dofs else np.empty((0,3),int)
    from .p1_wake_collision_w1 import (
        build_w1_virtual_pot_wake_torch,
        eval_w1_far_velocity_torch,
        get_w1_partition,
        weak_source_matrix_torch,
    )
    w1_part = get_w1_partition(mesh)
    H_clean = H
    nwake_clean = node_offset
    if w1_part is not None:
        clean_m = np.asarray(w1_part.clean_wake_mask, dtype=bool)
        wake_tris_clean = wake_tris[clean_m]
        wake_dofs_clean = wake_dofs[clean_m]
        if w1_part.n_pot_strips > 0 and H.shape[1] > 0:
            pot_built = build_w1_virtual_pot_wake_torch(
                w1_part,
                torch.as_tensor(wake_xyz_all, dtype=torch.float64),
                torch.as_tensor(H, dtype=torch.float64),
            )
            if pot_built is not None:
                pt_t, pd_t, pb_t = pot_built
                wake_tris_clean = np.concatenate((wake_tris_clean, pt_t.numpy()), axis=0)
                wake_dofs_clean = np.concatenate((wake_dofs_clean, pd_t.numpy() + node_offset), axis=0)
                H_clean = np.vstack((H, pb_t.numpy()))
                nwake_clean = len(H_clean)
    else:
        wake_tris_clean = wake_tris
        wake_dofs_clean = wake_dofs
    cuda_quad = None
    cuda_ops = None
    M_cuda = None
    if str(assembly_device).startswith("cuda"):
        prev_quad = None if static is None else static.get("_cuda_wall_quad")
        A,W,bxyz,M_cuda,cuda_quad,cuda_ops=_assemble_cuda(
            tris,dofs,areas,nm,bary,qweights,
            wake_tris_clean,wake_dofs_clean,H_clean,static is not None,targets,
            device=assembly_device, quad_cache=prev_quad)
    elif assembly_device == "cpu":
        A,W,bxyz=_assemble_batched(
            tris,dofs,areas,ms.centers,tris,nm,np.zeros(3),bary,qweights,
            wake_tris=wake_tris_clean,wake_dofs=wake_dofs_clean,wake_basis=H_clean,nwake=nwake_clean,
            target_face_batch=target_face_batch,kernel_block=block,wake_only=static is not None,
            targets=targets)
    else:
        raise ValueError("assembly_device must be cpu or cuda")
    w1_v_tan_full = None
    w1_v_tan_eff = None
    if w1_part is not None and w1_part.n_soft_faces > 0 and H.shape[1] > 0:
        from .p1_assembly_torch import cuda_assembly_chunks
        asm_dev = torch.device(assembly_device)
        with torch.no_grad():
            wxyz_t = torch.as_tensor(wake_xyz_all, dtype=torch.float64, device=asm_dev)
            h_full_t = torch.as_tensor(H_full, dtype=torch.float64, device=asm_dev)
            full_tris_t = torch.as_tensor(ms.triangles, dtype=torch.float64, device=asm_dev)
            normals_t = torch.as_tensor(ms.normals, dtype=torch.float64, device=asm_dev)
            v_wall_full = eval_w1_far_velocity_torch(
                w1_part, float(mesh.numerical_chord), wxyz_t, h_full_t, full_tris_t,
                checkpoint_blocks=False,
            )
            sigma_full = (v_wall_full * normals_t[:, :, None]).sum(dim=1)
            w1_v_tan_full = v_wall_full - normals_t[:, :, None] * sigma_full[:, None, :]
            if "symmetry" in base:
                _, G_sym = base["symmetry"]
                G_t = torch.as_tensor(G_sym, dtype=torch.float64, device=asm_dev)
                sigma_eff = sigma_full @ G_t
                w1_v_tan_eff = torch.einsum("fig,ge->fie", w1_v_tan_full, G_t)
                sigma_ord = sigma_eff[torch.as_tensor(order_ids, dtype=torch.long, device=asm_dev)]
            else:
                sigma_eff = sigma_full
                w1_v_tan_eff = w1_v_tan_full
                sigma_ord = sigma_eff
            tris_ord_t = torch.as_tensor(tris, dtype=torch.float64, device=asm_dev)
            n_tgt = len(tris) if targets is None else int(targets)
            bary_t = torch.as_tensor(bary, dtype=torch.float64, device=asm_dev)
            qw_t = torch.as_tensor(qweights, dtype=torch.float64, device=asm_dev)
            areas_tgt_t = torch.as_tensor(areas[:n_tgt], dtype=torch.float64, device=asm_dev)
            pts_t = torch.einsum("qk,fkj->fqj", bary_t, tris_ord_t[:n_tgt])
            wts_t = (2.0 * areas_tgt_t[:, None] * qw_t[None, :])[:, :, None] * bary_t[None, :, :]
            tdofs_t = torch.as_tensor(dofs[:n_tgt], dtype=torch.long, device=asm_dev)
            fc, tc = cuda_assembly_chunks(asm_dev, for_grad=False)
            W_soft_t = weak_source_matrix_torch(
                tris_ord_t, sigma_ord, pts_t, wts_t, tdofs_t, nm,
                self_faces=True, target_face_offset=0,
                face_chunk=fc, target_chunk=tc, device=asm_dev, checkpoint_blocks=False,
            )
            W = W + W_soft_t.cpu().numpy()
            if cuda_ops is not None:
                cuda_ops["W"] = cuda_ops["W"] + W_soft_t
    result=dict(base)
    if w1_v_tan_eff is not None:
        v_eff_np = w1_v_tan_eff.cpu().numpy()
        K_upd = result["K"].copy()
        row_s = 0
        for grp_pairs in result["te_face_pairs"]:
            for top_f, bot_f in grp_pairs:
                top_a = np.asarray(top_f, dtype=int)
                bot_a = np.asarray(bot_f, dtype=int)
                if len(top_a):
                    K_upd[row_s, nm:] += v_eff_np[top_a, 0, :].mean(axis=0)
                if len(bot_a):
                    K_upd[row_s, nm:] -= v_eff_np[bot_a, 0, :].mean(axis=0)
                row_s += 1
        result["K"] = K_upd
        result["w1_v_tan_full"] = w1_v_tan_full
        result["w1_v_tan_eff"] = w1_v_tan_eff
    result["W"]=W
    if cuda_quad is not None:
        result["_cuda_wall_quad"] = cuda_quad
        prev_ops = {} if static is None else dict(static.get("_cuda_ops") or {})
        if prev_ops.get("device") != cuda_ops["device"]:
            prev_ops = {}
        prev_ops.update(cuda_ops)
        result["_cuda_ops"] = prev_ops
    if static is None:
        if M_cuda is not None:
            M = M_cuda
        else:
            M=np.zeros((nm,nm))
            sub = dofs[:targets]
            w = areas[:targets] / 12.
            for a in range(3):
                for b in range(3):
                    np.add.at(M, (sub[:, a], sub[:, b]), w * (2. if a == b else 1.))
        result.update(A=A,M=M,b_xyz=bxyz,order=order,block=block,
                      target_face_batch=target_face_batch,wall_formulation="galerkin",
                      assembly_device=assembly_device)
    return result


def assemble_galerkin_wall(wing,freestream=(1.,0.,0.),order=3,
                           block=2048,include_wake=True,target_face_batch=64):
    """Assemble weak P1 wall A, wake W, RHS b, and exact mass matrix M.

    block controls target points per source-kernel chunk; target_face_batch
    controls the number of target triangles assembled at once.
    """
    U=np.asarray(freestream,dtype=float).reshape(3)
    if not np.isfinite(U).all():raise ValueError("freestream must be finite")
    if not isinstance(block,int) or block<1:raise ValueError("block must be positive")
    if not isinstance(target_face_batch,int) or target_face_batch<1:
        raise ValueError("target_face_batch must be positive")
    bary,qweights=_duffy_rule(order)
    mesh=_mesh_as_kernel(wing);tris=mesh.triangles
    if include_wake:
        wake_tris=np.asarray(wing.wake_xyz)[np.asarray(wing.wake_faces,int)]
        wake_dofs=np.asarray(wing.wake_faces,int);nwake=len(wing.wake_xyz)
        H=np.asarray(wing.gamma_hat,float)
        if H.shape[0]!=nwake:raise ValueError("wake Gamma interpolation shape mismatch")
    else:
        wake_tris=wake_dofs=H=None;nwake=0
    A,W,bxyz=_assemble_batched(
        tris,np.asarray(wing.dof_face,int),mesh.areas,mesh.centers,
        tris,int(wing.ndof_mu),U,bary,qweights,
        wake_tris=wake_tris,wake_dofs=wake_dofs,wake_basis=H,nwake=nwake,
        target_face_batch=target_face_batch,kernel_block=block)
    M=p1_mass_matrix(wing)
    b=bxyz@U
    return dict(A=A,W=W,b=b,M=M,mesh=mesh,order=order,
        formulation="P1 Galerkin target-test projection (batched)",
        self_jump="exact -1/2 local P1 mass contribution",
        includes_wake=bool(include_wake),target_face_batch=target_face_batch,
        kernel_block=block)
