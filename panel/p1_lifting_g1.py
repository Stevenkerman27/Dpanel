"""Experimental end-to-end continuous P1 lifting-wing framework on triangular panels.

Full-span sharp-TE wing with explicit independent upper/lower potential traces,
linear P1 wake doublet sheet, wake jump constraint and a *real* signed tangential
speed Kutta condition. No source sheet for the closed G0 Dirichlet extension.
This is research code; it is not the production P0 half-wing solver.

The fast reference follows the planar P1 doublet analytic moments in
p1_closed_body.influence_block.  The wake is a real triangulated doublet sheet,
not a fitted far-field load. Supports multiple alpha without remeshing.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import time
import numpy as np
from .p1_closed_body import Mesh, influence_block
from .p1_backend import resolve_backend


def _torch_null_space(matrix,rcond=1e-11):
    """Null space through torch.

    The NumPy/SciPy solver was retired in S9 and, separately, a SciPy LAPACK call after
    a torch kernel in the same interpreter dies with 0xC0000005
    (docs/archive/issue/ISSUE92_PHASE1_WAKE_EVALUATOR.md section 6f), so the derivative path uses the
    ported rank-aware helpers.
    """
    import torch
    from .p1_rank_aware_torch import null_space as _null_space
    basis=_null_space(torch.as_tensor(np.asarray(matrix,float),dtype=torch.float64),
                      rcond=rcond)
    return basis.detach().cpu().numpy()


def _torch_lstsq(matrix,rhs):
    """Minimum-norm least squares through torch, with gelsd truncation semantics."""
    import torch
    from .p1_rank_aware_torch import lstsq as _lstsq
    result=_lstsq(torch.as_tensor(np.asarray(matrix,float),dtype=torch.float64),
                  torch.as_tensor(np.asarray(rhs,float),dtype=torch.float64))
    return result.x.detach().cpu().numpy()


@dataclass(frozen=True)
class Wing:
    xyz: np.ndarray
    faces: np.ndarray
    face_bank: np.ndarray  # upper=+1, lower=-1, end cap=0
    te_geo: np.ndarray     # geometric node per span station
    te_up: np.ndarray      # P1 potential DOF per span station
    te_down: np.ndarray
    te_pairs: np.ndarray  # (N_TE,2) physical upper/lower wall P1 DOFs
    te_pair_y: np.ndarray  # TE row span locations
    dof_face: np.ndarray
    ndof_mu: int
    wake_xyz: np.ndarray
    wake_faces: np.ndarray
    gamma_y: np.ndarray
    gamma_hat: np.ndarray
    chord: float
    span: float
    section: str
    reference_area: float
    reference_point: np.ndarray
    contact_geo: object = None
    contact_pairs: object = None
    contact_gamma_hat: object = None
    trace_audit: object = None
    te_face_pairs: object = None


def _airfoil(x, *, thickness=.12, camber=.0):
    """Closed-TE NACA-00XX thickness; optional smooth symmetric-zero-end camber."""
    t=5*thickness*(.2969*np.sqrt(x)-.126*x-.3516*x*x+.2843*x**3-.1036*x**4)
    return t, 4*camber*x*(1-x)


def _quad_flip_bd(pts, a, b, c, d, *, tie_bd=False, tol=1e-12):
    """Choose diagonal (b, d) over (a, c) when it improves worst-triangle quality."""
    def quality(i, j, k):
        u = pts[j] - pts[i]
        v = pts[k] - pts[i]
        denom = (u * u + v * v + (u - v) ** 2).sum(axis=-1)
        return np.where(
            denom > 0.,
            np.linalg.norm(np.cross(u, v), axis=-1) / np.maximum(denom, 1e-300),
            0.,
        )
    ac = np.minimum(quality(a, b, c), quality(a, c, d))
    bd = np.minimum(quality(a, b, d), quality(b, c, d))
    return np.where(np.abs(bd - ac) <= tol, tie_bd, bd > ac)


def make_wing(*, chord_panels=6, span_panels=6, thickness=.12,
              camber=0.0, span=4.0, chord=1.0, wake_length=10.,
              wake_panels=3, taper=1.0, tip_cap="flat", cap_panels=4):
    """Closed full-span thick wing: identical geometric TE nodes, split potential traces.

    Tip caps default to ``"flat"`` (a two-row midline-symmetric chordwise strip cap)
    and also support ``"round"`` (a semicircular revolved tip cap with ``cap_panels``
    circumferential strips around the local tip thickness). Quad diagonals are chosen
    by worst-triangle quality with exact y=0 mirror symmetry, and reversed face windings
    keep vertex index 1 fixed so mirrored pairs share the Duffy quadrature pole.
    Gamma=0 at the tips; interior span TE nodes have duplicated *potential*, not geometry.
    """
    if chord_panels<3 or span_panels<3 or wake_panels<1 or not (0<thickness<.3):
        raise ValueError('Need small positive thickness and sufficient wing resolution')
    if not (0.0 < float(taper) <= 1.0):
        raise ValueError('taper must be in (0, 1]')
    if tip_cap not in ("flat", "round"):
        raise ValueError(f"Unsupported tip_cap={tip_cap!r}; expected 'flat' or 'round'")
    cap_panels = int(cap_panels)
    if tip_cap == "round" and (cap_panels < 2 or cap_panels % 2 != 0):
        raise ValueError("cap_panels must be an even integer >= 2 for tip_cap='round'")
    x=.5*(1-np.cos(np.linspace(0,np.pi,chord_panels+1)))
    y=np.linspace(-span/2,span/2,span_panels+1)
    t,zcam=_airfoil(x,thickness=thickness,camber=camber)
    local_scale=1.0-(1.0-float(taper))*np.abs(2.0*y/span)
    vertices=[]; ids={}
    def index(i,j,bank):
        tag=(i,j,0) if i in (0,chord_panels) else (i,j,bank)
        if tag not in ids:
            ids[tag]=len(vertices)
            offset=t[i] if bank==1 else (-t[i] if bank==-1 else 0.)
            s=float(local_scale[j])
            vertices.append([chord+(chord*x[i]-chord)*s,y[j],chord*s*(zcam[i]+offset)])
        return ids[tag]
    up=np.array([[index(i,j,1) for j in range(len(y))] for i in range(len(x))],int)
    lo=np.array([[index(i,j,-1) for j in range(len(y))] for i in range(len(x))],int)
    if tip_cap == "flat":
        mid={(i,j):index(i,j,0) for j in (0,span_panels) for i in range(1,chord_panels)}
    else:
        cap_grids={}
        half_cap=cap_panels//2
        for j,tip_sign in ((0,-1.0),(span_panels,1.0)):
            grid=np.empty((chord_panels+1,cap_panels+1),dtype=int)
            grid[0,:]=up[0,j]
            grid[chord_panels,:]=up[chord_panels,j]
            grid[1:-1,0]=up[1:-1,j]
            grid[1:-1,cap_panels]=lo[1:-1,j]
            for i in range(1,chord_panels):
                p_u=vertices[int(up[i,j])]
                p_l=vertices[int(lo[i,j])]
                x_i=0.5*(p_u[0]+p_l[0])
                y_i=y[j]
                z_mid=0.5*(p_u[2]+p_l[2])
                r_i=0.5*(p_u[2]-p_l[2])
                for k in range(1,cap_panels):
                    theta=np.pi*k/cap_panels
                    sin_t=1.0 if k==half_cap else float(np.sin(theta))
                    cos_t=0.0 if k==half_cap else float(np.cos(theta))
                    grid[i,k]=len(vertices)
                    vertices.append([x_i,y_i+tip_sign*r_i*sin_t,z_mid+r_i*cos_t])
            cap_grids[j]=grid
    vertices=np.asarray(vertices,float)
    # Decide diagonals on the +y half (and center strip if odd), then mirror onto -y.
    # On planar rectangular panels both diagonals tie; (a, c) on +y and (b, d) on -y
    # forms a mirror-symmetric chevron matching mirror_faces on the +y half.
    half=span_panels//2
    tie_right=np.zeros((chord_panels,span_panels-half),dtype=bool)
    flip_right=_quad_flip_bd(
        vertices,
        up[:-1,half:-1],up[1:,half:-1],up[1:,half+1:],up[:-1,half+1:],
        tie_bd=tie_right,
    )
    flip_wing=np.empty((chord_panels,span_panels),dtype=bool)
    flip_wing[:,half:]=flip_right
    flip_wing[:,:half]=~flip_right[:,::-1][:,:half]
    faces=[];bank=[]
    # Emit upper/lower banks in chord, span, triangle order, then both tip caps.
    # Reversing via (t2, t1, t0) keeps vertex 1 fixed (the Duffy quadrature pole).
    for side,grid in ((1,up),(-1,lo)):
        for i in range(chord_panels):
            for j in range(span_panels):
                a,b,c,d=int(grid[i,j]),int(grid[i+1,j]),int(grid[i+1,j+1]),int(grid[i,j+1])
                pair=((a,b,d),(b,c,d)) if flip_wing[i,j] else ((a,b,c),(a,c,d))
                if side==-1:
                    pair=tuple((p[2],p[1],p[0]) for p in pair)
                faces.extend(pair);bank.extend((side,side))
    if tip_cap == "flat":
        # End caps: two-row paired chordwise strips split along the camber line + LE/TE
        # triangles; orient exactly +/-y. Evaluate diagonal quality on the +y upper row,
        # mirror across the camber line (exact z=0 symmetry when camber=0), then mirror to -y.
        r=span_panels
        ci=np.arange(1,chord_panels-1)
        mr=np.array([mid[(i,r)] for i in range(1,chord_panels)],int)
        cap_flip=_quad_flip_bd(vertices,mr[:-1],up[ci,r],up[ci+1,r],mr[1:],tie_bd=False)
        for j,desired in ((0,-1),(span_panels,+1)):
            mj={i:mid[(i,j)] for i in range(1,chord_panels)}
            up_tris=[(int(up[0,j]),int(up[1,j]),mj[1])]
            lo_tris=[(mj[1],int(lo[1,j]),int(lo[0,j]))]
            for idx,i in enumerate(ci):
                if cap_flip[idx]:
                    up_tris.extend(((mj[i],int(up[i,j]),mj[i+1]),(int(up[i,j]),int(up[i+1,j]),mj[i+1])))
                    lo_tris.extend(((mj[i+1],int(lo[i,j]),mj[i]),(mj[i+1],int(lo[i+1,j]),int(lo[i,j]))))
                else:
                    up_tris.extend(((mj[i],int(up[i,j]),int(up[i+1,j])),(mj[i],int(up[i+1,j]),mj[i+1])))
                    lo_tris.extend(((int(lo[i+1,j]),int(lo[i,j]),mj[i]),(mj[i+1],int(lo[i+1,j]),mj[i])))
            up_tris.append((mj[chord_panels-1],int(up[chord_panels-1,j]),int(up[chord_panels,j])))
            lo_tris.append((int(lo[chord_panels,j]),int(lo[chord_panels-1,j]),mj[chord_panels-1]))
            for tri in up_tris+lo_tris:
                faces.append(tri if desired>0 else (tri[2],tri[1],tri[0]))
                bank.append(0)
    else:
        # Round tip cap: semicircular revolved cross-section evaluated on +y upper half,
        # mirrored across z=z_mid (exact z=0 symmetry when camber=0), then mirrored to -y.
        half_cap=cap_panels//2
        ci=np.arange(1,chord_panels-1)[:,None]
        kb=np.arange(half_cap)[None,:]
        gr=cap_grids[span_panels]
        cap_flip=_quad_flip_bd(vertices,gr[ci,kb],gr[ci+1,kb],gr[ci+1,kb+1],gr[ci,kb+1],tie_bd=False)
        for j,desired in ((0,-1),(span_panels,+1)):
            gj=cap_grids[j]
            up_tris=[];lo_tris=[]
            for b in range(half_cap):
                bp=cap_panels-1-b
                up_tris.append((int(gj[1,b+1]),int(gj[0,0]),int(gj[1,b])))
                lo_tris.append((int(gj[1,bp+1]),int(gj[0,0]),int(gj[1,bp])))
            for idx,i in enumerate(range(1,chord_panels-1)):
                for b in range(half_cap):
                    bp=cap_panels-1-b
                    a,b_v,c,d=int(gj[i,b]),int(gj[i+1,b]),int(gj[i+1,b+1]),int(gj[i,b+1])
                    la,lb,lc,ld=int(gj[i,bp+1]),int(gj[i+1,bp+1]),int(gj[i+1,bp]),int(gj[i,bp])
                    if cap_flip[idx,b]:
                        up_tris.extend(((a,b_v,d),(b_v,c,d)))
                        lo_tris.extend(((ld,lb,la),(ld,lc,lb)))
                    else:
                        up_tris.extend(((a,b_v,c),(a,c,d)))
                        lo_tris.extend(((lc,lb,la),(ld,lc,la)))
            for b in range(half_cap):
                bp=cap_panels-1-b
                up_tris.append((int(gj[chord_panels-1,b]),int(gj[chord_panels,0]),int(gj[chord_panels-1,b+1])))
                lo_tris.append((int(gj[chord_panels-1,bp]),int(gj[chord_panels,0]),int(gj[chord_panels-1,bp+1])))
            for tri in up_tris+lo_tris:
                faces.append(tri if desired>0 else (tri[2],tri[1],tri[0]))
                bank.append(0)
    faces=np.asarray(faces,int);bank=np.asarray(bank,int)
    # New unknown for the lower-face trace at interior TE stations only.
    geom_te=up[-1].copy(); dface=faces.copy();down=np.copy(geom_te);up_d=np.copy(geom_te)
    extra={int(geom_te[j]):len(vertices)+j-1 for j in range(1,span_panels)}
    for facei in range(len(faces)):
        if bank[facei]==-1:
            dface[facei]=[extra.get(int(v),int(v)) for v in faces[facei]]
    for j in range(1,span_panels):down[j]=extra[int(geom_te[j])]
    # Wake, oriented +z: x cross y = +z; same span stations as trailing edge.
    wake_verts=[]
    for k in range(wake_panels+1):
        X=chord*(1+wake_length*k/wake_panels)
        for j,yy in enumerate(y):
            wake_verts.append([X,yy,float(vertices[geom_te[j],2])])
    wake_verts=np.array(wake_verts,float)
    wake_faces=[]; stride=len(y)
    for k in range(wake_panels):
        for j in range(span_panels):
            a,b,c,d=k*stride+j,(k+1)*stride+j,(k+1)*stride+j+1,k*stride+j+1
            if flip_wing[0,j]:
                wake_faces.extend([(a,b,d),(b,c,d)])
            else:
                wake_faces.extend([(a,b,c),(a,c,d)])
    gamma_hat=np.zeros((len(wake_verts),span_panels-1))
    for k in range(wake_panels+1):
        for j in range(1,span_panels):gamma_hat[k*stride+j,j-1]=1.
    pair=np.stack([up_d[1:-1],down[1:-1]],axis=1)
    return Wing(vertices,faces,bank,geom_te,up_d,down,pair,y[1:-1],dface,len(vertices)+span_panels-1,
                wake_verts,np.asarray(wake_faces,int),y,gamma_hat,chord,span,
                'NACA00 closed TE' if camber==0 else 'smooth cambered closed TE',
                chord*span*(1.0+float(taper))/2.0,np.zeros(3))


def _interpolation_basis(values, stations):
    values = np.asarray(values, float).reshape(-1)
    stations = np.asarray(stations, float)
    if not np.all((values >= stations[0]-1e-12) & (values <= stations[-1]+1e-12)):
        raise ValueError('Stations do not cover wake/TE y')
    # Use one bracket per node. A tolerance on interior intervals can leave
    # a third nonzero weight when CAD stations are close together.
    values = np.clip(values, stations[0], stations[-1])
    for endpoint in stations[[0, -1]]:
        values[np.abs(values-endpoint) <= 1e-12] = endpoint
    left = np.clip(np.searchsorted(stations, values, side='right')-1, 0, len(stations)-2)
    t = (values-stations[left])/(stations[left+1]-stations[left])
    rows = np.arange(len(values))
    out = np.zeros((len(values), len(stations)))
    out[rows, left] = 1-t
    out[rows, left+1] = t
    return out



def _gamma_stations_on_te_support(half_y, te_y, data, tol):
    """Remove wake/contact-only stations from the independent lifting Gamma basis.

    Contact stations may be excluded only when the CAD writer's station map
    explicitly ties them to the physical TE-root DOF. This prevents silently
    discarding an independent physical unknown.
    """
    half_y=np.asarray(half_y,float)
    te_y=np.asarray(te_y,float)
    positive_te=te_y[te_y>=-tol]
    if not len(positive_te):
        raise ValueError('No nonnegative TE stations found in half-surface')
    root=float(np.min(positive_te));tip=float(np.max(positive_te))
    station_map=np.asarray(data.get('gamma_station_dof',np.arange(len(half_y))),int)
    if station_map.shape!=(len(half_y),):
        raise ValueError('gamma_station_dof length must match gamma_stations')
    keep=(half_y>=root-tol)&(half_y<=tip+tol)
    excluded=np.flatnonzero(~keep)
    root_candidates=np.flatnonzero(np.abs(half_y-root)<=tol)
    if not len(root_candidates):
        raise ValueError('Gamma stations must include the actual TE-root y station')
    root_label=int(station_map[root_candidates[0]])
    inboard=excluded[half_y[excluded]<root-tol]
    bad_inboard=[int(i) for i in inboard if station_map[i]!=root_label]
    outboard=excluded[half_y[excluded]>tip+tol]
    bad_outboard=[int(i) for i in outboard if station_map[i]>=0]
    if bad_inboard:
        i=bad_inboard[0]
        raise ValueError(
            f'Gamma station y={half_y[i]:.6f} lies inboard of the TE trace '
            f'(root {root:.6f}) but is not tied to the TE-root DOF; '
            'refusing a zero-support circulation basis')
    if bad_outboard:
        i=bad_outboard[0]
        raise ValueError(
            f'Gamma station y={half_y[i]:.6f} lies outboard of the TE tip '
            f'({tip:.6f}) but is still an independent DOF; '
            'refusing to discard a circulation basis function')
    clipped=half_y[keep]
    if len(clipped)<2 or abs(clipped[-1]-tip)>tol:
        raise ValueError('Gamma stations do not cover the actual TE root-to-tip span')
    if abs(clipped[0]-root)>tol:
        clipped=np.r_[root,clipped]
    if abs(clipped[-1]-tip)>tol:
        clipped=np.r_[clipped,tip]
    return np.unique(clipped)

def _from_dpanel_half_surface_edges(path):
    """Legacy adapter for surfaces that only declare trailing_edges vertex pairs.

    Keep for schemas whose TE banks really are distinct vertex pairs. Surfaces
    that declare upper_te_faces/lower_te_faces go through the fixed adapter
    below, which pairs the shared TE edge and splits only the potential trace.
    """

    data=json.loads(Path(path).read_text(encoding='utf-8'))
    xyz=np.asarray(data['coordinates'],float)
    faces=np.asarray(data['faces'],int)
    wake=np.asarray(data['wake_faces'],int)
    te=np.asarray(data['trailing_edges'],int)
    half_y=np.asarray(data['gamma_stations'],float)
    tol=1e-10*max(1.,float(np.ptp(xyz,axis=0).max()))
    if np.any(xyz[:,1]<-tol) or half_y[0]<-tol or np.any(np.diff(half_y)<=0):
        raise ValueError('Half surface must have nonnegative y and increasing stations')
    mirror_map=np.arange(len(xyz),dtype=int)
    others=np.flatnonzero(xyz[:,1]>tol)
    mirror_map[others]=len(xyz)+np.arange(len(others))
    reflected=xyz[others]*np.array([1.,-1.,1.])
    vertices=np.vstack([xyz,reflected])
    full_faces=np.vstack([faces,mirror_map[faces][:,::-1]])
    full_wake=np.vstack([wake,mirror_map[wake][:,::-1]])
    # Per-face bank is used only at declared TE locations, never to decide
    # which unrelated CAD part gets an independent circulation unknown.
    tri=vertices[full_faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    face_bank=np.where(normal[:,2]>1e-12,1,np.where(normal[:,2]<-1e-12,-1,0))
    full_te=np.unique(np.vstack([te,mirror_map[te]]),axis=0)
    te_y=np.mean(vertices[full_te][:,:,1],axis=1)
    order=np.argsort(te_y)
    full_te=full_te[order];te_y=te_y[order]
    half_y=_gamma_stations_on_te_support(half_y,te_y,data,tol)
    if abs(float(half_y[0]))<=tol:
        ys=np.r_[-half_y[:0:-1],half_y]
    else:
        ys=np.r_[-half_y[::-1],half_y]
    inner=(te_y>ys[0]+tol)&(te_y<ys[-1]-tol)
    full_te=full_te[inner];te_y=te_y[inner]
    # Some meshes have multiple geometric TE face pairs at a given station.
    # Keep each as a row in the Kutta functional, while Gamma(y) retains the
    # original prescribed independent station space.
    used_wall=np.unique(full_faces)
    compact=np.full(len(vertices),-1,dtype=int)
    compact[used_wall]=np.arange(len(used_wall))
    dface=compact[full_faces].copy();nd=len(used_wall)
    tips=[float(ys[0]),float(ys[-1])]
    duplicated={}
    for u,l in full_te:
        if u==l and all(abs(float(vertices[u,1])-tip)>tol for tip in tips):
            if int(u) not in duplicated:
                duplicated[int(u)]=nd;nd+=1
    for f in range(len(full_faces)):
        if face_bank[f]<0:
            dface[f]=[duplicated.get(int(v),int(compact[v])) for v in full_faces[f]]
    p1_te=compact[full_te].copy()
    p1_te[:,1]=np.asarray([duplicated.get(int(k),int(compact[k])) for k in full_te[:,1]])
    # Pin the wake tips to gamma=0, but give the root/mid-span its own DOF.
    H=_interpolation_basis(vertices[:,1][np.unique(full_wake)],ys)
    wids=np.unique(full_wake)
    Ghat=np.zeros((len(vertices),len(ys)-2))
    Ghat[wids]=H[:,1:-1]
    ref_area=float(data.get('reference_area',float(ys[-1]-ys[0])*data['reference_chord']))
    chord=float(data.get('reference_chord',1.))
    rp=np.asarray(data.get('reference_point',[0.,0.,0.]),float)
    return Wing(vertices,full_faces,face_bank,full_te[:,0],full_te[:,0],full_te[:,1],
                p1_te,te_y,dface,nd,vertices,full_wake,ys,Ghat,chord,
                float(ys[-1]-ys[0]),f'half CAD mirrored: {Path(path).name}',ref_area,rp)



def _from_dpanel_half_surface_te_only(path):
    """Load a true positive-y DPanel half-surface and create a FULL mirrored G1.

    The cross-TE pairing comes from the declared ``upper_te_faces`` /
    ``lower_te_faces`` arrays: each pair shares the physical TE edge, so a sharp
    TE has the same geometric node on both banks and only the P1 POTENTIAL trace
    is split. ``trailing_edges`` is the TE polyline (a chain of TE edges), not a
    bank pairing; mistaking the chain for bank pairs leaves the model without a
    circulation unknown and forces Gamma to its minimum-norm value of zero.

    Surfaces without upper/lower TE face arrays fall back to the legacy
    trailing_edges adapter.
    """
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if 'upper_te_faces' not in data or 'lower_te_faces' not in data:
        return _from_dpanel_half_surface_edges(path)
    xyz=np.asarray(data['coordinates'],float)
    faces=np.asarray(data['faces'],int)
    wake=np.asarray(data['wake_faces'],int)
    up_te=np.asarray(data['upper_te_faces'],int)
    lo_te=np.asarray(data['lower_te_faces'],int)
    half_y=np.asarray(data['gamma_stations'],float)
    tol=1e-10*max(1.,float(np.ptp(xyz,axis=0).max()))
    if np.any(xyz[:,1]<-tol) or half_y[0]<-tol or np.any(np.diff(half_y)<=0):
        raise ValueError('Half surface must have nonnegative y and increasing stations')
    mirror_map=np.arange(len(xyz),dtype=int)
    others=np.flatnonzero(xyz[:,1]>tol)
    mirror_map[others]=len(xyz)+np.arange(len(others))
    reflected=xyz[others]*np.array([1.,-1.,1.])
    vertices=np.vstack([xyz,reflected])
    n_faces=len(faces)
    full_faces=np.vstack([faces,mirror_map[faces][:,::-1]])
    full_wake=np.vstack([wake,mirror_map[wake][:,::-1]])
    tri=vertices[full_faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    face_bank=np.where(normal[:,2]>1e-12,1,np.where(normal[:,2]<-1e-12,-1,0))
    # Mirrored face k is row n_faces+k with reversed winding.
    up_full=np.concatenate([up_te,up_te+n_faces])
    lo_full=np.concatenate([lo_te,lo_te+n_faces])
    nodes=[]
    for fu,fl in zip(up_full,lo_full):
        shared=np.intersect1d(full_faces[fu],full_faces[fl])
        if not len(shared):
            raise ValueError('upper/lower TE faces share no node at row %d; '
                             'refusing to guess a TE bank pairing'%int(fu))
        nodes.extend(int(v) for v in shared)
    te_nodes=np.unique(np.asarray(nodes,int))
    te_y=vertices[te_nodes,1]
    order=np.argsort(te_y,kind='stable')
    te_nodes=te_nodes[order];te_y=te_y[order]
    half_y=_gamma_stations_on_te_support(half_y,te_y,data,tol)
    # If the actual half-wing TE root is off the symmetry plane, mirror
    # that root station too. The usual [-half_y[1:], half_y] construction is
    # only valid when half_y[0] == 0; otherwise it silently drops the negative
    # root and creates an asymmetric Gamma space.
    if abs(float(half_y[0]))<=tol:
        ys=np.r_[-half_y[:0:-1],half_y]
    else:
        ys=np.r_[-half_y[::-1],half_y]
    if te_y[0]<ys[0]-tol or te_y[-1]>ys[-1]+tol:
        raise ValueError('TE nodes fall outside the clipped gamma station span')
    used_wall=np.unique(full_faces)
    compact=np.full(len(vertices),-1,dtype=int)
    compact[used_wall]=np.arange(len(used_wall))
    dface=compact[full_faces].copy();nd=len(used_wall)
    # Gamma is pinned to zero at the ACTUAL TE tips (the extremes of the TE
    # node set), never at a station extrapolated outside the mesh.
    tips=[float(ys[0]),float(ys[-1])]
    inner=(te_y>tips[0]+tol)&(te_y<tips[1]-tol)
    te_nodes=te_nodes[inner];te_y=te_y[inner]
    duplicated={}
    for node in te_nodes:
        if int(node) not in duplicated:
            duplicated[int(node)]=nd;nd+=1
    for f in range(len(full_faces)):
        if face_bank[f]<0:
            dface[f]=[duplicated.get(int(v),int(compact[v])) for v in full_faces[f]]
    te_up=compact[te_nodes]
    te_down=np.asarray([duplicated[int(v)] for v in te_nodes],int)
    pair=np.stack([te_up,te_down],axis=1)
    H=_interpolation_basis(vertices[:,1][np.unique(full_wake)],ys)
    wids=np.unique(full_wake)
    Ghat=np.zeros((len(vertices),len(ys)-2))
    Ghat[wids]=H[:,1:-1]
    ref_area=float(data.get('reference_area',float(ys[-1]-ys[0])*data['reference_chord']))
    chord=float(data.get('reference_chord',1.))
    rp=np.asarray(data.get('reference_point',[0.,0.,0.]),float)
    return Wing(vertices,full_faces,face_bank,te_nodes,te_up,te_down,pair,te_y,dface,nd,
                vertices,full_wake,ys,Ghat,chord,float(ys[-1]-ys[0]),
                f'half CAD mirrored: {Path(path).name}',ref_area,rp)

def from_dpanel_half_surface(path):
    """Load a CAD half-surface with all declared TE and wake/body trace cuts."""
    from .p1_wake_contact import with_declared_contact_cuts
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return with_declared_contact_cuts(_from_dpanel_half_surface_te_only(path), data)


def _mesh_as_kernel(wing):
    tri=wing.xyz[wing.faces]
    area2=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    if np.any(area2<1e-12):raise ValueError('Degenerate wing triangle')
    norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/area2[:,None]
    e1,e2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    g1=np.cross(e2,norm)/area2[:,None];g2=np.cross(norm,e1)/area2[:,None]
    gradients=np.stack((-g1-g2,g1,g2),axis=1)
    return Mesh(wing.xyz,wing.faces,np.arange(len(wing.xyz)),tri,tri.mean(axis=1),norm,area2/2,gradients,
               dict(diameter=float(np.linalg.norm(np.ptp(wing.xyz,axis=0)))))


def _doublet_matrix(tris, targets, *, self_faces=None, face_dofs=None, ndof=None,
                    block=512):
    # Build from the single triangle analytic source moments; exact direct kernel.
    tris=np.asarray(tris,float);targets=np.asarray(targets,float)
    if face_dofs is None: face_dofs=np.arange(len(tris)*3).reshape(-1,3)
    if ndof is None:ndof=int(np.max(face_dofs))+1
    A=np.zeros((len(targets),ndof))
    for j,tri in enumerate(tris):
        # Same formula as p1_closed_body.influence_block, but vectorized only over targets.
        e1=tri[1]-tri[0];e2=tri[2]-tri[0];n=np.cross(e1,e2)
        a2=np.linalg.norm(n)
        if a2<=0: raise ValueError('Zero-area source triangle')
        n/=a2;g1=np.cross(e2,n)/a2;g2=np.cross(n,e1)/a2;G=np.stack((-g1-g2,g1,g2));ctr=tri.mean(axis=0)
        for start in range(0,len(targets),block):
            stop=min(len(targets),start+block);X=targets[start:stop]
            r=tri[None]-X[:,None,:];L=np.linalg.norm(r,axis=2)
            if np.any(L==0):raise ValueError('Source vertex target')
            a,b,c=r[:,0],r[:,1],r[:,2]
            dot=lambda u,v:np.einsum('bi,bi->b',u,v)
            den=L.prod(axis=1)+dot(a,b)*L[:,2]+dot(b,c)*L[:,0]+dot(c,a)*L[:,1]
            D=-2*np.arctan2(dot(a,np.cross(b,c)),den)/(4*np.pi)
            h=(X-tri[0])@n;gd=np.zeros((len(X),3))
            for k,l in ((0,1),(1,2),(2,0)):
                edge=tri[l]-tri[k];ll=np.linalg.norm(edge);out=np.cross(edge/ll,n)
                dotr=dot(r[:,k],r[:,l]);product=L[:,k]*L[:,l];op=dotr<0
                cr=np.cross(r[:,k],r[:,l]);plus=np.where(op,np.einsum('bi,bi->b',cr,cr)/np.where(op,product-dotr,1.),product+dotr)
                gap=2*plus/(L[:,k]+L[:,l]+ll)
                if np.any(gap<=0):raise FloatingPointError('Near-singular edge geometry')
                gd-=out[None]*np.log1p(2*ll/gap)[:,None]
            M=(X-ctr)*D[:,None]+h[:,None]*gd/(4*np.pi)
            rows=D[:,None]/3+M@G.T
            if self_faces is not None:
                indices=np.flatnonzero(np.asarray(self_faces[start:stop])==j)
                if len(indices):
                    B=1/3+(X[indices]-ctr)@G.T
                    rows[indices]=-.5*B
            for k in range(3):A[start:stop,face_dofs[j,k]]+=rows[:,k]
    return A


def _gradient_map(wing,mesh):
    grad=np.zeros((len(wing.faces),3,wing.ndof_mu))
    for i in range(len(wing.faces)):
        for k in range(3):grad[i,:,wing.dof_face[i,k]]+=mesh.basis_gradients[i,k]
    return grad


def assemble(wing, *, backend='numpy'):
    """Assemble the wall/wake system.

    backend='numpy' is the reference kernel; backend='torch' routes the two influence
    matrices through panel/p1_batched_influence.py, which evaluates the same closed form
    over target x source blocks and is bitwise-equivalent to it up to float64 summation
    order. The default does not move. The production P1 solve no longer calls this with
    backend='torch' (S10 retired the NumPy solve chain); the option remains for the
    evidence tools in tools/issue92/influence_*.py.
    """
    mesh=_mesh_as_kernel(wing)
    nface=len(wing.faces);nt=wing.ndof_mu;ng=wing.gamma_hat.shape[1]
    if backend=='numpy':
        A=_doublet_matrix(mesh.triangles,mesh.centers,self_faces=np.arange(nface),face_dofs=wing.dof_face,ndof=nt)
        W=np.zeros((nface,ng))
        for j,f in enumerate(wing.wake_faces):
            D=_doublet_matrix(wing.wake_xyz[f][None],mesh.centers,face_dofs=np.arange(3)[None],ndof=3)
            W+=D@wing.gamma_hat[f]
    elif backend=='torch':
        from .p1_batched_influence import influence_matrix, wake_matrix
        A=influence_matrix(mesh.triangles,mesh.centers,self_faces=np.arange(nface),face_dofs=wing.dof_face,ndof=nt)
        W=wake_matrix(wing.wake_xyz,wing.wake_faces,mesh.centers)@np.asarray(wing.gamma_hat,float)
    else:
        raise ValueError("backend must be 'numpy' or 'torch'")
    # mu_upper - mu_lower = Gamma at every inboard TE station.
    C=np.zeros((len(wing.te_pairs),nt));
    for i,(u,l) in enumerate(wing.te_pairs):
        C[i,u]+=1.;C[i,l]-=1.
    H=_interpolation_basis(wing.te_pair_y,wing.gamma_y)
    # Tip Gamma degrees are prescribed zero and are not unknowns.
    GH=H[:,1:-1]
    if wing.contact_pairs is not None and len(wing.contact_pairs):
        Cc=np.zeros((len(wing.contact_pairs),nt))
        for i,(u,l) in enumerate(wing.contact_pairs):
            Cc[i,u]+=1.; Cc[i,l]-=1.
        C=np.vstack((C,Cc))
        GH=np.vstack((GH,wing.contact_gamma_hat))

    # Define face-bank signed tangent speed near TE, at spanwise source strips.
    grad=_gradient_map(wing,mesh)
    Vface=np.array([1.,0.,0.]);K=np.zeros((len(wing.te_pairs),nt));pairs=[]
    for k, (uid,lid) in enumerate(wing.te_pairs):
        if wing.te_face_pairs is not None:
            top,bot=wing.te_face_pairs[k]
        else:
            yy=wing.te_pair_y[k]; idx=[]
            for side,node in ((1,uid),(-1,lid)):
                adjacent=np.flatnonzero(np.any(wing.dof_face==node,axis=1)&(wing.face_bank==side))
                if not len(adjacent):
                    raise ValueError('Missing upper/lower TE bank support')
                pair_xyz=wing.xyz[wing.te_geo[k]] if len(wing.te_geo)==len(wing.te_pairs) else np.array([wing.chord,yy,0.])
                metric=4*(mesh.centers[adjacent,0]-pair_xyz[0])**2+(mesh.centers[adjacent,1]-yy)**2
                idx.append(adjacent[np.argsort(metric)[:2]])
            top,bot=idx
        K[k]=np.mean(np.einsum('i,fij->fj',Vface,grad[top]),axis=0)-np.mean(np.einsum('i,fij->fj',Vface,grad[bot]),axis=0)
        pairs.append((top,bot))
    return dict(A=A,W=W,C=C,GH=GH,K=K,mesh=mesh,grad=grad,te_pairs=pairs)


def solve(wing,alpha_deg=5., *, kutta=None, wall_weight=1.,
          jump_weight=6.,kutta_weight=5.,seed=None, max_nfev=100,
          pressure_solver=None, backend=None, device='cpu',
          pressure_recovery="area"):
    """Solve one lifting surface as the single group of the G2 solver.

    One wing is not a separate equation set: it is solve_multi with exactly one
    LiftingGroup, so this entry point is a thin adapter over
    panel.p1_lifting_g2.solve_multi(combine_wings([wing])) that renames the coupled
    diagnostics back to the single-wing names the frozen fixtures and the issue92
    tools read. The torch single-wing kernel
    (p1_solve_torch.solve_single_torch) was a second implementation of the same
    equations and has been deleted; the retired NumPy/SciPy chain is preserved at tag
    numpy-path-frozen-s8 with its recorded answers in verification/issue92/references/.

    wall_weight and jump_weight belonged to that retired single-wing weighting. The
    Any other legacy wall/jump weight is rejected rather than silently ignored.
    seed is unused because the pressure solve is deterministic.
    """
    if float(wall_weight)!=1. or float(jump_weight)!=6.:
        raise ValueError(
            "wall_weight/jump_weight belonged to the retired single-wing weighting; "
            "the one-group solve uses uniform wall weighting and kutta_weight")
    from .p1_lifting_g2 import combine_wings, solve_multi
    out=solve_multi(combine_wings([wing]),alpha_deg,kutta=kutta,
                    kut_weight=kutta_weight,max_nfev=max_nfev,
                    pressure_solver=pressure_solver,backend=backend,device=device,
                    pressure_recovery=pressure_recovery)
    out['constrained_rank']=int(out['linear_constrained_rank'])
    # The multi kernel reports only the smallest singular value of the constrained
    # least-squares operator; keep a one-element spectrum under the legacy name.
    out['singular']=np.asarray([out['linear_singular_min']],float)
    out['method']=out.get('kutta_effective', kutta)
    out['diagnostics']=dict(
        n_wall_faces=int(len(wing.faces)),n_wall_dofs=int(np.size(out['mu'])),
        n_gamma_dofs=int(np.size(out['gamma'])),
        n_kutta_rows=int(len(wing.te_pairs)
                         +(0 if getattr(wing,'contact_pairs',None) is None
                           else len(wing.contact_pairs))),
        cp_min=float(np.min(out['cp'])),cp_max=float(np.max(out['cp'])),
        reference_area=float(wing.reference_area),source=wing.section)
    return out


def alpha_sensitivity(wing, alpha_deg=5.):
    """Analytic d(CL, CL_gamma, CM_y)/d(alpha_rad) for linear signed-speed Kutta.

    Fixed geometry, fixed wake, no finite-difference step or autodiff magic.
    Shape VJP and nonlinear pressure-Kutta implicit differentiation are separate.
    """
    from .p1_lifting_g2 import combine_wings, alpha_sensitivity_multi
    result=alpha_sensitivity_multi(combine_wings([wing]),alpha_deg)
    result.update(meaning='fixed-geometry exact linear-system sensitivity')
    return result
