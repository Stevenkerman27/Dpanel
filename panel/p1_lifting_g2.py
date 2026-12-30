"""Fully coupled independent continuous-P1 lifting groups on triangle meshes.

Research engine on top of P1 G1: each independent lifting component contributes
its OWN physical TE potential-cut constraints, wake doublet sheet, circulation
interpolation/DOFs and Kutta equations. All components interact via ONE wall
potential system. No group is added by superposing separately solved CLs.

Scope: disconnected, full-span generated wings / declared CAD wing group;
synthetic biplane or raised tail. No Gmsh or automatic CAD TE guessing.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import time
import numpy as np

from .p1_closed_body import Mesh
from .p1_lifting_g1 import (Wing, make_wing, _doublet_matrix, _gradient_map,
                            _interpolation_basis, _torch_lstsq, _torch_null_space)
from .p1_backend import resolve_backend


@dataclass(frozen=True)
class LiftingGroup:
    name: str
    face_ids: np.ndarray
    te_pairs: np.ndarray
    te_xyz: np.ndarray
    te_pair_y: np.ndarray
    wake_xyz: np.ndarray
    wake_faces: np.ndarray
    gamma_y: np.ndarray
    gamma_hat: np.ndarray
    chord: float
    reference_area: float
    contact_pairs: object = None
    contact_gamma_hat: object = None
    trace_audit: object = None
    te_face_pairs: object = None
    wake_attachment_nodes: object = None
    wake_wall_indices: object = None
    shared_wall: bool = False
    material_station: object = None
    # (first attachment-edge index, number of edges), in chain order.
    wall_contact_intervals: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class MultiLiftingMesh:
    xyz: np.ndarray
    faces: np.ndarray
    face_bank: np.ndarray
    face_group: np.ndarray
    dof_face: np.ndarray
    ndof_mu: int
    groups: tuple[LiftingGroup, ...]
    reference_area: float
    reference_chord: float
    reference_point: np.ndarray
    symmetry: bool = False
    wake_operator_mode: str | None = None
    half_model: bool = False
    n_half_vertices: int | None = None
    n_half_faces: int | None = None
    geometry_chord: float | None = None
    face_component_id: np.ndarray | None = None
    wake_collision_mode: str = "soft_core_w1"
    w1_partition: object = None
    near_wake_split: dict[str, int] | None = None

    @property
    def numerical_chord(self):
        """Frozen physical length for discretization; reporting chord only for legacy meshes."""
        return self.reference_chord if self.geometry_chord is None else self.geometry_chord


def from_grouped_half_surface(data, reference=None):
    """Mirror one conforming exterior and assemble every declared cut on it."""
    from .p1_lifting_g1 import _gamma_stations_on_te_support
    from .p1_wake_contact import split_wall_trace_fans

    reference = reference or {}
    half_xyz = np.asarray(data["coordinates"], float)
    half_faces = np.asarray(data["faces"], int)
    tol = 1e-10 * max(1., np.ptp(half_xyz, axis=0).max())
    other = np.flatnonzero(half_xyz[:, 1] > tol)
    mirror = np.arange(len(half_xyz))
    mirror[other] = len(half_xyz) + np.arange(len(other))
    xyz = np.vstack((half_xyz, half_xyz[other]*[1., -1., 1.]))
    faces = np.vstack((half_faces, mirror[half_faces][:, ::-1]))
    tags = np.tile(data["component_ids"], 2)
    all_wakes, all_edges, all_kinds, all_basis, all_stations = [], [], [], [], []
    cut_owners = set()
    for raw in data["wake_groups"]:
        wake = np.asarray(raw["wake_faces"], int)
        edges = np.asarray(raw["cut_edges"], int)
        kinds = np.tile(raw["cut_kind"], 2)
        wake = np.vstack((wake, mirror[wake][:, ::-1]))
        edges = np.vstack((edges, mirror[edges]))
        nodes = set(np.unique(edges))
        if nodes & cut_owners:
            raise ValueError("Two wake groups share a wall cut vertex")
        cut_owners.update(nodes)
        half_stations = _gamma_stations_on_te_support(raw["gamma_stations"],
            xyz[np.unique(edges[kinds == "trailing_edge"]), 1], raw, tol)
        start = 1 if abs(half_stations[0]) <= tol else 0
        stations = np.r_[-half_stations[start:][::-1], half_stations]
        used = np.unique(wake)
        basis = np.zeros((len(xyz), len(stations)-2))
        basis[used] = _interpolation_basis(xyz[used, 1], stations)[:, 1:-1]
        all_wakes.append(wake)
        all_edges.append(edges)
        all_kinds.append(kinds)
        all_basis.append(basis)
        all_stations.append(stations)

    trace = split_wall_trace_fans(xyz, faces, np.concatenate(all_wakes),
                                 np.concatenate(all_edges), np.concatenate(all_kinds),
                                 np.concatenate(all_basis, axis=1))
    groups = []
    face_group = np.full(len(faces), -1, int)
    for index, raw in enumerate(data["wake_groups"]):
        edges, kinds = all_edges[index], all_kinds[index]
        face_ids = np.flatnonzero(tags == raw["wall_tag"])
        face_group[face_ids] = index
        te = np.isin(trace["te_geo"], edges[kinds == "trailing_edge"])
        contact = np.isin(trace["contact_geo"], edges[kinds == "smooth_wall_contact"])
        te_xyz = xyz[trace["te_geo"][te]]
        groups.append(LiftingGroup(
            name=raw["name"], face_ids=face_ids, te_pairs=trace["te_pairs"][te],
            te_xyz=te_xyz, te_pair_y=te_xyz[:, 1], wake_xyz=xyz, wake_faces=all_wakes[index],
            gamma_y=all_stations[index], gamma_hat=all_basis[index], chord=raw["chord"],
            reference_area=raw["reference_area"], contact_pairs=trace["contact_pairs"][contact],
            contact_gamma_hat=all_basis[index][trace["contact_geo"][contact]],
            te_face_pairs=tuple(pair for pair, keep in zip(trace["te_face_pairs"], te) if keep),
            wake_attachment_nodes=np.unique(edges)))
    tri = xyz[faces]
    face_bank = np.sign(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])[:, 2]).astype(int)
    return MultiLiftingMesh(
        xyz, faces, face_bank, face_group, trace["dof_face"], trace["ndof_mu"], tuple(groups),
        float(reference.get("area", data["reference_area"])),
        float(reference.get("chord", data["reference_chord"])),
        np.asarray(reference.get("point", data["moment_reference"]), float))


def combine_wings(wings: Sequence[Wing], *, origins=None, names=None,
                  reference_area=None, reference_chord=None, reference_point=(0,0,0)):
    """Combine independent full-span lifting components into one BEM solve.

    Origins translate each component including its physical wake and TE, but
    never transform an individual group into a fake merged Gamma space.
    """
    n=len(wings)
    if n < 1:
        raise ValueError('At least one lifting surface required')
    if origins is None:
        origins=[(0.,0.,0.)]*n
    if names is None:
        names=[f'lifting_{j}' for j in range(n)]
    if len(origins)!=n or len(names)!=n or len(set(names))!=n:
        raise ValueError('Each lifting surface needs unique name and an origin')
    all_xyz=[];all_faces=[];all_dface=[];all_bank=[];all_owner=[];groups=[]
    node_offset=0;dof_offset=0;face_offset=0
    for k,(wing,trans,name) in enumerate(zip(wings,origins,names)):
        origin=np.asarray(trans,float)
        if origin.shape!=(3,) or not np.isfinite(origin).all():
            raise ValueError('Invalid lifting surface translation')
        xyz=np.asarray(wing.xyz,float)+origin
        faces=np.asarray(wing.faces,int)+node_offset
        dface=np.asarray(wing.dof_face,int)+dof_offset
        all_xyz.append(xyz);all_faces.append(faces)
        all_dface.append(dface);all_bank.append(np.asarray(wing.face_bank,int))
        all_owner.extend([k]*len(faces))
        # Resolve each actual paired TE station to its physical 3-D point;
        # wing.te_geo may additionally contain the two tip stations.
        te_line=xyz[np.asarray(wing.te_geo,int)]
        te_y=np.asarray(wing.te_pair_y,float)+origin[1]
        match=np.argmin(abs(te_line[:,1,None]-te_y[None,:]),axis=0)
        te_xyz=te_line[match]
        # Carry declared TE geometric-node identity into separate wake numbering.
        # This is topology metadata, not an inference from predecessor graph roots.
        te_nodes=np.asarray(wing.te_geo,int)
        te_points=xyz[te_nodes]
        wake_points=np.asarray(wing.wake_xyz,float)+origin
        wake_used=np.unique(wing.wake_faces)
        attachment_nodes=[]
        match_tol=1e-10*max(1.,float(wing.chord))
        for point in te_points:
            distance=np.linalg.norm(wake_points[wake_used]-point,axis=1)
            matches=wake_used[distance <= match_tol]
            if len(matches) != 1:
                raise ValueError(f"{name}: declared TE node needs one coincident used wake attachment")
            node=int(matches[0])
            if node in attachment_nodes:
                raise ValueError(f"{name}: duplicate wake node maps to multiple TE nodes")
            attachment_nodes.append(node)
        if wing.trace_audit is not None:
            # Conforming cuts share wall and wake vertex IDs, including
            # smooth-body contact and unsplit zero-circulation endpoints.
            for edge in wing.trace_audit['oriented_edge_records']:
                attachment_nodes.extend(edge['vertices'])
        groups.append(LiftingGroup(
            name=str(name),face_ids=np.arange(face_offset,face_offset+len(faces)),
            te_pairs=np.asarray(wing.te_pairs,int)+dof_offset,
            te_xyz=te_xyz,
            te_pair_y=np.asarray(wing.te_pair_y,float)+origin[1],
            wake_xyz=wake_points,
            wake_faces=np.asarray(wing.wake_faces,int),
            gamma_y=np.asarray(wing.gamma_y,float)+origin[1],
            gamma_hat=np.asarray(wing.gamma_hat,float),
            chord=float(wing.chord),reference_area=float(wing.reference_area),
            contact_pairs=(None if wing.contact_pairs is None else
                           np.asarray(wing.contact_pairs,int)+dof_offset),
            contact_gamma_hat=wing.contact_gamma_hat,trace_audit=wing.trace_audit,
            te_face_pairs=(None if wing.te_face_pairs is None else tuple(
                (np.asarray(a,int)+face_offset,np.asarray(b,int)+face_offset)
                for a,b in wing.te_face_pairs)),
            wake_attachment_nodes=np.unique(np.asarray(attachment_nodes,int))))
        node_offset+=len(xyz);dof_offset+=int(wing.ndof_mu);face_offset+=len(faces)
    if reference_area is None:
        reference_area=sum(g.reference_area for g in groups)
    if reference_chord is None:
        reference_chord=groups[0].chord
    point=np.asarray(reference_point,float)
    if not (np.isfinite(reference_area) and reference_area>0
            and np.isfinite(reference_chord) and reference_chord>0
            and point.shape==(3,) and np.isfinite(point).all()):
        raise ValueError('Invalid aerodynamic reference')
    return MultiLiftingMesh(
        xyz=np.concatenate(all_xyz),faces=np.concatenate(all_faces),
        face_bank=np.concatenate(all_bank),face_group=np.asarray(all_owner,int),
        dof_face=np.concatenate(all_dface),ndof_mu=dof_offset,
        groups=tuple(groups),reference_area=float(reference_area),
        reference_chord=float(reference_chord),reference_point=point)


def make_conventional_fixture(*, main=(4,6,4.,1.,.02),
                              tail=(4,4,1.8,.55,0.),
                              tail_origin=(1.6,0.,.35),wake_panels=2,wake_length=10.):
    """A real 3-D lifting main wing + raised horizontal tail, each with own wake."""
    def create(a):
        chord_panels,span_panels,span,chord,camber=a
        return make_wing(chord_panels=chord_panels,span_panels=span_panels,
                         span=span,chord=chord,camber=camber,
                         wake_panels=wake_panels,wake_length=wake_length)
    return combine_wings([create(main),create(tail)],
                         origins=[(0.,0.,0.),tail_origin],
                         names=['main_wing','raised_tail'])


def _mesh(mesh):
    tri=mesh.xyz[mesh.faces]
    edge1=tri[:,1]-tri[:,0];edge2=tri[:,2]-tri[:,0]
    av=np.cross(edge1,edge2);norm=np.linalg.norm(av,axis=1)
    if np.any(norm<=0):raise ValueError('Degenerate wet wall triangle')
    normal=av/norm[:,None]
    g1=np.cross(edge2,normal)/norm[:,None];g2=np.cross(normal,edge1)/norm[:,None]
    grad=np.stack((-g1-g2,g1,g2),axis=1)
    return Mesh(mesh.xyz,mesh.faces,np.arange(len(mesh.xyz)),tri,tri.mean(axis=1),
                normal,norm/2,grad,dict(diameter=float(np.linalg.norm(np.ptp(mesh.xyz,axis=0)))))


def _blocked_matmul(left, right, *, rows=512):
    """left @ right, cut into row blocks of `rows`.

    One large float64 dgemm faults with some BLAS builds: on this workstation the
    numpy 2.5.2 wheel in the torch environment raises an access violation
    (0xC0000005) for a 2764 x 1928 @ 1928 x 15 product, at every thread count and
    every instruction-set override, while the same product in 512-row blocks is
    fine (float32 and einsum are also fine, so it is the dgemm kernel, not the
    data). Blocking is FLOP-equivalent and changes only how the BLAS call is cut,
    so the assembled matrix is unchanged; it keeps the free-wake assembly from
    taking the whole interpreter down.
    """
    left = np.asarray(left)
    right = np.asarray(right)
    out = np.empty((left.shape[0], right.shape[1]), dtype=np.result_type(left, right))
    for start in range(0, left.shape[0], rows):
        stop = min(left.shape[0], start + rows)
        out[start:stop] = left[start:stop] @ right
    return out


def assemble_te_constraints(mesh, centers):
    """Build jump constraints and signed-speed face pairs without influence kernels."""
    nm=mesh.ndof_mu
    J_parts=[];TEface=[];slices={};offset=0;groups_receipt=[]
    for group in mesh.groups:
        ng=group.gamma_hat.shape[1]
        slices[group.name]=slice(offset,offset+ng)
        offset+=ng
        c=np.zeros((len(group.te_pairs),nm))
        for i,(up,down) in enumerate(group.te_pairs):
            c[i,up]+=1.;c[i,down]-=1.
        # Automatic ridges have one unknown per interior vertex, in chain
        # order. Physical y can repeat or reverse at fins and folded tips.
        H=(np.eye(ng) if group.material_station is not None else
           _interpolation_basis(group.te_pair_y,group.gamma_y)[:,1:-1])
        if group.contact_pairs is not None and len(group.contact_pairs):
            cc=np.zeros((len(group.contact_pairs),nm))
            for i,(up,down) in enumerate(group.contact_pairs):
                cc[i,up]+=1.; cc[i,down]-=1.
            c=np.vstack((c,cc))
            H=np.vstack((H,group.contact_gamma_hat))
        J_parts.append((c,H))
        pairs=[]
        for i,(up,down) in enumerate(group.te_pairs):
            if group.te_face_pairs is not None:
                top,bot=group.te_face_pairs[i]
            else:
                y=float(group.te_pair_y[i]); pos=group.te_xyz[i]
                found=[]
                for bank,dof in ((1,up),(-1,down)):
                    cand=group.face_ids[(mesh.face_bank[group.face_ids]==bank)&
                        np.any(mesh.dof_face[group.face_ids]==dof,axis=1)]
                    if not len(cand):
                        raise ValueError(f'Missing {group.name} TE face-bank support')
                    metric=4*(centers[cand,0]-pos[0])**2+(centers[cand,1]-y)**2
                    found.append(cand[np.argsort(metric)[:2]])
                top,bot=found
            for bank_faces,dof in ((top,up),(bot,down)):
                if not len(bank_faces) or not np.all(np.any(mesh.dof_face[bank_faces]==dof,axis=1)):
                    raise ValueError(f'Invalid declared {group.name} TE sampling faces')
            pairs.append((top,bot))
        TEface.append(pairs)
        groups_receipt.append(dict(name=group.name,n_gamma=ng,n_kutta=len(group.te_pairs),
                                   n_jump=len(c),n_contact_jump=len(c)-len(group.te_pairs),
                                   n_wall_faces=len(group.face_ids)))
    J=[]
    for group,(c,h) in zip(mesh.groups,J_parts):
        part=np.zeros((len(c),offset));part[:,slices[group.name]]=-h
        J.append(np.column_stack((c,part)))
    return dict(J=np.concatenate(J,axis=0) if J else np.empty((0,nm)),
                slices=slices,te_face_pairs=TEface,group_info=groups_receipt)


def _assemble_multi_geometry(mesh: MultiLiftingMesh, *, include_dense_grad: bool = True):
    """Assemble geometry, Kutta topology, and face-gradient data shared by wall forms."""
    ms = _mesh(mesh)
    nm = mesh.ndof_mu
    te = assemble_te_constraints(mesh, ms.centers)
    n_signed = sum(len(group) for group in te["te_face_pairs"])
    signed_mat = np.zeros((n_signed, nm), dtype=float)
    row_s = 0
    for group in te["te_face_pairs"]:
        for top, bot in group:
            top_a = np.asarray(top, dtype=int)
            bot_a = np.asarray(bot, dtype=int)
            if len(top_a):
                np.add.at(signed_mat[row_s], mesh.dof_face[top_a], ms.basis_gradients[top_a, :, 0] / float(len(top_a)))
            if len(bot_a):
                np.add.at(signed_mat[row_s], mesh.dof_face[bot_a], -ms.basis_gradients[bot_a, :, 0] / float(len(bot_a)))
            row_s += 1
    ng = sum(int(group.gamma_hat.shape[1]) for group in mesh.groups)
    K = np.column_stack((signed_mat, np.zeros((n_signed, ng), dtype=float)))
    grad = _gradient_map(mesh, ms) if include_dense_grad else None
    return dict(K=K, grad=grad, mesh=ms, **te)


def assemble_multi(mesh: MultiLiftingMesh, *, backend='numpy'):
    """Assemble the legacy centroid-collocation operator for diagnostics only."""
    base=_assemble_multi_geometry(mesh)
    ms=base['mesh'];nf=len(mesh.faces);nm=mesh.ndof_mu
    if backend not in ('numpy','torch'):
        raise ValueError("backend must be 'numpy' or 'torch'")
    if backend=='numpy':
        A=_doublet_matrix(ms.triangles,ms.centers,self_faces=np.arange(nf),
                          face_dofs=mesh.dof_face,ndof=nm)
    else:
        from .p1_batched_influence import influence_matrix
        A=influence_matrix(ms.triangles,ms.centers,self_faces=np.arange(nf),
                           face_dofs=mesh.dof_face,ndof=nm)
    W_parts=[]
    for group in mesh.groups:
        coefficients=_doublet_matrix(group.wake_xyz[group.wake_faces],ms.centers,
            face_dofs=group.wake_faces,ndof=len(group.wake_xyz))
        W_parts.append(_blocked_matmul(coefficients,np.asarray(group.gamma_hat,float)))
    base.update(A=A,W=np.column_stack(W_parts),wall_formulation='collocation')
    return base


def pressure_kutta_acceptance(*, result, fun, jac, z, wall_operator, wall_rhs, pressure_residual,
                              gradient_tolerance=1e-6, pressure_tolerance=1e-4,
                              wall_floor_ratio=1.05):
    """NumPy-input wrapper around `panel.p1_solve_torch._acceptance_torch`."""
    import torch
    from .p1_solve_torch import _acceptance_torch

    z_t = torch.as_tensor(np.asarray(z, float), dtype=torch.float64)
    op_t = torch.as_tensor(np.asarray(wall_operator, float), dtype=torch.float64)
    rhs_t = torch.as_tensor(np.asarray(wall_rhs, float), dtype=torch.float64)
    pr_t = torch.as_tensor(np.asarray(pressure_residual, float), dtype=torch.float64)
    return _acceptance_torch(
        result=result,
        fun=lambda v: torch.as_tensor(np.asarray(fun(v.detach().cpu().numpy()), float), dtype=torch.float64),
        jac=lambda v: torch.as_tensor(np.asarray(jac(v.detach().cpu().numpy()), float), dtype=torch.float64),
        z=z_t,
        wall_operator=op_t,
        wall_rhs=rhs_t,
        pressure_residual=pr_t,
        gradient_tolerance=gradient_tolerance,
        pressure_tolerance=pressure_tolerance,
        wall_floor_ratio=wall_floor_ratio,
    )


# The production closure stays pressure.  potential_jump is the more accurate closure on
# unswept wings (CL within 1.2% of lifting line and e = 0.992 on the AR 6 elliptic wing,
# against a 7% low CL and e = 0.907 for pressure), but on a 30-degree swept wing it returns
# a sawtooth circulation: adjacent trailing-edge stations alternate in sign, |dGamma/dy| at
# the tip reaches 5.2 (pressure: 0.29) and the Trefftz drag comes out 6x too high
# (CDi 3.98e-02 against 4.22e-03, tools/wake_closure_study.py, 2026-11-10).  A default that
# is silently wrong on every swept planform is worse than a closure that is 7% low, so the
# switch flips only after that sawtooth is understood and gated.  Callers who want the
# Morino closure ask for it: kutta='potential_jump'.
PRODUCTION_KUTTA = 'pressure'


def _check_disk_clearance(mesh, expanded):
    """Reject a swept annulus cutting or immersed in the solid (not its wake)."""
    from .universal_mesher import _solid_angle_winding_number

    tris = mesh.xyz[mesh.faces]
    for disk, _, _ in expanded:
        axis = np.asarray(disk.axis)
        center = np.asarray(disk.center)
        rel = tris - center
        height = rel @ axis
        eps = 1e-10 * disk.radius
        cut = (height.min(1) <= eps) & (height.max(1) >= -eps)
        error = f"Actuator disk {disk.name!r} intersects the solid wall"
        for tri, h in zip(rel[cut], height[cut]):
            points = list(tri[abs(h) <= eps])
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if h[i] * h[j] < 0:
                    points.append(tri[i] + h[i] / (h[i] - h[j]) * (tri[j] - tri[i]))
            if not points or max(np.linalg.norm(p) for p in points) < disk.hub_radius - eps:
                continue
            for a, b in zip(points, points[1:] + points[:1]):
                ab = b - a
                t = np.clip(-(a @ ab) / max(ab @ ab, eps**2), 0., 1.)
                if np.linalg.norm(a + t * ab) <= disk.radius + eps:
                    raise ValueError(error)
            if np.all(abs(h) <= eps):
                signs = np.cross(tri, np.roll(tri, -1, axis=0)) @ axis
                if signs.min() >= 0 or signs.max() <= 0:
                    raise ValueError(error)
        # Without an intersection the connected annulus is either all in or all out.
        tangent = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
        sample = center + 0.5 * (disk.radius + disk.hub_radius) * tangent / np.linalg.norm(tangent)
        if abs(_solid_angle_winding_number(sample[None], mesh.xyz, mesh.faces)[0]) > 0.5:
            raise ValueError(error)


class FixedWakePolarSolver:
    """One immutable wall/wake topology and one ordered sequence of incidences."""
    def __init__(self, mesh, *, symmetry=None, assembly_device="cpu", galerkin_order=3,
                 warm_start=True, mach=0.0, disks=(), **settings):
        from time import perf_counter
        from .actuator_disk import coerce_disks, disks_symmetry_error
        from .compressibility import gothert_transform_mesh, validate_mach
        from .p1_galerkin_wall import assemble_galerkin_multi
        start = perf_counter()
        self.mach, self.beta = validate_mach(mach)
        self.disks = coerce_disks(disks)
        if self.mach > 0.0 and self.disks:
            raise ValueError("Actuator disks require incompressible mode (mach=0.0)")
        if self.disks:
            sym_err = disks_symmetry_error(self.disks)
            if sym_err is not None:
                if symmetry is True or mesh.half_model:
                    raise ValueError(sym_err)
                if symmetry is None and mesh.symmetry:
                    symmetry = False
        self.mesh, self.settings = mesh, settings
        self._solve_mesh = gothert_transform_mesh(mesh, self.mach)
        self.warm_start = warm_start
        self.ops = assemble_galerkin_multi(self._solve_mesh, order=galerkin_order, symmetry=symmetry,
                                           assembly_device=assembly_device)
        self.ops["_mach"] = self.mach
        self.ops["_material_wall_cache"] = {}
        self.ops["_polar"] = dict(warm_starts=0)
        self.setup_seconds = perf_counter()-start

    @property
    def warm_starts(self):
        return self.ops["_polar"]["warm_starts"]

    def solve(self, alpha, *, disks=None):
        from .compressibility import apply_gothert_loads, gothert_alpha_deg
        if not self.warm_start:
            self.ops["_polar"].pop("previous", None)
            self.ops["_polar"].pop("previous_disk", None)
        active_disks = self.disks if disks is None else disks
        if self.mach > 0 and active_disks:
            raise ValueError("Actuator disks require incompressible mode (mach=0.0)")
        solve_alpha = gothert_alpha_deg(alpha, self.mach)
        out = solve_multi(self._solve_mesh, solve_alpha, operators=self.ops,
                          mach=0.0, disks=active_disks, **self.settings)
        self.setup_seconds += self.ops["_polar"].pop("factor_seconds", 0.)
        return apply_gothert_loads(self.mesh, out, self.mach, alpha)


def solve_polar_multi(mesh, alphas_deg, **options):
    solver = FixedWakePolarSolver(mesh, **options)
    return [solver.solve(alpha) for alpha in alphas_deg]


def solve_multi(mesh, alpha_deg=5., *, kutta=None,kut_weight=5.,
                max_nfev=80,operators=None,pressure_solver=None,
                backend=None, device='cpu', galerkin_order=3,
                pressure_recovery="area", assembly_device="cpu", symmetry=None,
                mach=0.0, disks=(), disk_inflows=None,
                coupling_max_iter=12, coupling_tol=1e-5, coupling_relax=0.85,
                coupling_iterations=0, coupling_residual=0.0):
    """Solve wall P1 mu and ALL independent wake Gamma simultaneously, on torch.

    The NumPy/SciPy implementation of this equation set was retired in S9; it is
    preserved at tag numpy-path-frozen-s8 and its answers for the frozen fixtures are
    verification/issue92/references/. pressure_solver='reference' named the SciPy
    trust-region solver and is rejected here on purpose.

    kutta=None means PRODUCTION_KUTTA, currently pressure.  When an unpinned call does
    use a potential_jump production closure that reports an ill-conditioned trailing edge
    (cond(dp/dgamma) above the gate) or a non-converged Newton solve, the same operators
    are re-solved with pressure and the answer carries
    kutta_requested/kutta_effective/kutta_fallback.  The fallback is never silent, and the
    answer always names the closure that produced it: read kutta_effective.
    """
    from .actuator_disk import (
        coerce_disks,
        compute_two_way_inflows,
        disks_symmetry_error,
        disk_wall_field,
        expand_disks,
    )
    from .compressibility import (
        apply_gothert_loads,
        gothert_alpha_deg,
        gothert_transform_mesh,
        validate_mach,
    )
    disk_tuple = coerce_disks(disks)
    mach_val, _ = validate_mach(mach)
    if mach_val > 0.0 and disk_tuple:
        raise ValueError("Actuator disks require incompressible mode (mach=0.0)")
    physical_mesh = mesh
    physical_alpha = float(alpha_deg)
    if mach_val > 0.0:
        if operators is not None and abs(float(operators.get("_mach", 0.0)) - mach_val) > 1e-12:
            raise ValueError(
                f"Preassembled operators were built for mach={operators.get('_mach', 0.0)}, "
                f"cannot reuse for mach={mach_val}"
            )
        mesh = gothert_transform_mesh(physical_mesh, mach_val)
        alpha_deg = gothert_alpha_deg(physical_alpha, mach_val)
    pinned = kutta is not None
    if kutta is None:
        kutta = PRODUCTION_KUTTA
    if kutta not in ('pressure', 'signed_speed', 'potential_jump'):
        raise ValueError("kutta=pressure, signed_speed or potential_jump")
    backend,backend_source=resolve_backend(backend)
    if disk_tuple:
        _check_disk_clearance(mesh, expand_disks(disk_tuple))
        sym_err = disks_symmetry_error(disk_tuple)
        if sym_err is not None:
            if mesh.half_model or symmetry is True or (operators is not None and "symmetry" in operators):
                raise ValueError(sym_err)
            if symmetry is None and operators is None and mesh.symmetry:
                symmetry = False
    if operators is None:
        from .p1_galerkin_wall import assemble_galerkin_multi
        operators=assemble_galerkin_multi(mesh,order=galerkin_order,
                                          assembly_device=assembly_device, symmetry=symmetry)
        if mach_val > 0.0:
            operators["_mach"] = mach_val
    elif symmetry and "symmetry" not in operators:
        raise ValueError("Assemble symmetric operators before reuse")
    if operators.get('wall_formulation') != 'galerkin':
        raise ValueError("solve_multi requires Galerkin wall operators")
    if kutta=='pressure' and pressure_solver not in (None,'structured'):
        raise ValueError(
            "pressure_solver=%r was retired with the NumPy chain; its recorded answers "
            "are verification/issue92/references/ and its code is tag numpy-path-frozen-s8"
            % (pressure_solver,))
    from .p1_solve_torch import solve_multi_torch
    requested = kutta
    fallback = None

    def _run_once(inflows_arg, c_iter=0, c_res=0.0, disk_field=None):
        nonlocal fallback
        try:
            return solve_multi_torch(
                mesh, alpha_deg, kutta=kutta, kut_weight=kut_weight,
                max_nfev=max_nfev, operators=operators, device=device,
                pressure_recovery=pressure_recovery,
                disks=disk_tuple, disk_inflows=inflows_arg, disk_field=disk_field,
                coupling_iterations=c_iter, coupling_residual=c_res,
            )
        except RuntimeError as error:
            if (pinned or kutta != 'potential_jump'
                    or not str(error).startswith('potential-jump Kutta')):
                raise
            fallback = str(error)
            return solve_multi_torch(
                mesh, alpha_deg, kutta='pressure', kut_weight=kut_weight,
                max_nfev=max_nfev, operators=operators, device=device,
                pressure_recovery=pressure_recovery,
                disks=disk_tuple, disk_inflows=inflows_arg, disk_field=disk_field,
                coupling_iterations=c_iter, coupling_residual=c_res,
            )

    run_two_way = (bool(disk_tuple) and disk_inflows is None
                   and any(d.coupling == "two_way" for d in disk_tuple))
    if not run_two_way:
        out = _run_once(disk_inflows, coupling_iterations, coupling_residual)
    else:
        import torch
        if not (0 < coupling_relax <= 1 and np.isfinite(coupling_tol) and coupling_tol > 0
                and int(coupling_max_iter) == coupling_max_iter and coupling_max_iter >= 1):
            raise ValueError("Invalid actuator disk coupling controls")
        created_cache = "_material_wall_cache" not in operators
        if created_cache:
            operators["_material_wall_cache"] = {}
        try:
            use_sym = "symmetry" in operators
            theta = np.deg2rad(float(alpha_deg))
            U_t = torch.tensor([np.cos(theta), 0.0, np.sin(theta)], dtype=torch.float64, device=device)
            expanded = expand_disks(disk_tuple, symmetry=use_sym)
            cur_inflows = [U_t.clone() for _ in expanded]
            ms = operators["mesh"]
            tris_t = torch.as_tensor(ms.triangles, dtype=torch.float64, device=device)
            normals_t = torch.as_tensor(ms.normals, dtype=torch.float64, device=device)
            fixed_maps = []
            for it in range(int(coupling_max_iter) + 1):
                with torch.no_grad():
                    field = disk_wall_field(
                        disk_tuple, tris_t, U_t, symmetry=use_sym, inflows=cur_inflows,
                    )
                    sigma_d = (field[0] * normals_t).sum(dim=1)
                out = _run_once(cur_inflows, it, disk_field=field)
                prop_inflows = compute_two_way_inflows(
                    mesh, disk_tuple, out["mu"], out["gamma"], U_t,
                    symmetry=use_sym, current_inflows=cur_inflows,
                    sigma_disk=sigma_d, device=device, _fixed_maps=fixed_maps,
                )
                delta = torch.stack(prop_inflows) - torch.stack(cur_inflows)
                c_res = float(torch.linalg.vector_norm(delta, dim=1).max())
                if not np.isfinite(c_res):
                    raise FloatingPointError("Nonfinite actuator disk inflow residual")
                out["propulsion"].update(coupling_residual=c_res, coupling_tol=float(coupling_tol),
                                         coupling_converged=c_res <= coupling_tol)
                if c_res <= coupling_tol or it == coupling_max_iter:
                    break
                cur_inflows = [
                    (1.0 - float(coupling_relax)) * old_u + float(coupling_relax) * new_u
                    for old_u, new_u in zip(cur_inflows, prop_inflows)
                ]
        finally:
            if created_cache:
                operators.pop("_material_wall_cache", None)
    out['kutta_requested']=requested
    out['kutta_effective']=out.get('kutta', requested)
    out['kutta_fallback']=fallback
    for key in ('mu','cp','gamma'):
        value=out.get(key)
        if hasattr(value,'detach'):out[key]=value.detach().cpu().numpy()
    out['backend']=backend;out['backend_source']=backend_source
    return apply_gothert_loads(physical_mesh, out, mach_val, physical_alpha)


def alpha_sensitivity_multi(mesh,alpha_deg=5.,*,operators=None):
    """Exact fixed-geometry alpha derivative for the coupled G1/G2 signed Kutta.

    Linear state equations have the same constrained operator for all alpha;
    solve both freestream directions in a single factorization. This is not
    geometry VJP or the derivative of nonlinear pressure Kutta.
    """
    if operators is None:
        from .p1_galerkin_wall import assemble_galerkin_multi
        ops=assemble_galerkin_multi(mesh)
    else:
        ops=operators
    if ops.get('wall_formulation') != 'galerkin':
        raise ValueError("alpha_sensitivity_multi requires Galerkin wall operators")
    A,W,J,K=ops['A'],ops['W'],ops['J'],ops['K'];ms=ops['mesh']
    nm=A.shape[1];theta=np.deg2rad(alpha_deg)
    U=np.array([np.cos(theta),0.,np.sin(theta)])
    dU=np.array([-np.sin(theta),0.,np.cos(theta)])
    N=_torch_null_space(np.vstack((J,K)),rcond=1e-11)
    import torch
    L=torch.linalg.cholesky(torch.as_tensor(ops['M'],dtype=torch.float64))
    B=torch.linalg.solve_triangular(L,torch.as_tensor(np.column_stack((A,W)),dtype=torch.float64),upper=False).numpy()@N
    RHS=torch.linalg.solve_triangular(L,torch.as_tensor(ops['b_xyz'],dtype=torch.float64),upper=False).numpy()
    coeff=_torch_lstsq(B,np.column_stack((RHS@U,RHS@dU)))
    X=N@coeff;mu,dmu=X[:nm,0],X[:nm,1]
    dg=X[nm:,1]
    grad=ops.get('grad')
    if grad is not None:
        v=np.einsum('fij,j->fi',grad,mu)
        dv=np.einsum('fij,j->fi',grad,dmu)
    else:
        v=np.einsum('fki,fk->fi',ms.basis_gradients,mu[mesh.dof_face])
        dv=np.einsum('fki,fk->fi',ms.basis_gradients,dmu[mesh.dof_face])
    from .p1_velocity_recovery import get_mesh_velocity_fans, recover_smooth_face_velocity_np
    fc_np, nf_val = get_mesh_velocity_fans(mesh)
    v = recover_smooth_face_velocity_np(v, ms.areas, ms.normals, fc_np, nf_val)
    dv = recover_smooth_face_velocity_np(dv, ms.areas, ms.normals, fc_np, nf_val)
    w1_v_eff = ops.get('w1_v_tan_eff')
    if w1_v_eff is not None and X.shape[0] > nm:
        w1_np = w1_v_eff.detach().cpu().numpy() if hasattr(w1_v_eff, 'detach') else np.asarray(w1_v_eff, float)
        v = v + np.einsum('fig,g->fi', w1_np, X[nm:, 0])
        dv = dv + np.einsum('fig,g->fi', w1_np, dg)
    cp=1-np.sum(v**2,axis=1)
    dcp=-2*np.einsum('fi,fi->f',v,dv)
    force=-np.einsum('f,f,fi->i',cp,ms.areas,ms.normals)
    dforce=-np.einsum('f,f,fi->i',dcp,ms.areas,ms.normals)
    lift=np.array([-np.sin(theta),0.,np.cos(theta)])
    dlift=np.array([-np.cos(theta),0.,-np.sin(theta)])
    sensitivity=dict(alpha_deg=float(alpha_deg),
        dCL_dalpha_rad=float((dforce@lift+force@dlift)/mesh.reference_area),
        dCM_y_dalpha_rad=float(np.sum(np.cross(ms.centers-mesh.reference_point,
                        -(dcp*ms.areas)[:,None]*ms.normals),axis=0)[1]
                         /(mesh.reference_area*mesh.reference_chord)))
    group_derivatives={}
    for group in mesh.groups:
        dG=dg[ops['slices'][group.name]]
        dG_full=np.r_[dG,dG[:1]] if len(dG)==len(group.gamma_y)-1 else np.r_[0.,dG,0.]
        group_derivatives[group.name]=float(2*np.trapezoid(dG_full,group.gamma_y)
                                           /mesh.reference_area)
    sensitivity['dCL_gamma_dalpha_rad']=float(sum(group_derivatives.values()))
    sensitivity['dCL_gamma_groups_dalpha_rad']=group_derivatives
    return sensitivity
