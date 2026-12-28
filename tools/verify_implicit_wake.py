"""Compare implicit straight strips with the explicit P1 wake at real wall points."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def compare_finite_extension(mesh, strength, points, alpha, device):
    """Keep a potentially bent near sheet and replace only its fixed-length far extension."""
    import torch

    from panel.p1_analytic_sheet_velocity import AnalyticSheetField
    from panel.p1_assembly_torch import wake_operator
    from panel.p1_implicit_wake import straight_strip_influence
    from panel.wake_far_field import EXTENSION, outlet, wall_extension

    theta = np.radians(alpha)
    direction = np.array([np.cos(theta), 0., np.sin(theta)])
    if direction[0] <= 0. or not mesh.groups:
        raise ValueError('Need a downstream direction and at least one wake group')
    points = np.asarray(points)
    targets = torch.as_tensor(points, dtype=torch.float64, device=device)
    chord = float(mesh.numerical_chord)
    tol = 1e-9*chord
    far_start = [outlet(g)[0] for g in mesh.groups]
    if any(not len(e) for e in far_start):
        raise ValueError('Missing outlet edges')
    x_clear = min(float(g.wake_xyz[e, 0].min()) for g, e in zip(mesh.groups, far_start, strict=True)) - mesh.xyz[:, 0].max()
    if x_clear <= tol:
        raise ValueError('Outlet has not passed the wall envelope; far replacement needs a contact check')

    def explicit(xyz, faces, values):
        triangles = torch.as_tensor(xyz[faces], dtype=targets.dtype, device=targets.device)
        phi = wake_operator(triangles, targets, values[:, None], mode='nodal',
                            face_dofs=faces, ndof=len(values), device=device)[:, 0].cpu().numpy()
        velocity = AnalyticSheetField([(xyz, faces, values[faces])], freestream=(0., 0., 0.)).evaluate_many(points)
        return phi, velocity

    def relative(x, y):
        return float(np.linalg.norm(x-y)/max(np.linalg.norm(y), 1e-30))

    shift = EXTENSION*chord*direction
    extended = wall_extension(mesh, alpha)
    results = []
    fields = [np.zeros(len(points)), np.zeros_like(points)]
    correction = [np.zeros_like(fields[0]), np.zeros_like(fields[1])]
    offset = 0
    for near, long, edges in zip(mesh.groups, extended.groups, far_start, strict=True):
        n_gamma = near.gamma_hat.shape[1]
        coeff = np.asarray(strength)[offset:offset+n_gamma]
        offset += n_gamma
        gamma = long.gamma_hat @ coeff
        eft = long.wake_faces[len(near.wake_faces):]
        far_xyz = near.wake_xyz[edges]
        tri = long.wake_xyz[eft[::2]]
        explicit_normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        sign = np.sign(np.einsum('ij,ij->i', explicit_normal, np.cross(far_xyz[:, 1]-far_xyz[:, 0], direction)))
        if not np.all(sign):
            raise ValueError(f'{near.name}: degenerate extension orientation')
        jump = torch.as_tensor(gamma[edges]*sign[:, None], device=targets.device)

        def ray(origin):
            return straight_strip_influence(targets, origin[:, 0], origin[:, 1], direction, velocity=True)

        start_phi, start_u = ray(far_xyz)
        end_phi, end_u = ray(far_xyz+shift)
        exact = (torch.einsum('psi,si->p', start_phi-end_phi, jump).cpu().numpy(),
                 torch.einsum('psic,si->pc', start_u-end_u, jump).cpu().numpy())
        far = explicit(long.wake_xyz, eft, gamma)
        total = explicit(long.wake_xyz, long.wake_faces, gamma)
        prefix = explicit(near.wake_xyz, near.wake_faces, gamma[:len(near.wake_xyz)])
        results.append(dict(group=near.name, retained_near_faces=len(near.wake_faces), replaced_far_faces=len(eft),
                            phi_l2=relative(exact[0], far[0]), velocity_l2=relative(exact[1], far[1])))
        for j in range(2):
            fields[j] += total[j]
            correction[j] += prefix[j]+exact[j]-total[j]
    return dict(groups=results, wall_targets=len(points), clearance_over_numerical_chord=float(x_clear/chord),
                matched_length_over_numerical_chord=EXTENSION,
                total_phi_l2=float(np.linalg.norm(correction[0])/max(np.linalg.norm(fields[0]), 1e-30)),
                total_velocity_l2=float(np.linalg.norm(correction[1])/max(np.linalg.norm(fields[1]), 1e-30)))


def _run_inspected(task):
    """Test the actual Track 1 solve entry point on previously admitted walls."""
    from panel.neural import build_panel_mesh, panel_state_acceptance, preferred_solve_device, solve_exact_panel_outlet
    from panel.neural.features import build_derived_features, trailing_edge_jump

    path, device, alpha = task
    result = dict(mesh=str(path), alpha_deg=alpha)
    try:
        mesh_data = json.loads(path.read_text(encoding="utf-8"))
        if mesh_data.get("schema") != "dpanel.mesh_inspection.v1" or mesh_data.get("half_model") is not True:
            raise ValueError("Expected a validated inspection half-wall")
        x, f = np.asarray(mesh_data["coordinates"]), np.asarray(mesh_data["faces"])
        if x[:, 1].min() < 0.:
            raise ValueError("Inspection wall extends below y=0")
        model = build_panel_mesh(x, f, symmetry=True)
        if not model.groups:
            raise ValueError("No lifting groups on this wall")
        result.update(geometry=mesh_data["geometry"], wall_faces=len(f), groups=len(model.groups))

        def solve(compact):
            start = perf_counter()
            _, state, geom, outlet = solve_exact_panel_outlet(
                model, alpha, wake_mode="fixed", operator_cache={}, compact_fixed_tail=compact,
                assembly_device=device, solve_device=preferred_solve_device(device))
            elapsed = perf_counter()-start
            ok, status, _ = panel_state_acceptance(state, "fixed")
            if not ok:
                raise ValueError(status)
            feat = build_derived_features(geom, outlet, alpha, .2, 3e6)
            return state, feat.phys_features[geom.valid], trailing_edge_jump(geom, feat.phi_panel)[geom.te_valid], elapsed

        old, v0, j0, t0 = solve(False)
        new, v1, j1, t1 = solve(True)
        result.update(baseline_s=t0, compact_s=t1, wake_faces_before=new["fixed_wake_faces_original"],
                      wake_faces_after=new["fixed_wake_faces_assembled"],
                      v5_max_delta=float((v0-v1).abs().max()), edge_jump_max_delta=float((j0-j1).abs().max()),
                      load_delta={k: float(new[k]-old[k]) for k in ("CL", "CD_pressure", "CM_y", "CDi")})
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _run(task):
    import torch

    from panel.contour_skin import remesh_contour_skin
    from panel.neural import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
    from panel.neural.features import build_derived_features, trailing_edge_jump
    from panel.p1_analytic_sheet_velocity import AnalyticSheetField
    from panel.p1_assembly_torch import wake_operator
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_implicit_wake import straight_strip_influence
    from panel.universal_mesher import mesh_exposed_skin
    from tools.neural.blendednet_io import read_blendednet_vtk

    case, target, device, compact_solve = task
    report = dict(geometry=case.geom_name, case=case.case_name, target_faces=target)
    try:
        src = read_blendednet_vtk(case.vtk_path)
        with patch('panel.skin_mesh.remesh_skin', remesh_contour_skin):
            x, f, meta = mesh_exposed_skin(src['points'], src['faces'], half_model=True,
                                           target_faces=target, return_meta=True)
        mesh = build_panel_mesh(x, f, ref_area=1., ref_chord=1., symmetry=True,
                                component_id=meta['face_component_id'])
        def solve(model):
            now = perf_counter()
            result = solve_exact_panel_outlet(model, alpha_deg=case.alpha_deg, mach=0., wake_mode='fixed',
                                              assembly_device=device, solve_device=device, operator_cache={})
            return result, perf_counter()-now

        (mesh, state, geom, outlet), baseline_s = solve(mesh)
        accepted, reason, _ = panel_state_acceptance(state, 'fixed')
        if not accepted or not mesh.groups:
            raise ValueError(f'Need an accepted lifting baseline: {reason}')
        centers = x[f].mean(axis=1)
        reports = []
        compact_groups = []
        offset = 0
        for group in mesh.groups:
            grid = structured_wake(group)
            grid_xyz = group.wake_xyz[grid]
            root = grid_xyz[0]
            ray = grid_xyz[-1, 0]-root[0]
            length = np.linalg.norm(ray)
            direction = ray/length
            shift = grid_xyz-root[None]
            if (not np.allclose(shift, shift[:, :1], atol=1e-10, rtol=0)
                    or not np.allclose(shift, (shift@direction)[..., None]*direction, atol=1e-10, rtol=0)):
                raise ValueError(f'{group.name} is not a straight planar extrusion per strip')
            # Stratify the targets: a sample covering the skin and a finer
            # sample of the faces immediately next to the released edge.
            from scipy.spatial import cKDTree
            distance, _ = cKDTree(root).query(centers)
            ids = np.unique(np.r_[np.linspace(0, len(centers)-1, 256, dtype=int),
                                  np.argsort(distance)[:128]])
            points = centers[ids]
            xy = torch.as_tensor(points, dtype=torch.float64, device=device)
            n_gamma = group.gamma_hat.shape[1]
            strength = group.gamma_hat @ np.asarray(state['gamma'])[offset:offset+n_gamma]
            offset += n_gamma
            release = strength[grid[0]]
            tr = group.wake_xyz[group.wake_faces]
            normal = np.cross(tr[0, 1]-tr[0, 0], tr[0, 2]-tr[0, 0])
            sign = np.sign(normal@np.cross(root[1]-root[0], direction))
            if sign == 0:
                raise ValueError(f'{group.name} has a degenerate first strip')
            gam = torch.as_tensor(np.stack((release[:-1], release[1:]), axis=1)*sign,
                                  dtype=torch.float64, device=device)

            def exact(at):
                phi, grad = straight_strip_influence(xy, at[:-1], at[1:], direction, velocity=True)
                return torch.einsum('psi,si->p', phi, gam), torch.einsum('psic,si->pc', grad, gam)

            tr_t = torch.as_tensor(tr, dtype=xy.dtype, device=xy.device)
            reference = wake_operator(tr_t, xy, strength[:, None], mode='nodal',
                                      face_dofs=group.wake_faces, ndof=len(strength), device=device)[:, 0].cpu().numpy()
            field = AnalyticSheetField([(group.wake_xyz, group.wake_faces, strength[group.wake_faces])],
                                       freestream=(0., 0., 0.))
            reference_u = field.evaluate_many(points)
            at_root = exact(root)
            at_end = exact(root + ray)
            finite, finite_u = [(a-b).cpu().numpy() for a, b in zip(at_root, at_end, strict=True)]
            inf, inf_u = [v.cpu().numpy() for v in at_root]

            def rel(a, b):
                return float(np.linalg.norm(a-b)/max(1e-30, np.linalg.norm(b)))

            reports.append(dict(group=group.name, wall_targets=len(points), length=length,
                                explicit_triangles=len(tr), strips=len(root)-1,
                                equal_length_phi_l2=rel(finite, reference), equal_length_u_l2=rel(finite_u, reference_u),
                                infinite_phi_l2=rel(inf, reference), infinite_u_l2=rel(inf_u, reference_u)))
            if compact_solve:
                # This is a second fixed solve on the exact same sheet with
                # only its two end rows. No change to wake geometry or cut.
                k = np.arange(len(root)-1)
                n = len(root)
                faces = np.stack((k, k+1, k+n, k+1, k+n+1, k+n), axis=1).reshape(-1, 3)
                if sign < 0:
                    faces = faces[:, ::-1].copy()
                ids = grid[[0, -1]].ravel()
                compact_groups.append(replace(group, wake_xyz=group.wake_xyz[ids], wake_faces=faces,
                                              gamma_hat=group.gamma_hat[ids], wake_attachment_nodes=np.arange(n),
                                              wake_wall_indices=group.wake_wall_indices[ids],
                                              material_station=group.material_station[ids]))
        report['groups'] = reports
        if compact_groups:
            (_, alt_state, alt_geom, alt_outlet), compact_s = solve(replace(mesh, groups=tuple(compact_groups)))
            ok, why, _ = panel_state_acceptance(alt_state, 'fixed')
            def features(g, out):
                f = build_derived_features(g, out, case.alpha_deg, case.mach, case.reynolds)
                return f.phys_features[g.valid], trailing_edge_jump(g, f.phi_panel)[g.te_valid]
            before, after = features(geom, outlet), features(alt_geom, alt_outlet)
            report['compact_solve'] = dict(accepted=ok, reason=why, baseline_s=baseline_s, compact_s=compact_s,
                                           v5_max_delta=float((before[0]-after[0]).abs().max()),
                                           edge_jump_max_delta=float((before[1]-after[1]).abs().max()),
                                           load_delta={k: float(alt_state[k]-state[k]) for k in ('CL', 'CD_pressure', 'CM_y')})
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    return report


def main():
    from tools.neural.blendednet_io import load_blendednet_cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--case', nargs='+', default=['geom_000', 'geom_500', 'geom_949'])
    parser.add_argument('--face-reference', type=Path)
    parser.add_argument('--inspection-dir', type=Path, help='Validate the integrated Track 1 path on exported half walls')
    parser.add_argument('--alpha', type=float, default=6., help='Incidence for the inspection-wall comparison')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--compact-solve', action='store_true', help='Compare fixed loads and v5 with two wake rows')
    args = parser.parse_args()
    if args.inspection_dir:
        tasks = [(args.inspection_dir/f"{name}_gmsh_contour.json", args.device, args.alpha) for name in args.case]
        now = perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_run_inspected, tasks))
        report = dict(seconds=perf_counter()-now, cases=results)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(report, allow_nan=False), flush=True)
        if any("error" in r or r["v5_max_delta"] > 1e-7 or r["edge_jump_max_delta"] > 1e-8
               or max(map(abs, r["load_delta"].values())) > 1e-8 for r in results):
            raise SystemExit(1)
        return
    if args.face_reference is None:
        parser.error('--face-reference is required unless --inspection-dir is provided')
    refs = {row['geometry']: row['faces'] for row in json.loads(args.face_reference.read_text(encoding='utf-8'))}
    cases = load_blendednet_cases(args.data_root/'blendednet'/'extracted', 'train', only_existing_vtk=True)
    tasks = []
    for name in args.case:
        subset = [c for c in cases if name == c.geom_name and abs(c.beta_deg) < 1e-6 and 0 < c.mach < .78]
        if not subset or name not in refs:
            parser.error(f'need a supported BlendedNet train case and face reference for {name}')
        case = min(subset, key=lambda c: (abs(c.alpha_deg-6.), c.case_name))
        tasks.append((case, refs[name], args.device, args.compact_solve))
    now = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, tasks))
    report = dict(seconds=perf_counter()-now, cases=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, allow_nan=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
