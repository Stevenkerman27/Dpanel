"""Half-domain audit probes. Run from the repository root; never train or open test labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import gmsh
import numpy as np
import torch

if __name__ == "__main__" and find_spec("panel.universal_mesher") is None:
    raise SystemExit("This audit requires the Gmsh v8 half-domain implementation (panel.universal_mesher).")

from panel.mesh_quality import compute_mesh_quality_metrics
from panel.neural.exact_bridge import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
from panel.neural.features import build_derived_features, face_neighbors_k3
from panel.neural.sensors import integrate_surface_loads, project_surface_rans_to_panel
from panel.universal_mesher import Geometry3D, mesh_geometry_universal
from tools.neural.external_adapters import naca4_section
from tools.neural.train_surrogate import evaluate_surrogate
from tools.neural.training_common import (
    PrecomputedAeroDataset, _build_diff_geom, _collate_cases, _to_device,
)
from tools.neural.unified_db import audit_raw_surface_and_reproject, mesh_face_geometry_np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/rans_head"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_mesh(shape, budget):
    span = 1.0 if shape == "rect" else 1.0 / np.tan(np.deg2rad(65.0))
    y = np.linspace(0, span, 201)
    le = y * 0 if shape == "rect" else y / span
    started = perf_counter()
    x, f, meta = mesh_geometry_universal(
        Geometry3D.from_planform(y, le, np.ones_like(y), lambda u: naca4_section("0010", u)),
        target_faces=budget, half_model=True, return_meta=True,
    )
    dt = perf_counter() - started
    t = x[f]
    nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
    s = span if shape == "rect" else 0.5 * span
    info = dict(shape=shape, target=budget, sec=dt, span_ratio=float(x[:, 1].max()/span),
                projected_area_ratio=float(nz.clip(min=0).sum()/(2*s)),
                seam=meta["half_stats"], quality=compute_mesh_quality_metrics(x, f))
    return x, f, info


def record(name, x, f, cp, alpha, area, chord, point):
    nbr, mask = face_neighbors_k3(f, x)
    return dict(geom_name=name, xyz=torch.tensor(x), faces=torch.tensor(f),
                neighbors=nbr, neighbor_mask=mask, cp_panel=torch.tensor(cp, dtype=torch.float32),
                u_e_panel=torch.zeros((len(f), 3)), alpha_deg=alpha, mach=0.25, reynolds=2e6,
                ref_area=area, ref_chord=chord, ref_point=point, half_model=True)


def transfer(records):
    # Cp is a frozen diagnostic signal; no prediction or friction label is inferred here.
    ds = PrecomputedAeroDataset(records)
    raw = _collate_cases([ds[i] for i in range(len(ds))])
    moved = _to_device(raw, torch.device("cpu"))
    diff = _build_diff_geom(moved, moved["xyz"].requires_grad_(True))
    out = dict(names=raw["geom_names"])
    for key, g in (("collated", raw["geom"]), ("device", moved["geom"]), ("diff", diff)):
        val = integrate_surface_loads(raw["outlet"].cp, torch.zeros_like(g.normals), g, raw["alpha_deg"])
        out[key] = dict(factor=None if g.symmetry_factor is None else g.symmetry_factor.tolist(),
                        pressure_loads=val["loads"].tolist(), force_y=val["force"][:, 1].tolist())
    return out


def controls(rec):
    """A perfect copy cannot have load error. Toggle VJP availability only."""
    raw = _collate_cases([PrecomputedAeroDataset([rec])[0]])

    class Copy(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return raw["outlet"]

    report = {}
    for flag in (False, True):
        # The dummy VJP only selects the branch. Its gradient scores have no meaning.
        raw["has_vjp"].fill_(flag)
        m = evaluate_surrogate(Copy(), [raw], torch.device("cpu"))
        report[str(flag)] = {k: m[k] for k in ("cp_rmse", "u_e_rmse", "CL_mae", "CDp_counts_mae", "CMy_mae")}
    return report


def tandem(x, f):
    """Rigidly translate only the rear wing; both local panel outlets stay identical."""
    c, _, _ = mesh_face_geometry_np(x, f)
    cp = np.tile(-6*c[:, 2], 2)
    result = []
    for distance in (1.5, 3.0):
        r = record("pair", np.vstack([x, x+[distance, 0., 0.]]),
                   np.vstack([f, f+len(x)]), cp, 5., 4., 1., (0.25, 0., 0.))
        r["u_e_panel"][:, 0] = 1.
        b = _collate_cases([PrecomputedAeroDataset([r])[0]])
        g = b["geom"]
        d = build_derived_features(g, b["outlet"], 5., 0.25, 2e6, feature_version="v3")
        result.append(dict(dx=distance, components=int(g.component_id.unique().numel()),
                           front_median_re_s=d.re_x[0, :len(f)].median().item(),
                           rear_median_re_s=d.re_x[0, len(f):].median().item(),
                           front_median_attachment=d.phys_features[0, :len(f), 5].median().item()))
    return result


def replay(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    recs, stats = [], []
    for row in data["blendednet"] + data["double_delta"]:
        surf = row["v8_curv_half"]
        x, f = np.asarray(surf["xyz"]), np.asarray(surf["faces"])
        alpha = row.get("case_info", row)["alpha_deg"]
        recs.append(record(row["geom_name"], x, f, surf["cp_rans"], alpha,
                           row.get("s_ref", 1.), row.get("c_ref", 1.), row.get("ref_point", [0.]*3)))
        stats.append(dict(name=row["geom_name"], n=len(f), uniform_n=len(row["v8_unif_half"]["faces"]),
                          y_min=float(x[:, 1].min()), p95_ar=surf["q"]["p95_ar"],
                          tip=surf["meta"].get("y_tip_ratio"), mesh=surf["meta"]["half_stats"]))
    return dict(sha256=digest(path), samples=stats, transfer=transfer(recs))


def projection(src, dst):
    x, f = src
    c, n, a = mesh_face_geometry_np(x, f)
    p = 0.55*np.sin(11*x[:, 0]) - 6*x[:, 2] + 0.2*x[:, 1]**2
    cf = np.zeros_like(x)
    raw = dict(points=x, faces=f, cp=p, cf=cf, face_cp=p[f].mean(axis=1),
               face_cf=cf[f].mean(axis=1), face_normals=n, face_areas=a, face_centers=c)
    ref = (0.25, 0., 0.)
    kw = dict(k_nearest=12, normal_weight=0.15, preserve_loads=True, ref_point=ref)
    direct, _, d = project_surface_rans_to_panel(
        c, n, a, raw["face_cp"], raw["face_cf"], *dst, src_points=x, src_faces=f,
        src_point_cp=p, src_point_cf=cf, return_diagnostics=True, **kw)
    unified, _, u, audit = audit_raw_surface_and_reproject(
        raw, *dst, alpha_deg=5., mach=0.25, reynolds=2e6, ref_area=2., ref_chord=1.,
        loads_rans=(0., 0., 0.), **kw)
    _, _, w = mesh_face_geometry_np(*dst)
    return dict(direct=d, unified=u, raw_audit_loads=audit["loads_vtk"],
                area_rms_cp_difference=float(np.sqrt(np.average((direct-unified)**2, weights=w))),
                max_cp_difference=float(np.max(abs(direct-unified))))


def topology():
    """Stress geometry dispatch, ownership and half-model preservation without a solve."""
    from panel.adaptive_mesh import bisect_wall
    from panel.universal_mesher import TriSurface3D, freeass_spec_to_geometry3d
    from tools.neural.study_unified_mesher_robustness import _make_prowim_geom

    def generate(geom):
        return mesh_geometry_universal(geom, target_faces=500, half_model=True, return_meta=True)

    def area(x, f):
        tri = x[f]
        nz = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])[:, 2]
        return float(nz.clip(min=0).sum()/2)

    def counts(pm):
        return dict(half=pm.half_model, faces=len(pm.faces), vertices=len(pm.xyz),
                    half_faces=pm.n_half_faces, half_vertices=pm.n_half_vertices)

    result = {}
    if gmsh.isInitialized():
        raise RuntimeError("Run this probe in a fresh process")
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.model.add("caller")
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 5)
        wing, s, c, rp, _, _ = _make_prowim_geom()
        x, f, meta = generate(wing)
        result["session"] = dict(model=gmsh.model.getCurrent(),
                                 terminal=gmsh.option.getNumber("General.Terminal"),
                                 algorithm=gmsh.option.getNumber("Mesh.Algorithm"))
    finally:
        gmsh.finalize()
    pm = build_panel_mesh(x, f, ref_area=s, ref_chord=c, ref_point=rp,
                          component_id=meta.get("face_component_id"))
    result["before"] = counts(pm)
    result["after"] = counts(bisect_wall(pm, np.ones(len(pm.faces)), .2))

    # Two non-intersecting +y skins, one chord of empty space between them.
    both = np.vstack((x, x + [2*c, 0, 0]))
    faces = np.vstack((f, f+len(x)))
    try:
        z, t, h = generate(Geometry3D.from_surface(both, faces))
        xc = z[t].mean(1)[:, 0]
        result["tandem"] = dict(original=area(both, faces), new=area(z, t),
                                gap_faces=int(((xc > c) & (xc < 2*c)).sum()),
                                watertight=h["half_stats"]["watertight"])
    except ValueError as exc:
        result["tandem"] = dict(rejected=str(exc))

    spec = json.loads((ROOT/"cases/freeass_showcase/canard_layout.json").read_text(encoding="utf8"))
    aircraft = freeass_spec_to_geometry3d(spec)
    z, t, _ = generate(aircraft)
    extra = x + [z[:, 0].max()+1., 0., 0.]
    try:
        z2, t2, _ = generate(Geometry3D((*aircraft.bodies, TriSurface3D(extra, f))))
        result["mixed"] = dict(before=len(t), after=len(t2), old_max_x=float(z[:, 0].max()),
                               new_max_x=float(z2[:, 0].max()), input_max_x=float(extra[:, 0].max()),
                               identical=bool(np.array_equal(t, t2) and np.array_equal(z, z2)))
    except ValueError as exc:
        result["mixed"] = dict(rejected=str(exc))
    result["reference"] = {}
    for name in ("canard_layout", "box_joined_wing", "t_tail_layout"):
        spec = json.loads((ROOT/"cases/freeass_showcase"/(name+".json")).read_text(encoding="utf8"))
        x, f, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(spec), target_faces=800,
                                              return_meta=True, half_model=True)
        rows = []
        for factor in (1., 4.):
            pm = build_panel_mesh(x, f, ref_area=spec["reference_area"],
                                  ref_chord=factor*spec["reference_chord"], ref_point=spec["reference_point"])
            rows.append(dict(factor=factor, faces=len(f), parts=len(np.unique(meta["face_component_id"])),
                             attachment_counts=[len(g.wake_attachment_nodes) for g in pm.groups]))
        result["reference"][name] = rows
    return result


def clearance(samples):
    """Isolate wall steering on cached geometry. Always retain the intersection guard."""
    from panel.neural import load_dpanel_solver_config
    from panel.p1_filament_free_wake import structured_wake

    rows = []
    cfg = load_dpanel_solver_config()
    for item in json.loads(samples.read_text(encoding="utf8"))["blendednet"][:2]:
        raw = item["v7_full"]
        geom = Geometry3D.from_surface(np.asarray(raw["xyz"]), np.asarray(raw["faces"]))
        x, f = mesh_geometry_universal(geom, target_faces=500, half_model=True)
        pm = build_panel_mesh(x, f)
        lengths = [float(np.median(np.linalg.norm(np.diff(g.wake_xyz[structured_wake(g)],
                                                         axis=0), axis=2))) for g in pm.groups]
        for steering in (cfg.free_wake.wall_clearance, 0.):
            _, state, _, _ = solve_exact_panel_outlet(
                pm, 6., mach=.2, wake_mode="free_filament", wall_clearance=steering,
                intersection_guard=True, compute_l2_diagnostics=False,
                assembly_device="cuda", solve_device="auto")
            ok, status, _ = panel_state_acceptance(state, "free_filament")
            hist = state["history"]
            rows.append(dict(name=item["geom_name"], faces=len(f), initial_lengths=lengths,
                             clearance=steering, accepted=ok, status=status,
                             iterations=state["free_wake_iterations"],
                             checks={k: bool(v) for k, v in hist[-1]["engineering_checks"].items()},
                             map_rms=[float(h["map_rms"]) for h in hist],
                             hits=[int(h["wall_avoidance_hits"]) for h in hist],
                             loads=[float(state[k]) for k in ("CL", "CD_pressure", "CM_y")]))
    return dict(input_sha=digest(samples), rows=rows)


def solve(x, f, mode):
    started = perf_counter()
    pm = build_panel_mesh(x, f, ref_area=2., ref_chord=1., ref_point=(0.25, 0., 0.), symmetry=True)
    if not pm.half_model:
        raise ValueError("Expected a half mesh")
    _, state, g, o = solve_exact_panel_outlet(pm, 5., mach=0.25, wake_mode=mode)
    sec = perf_counter() - started
    ok, reason, _ = panel_state_acceptance(state, mode)
    loads = integrate_surface_loads(o.cp, torch.zeros_like(g.normals), g, 5.)["loads"][0]
    return dict(accepted=bool(ok), reason=reason, sec=sec, pressure_loads=loads.tolist(),
                state=[float(state[k]) for k in ("CL", "CD_pressure", "CM_y")],
                operator_faces=len(pm.faces), input_faces=len(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("contracts", "topology", "clearance", "solve", "all"), default="contracts")
    ap.add_argument("--samples", type=Path, help="Optional cached v8 half sample JSON")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.relative_to(MODEL.resolve())
    if out.exists() or out.suffix != ".json" or out.parent == MODEL.resolve():
        ap.error("Provide a fresh .json under models/rans_head/<experiment>/")
    torch.set_num_threads(4)
    files = ["panel/universal_mesher.py", "tools/neural/unified_db.py",
             "panel/neural/features.py", "tools/neural/train_surrogate.py",
             "tools/neural/training_common.py", "panel/neural/sensors.py",
             "panel/neural/configs/rans_mesh_smoothing_latest.json", "panel/neural/exact_bridge.py"]
    report = dict(gmsh=gmsh.__version__, torch=str(torch.__version__),
                  sources={k: digest(ROOT/k) for k in files})
    if args.case == "clearance":
        if not args.samples:
            ap.error("clearance requires --samples and CUDA")
        report["clearance"] = clearance(args.samples)
    if args.case in ("all", "topology"):
        report["topology"] = topology()
    if args.case in ("all", "contracts"):
        meshes = {(s, t): make_mesh(s, t) for s in ("rect", "delta65") for t in (400, 1050, 1800)}
        report["meshes"] = [m[2] for m in meshes.values()]
        report["projection"] = projection(meshes["rect", 1800][:2], meshes["rect", 400][:2])
        x, f, _ = meshes["rect", 400]
        c, _, _ = mesh_face_geometry_np(x, f)
        rec = record("rect", x, f, -6*c[:, 2], 5., 2., 1., (0.25, 0., 0.))
        report["analytic"] = transfer([rec])
        report["perfect_copy"] = controls(rec)
        report["tandem"] = tandem(x, f)
        # This standalone process owns its own in-memory Gmsh session.
        if not gmsh.isInitialized():
            gmsh.initialize([], readConfigFiles=False, interruptible=False)
            try:
                gmsh.model.add("session_probe")
                make_mesh("rect", 400)
                report["caller_model_preserved"] = "session_probe" in gmsh.model.list()
            finally:
                gmsh.finalize()
        if args.samples:
            report["sample_replay"] = replay(args.samples)
    if args.case in ("all", "solve"):
        report["rect_5deg_M025"] = []
        for t in (400, 700, 1050):
            x, f, item = make_mesh("rect", t)
            for mode in ("fixed", "free_filament"):
                item[mode] = solve(x, f, mode)
                print(t, mode, item[mode], flush=True)
            report["rect_5deg_M025"].append(item)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    print(out)


if __name__ == "__main__":
    main()
