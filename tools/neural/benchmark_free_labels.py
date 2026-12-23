"""Time symmetry-half free-filament label production on a CUDA worker, from repo root.

Includes failed attempts; excludes RANS projection, file I/O and dataset scheduling.
Use --case all on the data node or --case showcase with just the repository.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from panel.neural import (build_panel_mesh, compute_exact_panel_load_gradients,
                          panel_state_acceptance, solve_exact_panel_outlet)
from panel.neural.exact_bridge import preferred_solve_device
from panel.p1_triton_kernels import triton_available
from panel.universal_mesher import Geometry3D, freeass_spec_to_geometry3d, mesh_geometry_universal
from tools.neural import external_adapters as ext
from tools.neural.blendednet_io import load_blendednet_cases, read_blendednet_vtk


def examples(case):
    # Reference quantities and flow conditions are passed to the solver only.
    if case in ("all", "single"):
        yield "prowim", lambda n: ext._build_prowim_wing_mesh(.748, .24, target_faces=n), (.35904, .24, (.06, 0, 0))
        b = 1 / np.tan(np.deg2rad(65))
        yield "delta65", lambda n: ext._build_delta_wing_mesh(65, "0010", 1., b, target_faces=n), (b, 2/3, (.5, 0, 0))
        with np.load("data/optiwing3d/dpanel_ready/train_subsonic_m070.npz") as ow:
            coords, span = ow["coords"][0], ow["span_stations"][0]
        yield "opti0", lambda n: ext._build_optiwing3d_mesh(coords, span, target_faces=n), (5., 1., (.25, 0, 0))
        root = Path("data/double_delta")
        rec = json.loads((root / "dpanel_ready/manifest.json").read_text())["splits"]["train"]["records"][0]
        surf = ext.read_su2_surface_vtu(root / "extracted" / rec["surface_vtu"])
        geom = Geometry3D.from_surface(surf["points"], surf["faces"])
        yield rec["geom_name"], lambda n: mesh_geometry_universal(geom, target_faces=n), (
            rec["ref_area"], rec["ref_chord"], tuple(rec["ref_point"]))
        cases = load_blendednet_cases("data/blendednet/extracted", "train")
        for name in ("geom_033", "geom_949", "geom_152"):
            c = next(i for i in cases if i.geom_name == name)
            raw = read_blendednet_vtk(c.vtk_path)
            geom = Geometry3D.from_surface(raw["points"], raw["faces"])
            yield name, lambda n: mesh_geometry_universal(geom, target_faces=n), (1., 1., (0., 0., 0.))
    if case in ("all", "showcase"):
        for name in ("canard_layout", "box_joined_wing", "t_tail_layout"):
            spec = json.loads(Path(f"cases/freeass_showcase/{name}.json").read_text(encoding="utf8"))
            geom = freeass_spec_to_geometry3d(spec)
            yield name, lambda n: mesh_geometry_universal(geom, target_faces=n), (
                spec["reference_area"], spec["reference_chord"], tuple(spec["reference_point"]))


def solve(pm, alpha, mach, ops, row):
    mode = "free_filament"
    kw = dict(mach=mach, wake_mode=mode, assembly_device="cuda", solve_device="auto")
    torch.cuda.synchronize()
    t = perf_counter()
    final, state, _, outlet = solve_exact_panel_outlet(
        pm, alpha, operator_cache=ops, compute_l2_diagnostics=False, **kw)
    torch.cuda.synchronize()
    row["solve_s"] = perf_counter() - t
    ok, status, _ = panel_state_acceptance(state, mode)
    row.update(l1=bool(ok), status=status, iters=int(state["free_wake_iterations"]))
    if ok:
        row["loads"] = [float(state[k]) for k in ("CL", "CD_pressure", "CM_y")]
        t = perf_counter()
        _, grad, _ = compute_exact_panel_load_gradients(final, alpha, forward_state=state, **kw)
        torch.cuda.synchronize()
        row.update(vjp_s=perf_counter()-t, vjp_ok=tuple(grad.shape) == (3, row["vertices"], 3)
                   and bool(torch.isfinite(grad).all()) and bool(torch.isfinite(outlet.cp).all()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", "single", "showcase"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", type=int, nargs="+", default=[500, 800, 0], help="0 uses current defaults")
    parser.add_argument("--angles", type=float, nargs="+", default=[6., 12.])
    parser.add_argument("--mach", type=float, default=.2)
    args = parser.parse_args()
    root = Path("models/rans_head").resolve()
    if not args.out.resolve().is_relative_to(root) or args.out.parent.resolve() == root:
        parser.error("use models/rans_head/<experiment>/<file>.jsonl")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    files = ["panel/universal_mesher.py", "panel/automatic_wake.py", "panel/neural/exact_bridge.py",
             "panel/configs/dpanel_solver_latest.json", "panel/neural/configs/rans_mesh_smoothing_latest.json",
             "panel/p1_cst_gradient.py", "panel/p1_filament_free_wake.py", "panel/p1_geometry_contact.py",
             "panel/p1_symmetry.py", "panel/p1_lifting_g2.py", "panel/p1_solve_torch.py",
             "panel/wake_far_field.py", "tools/neural/external_adapters.py"]
    with args.out.open("x", encoding="utf8") as out:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(row, flush=True)

        emit(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  triton=bool(triton_available("cuda")), dense=preferred_solve_device("cuda"),
                  sources={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}))
        for name, mesh, (area, chord, point) in examples(args.case):
            for target in args.targets:
                base = dict(name=name, target=target or None, mach=args.mach)
                t = perf_counter()
                try:
                    x, f = mesh(target or None)
                    base.update(mesh_s=perf_counter()-t, faces=len(f), vertices=len(x),
                                mesh_sha=hashlib.sha256(x.tobytes()+f.tobytes()).hexdigest())
                    t = perf_counter()
                    pm = build_panel_mesh(x, f, ref_area=area, ref_chord=chord, ref_point=point)
                    if not pm.half_model:
                        raise ValueError("expected +y half model")
                    base.update(setup_s=perf_counter()-t, groups=len(pm.groups))
                except Exception as exc:
                    emit(dict(base, failed_s=perf_counter()-t, error=repr(exc)))
                    continue
                ops = {}
                for i, alpha in enumerate(args.angles):
                    row = dict(base, alpha=alpha, position=i)
                    t = perf_counter()
                    try:
                        solve(pm, alpha, args.mach, ops, row)
                    except Exception as exc:
                        row.update(error=repr(exc))
                    emit(dict(row, elapsed_s=perf_counter()-t))


if __name__ == "__main__":
    main()
