"""Export the Euler/wake inspection and verified face-pressure replays for offline viewing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from plotly.offline import get_plotlyjs

from panel.automatic_wake import solve_active_wakes
from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g2 import solve_multi
from tools.automatic_wake_study import bwb_mesh
from tools.euler_span_efficiency import planform
from tools.euler_tapered_wing import baseline_mesh
from tools.free_wake_comparison import free_states

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/web/wake_review/index.html"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def surface(vertices, faces):
    return dict(vertices=np.asarray(vertices).round(8).tolist(), faces=faces.tolist())


def collect():
    span = read("benchmarks/euler_span_efficiency/reference.json")
    taper = read("benchmarks/euler_tapered_wing/reference.json")
    fixed = read("verification/euler_span_efficiency/results.json")
    tapered = read("verification/euler_tapered_wing/results.json")
    free = read("verification/euler_span_efficiency/free.json")
    bwb = read("verification/automatic_wake/bwb.json")
    meshes, fields = {}, []

    def add(key, mesh, state, expected, label, **metrics):
        loads = [state["CL"], state["CL_gamma"]]
        np.testing.assert_allclose(loads, expected, atol=1e-7, rtol=0, err_msg=label)
        cp = np.asarray(state["cp"])
        assert cp.shape == (len(mesh.faces),) and np.isfinite(cp).all(), label
        if key not in meshes:
            meshes[key] = dict(wall=surface(mesh.xyz, mesh.faces),
                               wakes=[surface(g.wake_xyz, g.wake_faces) for g in mesh.groups])
        fields.append(dict(mesh=key, label=label, cp=cp.round(7).tolist(), loads=expected,
                           replay_error=float(np.max(np.abs(np.subtract(loads, expected)))), **metrics))

    torch.set_num_threads(4)
    grids = defaultdict(list)
    for row in fixed["rows"]:
        grids[row["case"], row["chord_panels"], row["span_panels"]].append(row)
    for (case, nc, ns), rows in grids.items():
        mesh, _, _ = planform(span, case, nc, ns)
        key = f"{case} {nc}×{ns}"
        ops = assemble_galerkin_multi(mesh, order=3, assembly_device=fixed["device"])
        for row in rows:
            state = solve_multi(mesh, span["alpha_deg"], operators=ops, kutta=row["kutta"])
            add(key, mesh, state, [row["CL_pressure"], row["CL_gamma"]], key+" "+row["kutta"],
                e=row["e"], reference_e=row["reference_e"], CDi=row["CDi_ideal"],
                profiles=[dict(name=g["name"], y=g["gamma_y"], gamma=[0, *g["gamma"], 0])
                          for g in row["groups"]])
    for row in tapered["rows"]:
        mesh = baseline_mesh(taper, row["nc"], row["ns"])
        state = solve_multi(mesh, taper["alpha_deg"], kutta="pressure", assembly_device=tapered["device"])
        key = f"梯形翼 {row['nc']}×{row['ns']}"
        add(key, mesh, state, [row["surface_CL"], row["CL_gamma"]], key+" pressure",
            CD=row["surface_CD"], CDi=row["circulation_CDi"])
    _, mesh = bwb_mesh()
    model, state, _ = solve_active_wakes(mesh, bwb["alpha_deg"], assembly_device=fixed["device"])
    add("BWB", model, state, [bwb["CL_pressure"], bwb["CL_gamma"]], "BWB 自动尾迹",
        stations=sum(bwb["kutta_rows"]))
    torch.set_num_threads(2)
    mesh, _, _ = planform(span, free["case"], 4, 12)
    by_method = {r["method"]: r for r in free["rows"]}
    for method, result in free_states(mesh, span["alpha_deg"], free["iterations"]):
        row = by_method[method]
        key = f"椭圆双翼 {method} · 第 {row['updates']} 步"
        add(key, result["mesh"], result["state"], [row["CL_pressure"], row["CL_gamma"]], key,
            raw=row["raw_map_residual"], converged=row["kinematic_converged"])
    return dict(meshes=meshes, fields=fields, free=free["rows"], taper=taper,
                readings=span["spanload_figure_readings"],
                sections=[dict(case=r["case"], values=r["section_circulation_comparison"])
                          for r in fixed["rows"] if r["section_circulation_comparison"]
                          and r["kutta"] == "pressure" and r["span_panels"] == max(n for _, n in span["grids_chord_span"])],
                kernel=read("verification/wake_filament/ribbon_kernel.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all"], default="all")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = collect()
    page = (ROOT/"tools/web/templates/wake_review.html").read_text(encoding="utf-8")
    page = page.replace("/* PLOTLY_BUNDLE */", get_plotlyjs()).replace(
        "/* REVIEW_DATA */", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.out.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(page)
    Path(tmp.name).replace(args.out)
    print(f"{len(data['fields'])} fields, max |ΔCL| = "
          f"{max(f['replay_error'] for f in data['fields']):.3g}: {args.out}")


if __name__ == "__main__":
    main()
