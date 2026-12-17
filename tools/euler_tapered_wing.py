"""Compare absolute loads on the nominal Chao & van Dam baseline wing."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings, solve_multi
from tools.euler_span_efficiency import ideal_parallel_drag
from tools.web.compute_devices import device_metadata


def baseline_mesh(ref, nc, ns, *, tip_cap="flat", cap_panels=4, wake_panels=4, wake_length=20.):
    span, taper = ref["span_over_root_chord"], ref["taper"]
    wing = make_wing(
        chord_panels=nc,
        span_panels=ns,
        span=span,
        taper=taper,
        tip_cap=tip_cap,
        cap_panels=cap_panels,
        wake_panels=wake_panels,
        wake_length=wake_length,
    )
    return combine_wings([wing])


def _edge_median(mesh) -> float:
    tri = np.asarray(mesh.xyz, float)[np.asarray(mesh.faces, int)]
    e = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).ravel()
    return float(np.median(e))


def _metrics_row(ref, mesh, state, area, *, seconds, nc, ns, extra=None):
    cdi = ideal_parallel_drag(state["group_results"], [0.], area)
    measured = dict(
        surface_CL=float(state["CL"]),
        surface_CD=float(state["CD_pressure"]),
        circulation_CDi=float(cdi),
    )
    h_med = _edge_median(mesh)
    row = dict(
        **measured,
        CL_gamma=float(state["CL_gamma"]),
        CM_y=float(state["CM_y"]),
        seconds=float(seconds),
        wake_panels=int(sum(len(g.wake_faces) for g in mesh.groups)),
        residual=float(state["wall_dual_rms"]),
        unknowns=int(len(state["mu"]) + len(state["gamma"])),
        edge_median=h_med,
        size_label=f"{nc}×{ns} · h̄={h_med:.3f}m",
        relative_error={key: float(value / ref[key] - 1.0) for key, value in measured.items()},
        relative_to_wake_CDi=float(cdi / ref["wake_CDi"] - 1.0),
    )
    if extra:
        row.update(extra)
    return row


def run_round_cap_study(ref, device: str, *, cap_panels: int = 6, field_callback=None) -> dict:
    """Compare flat vs rounded wingtip caps across fixed/free wakes and M=0/0.25."""
    alpha = float(ref["alpha_deg"])
    mach_ref = float(ref["mach"])
    fixed_rows = []
    for tip_cap in ("flat", "round"):
        for nc, ns in ref["grids"]:
            mesh = baseline_mesh(
                ref, nc, ns,
                tip_cap=tip_cap,
                cap_panels=cap_panels,
                wake_panels=4,
                wake_length=20.0,
            )
            for mach in (0.0, mach_ref):
                t0 = time.perf_counter()
                state = solve_multi(mesh, alpha, kutta="pressure", assembly_device=device, mach=mach)
                dt = time.perf_counter() - t0
                if tip_cap == "round" and field_callback is not None:
                    tag = "m25" if mach > 0 else "m0"
                    field_callback(f"euler_tapered_round_fixed_{tag}__{nc}x{ns}", mesh, state)
                fixed_rows.append(
                    _metrics_row(
                        ref, mesh, state, mesh.reference_area, seconds=dt, nc=nc, ns=ns,
                        extra=dict(
                            wake_mode="fixed",
                            tip_cap=tip_cap,
                            nc=nc, ns=ns,
                            faces=len(mesh.faces),
                            mach=mach,
                            y_max=float(mesh.xyz[:, 1].max()),
                            success=bool(state["nonlinear"]["success"]),
                        ),
                    )
                )

    free_rows = []
    for tip_cap, grids in (("flat", ref["grids"][:2]), ("round", ref["grids"])):
        for nc, ns in grids:
            mesh = baseline_mesh(
                ref, nc, ns,
                tip_cap=tip_cap,
                cap_panels=cap_panels,
                wake_panels=8,
                wake_length=12.0,
            )
            for mach in (0.0, mach_ref):
                res = solve_filament_free_wake(
                    mesh, alpha,
                    iterations=20,
                    relaxation=0.5,
                    core_radius=0.035,
                    diffusion=0.04,
                    intersection_guard=True,
                    stop_at_engineering=True,
                    assembly_device=device,
                    mach=mach,
                )
                fmodel = res["mesh"]
                state = res["state"]
                if tip_cap == "round" and field_callback is not None:
                    tag = "m25" if mach > 0 else "m0"
                    field_callback(f"euler_tapered_round_free_{tag}__{nc}x{ns}", fmodel, state)
                free_rows.append(
                    _metrics_row(
                        ref, fmodel, state, mesh.reference_area, seconds=res["seconds"], nc=nc, ns=ns,
                        extra=dict(
                            wake_mode="free_filament",
                            tip_cap=tip_cap,
                            nc=nc, ns=ns,
                            faces=len(mesh.faces),
                            mach=mach,
                            y_max=float(mesh.xyz[:, 1].max()),
                            converged=bool(res["converged"]),
                            status=res["status"],
                            iterations=int(res["iterations"]),
                        ),
                    )
                )

    return dict(
        schema="dpanel.euler_tapered_round_cap.v1",
        **device_metadata(device),
        cap_panels=cap_panels,
        reference=ref,
        fixed_rows=fixed_rows,
        free_rows=free_rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["baseline", "round_study"], default="baseline")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cap-panels", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1]/"benchmarks/euler_tapered_wing/reference.json"
    ref = json.loads(path.read_text())
    torch.set_num_threads(4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.case == "round_study":
        payload = run_round_cap_study(ref, args.device, cap_panels=args.cap_panels)
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        for label, rows in (("FIXED", payload["fixed_rows"]), ("FREE ", payload["free_rows"])):
            for r in rows:
                print(
                    f"[{label} {r['tip_cap']:5s} {r['nc']:2d}x{r['ns']:2d} M={r['mach']:.2f}] "
                    f"faces={r['faces']:4d} CL={r['surface_CL']:.4f} ({r['relative_error']['surface_CL']:+.2%}) "
                    f"CDi={r['circulation_CDi']:.5f} ({r['relative_error']['circulation_CDi']:+.2%}) "
                    f"CDp={r['surface_CD']:.5f} ({r['relative_error']['surface_CD']:+.2%}) t={r['seconds']:.2f}s",
                    flush=True,
                )
        return

    rows = []
    for nc, ns in ref["grids"]:
        mesh = baseline_mesh(ref, nc, ns)
        t0 = time.perf_counter()
        state = solve_multi(mesh, ref["alpha_deg"], kutta="pressure", assembly_device=args.device)
        dt = time.perf_counter() - t0
        rows.append(
            _metrics_row(
                ref, mesh, state, mesh.reference_area, seconds=dt, nc=nc, ns=ns,
                extra=dict(nc=nc, ns=ns, faces=len(mesh.faces), closure=state["nonlinear"]),
            )
        )
    args.out.write_text(json.dumps(dict(rows=rows, device=args.device, limits=ref["limits"]),
                                   indent=2, allow_nan=False), encoding="utf-8")
    print(rows[-1]["surface_CL"], rows[-1]["surface_CD"], rows[-1]["circulation_CDi"], rows[-1]["relative_error"])


if __name__ == "__main__":
    main()
