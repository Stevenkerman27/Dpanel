"""Generate formal Web workbench benchmark results (including wall Cp and design convergence).

Outputs:
  - verification/concept_sweep/design_convergence.json:
      Mesh-tier convergence (screen/design/check at alpha=4 deg) + fixed-wake polars
      for all 6 design-library exterior geometries (`crm`, `bwb`, `joined_wing`,
      `box_wing`, `twin_tail`, `downstream_body`).
  - verification/concept_sweep/benchmark_fields.npz:
      Wall Cp (`float32`), active/deformed wake coordinates & connectivity, AMR masks,
      and Euler/VSPAERO/engineering per-tier & per-angle field arrays so every entry
      in the unified Web workbench dropdown loads complete results including 3D Cp.

Usage:
    python -m tools.build_web_benchmarks --device cuda
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from panel.adjoint_amr import adaptive_solve
from panel.automatic_wake import solve_active_wakes
from panel.compressibility import fixed_wake_drag_guidance
from panel.loft_mesh import PRESETS
from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_lifting_g2 import FixedWakePolarSolver, solve_multi
from panel.trefftz_energy_exact import exact_trefftz_piecewise_linear
from tools.concept_sweep import ANGLES, FREE_ANGLES, configuration_meshes, tail_pressure, tapered_wing
from tools.design_library import DESIGNS, design_mesh
from tools.euler_span_efficiency import ideal_parallel_drag, planform
from tools.web import benchmarks as wb
from tools.web.compute_devices import device_metadata

ROOT = Path(__file__).resolve().parents[1]
OUT_DESIGN = ROOT / "verification" / "concept_sweep" / "design_convergence.json"
OUT_FIELDS = ROOT / "verification" / "concept_sweep" / "benchmark_fields.npz"
DESIGN_ANGLES = [-5, -2, 0, 2, 4, 6, 8, 12, 16, 20]
CHECK_ANGLES = [0, 4, 8, 12, 16]


def _trefftz_sum(state: dict, reference_area: float) -> float | None:
    if not state.get("group_results"):
        return None
    total = 0.0
    for g in state["group_results"]:
        y = np.asarray(g["gamma_y"], float)
        if y.ndim != 1 or len(y) < 3 or not np.all(np.diff(y) > 1e-12):
            return None
        total += float(
            exact_trefftz_piecewise_linear(
                y, [0.0, *g["gamma"], 0.0], U=1.0, density=1.0, reference_area=reference_area
            )["CDi_ideal"]
        )
    return float(total)


def _edge_stats(mesh) -> dict[str, float]:
    tri = np.asarray(mesh.xyz, float)[np.asarray(mesh.faces, int)]
    e = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).ravel()
    return dict(
        edge_min=float(e.min()),
        edge_median=float(np.median(e)),
        edge_p95=float(np.percentile(e, 95)),
    )


def _pack_wake(model) -> tuple[np.ndarray, np.ndarray]:
    if not model.groups:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    pts = []
    faces = []
    offset = len(model.xyz)
    for g in model.groups:
        pts.append(np.asarray(g.wake_xyz, dtype=np.float32))
        faces.append(np.asarray(g.wake_faces, dtype=np.int32) + offset)
        offset += len(g.wake_xyz)
    return np.vstack(pts), np.vstack(faces)


def _save_field(store: dict[str, np.ndarray], prefix: str, model, state: dict, *, wall: bool = False, extra: dict | None = None):
    store[f"{prefix}__cp"] = np.asarray(state["cp"], dtype=np.float32)
    w_xyz, w_faces = _pack_wake(model)
    store[f"{prefix}__wake_xyz"] = w_xyz
    store[f"{prefix}__wake_faces"] = w_faces
    if wall:
        store[f"{prefix}__wall_xyz"] = np.asarray(model.xyz, dtype=np.float32)
        store[f"{prefix}__wall_faces"] = np.asarray(model.faces, dtype=np.int32)
    if extra:
        for k, v in extra.items():
            store[f"{prefix}__{k}"] = v


def build_design_library_suite(device: str, store: dict[str, np.ndarray]) -> dict:
    """Run screen/design/check mesh convergence + polars + Cp for all 6 design geometries."""
    tiers = ("screen", "design", "check")
    out_cases = {}
    for name in DESIGNS:
        t0_case = time.perf_counter()
        tier_rows = []
        polars = {}
        for tier in tiers:
            cfg = PRESETS[tier]
            mesh = design_mesh(name, config=tier, wake_panels=1)
            estats = _edge_stats(mesh)
            t0 = time.perf_counter()
            model, state, receipt = solve_active_wakes(mesh, 4.0, kutta="pressure", assembly_device=device)
            dt = time.perf_counter() - t0
            cdi = _trefftz_sum(state, float(model.reference_area))
            wake_panels = int(sum(len(g.wake_faces) for g in model.groups))
            span_m = float(model.xyz[:, 1].max() - model.xyz[:, 1].min())
            span_eff = float(state["CL_gamma"] ** 2 * model.reference_area / (math.pi * span_m * span_m * cdi)) if (cdi is not None and cdi > 0) else None
            _save_field(store, f"design_{name}__{tier}", model, state)
            row = dict(
                tier=tier,
                grid_label=f"{cfg.chord}x{cfg.span} (body {cfg.half_body})",
                size_label=f"{cfg.chord}×{cfg.span} · h̄={estats['edge_median']:.3f}m",
                panels=int(len(model.faces)),
                wake_panels=wake_panels,
                sheets=int(len(model.groups)),
                vertices=int(len(model.xyz)),
                **estats,
                alpha=4.0,
                CL=float(state["CL"]),
                CL_gamma=float(state["CL_gamma"]),
                CDi=cdi,
                CD_pressure=float(state["CD_pressure"]),
                CM_y=float(state["CM_y"]),
                span_efficiency=span_eff,
                residual=float(state["wall_dual_rms"]),
                unknowns=int(len(state["mu"]) + len(state["gamma"])),
                seconds=float(dt),
                drag_guidance=fixed_wake_drag_guidance(panels=len(model.faces), tier=tier),
                success=bool(state["nonlinear"]["success"]),
                group_rows=[
                    dict(
                        group=g["name"],
                        CL_pressure=None if g.get("CL_pressure") is None else float(g["CL_pressure"]),
                        CL_gamma=float(g["CL_gamma"]),
                        wake_activity=g["wake_activity"],
                    )
                    for g in state["group_results"]
                ],
            )
            tier_rows.append(row)

            # Sweep polar on active wake model for compare view
            angles = CHECK_ANGLES if tier == "check" else DESIGN_ANGLES
            solver = FixedWakePolarSolver(model, kutta="pressure", symmetry=True, assembly_device=device)
            p_rows = []
            for a in angles:
                st = solver.solve(a)
                p_cdi = _trefftz_sum(st, float(model.reference_area))
                p_rows.append(
                    dict(
                        alpha=float(a),
                        CL=float(st["CL"]),
                        CL_gamma=float(st["CL_gamma"]),
                        CDi=p_cdi,
                        CD_pressure=float(st["CD_pressure"]),
                        CM_y=float(st["CM_y"]),
                        resolved=bool(st["nonlinear"]["success"]),
                    )
                )
            polars[tier] = p_rows

        tiers_free = []
        if name != "downstream_body":
            extra_kw = dict(bridge_width=1.5) if name == "crm" else {}
            for tier in tiers:
                cfg = PRESETS[tier]
                mesh_fw = design_mesh(name, config=tier, wake_panels=4, wake_chords=4.0)
                estats_fw = _edge_stats(mesh_fw)
                fres = solve_filament_free_wake(
                    mesh_fw, 4.0, iterations=20, relaxation=0.5, initial_alpha=0.0,
                    stop_at_engineering=True, intersection_guard=True,
                    core_radius=0.035, diffusion=0.04, assembly_device=device,
                    **extra_kw,
                )
                fmodel = fres["mesh"]
                fst = fres["state"]
                _save_field(store, f"design_{name}__free__{tier}", fmodel, fst)
                tiers_free.append(
                    dict(
                        tier=tier,
                        grid_label=f"{cfg.chord}x{cfg.span} (body {cfg.half_body})",
                        size_label=f"{cfg.chord}×{cfg.span} · h̄={estats_fw['edge_median']:.3f}m",
                        panels=int(len(fmodel.faces)),
                        wake_panels=int(sum(len(g.wake_faces) for g in fmodel.groups)),
                        sheets=int(len(fmodel.groups)),
                        vertices=int(len(fmodel.xyz)),
                        **estats_fw,
                        alpha=4.0,
                        CL=float(fst["CL"]),
                        CL_gamma=float(fst["CL_gamma"]),
                        CD_pressure=float(fst["CD_pressure"]),
                        CM_y=float(fst["CM_y"]),
                        residual=float(fst["wall_dual_rms"]),
                        unknowns=int(len(fst["mu"]) + len(fst["gamma"])),
                        seconds=float(fres["seconds"]),
                        iterations=int(fres["iterations"]),
                        converged=bool(fres["converged"]),
                        status=str(fres["status"]),
                    )
                )
            finest_f = tiers_free[-1]
            for r in tiers_free:
                r["CL_rel_vs_check"] = float(r["CL"] / finest_f["CL"] - 1.0)
                r["CDp_rel_vs_check"] = float(r["CD_pressure"] / finest_f["CD_pressure"] - 1.0) if finest_f["CD_pressure"] else None

        finest = tier_rows[-1]
        for r in tier_rows:
            r["CL_rel_vs_check"] = float(r["CL"] / finest["CL"] - 1.0)
            r["CDi_rel_vs_check"] = float(r["CDi"] / finest["CDi"] - 1.0) if (r["CDi"] is not None and finest["CDi"]) else None
            r["CDp_rel_vs_check"] = float(r["CD_pressure"] / finest["CD_pressure"] - 1.0) if finest["CD_pressure"] else None
        out_cases[name] = dict(
            name=name,
            alpha_deg=4.0,
            tiers=tier_rows,
            tiers_free=tiers_free or None,
            polars=polars,
            total_seconds=float(time.perf_counter() - t0_case),
        )
        cdi_str = f"{finest['CDi']:.5f}" if finest["CDi"] is not None else "n/a"
        free_note = f" | free check CL={tiers_free[-1]['CL']:.4f} conv={tiers_free[-1]['converged']}" if tiers_free else ""
        print(
            f"[Design {name:16s}] screen={tier_rows[0]['panels']}f CL={tier_rows[0]['CL']:.4f} -> "
            f"check={finest['panels']}f CL={finest['CL']:.4f} CDi={cdi_str} CDp={finest['CD_pressure']:.5f}{free_note} ({out_cases[name]['total_seconds']:.1f}s)",
            flush=True,
        )
    return dict(schema="dpanel.design_convergence.v1", **device_metadata(device), cases=out_cases)


def build_euler_fields(device: str, store: dict[str, np.ndarray]) -> dict:
    """Solve all Schirra & Watmuff Euler grids to attach complete Cp + stats."""
    euler_meta = {}

    # Schirra & Watmuff (2013) single & biplane cases across all 3 grids at M=0.20
    ref_e = json.loads(wb.EULER_EFF_REF.read_text(encoding="utf-8"))
    mach_e = float(ref_e["mach"])
    alpha_e = float(ref_e["alpha_deg"])
    for bench_id, case in (
        ("euler_ellipse", "ellipse"),
        ("euler_crescent", "crescent"),
        ("euler_ellipse_double", "ellipse-double"),
        ("euler_crescent_double", "crescent-double"),
    ):
        rows = []
        ref_val = float(ref_e["e_farfield"][case])
        for nc, ns in ref_e["grids_chord_span"]:
            mesh, heights, _ = planform(ref_e, case, nc, ns)
            estats = _edge_stats(mesh)
            t0 = time.perf_counter()
            st = solve_multi(mesh, alpha_e, kutta="pressure", assembly_device=device, mach=mach_e)
            dt = time.perf_counter() - t0
            cdi = ideal_parallel_drag(st["group_results"], heights, mesh.reference_area)
            e_val = float(st["CL_gamma"] ** 2 * mesh.reference_area / (math.pi * ref_e["span_m"] ** 2 * cdi))
            _save_field(store, f"{bench_id}__{nc}x{ns}", mesh, st)
            rows.append(
                dict(
                    tag=f"{nc}x{ns}",
                    size_label=f"{nc}×{ns} · h̄={estats['edge_median']:.3f}m",
                    panels=int(len(mesh.faces)),
                    wake_panels=int(sum(len(g.wake_faces) for g in mesh.groups)),
                    CL=float(st["CL"]),
                    CL_gamma=float(st["CL_gamma"]),
                    CDi=float(cdi),
                    CD_pressure=float(st["CD_pressure"]),
                    CM_y=float(st["CM_y"]),
                    span_efficiency=e_val,
                    e_err_pct=100.0 * (e_val / ref_val - 1.0),
                    residual=float(st["wall_dual_rms"]),
                    unknowns=int(len(st["mu"]) + len(st["gamma"])),
                    seconds=float(dt),
                    **estats,
                )
            )
        euler_meta[bench_id] = rows
        print(f"[Euler {bench_id:21s}] 3 grids M={mach_e} solved, finest e={rows[-1]['span_efficiency']:.4f}", flush=True)
    return euler_meta


def build_vspaero_fields(device: str, store: dict[str, np.ndarray]):
    """Compute M=0.5 Cp & wake fields for VSPAERO matched wings across alpha in {0, 2, 4, 6}."""
    alphas = [0.0, 2.0, 4.0, 6.0]
    for bench_id in ("vspaero_rect", "vspaero_elliptic", "vspaero_swept30"):
        mesh, _ = wb.build_benchmark_mesh(bench_id, None)
        if bench_id in ("vspaero_rect", "vspaero_swept30"):
            for a in alphas:
                fres = solve_filament_free_wake(
                    mesh, float(a), mach=0.5, iterations=20, relaxation=0.5,
                    stop_at_engineering=True, intersection_guard=True, assembly_device=device,
                )
                _save_field(store, f"{bench_id}__a{int(a)}", fres["mesh"], fres["state"])
            print(f"[VSPAERO {bench_id:15s}] M=0.5 free-wake Cp + wake captured for {alphas}", flush=True)
        else:
            solver = FixedWakePolarSolver(mesh, kutta="pressure", assembly_device=device, mach=0.5)
            for a in alphas:
                st = solver.solve(a)
                _save_field(store, f"{bench_id}__a{int(a)}", mesh, st)
            print(f"[VSPAERO {bench_id:15s}] M=0.5 fixed-wake Cp captured for {alphas}", flush=True)


def build_tier_taper10_fields(device: str, store: dict[str, np.ndarray]) -> list[dict]:
    tiers_meta = []
    for tier in ("screen", "design", "check"):
        cfg = PRESETS[tier]
        mesh = tapered_wing(cfg)
        estats = _edge_stats(mesh)
        model, state, _ = solve_active_wakes(mesh, 4.0, kutta="pressure", assembly_device=device)
        _save_field(store, f"tier_taper10__{tier}", model, state)
        tiers_meta.append(
            dict(
                tier=tier,
                size_label=f"{cfg.chord}×{cfg.span} · h̄={estats['edge_median']:.3f}m",
                panels=int(len(model.faces)),
                wake_panels=int(sum(len(g.wake_faces) for g in model.groups)),
                residual=float(state["wall_dual_rms"]),
                unknowns=int(len(state["mu"]) + len(state["gamma"])),
                span_efficiency=None,
                **estats,
            )
        )
    print("[Tier taper10] screen/design/check Cp captured", flush=True)
    return tiers_meta


def build_amr_fields(device: str, store: dict[str, np.ndarray]):
    """Capture finest adjoint free-filament AMR mesh, Cp, and refined flags for amr_taper10 and amr_tandem."""
    for bench_id, mesh_fn, wake_mode, w_rows in (
        ("amr_taper10", lambda: tapered_wing(PRESETS["screen"]), "free_filament", 2),
        ("amr_tandem", lambda: dict(configuration_meshes(engineering=True))["tandem"], "free_filament", 2),
    ):
        base = mesh_fn()
        kwargs = dict(wake_mode=wake_mode, rounds=2, wall_growth=0.20, wake_insert_rows=w_rows, objective="CD_pressure",
                      device=device, strategy="adjoint")
        if wake_mode != "fixed":
            kwargs.update(initial_alpha=0.0, core_radius=0.035, diffusion=0.04, relaxation=0.5, iterations=20)
        val = adaptive_solve(base, 8.0, **kwargs)
        model = val["mesh"]
        st = val["state"]
        refined = (model.faces >= len(base.xyz)).any(axis=1)
        refined_wake = []
        for g in base.groups:
            width = 2 * (len(g.wake_attachment_nodes) - 1)
            flags = [False] * (len(g.wake_faces) // width)
            for lvl in val["levels"]:
                for index in sorted(lvl.get("insertions", {}).get(g.name, []), reverse=True):
                    flags[index:index + 1] = [True, True]
            refined_wake.extend(flag for flag in flags for _ in range(width))
        _save_field(
            store,
            bench_id,
            model,
            st,
            wall=True,
            extra=dict(
                refined=np.asarray(refined, dtype=bool),
                refined_wake=np.asarray(refined_wake, dtype=bool),
            ),
        )
        print(f"[AMR {bench_id:12s}] faces={len(model.faces)} wake={sum(len(g.wake_faces) for g in model.groups)} CL={st['CL']:.4f}", flush=True)


def build_engineering_fields(device: str, store: dict[str, np.ndarray]):
    """Capture Cp and deformed filament wake vertices across all 8 angles for eng_* benchmarks."""
    cfg_meshes = dict(configuration_meshes(engineering=True))
    models = dict(
        eng_tandem=cfg_meshes["tandem"],
        eng_swept30=cfg_meshes["swept30"],
        eng_canard=cfg_meshes["canard"],
        eng_crm_design=design_mesh("crm", config="design", wake_panels=4, wake_chords=4.0),
        eng_taper10=tapered_wing(PRESETS["design"]),
    )
    for bench_id, mesh in models.items():
        t0 = time.perf_counter()
        settings = dict(initial_alpha=0.0, bridge_width=1.5) if bench_id == "eng_crm_design" else ({
            "initial_alpha": 0.0} if bench_id == "eng_tandem" else {})
        for a in FREE_ANGLES:
            res = solve_filament_free_wake(
                mesh,
                float(a),
                relaxation=0.5,
                iterations=20,
                assembly_device=device,
                stop_at_engineering=True,
                intersection_guard=True,
                core_radius=0.035,
                diffusion=0.04,
                **settings,
            )
            fmodel = res["mesh"]
            st = res["state"]
            _save_field(store, f"{bench_id}__a{int(a)}", fmodel, st)
        print(f"[Eng {bench_id:14s}] all {len(FREE_ANGLES)} angles Cp + wake captured ({time.perf_counter()-t0:.1f}s)", flush=True)


def build_prop_fields(device: str, store: dict[str, np.ndarray]):
    """Capture 3D wall Cp + wake arrays for P2-Prop VSPAERO and TU Delft PROWIM benchmarks."""
    from panel.actuator_disk import coerce_disks

    cases = [
        ("prop_vspaero_tractor", [0.0, 4.0, 8.0], False),
        ("prop_prowim_conv", [-4.0, 0.0, 2.0, 4.0, 6.0, 8.0], True),
        ("prop_prowim_tip", [-4.0, 0.0, 2.0, 4.0, 6.0, 8.0], True),
    ]
    from panel.neural import preferred_solve_device
    solve_dev = preferred_solve_device(device)
    for bench_id, alphas, is_free in cases:
        t0 = time.perf_counter()
        mesh, meta = wb.build_benchmark_mesh(bench_id, None)
        disks = coerce_disks(meta.get("default_disks") or ())
        if is_free:
            for a in alphas:
                fres = solve_filament_free_wake(
                    mesh, float(a), iterations=20, relaxation=0.4,
                    stop_at_engineering=True, intersection_guard=True,
                    assembly_device=device, solve_device=solve_dev, disks=disks,
                )
                _save_field(store, f"{bench_id}__a{int(round(a))}", fres["mesh"], fres["state"])
        else:
            polar = FixedWakePolarSolver(mesh, symmetry=bool(mesh.symmetry), kutta="pressure",
                                         assembly_device=device, device=device)
            for a in alphas:
                st = polar.solve(float(a), disks=disks)
                _save_field(store, f"{bench_id}__a{int(round(a))}", mesh, st)
        print(f"[Prop {bench_id:20s}] {len(alphas)} angles {'free' if is_free else 'fixed'} Cp captured ({time.perf_counter()-t0:.1f}s)", flush=True)


def build_euler_round_fields(device: str, store: dict[str, np.ndarray]):
    """Run & capture 3D Cp + wake arrays for the 4 Chao & van Dam rounded-tip-cap variants."""
    from tools.euler_tapered_wing import run_round_cap_study

    ref = json.loads(wb.EULER_TAPER_REF.read_text(encoding="utf-8"))
    out_path = wb.EULER_TAPER_ROUND_RES
    t0 = time.perf_counter()
    payload = run_round_cap_study(
        ref, device, cap_panels=6,
        field_callback=lambda prefix, model, st: _save_field(store, prefix, model, st),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Euler round_cap] 4 variants x 3 grids captured in {time.perf_counter() - t0:.1f}s -> {out_path.relative_to(ROOT)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only-prop", action="store_true",
                        help="Only build/update P2-Prop fields in existing benchmark_fields.npz.")
    parser.add_argument("--only-euler-round", action="store_true",
                        help="Only build/update Chao & van Dam rounded-tip-cap fields in benchmark_fields.npz.")
    args = parser.parse_args(argv)

    torch.set_num_threads(4)
    t_start = time.perf_counter()
    if args.only_prop or args.only_euler_round:
        store: dict[str, np.ndarray] = {}
        if OUT_FIELDS.is_file():
            with np.load(OUT_FIELDS, allow_pickle=False) as prev:
                store = {k: prev[k] for k in prev.files}
        if args.only_prop:
            build_prop_fields(args.device, store)
        if args.only_euler_round:
            build_euler_round_fields(args.device, store)
        OUT_FIELDS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT_FIELDS, **store)
        dt = time.perf_counter() - t_start
        print(f"Updated fields in {dt:.1f}s -> {OUT_FIELDS.relative_to(ROOT)} ({OUT_FIELDS.stat().st_size/1024:.1f} KB)", flush=True)
        return

    store = {}
    design_doc = build_design_library_suite(args.device, store)
    euler_meta = build_euler_fields(args.device, store)
    build_euler_round_fields(args.device, store)
    build_vspaero_fields(args.device, store)
    tier_meta = build_tier_taper10_fields(args.device, store)
    build_amr_fields(args.device, store)
    build_engineering_fields(args.device, store)
    build_prop_fields(args.device, store)

    from panel.neural import load_dpanel_solver_config
    scfg = load_dpanel_solver_config()
    design_doc["dpanel_solver_fp"] = scfg.fingerprint()
    design_doc["solver_version"] = scfg.solver_code_version
    design_doc["euler_meta"] = euler_meta
    design_doc["tier_taper10_meta"] = tier_meta
    OUT_DESIGN.parent.mkdir(parents=True, exist_ok=True)
    OUT_DESIGN.write_text(json.dumps(design_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_FIELDS, **store)
    dt = time.perf_counter() - t_start
    print(
        f"Done in {dt:.1f}s -> {OUT_DESIGN.relative_to(ROOT)} ({OUT_DESIGN.stat().st_size/1024:.1f} KB), "
        f"{OUT_FIELDS.relative_to(ROOT)} ({OUT_FIELDS.stat().st_size/1024:.1f} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
