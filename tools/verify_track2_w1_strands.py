"""Paired multi-geometry benchmark for Track 2 ``w1_strands`` + Uhlman BIE Cp recovery.

Compares three modes on the exact same wall mesh and trailing-edge partition:
  1. ``fixed_w1``        — Track 1 fixed wake (``soft_core_w1``) reference baseline
  2. ``free_full_sheet`` — Track 2 legacy filament/sheet free wake (``near_wake_mode="full_sheet"``)
  3. ``free_w1_strands`` — Track 2 1-row W1 collar + independent 1D strands + Uhlman Cp recovery

Suites:
  - Suite A (7 parametric concept designs from ``tools/design_library.py``, ``config="screen"``):
    ``bwb``, ``crm``, ``twin_tail``, ``joined_wing``, ``box_wing``,
    ``downstream_body_clear`` (h=0.28), ``downstream_body_impinge`` (h=0.12).
  - Suite B (all 13 ``freeAss`` multi-component aircraft from ``cases/freeass_showcase/*.json``).

Usage:
    python -B -m tools.verify_track2_w1_strands --only canard_layout --alphas 6
    python -B -m tools.verify_track2_w1_strands --workers 4 --out runs/verification/track2_w1_strands_multigeom.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SHOWCASE_DIR = ROOT / "cases" / "freeass_showcase"
DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 6.0, 12.0)

CONCEPT_NAMES: tuple[str, ...] = (
    "bwb",
    "crm",
    "twin_tail",
    "joined_wing",
    "box_wing",
    "downstream_body_clear",
    "downstream_body_impinge",
)


def _mesh_freeass_worker(path_str: str) -> dict[str, Any]:
    """Build positive-y half-model wall mesh in an isolated CPU worker."""
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal

    p = Path(path_str)
    spec = json.loads(p.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    xyz, faces, meta = mesh_geometry_universal(
        freeass_spec_to_geometry3d(spec), half_model=True, return_meta=True
    )
    return {
        "name": p.stem,
        "suite": "suite_b_freeass",
        "family": spec.get("family", p.stem),
        "xyz": np.asarray(xyz, dtype=np.float64),
        "faces": np.asarray(faces, dtype=np.int64),
        "comp_id": None if meta.get("face_component_id") is None else np.asarray(meta["face_component_id"], dtype=np.int64),
        "reference_area": float(spec["reference_area"]),
        "reference_chord": float(spec["reference_chord"]),
        "reference_point": [float(v) for v in spec["reference_point"]],
        "mesh_seconds": round(time.perf_counter() - t0, 3),
    }


def _build_concept_mesh(name: str, scfg) -> tuple[Any, float]:
    from panel.automatic_wake import candidate_mesh
    from panel.loft_mesh import PRESETS, mirror_parts
    from panel.p1_wake_collision_w1 import prepare_w1_fixed_wake
    from tools.design_library import _downstream_body, design_mesh

    t0 = time.perf_counter()
    if name == "downstream_body_clear":
        raw = design_mesh("downstream_body", config="screen", wake_panels=8, wake_chords=6.0)
    elif name == "downstream_body_impinge":
        cfg = PRESETS["screen"]
        raw = candidate_mesh(
            *mirror_parts(_downstream_body(cfg, height=0.12)),
            reference_area=4.0,
            reference_chord=1.0,
            wake_panels=8,
            wake_chords=6.0,
            wake_collision_mode="soft_core_w1",
        )
    else:
        raw = design_mesh(name, config="screen", wake_panels=8, wake_chords=6.0)
    cm = raw if getattr(raw, "w1_partition", None) is not None else prepare_w1_fixed_wake(raw)
    _ = scfg
    return cm, round(time.perf_counter() - t0, 3)


def _collar_reference(cm) -> list[np.ndarray]:
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_wake_collision_w1 import extrude_w1_collar_strands

    ext = extrude_w1_collar_strands(cm)
    return [g.wake_xyz[structured_wake(g)[:2]].copy() for g in ext.groups]


def _extract_group_cl(state: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for gr in state.get("group_results") or ():
        if "CL_pressure" in gr and gr["CL_pressure"] is not None:
            out[str(gr["name"])] = float(gr["CL_pressure"])
    return out


def _run_mode(
    cm,
    alpha: float,
    mode: str,
    *,
    scfg,
    op_cache: dict[str, Any],
    assembly_device: str,
    solve_device: str,
    collar_ref: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    from panel.neural import panel_state_acceptance, solve_exact_panel_outlet
    from panel.p1_filament_free_wake import structured_wake
    from tools.web.wake_display import extract_wake_display_overlay

    t0 = time.perf_counter()
    try:
        if mode == "fixed_w1":
            fcm, st, _, out = solve_exact_panel_outlet(
                cm,
                float(alpha),
                wake_mode="fixed",
                assembly_device=assembly_device,
                solve_device=solve_device,
                operator_cache=op_cache,
                solver_config=scfg,
            )
            ok, status, _ = panel_state_acceptance(st, "fixed")
        elif mode == "free_full_sheet":
            fcm, st, _, out = solve_exact_panel_outlet(
                cm,
                float(alpha),
                wake_mode="free_filament",
                near_wake_mode="full_sheet",
                compute_l2_diagnostics=False,
                assembly_device=assembly_device,
                solve_device=solve_device,
                operator_cache=op_cache,
                solver_config=scfg,
            )
            ok, status, _ = panel_state_acceptance(st, "free_filament")
        elif mode == "free_w1_strands":
            fcm, st, _, out = solve_exact_panel_outlet(
                cm,
                float(alpha),
                wake_mode="free_filament",
                near_wake_mode="w1_strands",
                compute_l2_diagnostics=False,
                assembly_device=assembly_device,
                solve_device=solve_device,
                operator_cache=op_cache,
                solver_config=scfg,
            )
            ok, status, _ = panel_state_acceptance(st, "free_filament")
        else:
            raise ValueError(f"Unknown mode {mode!r}")

        cp_t = out.cp.detach().cpu().numpy().reshape(-1)
        cp_finite = bool(np.isfinite(cp_t).all())
        dt = time.perf_counter() - t0
        rec: dict[str, Any] = {
            "mode": mode,
            "alpha": float(alpha),
            "l1_converged": bool(ok and cp_finite),
            "cp_finite": cp_finite,
            "status": str(status),
            "seconds": round(dt, 3),
            "CL": float(st["CL"]),
            "CL_gamma": float(st["CL_gamma"]) if st.get("CL_gamma") is not None else None,
            "CD_pressure": float(st["CD_pressure"]),
            "CM_y": float(st["CM_y"]),
            "min_cp": float(np.nanmin(cp_t)) if len(cp_t) else None,
            "max_cp": float(np.nanmax(cp_t)) if len(cp_t) else None,
            "group_CL": _extract_group_cl(st),
        }
        if mode != "fixed_w1":
            hist = st.get("history") or []
            h_last = hist[-1] if hist else {}
            step_val = h_last.get("step_rms")
            if step_val is None and len(hist) >= 2:
                step_val = hist[-2].get("step_rms")
            eng = h_last.get("engineering_checks") or {}
            failed = [k for k, v in eng.items() if not v]
            rec.update(
                {
                    "iterations": int(st.get("free_wake_iterations", max(len(hist) - 1, 0))),
                    "failed_checks": failed,
                    "map_rms": float(h_last["map_rms"]) if "map_rms" in h_last else None,
                    "step_rms": None if step_val is None else float(step_val),
                    "raw_map_residual": float(h_last["raw_map_residual"]) if "raw_map_residual" in h_last else None,
                    "wall_avoidance_hits": int(h_last.get("wall_avoidance_hits", 0)),
                    "backtracking_factor": float(h_last.get("backtracking_factor", 1.0)),
                    "first_wall_contact": st.get("first_wall_contact"),
                    "near_wake_split": st.get("near_wake_split"),
                    "uhlman_dcp_max": float(st.get("uhlman_dcp_max", 0.0)),
                }
            )
            if mode == "free_w1_strands":
                from panel.p1_wake_collision_w1 import active_wake_strand_mask
                drift = 0.0
                if collar_ref is not None and len(collar_ref) == len(fcm.groups):
                    for g_out, ref01 in zip(fcm.groups, collar_ref):
                        gr = structured_wake(g_out)
                        drift = max(drift, float(np.max(np.abs(g_out.wake_xyz[gr[:2]] - ref01))))
                ov = extract_wake_display_overlay(fcm, is_fixed=False)
                expected_tris = sum(2 * (structured_wake(g).shape[1] - 1) for g in fcm.groups)
                expected_strands = sum(
                    int(active_wake_strand_mask(g, structured_wake(g).shape[1]).sum()) for g in fcm.groups
                )
                rec["max_collar_drift"] = drift
                rec["overlay_wake_faces"] = int(len(ov.get("wake_faces", ())))
                rec["overlay_expected_collar_faces"] = int(expected_tris)
                rec["overlay_wake_strands"] = int(len(ov.get("wake_strands", ())))
                rec["overlay_expected_strands"] = int(expected_strands)
                rec["overlay_ok"] = bool(
                    len(ov.get("wake_faces", ())) <= expected_tris
                    and len(ov.get("wake_strands", ())) > 0
                )
                rec["overlay_pos_y_expected"] = int(expected_strands)
        return rec
    except Exception as exc:
        return {
            "mode": mode,
            "alpha": float(alpha),
            "l1_converged": False,
            "cp_finite": False,
            "status": f"error:{type(exc).__name__}",
            "error": str(exc),
            "failed_checks": ["exception"],
            "seconds": round(time.perf_counter() - t0, 3),
        }


def _summarize_group(geom_docs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    cases = [c for g in geom_docs for c in g["cases"]]
    n_tot = len(cases)
    if n_tot == 0:
        return {"label": label, "n_geoms": 0, "n_cases": 0}
    out: dict[str, Any] = {"label": label, "n_geoms": len(geom_docs), "n_cases": n_tot}
    for mode in ("fixed_w1", "free_full_sheet", "free_w1_strands"):
        m_rows = [c[mode] for c in cases]
        conv = [r for r in m_rows if r.get("l1_converged")]
        dts = [float(r["seconds"]) for r in m_rows if r.get("seconds") is not None]
        fails = Counter(fk for r in m_rows if not r.get("l1_converged") for fk in (r.get("failed_checks") or [r.get("status", "unknown")]))
        mono_ok = 0
        mono_tot = 0
        for g in geom_docs:
            g_rows = [c[mode] for c in g["cases"] if c[mode].get("CL") is not None]
            if len(g_rows) >= 2:
                g_rows.sort(key=lambda x: x["alpha"])
                mono_tot += 1
                if all(g_rows[i + 1]["CL"] > g_rows[i]["CL"] for i in range(len(g_rows) - 1)):
                    mono_ok += 1
        md: dict[str, Any] = {
            "converged": len(conv),
            "total": n_tot,
            "rate": round(len(conv) / n_tot, 4),
            "median_seconds": round(float(np.median(dts)), 3) if dts else None,
            "total_seconds": round(float(np.sum(dts)), 3) if dts else None,
            "monotonic_geoms": mono_ok,
            "monotonic_total": mono_tot,
            "failed_check_counts": dict(fails),
        }
        if mode == "free_w1_strands":
            drifts = [r["max_collar_drift"] for r in m_rows if r.get("max_collar_drift") is not None]
            uhls = [r["uhlman_dcp_max"] for r in m_rows if r.get("uhlman_dcp_max") is not None]
            md["max_collar_drift"] = float(max(drifts)) if drifts else None
            md["median_uhlman_dcp_max"] = float(np.median(uhls)) if uhls else None
            md["max_uhlman_dcp_max"] = float(max(uhls)) if uhls else None
            md["overlay_ok"] = sum(1 for r in m_rows if r.get("overlay_ok"))
        out[mode] = md

    cl_diffs_sheet = [
        abs(c["free_w1_strands"]["CL"] - c["free_full_sheet"]["CL"])
        for c in cases
        if c["free_w1_strands"].get("l1_converged") and c["free_full_sheet"].get("l1_converged")
    ]
    cl_diffs_fix = [
        abs(c["free_w1_strands"]["CL"] - c["fixed_w1"]["CL"])
        for c in cases
        if c["free_w1_strands"].get("l1_converged") and c["fixed_w1"].get("l1_converged")
    ]
    out["paired_CL_mae_w1s_vs_full_sheet"] = round(float(np.mean(cl_diffs_sheet)), 5) if cl_diffs_sheet else None
    out["paired_CL_mae_w1s_vs_fixed_w1"] = round(float(np.mean(cl_diffs_fix)), 5) if cl_diffs_fix else None
    out["paired_both_free_conv"] = len(cl_diffs_sheet)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired multi-geometry Track 2 w1_strands vs full_sheet benchmark.")
    parser.add_argument("--only", type=str, default=None, help="Case-insensitive substring filter on geometry name.")
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers for freeAss universal meshing.")
    parser.add_argument("--assembly-device", type=str, default="cuda")
    parser.add_argument("--solve-device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "verification" / "track2_w1_strands_multigeom.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    from panel.neural import build_panel_mesh, load_dpanel_solver_config

    scfg = load_dpanel_solver_config()
    filt = None if not args.only else args.only.lower()

    concept_selected = [n for n in CONCEPT_NAMES if (filt is None or filt in n.lower())]
    freeass_paths = sorted(p for p in SHOWCASE_DIR.glob("*.json") if p.name != "manifest.json")
    freeass_selected = [p for p in freeass_paths if (filt is None or filt in p.stem.lower())]

    print(
        f"[verify_w1_strands] Selected {len(concept_selected)} concept + {len(freeass_selected)} freeAss "
        f"geometries x {len(args.alphas)} alphas={args.alphas} (asm={args.assembly_device}, solve={args.solve_device})",
        flush=True,
    )

    # Pre-mesh all selected freeAss geometries in parallel on CPU
    freeass_meshed: list[dict[str, Any]] = []
    if len(freeass_selected) == 1 or args.workers <= 1:
        for p in freeass_selected:
            freeass_meshed.append(_mesh_freeass_worker(str(p)))
    elif freeass_selected:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(int(args.workers), len(freeass_selected)), mp_context=ctx) as ex:
            freeass_meshed = list(ex.map(_mesh_freeass_worker, [str(p) for p in freeass_selected]))

    all_items: list[tuple[str, str, Any, float]] = []
    for name in concept_selected:
        cm, dt_m = _build_concept_mesh(name, scfg)
        all_items.append((name, "suite_a_concept", cm, dt_m))
    for item in freeass_meshed:
        cm = build_panel_mesh(
            item["xyz"],
            item["faces"],
            ref_area=item["reference_area"],
            ref_chord=item["reference_chord"],
            ref_point=tuple(item["reference_point"]),
            symmetry=True,
            solver_config=scfg,
            component_id=item["comp_id"],
        )
        all_items.append((item["name"], item["suite"], cm, item["mesh_seconds"]))

    geom_docs: list[dict[str, Any]] = []
    # Mesh Suite A concepts lazily and Suite B sequentially inside --workers 1 (or parallel when >1)
    for idx_g, (name, suite, cm, dt_m) in enumerate(all_items, start=1):
        n_groups = len(cm.groups)
        n_faces = len(cm.faces)
        collar_ref = _collar_reference(cm) if n_groups > 0 else []
        cache_fix: dict[str, Any] = {}
        cache_sheet: dict[str, Any] = {}
        cache_strands: dict[str, Any] = {}
        case_rows: list[dict[str, Any]] = []

        for alpha in args.alphas:
            r_fix = _run_mode(
                cm, alpha, "fixed_w1", scfg=scfg, op_cache=cache_fix,
                assembly_device=args.assembly_device, solve_device=args.solve_device,
            )
            r_sh = _run_mode(
                cm, alpha, "free_full_sheet", scfg=scfg, op_cache=cache_sheet,
                assembly_device=args.assembly_device, solve_device=args.solve_device,
            )
            r_ws = _run_mode(
                cm, alpha, "free_w1_strands", scfg=scfg, op_cache=cache_strands,
                assembly_device=args.assembly_device, solve_device=args.solve_device,
                collar_ref=collar_ref,
            )
            case_rows.append(
                {
                    "geom": name,
                    "suite": suite,
                    "n_groups": n_groups,
                    "alpha": float(alpha),
                    "fixed_w1": r_fix,
                    "free_full_sheet": r_sh,
                    "free_w1_strands": r_ws,
                }
            )
            print(
                f"  [{idx_g:02d}/{len(all_items):02d}] {name:24s} g={n_groups} a={alpha:4.1f} | "
                f"fix={'OK' if r_fix['l1_converged'] else 'NO'}({r_fix.get('CL', float('nan')):+.3f},{r_fix['seconds']:4.1f}s) | "
                f"sheet={'OK' if r_sh['l1_converged'] else 'NO'}({r_sh.get('CL', float('nan')):+.3f},{r_sh['seconds']:4.1f}s,{','.join(r_sh.get('failed_checks',()))}) | "
                f"w1s={'OK' if r_ws['l1_converged'] else 'NO'}({r_ws.get('CL', float('nan')):+.3f},{r_ws['seconds']:4.1f}s,uhl={r_ws.get('uhlman_dcp_max',0):.4f},{','.join(r_ws.get('failed_checks',()))})",
                flush=True,
            )

        geom_docs.append(
            {
                "name": name,
                "suite": suite,
                "n_faces": n_faces,
                "n_groups": n_groups,
                "mesh_seconds": dt_m,
                "cases": case_rows,
            }
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        partial_summary = {
            "overall": _summarize_group(geom_docs, "overall"),
            "suite_a_concept": _summarize_group([g for g in geom_docs if g["suite"] == "suite_a_concept"], "suite_a_concept"),
            "suite_b_freeass": _summarize_group([g for g in geom_docs if g["suite"] == "suite_b_freeass"], "suite_b_freeass"),
            "groups_1_2": _summarize_group([g for g in geom_docs if g["n_groups"] <= 2], "groups_1_2"),
            "groups_3_plus": _summarize_group([g for g in geom_docs if g["n_groups"] >= 3], "groups_3_plus"),
        }
        args.out.write_text(
            json.dumps(
                {
                    "schema": "dpanel_track2_w1_strands_multigeom_v1",
                    "elapsed_seconds": round(time.perf_counter() - t_start, 2),
                    "alphas": [float(a) for a in args.alphas],
                    "assembly_device": args.assembly_device,
                    "solve_device": args.solve_device,
                    "partial": True,
                    "completed_geoms": len(geom_docs),
                    "total_geoms": len(all_items),
                    "summary": partial_summary,
                    "geometries": geom_docs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    summary = {
        "overall": _summarize_group(geom_docs, "overall"),
        "suite_a_concept": _summarize_group([g for g in geom_docs if g["suite"] == "suite_a_concept"], "suite_a_concept"),
        "suite_b_freeass": _summarize_group([g for g in geom_docs if g["suite"] == "suite_b_freeass"], "suite_b_freeass"),
        "groups_1_2": _summarize_group([g for g in geom_docs if g["n_groups"] <= 2], "groups_1_2"),
        "groups_3_plus": _summarize_group([g for g in geom_docs if g["n_groups"] >= 3], "groups_3_plus"),
    }

    report = {
        "schema": "dpanel_track2_w1_strands_multigeom_v1",
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "alphas": [float(a) for a in args.alphas],
        "assembly_device": args.assembly_device,
        "solve_device": args.solve_device,
        "summary": summary,
        "geometries": geom_docs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[verify_w1_strands] Saved report -> {args.out} ({report['elapsed_seconds']}s)", flush=True)
    for k in ("overall", "suite_a_concept", "suite_b_freeass", "groups_1_2", "groups_3_plus"):
        s = summary[k]
        if s["n_cases"] == 0:
            continue
        fs = s["free_full_sheet"]
        ws = s["free_w1_strands"]
        print(
            f"  {k:16s} (n={s['n_cases']:2d}): "
            f"full_sheet={fs['converged']}/{fs['total']} ({100*fs['rate']:5.1f}%, med {fs['median_seconds']}s) | "
            f"w1_strands={ws['converged']}/{ws['total']} ({100*ws['rate']:5.1f}%, med {ws['median_seconds']}s, "
            f"drift={ws['max_collar_drift']:.1e}, uhl_med={ws['median_uhlman_dcp_max']:.4f}) | "
            f"paired_dCL={s['paired_CL_mae_w1s_vs_full_sheet']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
