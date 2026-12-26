#!/usr/bin/env python3
"""Standardized S-A RANS operations controller for deterministic & Neon-subagent execution.

Subcommands:
  status   Summarize manifest, mesh audits, solve completion, L1 convergence, and y+ buffer stats.
  sample   Generate freeAss-independent gap-filling positive-y geometries (.step + _dpanel_half.npz + manifest).
  mesh     Run STAR-CCM+ --mesh-only (5-deg wake, y+~1.0) and verify mesh audit JSONs.
  solve    Verify _meshed.sim exists and run STAR-CCM+ warm-start solve with --conv-tier.
  audit    Run 6-gate ingestion check (+ optional plot_yplus_audit.py) and print structured triage JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

DEFAULT_MANIFEST = SA_DIR / "manifest_100_cases.json"
DEFAULT_MESHES_DIR = SA_DIR / "meshes"
DEFAULT_RESULTS_DIR = SA_DIR / "results"


def _summarize_status(
    manifest_path: Path,
    meshes_dir: Path,
    results_dir: Path,
    *,
    fold: int = -1,
) -> dict[str, Any]:
    from ingest_to_dpanel import final_l1_passed
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = list(manifest.get("cases", []))
    if fold >= 0:
        cases = [c for c in cases if int(c.get("cv_fold", -1)) == int(fold)]
    geom_ids = sorted({str(c["geom_id"]) for c in cases})

    meshed = []
    mesh_missing = []
    for gid in geom_ids:
        sim_p = meshes_dir / gid / f"{gid}_meshed.sim"
        aud_p = meshes_dir / gid / f"{gid}_mesh_audit.json"
        if sim_p.is_file() and aud_p.is_file():
            aud = json.loads(aud_p.read_text(encoding="utf-8"))
            meshed.append({
                "geom_id": gid,
                "volume_cell_count": int(aud.get("volume_cell_count", 0)),
                "wake_spread_deg": float(aud.get("wake_spread_deg", 0.0)),
                "symmetry_mean_abs_ny": float(aud.get("symmetry_mean_abs_ny", 0.0)),
            })
        else:
            mesh_missing.append(gid)

    solved = []
    pending = []
    l1_ok = 0
    buf_ok = 0
    max_buf = None
    for c in cases:
        cid = str(c["case_id"])
        lp = results_dir / cid / f"{cid}_loads.json"
        wp = results_dir / cid / f"{cid}_wall_surface.csv"
        if lp.is_file() and wp.is_file():
            doc = json.loads(lp.read_text(encoding="utf-8"))
            conv = doc.get("convergence", {})
            diag = doc.get("diagnostics", {})
            is_l1 = final_l1_passed(conv)
            l1_ok += int(is_l1)
            raw = diag.get("area_frac_buffer_3_to_30")
            buf_f = float(raw) if raw is not None and 0 <= float(raw) <= 1 else None
            if buf_f is not None:
                buf_ok += int(buf_f <= 0.05)
                max_buf = max(max_buf or 0.0, buf_f)
            solved.append({
                "case_id": cid,
                "geom_id": str(c["geom_id"]),
                "alpha_deg": float(c["alpha_deg"]),
                "convergence_tier": str(conv.get("convergence_tier", "legacy_precision")),
                "converged_l1": is_l1,
                "aoa_sweep_iters": int(conv.get("aoa_sweep_iters", conv.get("iterations", 0))),
                "mean_yplus": float(diag.get("mean_yplus", 0.0)),
                "buffer_3_30_area_frac": buf_f,
            })
        else:
            pending.append(cid)

    failed_file = results_dir / "failed_cases.json"
    failures = json.loads(failed_file.read_text(encoding="utf-8")).get("failed", []) if failed_file.is_file() else []
    return {
        "manifest": str(manifest_path),
        "meshes_dir": str(meshes_dir),
        "results_dir": str(results_dir),
        "fold_filter": fold,
        "n_geometries": len(geom_ids),
        "n_meshed": len(meshed),
        "mesh_missing": mesh_missing,
        "n_cases_total": len(cases),
        "n_solved": len(solved),
        "n_pending": len(pending),
        "l1_converged": l1_ok,
        "yplus_buffer_le_5pct": buf_ok,
        "max_buffer_3_30_area_frac": max_buf,
        "n_logged_failures": len(failures),
        "meshed": meshed,
        "solved": solved,
    }


def _cmd_status(args: argparse.Namespace) -> int:
    rep = _summarize_status(args.manifest, args.meshes_dir, args.results_dir, fold=args.fold)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        buf = rep["max_buffer_3_30_area_frac"]
        buf_text = "unknown" if buf is None else f"{100*buf:.2f}%"
        print(
            f"[RANS STATUS] geoms={rep['n_meshed']}/{rep['n_geometries']} meshed | "
            f"cases={rep['n_solved']}/{rep['n_cases_total']} solved | "
            f"L1={rep['l1_converged']}/{rep['n_solved']} | "
            f"buf[3,30]<=5%={rep['yplus_buffer_le_5pct']}/{rep['n_solved']} "
            f"(max={buf_text}) | "
            f"failures={rep['n_logged_failures']}"
        )
        if rep["mesh_missing"]:
            print(f"  Pending meshes ({len(rep['mesh_missing'])}): {', '.join(rep['mesh_missing'][:10])}")
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    import numpy as np
    from generate_multiwing_campaign import (
        _save_dpanel_half_npz,
        compute_freestream_si,
        export_positive_y_step,
    )
    from panel.universal_mesher import mesh_geometry_universal
    from standalone_geom_sampler import (
        DESCRIPTOR_KEYS_10D, STANDALONE_FAMILIES,
        sample_standalone_aircraft,
        select_gap_candidates_standalone,
    )

    if args.count < 1 or not 0 <= args.prop_fraction <= 1:
        raise ValueError("Invalid count or prop fraction")
    aoas = tuple(float(a) for a in args.aoas.split(",") if a.strip())
    if (not aoas or not all(math.isfinite(a) for a in aoas)
            or len({round(a, 6) for a in aoas}) != len(aoas)):
        raise ValueError("Need distinct finite incidences (6 decimals)")
    out_dir: Path = args.out_dir
    geom_dir = out_dir / "geometries"
    geom_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    pool: list[dict[str, Any]] = []
    allowed = [f for f in STANDALONE_FAMILIES if args.include_bwb or f != "bwb_blended"]
    n_pool = max(args.count * 2, len(allowed))
    families = rng.permutation(allowed).tolist()
    prop_choices = ("wing_tractor", "tip_tractor", "center_pusher", "multi_prop")
    for i in range(n_pool):
        fam = families[i % len(families)]
        use_prop = (rng.random() < args.prop_fraction)
        pm = str(rng.choice(prop_choices)) if use_prop else "none"
        mach = float(rng.uniform(0.18, 0.58))
        re_val = float(10.0 ** rng.uniform(5.75, 7.15))
        cand = sample_standalone_aircraft(
            fam, seed=int(args.seed) + i * 17, prop_mode=pm,
            ct_aircraft=(float(rng.uniform(0.05, 0.10)) if use_prop else 0.0),
            flow=(round(mach, 4), float(round(re_val, -3))),
        )
        cand["mach"] = round(mach, 4)
        cand["reynolds"] = float(round(re_val, -3))
        pool.append(cand)

    catalog = [{k: v for k, v in c.items() if k != "geometry3d"} for c in pool]
    if args.pool_only:
        (out_dir / "candidate_pool.json").write_text(json.dumps(catalog, indent=2), encoding="utf8")
        return 0
    if args.scores:
        scores = json.loads(args.scores.read_text(encoding="utf8"))
        for c in pool:
            row = scores.get(c["geom_id"], {})
            for key in ("uncertainty_score", "q98_local_mach"):
                if key in row:
                    c[key] = float(row[key])
    anchors = []
    if args.anchors:
        anchors = json.loads(args.anchors.read_text(encoding="utf8"))
        if not all(a["split"] == "train" and a["accepted"] is True and
                   all(math.isfinite(float(a["descriptors"][k])) for k in DESCRIPTOR_KEYS_10D)
                   for a in anchors):
            raise ValueError("Expected complete, accepted training anchors")
    chosen, acq_rep = select_gap_candidates_standalone(
        pool, args.count, existing_anchors=anchors, mode=args.mode, seed=args.seed)
    acq_rep.update(seed=args.seed, prop_fraction=args.prop_fraction, include_bwb=args.include_bwb)
    geoms_meta = []
    cases_meta = []
    for idx, entry in enumerate(chosen):
        gid = entry["geom_id"]
        identity = f"{entry['family']}:{entry['seed']}"
        fold = int(hashlib.sha256(identity.encode()).hexdigest(), 16) % 5
        slot = f"S{idx+1:02d}"
        step_p = geom_dir / f"{gid}.step"
        npz_p = geom_dir / f"{gid}_dpanel_half.npz"
        step_info = export_positive_y_step(entry["geometry3d"], step_p, te_blunt_frac=0.005)
        xyz_h, faces_h, m_meta = mesh_geometry_universal(entry["geometry3d"], half_model=True, return_meta=True)
        npz_info = _save_dpanel_half_npz(
            npz_p, xyz_h, faces_h, m_meta,
            geom_id=gid, family=entry["family"], regime="S",
            ref_area=entry["ref_area"], ref_chord=entry["ref_chord"], ref_point=entry["ref_point"],
        )
        fs = compute_freestream_si(entry["mach"], entry["reynolds"], entry["ref_chord"], target_yplus=1.0, prism_stretch=1.30)
        g_rec = {
            "geom_id": gid,
            "slot": slot,
            "family": entry["family"],
            "cv_fold": fold,
            "split": f"fold_{fold}",
            "mach": entry["mach"],
            "reynolds": entry["reynolds"],
            "prop_mode": entry["prop_mode"],
            "descriptors": entry["descriptors"],
            "airfoil_root_cst18": entry["airfoil_root_cst18"],
            "airfoil_tip_cst18": entry["airfoil_tip_cst18"],
            "ref_area": entry["ref_area"],
            "ref_chord": entry["ref_chord"],
            "ref_point": entry["ref_point"],
            "half_model": True,
            "symmetry": True,
            "symmetry_factor": 2.0,
            "step_file": step_p.relative_to(out_dir).as_posix(),
            "dpanel_npz": npz_p.relative_to(out_dir).as_posix(),
            "step_diagnostics": step_info,
            "dpanel_mesh_diagnostics": npz_info,
            "prop_disks": entry["prop_disks"],
            "dpanel_disks": entry["dpanel_disks"],
        }
        geoms_meta.append(g_rec)
        common = {k: g_rec[k] for k in (
            "geom_id", "slot", "family", "cv_fold", "split", "mach", "reynolds", "ref_area",
            "ref_chord", "ref_point", "half_model", "symmetry", "symmetry_factor",
            "step_file", "dpanel_npz", "prop_disks", "dpanel_disks")}
        flow_id = f"M{entry['mach']:.4f}_Re{entry['reynolds']:.0f}".replace(".", "d")
        for active in ((False, True) if entry["prop_disks"] else (False,)):
            state = "on" if active else "off"
            for alpha in aoas:
                angle = f"{alpha:+.6f}".replace("+", "p").replace("-", "m").replace(".", "d")
                cases_meta.append({
                    **common, **fs, "case_id": f"{gid}_{flow_id}_{state}_a{angle}",
                    "alpha_deg": alpha, "airframe_extent_m": entry["airframe_extent_m"],
                    "prop_active": active, "pure_airframe": not active,
                })

    manifest_out = out_dir / "manifest_standalone.json"
    manifest_out.write_text(json.dumps({
        "schema": "dpanel.sa_rans_standalone.v1",
        "acquisition": acq_rep,
        "half_model": True,
        "symmetry": True,
        "symmetry_factor": 2.0,
        "wake_spread_angle_deg": 5.0,
        "target_yplus": 1.0,
        "geometries": geoms_meta,
        "cases": cases_meta,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_out} ({len(geoms_meta)} geometries, {len(cases_meta)} cases)")
    return 0


def _cmd_mesh(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable, "-B", "-u", str(SA_DIR / "run_starccm_batch.py"),
        "--manifest", str(args.manifest),
        "--meshes-dir", str(args.meshes_dir),
        "--results-dir", str(args.results_dir),
        "--mesh-only", "--resume",
        "--np", str(args.np_cores),
    ]
    if args.geoms:
        cmd.extend(["--geoms", args.geoms])
    if args.fold >= 0:
        cmd.extend(["--fold", str(args.fold)])
    if args.dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd, check=False).returncode


def _cmd_solve(args: argparse.Namespace) -> int:
    rep = _summarize_status(args.manifest, args.meshes_dir, args.results_dir, fold=args.fold)
    if not args.dry_run and rep["mesh_missing"]:
        req_g = {s.strip() for s in args.geoms.split(",") if s.strip()} if args.geoms else None
        missing = [g for g in rep["mesh_missing"] if (req_g is None or g in req_g or any(g.startswith(r + "_") for r in req_g))]
        if missing:
            raise SystemExit(f"Missing approved _meshed.sim for: {missing}. Run 'rans_ops.py mesh' first!")
    cmd = [
        sys.executable, "-B", "-u", str(SA_DIR / "run_starccm_batch.py"),
        "--manifest", str(args.manifest),
        "--meshes-dir", str(args.meshes_dir),
        "--results-dir", str(args.results_dir),
        "--use-meshed-sim", "--resume",
        "--conv-tier", str(args.conv_tier),
        "--np", str(args.np_cores),
    ]
    if args.geoms:
        cmd.extend(["--geoms", args.geoms])
    if args.fold >= 0:
        cmd.extend(["--fold", str(args.fold)])
    if args.dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd, check=False).returncode


def _cmd_audit(args: argparse.Namespace) -> int:
    import ingest_to_dpanel

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sa_dir = args.manifest.resolve().parent
    accepted = []
    rejected = []
    for c in manifest.get("cases", []):
        if args.fold >= 0 and int(c.get("cv_fold", -1)) != args.fold:
            continue
        cid = str(c["case_id"])
        cdir = args.results_dir / cid
        if not (cdir / f"{cid}_loads.json").is_file():
            continue
        ev = ingest_to_dpanel.evaluate_case_gates(c, cdir, sa_dir=sa_dir)
        if ev.get("convergence_tier") == "screening":
            ev["passed"] = False
            ev.setdefault("gates", {})["training_tier"] = {"passed": False}
        rec = {
            "case_id": cid,
            "passed": bool(ev.get("passed", False)),
            "reason": ev.get("reason"),
            "failed_gates": [k for k, v in ev.get("gates", {}).items() if not v.get("passed", True)],
            "mean_yplus": ev.get("gates", {}).get("yplus_mean", {}).get("value"),
            "buffer_3_30": ev.get("gates", {}).get("yplus_mean", {}).get("buffer_3_30_area_frac"),
        }
        (accepted if rec["passed"] else rejected).append(rec)

    triage = {
        "n_evaluated": len(accepted) + len(rejected),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
    }
    print(json.dumps(triage, indent=2))
    return 0 if len(rejected) == 0 else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified S-A RANS operations controller.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_st.add_argument("--meshes-dir", type=Path, default=DEFAULT_MESHES_DIR)
    p_st.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p_st.add_argument("--fold", type=int, default=-1)
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    p_sa = sub.add_parser("sample")
    p_sa.add_argument("--count", type=int, default=4)
    p_sa.add_argument("--prop-fraction", type=float, default=0.35)
    p_sa.add_argument("--mode", choices=("physics_maxpro", "hybrid_active"), default="physics_maxpro")
    p_sa.add_argument("--include-bwb", action="store_true", help="Also sample blended single wings")
    p_sa.add_argument("--anchors", type=Path, help="Accepted training-only descriptor rows (JSON)")
    p_sa.add_argument("--scores", type=Path, help="Training-side model scores keyed by candidate ID")
    p_sa.add_argument("--pool-only", action="store_true", help="Export candidates for scoring without meshing")
    p_sa.add_argument("--aoas", type=str, default="-2,4,10,15")
    p_sa.add_argument("--seed", type=int, default=20261226)
    p_sa.add_argument("--out-dir", type=Path, default=SA_DIR / "standalone_batch")
    p_sa.set_defaults(func=_cmd_sample)

    p_me = sub.add_parser("mesh")
    p_me.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_me.add_argument("--meshes-dir", type=Path, default=DEFAULT_MESHES_DIR)
    p_me.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p_me.add_argument("--geoms", type=str, default="")
    p_me.add_argument("--fold", type=int, default=-1)
    p_me.add_argument("--np", dest="np_cores", type=int, default=14)
    p_me.add_argument("--dry-run", action="store_true")
    p_me.set_defaults(func=_cmd_mesh)

    p_so = sub.add_parser("solve")
    p_so.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_so.add_argument("--meshes-dir", type=Path, default=DEFAULT_MESHES_DIR)
    p_so.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p_so.add_argument("--geoms", type=str, default="")
    p_so.add_argument("--fold", type=int, default=-1)
    p_so.add_argument("--conv-tier", choices=("dataset", "precision", "screening"), default="dataset")
    p_so.add_argument("--np", dest="np_cores", type=int, default=14)
    p_so.add_argument("--dry-run", action="store_true")
    p_so.set_defaults(func=_cmd_solve)

    p_au = sub.add_parser("audit")
    p_au.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_au.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p_au.add_argument("--fold", type=int, default=-1)
    p_au.set_defaults(func=_cmd_audit)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
