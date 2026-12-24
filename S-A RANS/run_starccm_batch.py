#!/usr/bin/env python3
"""Batch automation launcher for STAR-CCM+ S-A RANS multi-wing campaign.

Supports:
  --manifest     Path to manifest_100_cases.json
  --cases        Comma-separated subset of case_ids (optional)
  --shard i/N    Deterministic shard selection (0 <= i < N)
  --np           MPI core count passed to STAR-CCM+
  --starccm-exe  Path/name of starccm+ executable
  --resume       Skip cases whose <case_id>_loads.json & <case_id>_wall_surface.csv already exist
  --dry-run      Print exact STAR-CCM+ command lines without launching
  --save-sim     Pass -Dcase.save_sim=true to retain .sim checkpoints
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

SA_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = SA_DIR / "manifest_100_cases.json"
DEFAULT_MACRO = SA_DIR / "macros" / "RunSaRansCase.java"
DEFAULT_RESULTS_DIR = SA_DIR / "results"


def _parse_shard(shard_str: str) -> tuple[int, int]:
    parts = shard_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard format {shard_str!r}; expected i/N (e.g. 0/4)")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"Invalid --shard bounds {shard_str!r}; require 0 <= i < N and N >= 1")
    return idx, total


def _is_case_completed(case_out: Path, case_id: str) -> bool:
    loads = case_out / f"{case_id}_loads.json"
    wall = case_out / f"{case_id}_wall_surface.csv"
    return loads.is_file() and loads.stat().st_size > 100 and wall.is_file() and wall.stat().st_size > 100


def find_starccm_executable(requested: str = "auto") -> str:
    """Resolve STAR-CCM+ executable across PATH, env STARCCM_EXE, and default Windows installs."""
    req = str(requested or "auto").strip()
    if req not in ("", "auto", "starccm+"):
        return req
    on_path = shutil.which("starccm+")
    if on_path:
        return on_path
    env_exe = os.environ.get("STARCCM_EXE", "").strip()
    if env_exe and Path(env_exe).is_file():
        return env_exe
    cands: list[Path] = []
    for base in (Path("D:/Program Files/Siemens"), Path("C:/Program Files/Siemens"), Path("C:/Program Files/CD-adapco")):
        if base.is_dir():
            cands.extend(base.rglob("starccm+.exe"))
    if cands:
        cands.sort(key=lambda p: str(p), reverse=True)
        return str(cands[0])
    return "starccm+"


def build_starccm_command(
    case: dict[str, Any],
    *,
    sa_dir: Path,
    results_dir: Path,
    macro_path: Path,
    starccm_exe: str,
    np_cores: int,
    max_iters: int = 2500,
    farfield_mult: float = 40.0,
    save_sim: bool = False,
    power_license: bool = True,
) -> list[str]:
    case_id = str(case["case_id"])
    step_path = (sa_dir / str(case["step_file"])).resolve()
    case_out = (results_dir / case_id).resolve()
    rp = case["ref_point"]

    cmd: list[str] = [starccm_exe, "-batch", str(macro_path.resolve()), "-np", str(int(np_cores))]
    if power_license:
        cmd.append("-power")

    props = {
        "case.id": case_id,
        "case.geom_id": str(case["geom_id"]),
        "case.step_path": str(step_path),
        "case.out_dir": str(case_out),
        "case.alpha_deg": f"{float(case['alpha_deg']):.6f}",
        "case.mach": f"{float(case['mach']):.6f}",
        "case.reynolds": f"{float(case['reynolds']):.6e}",
        "case.p_inf": f"{float(case['P_inf_Pa']):.6f}",
        "case.t_inf": f"{float(case['T_inf_K']):.6f}",
        "case.rho_inf": f"{float(case['rho_inf']):.8f}",
        "case.u_inf": f"{float(case['U_inf_mps']):.6f}",
        "case.mu_inf": f"{float(case['mu_inf_Pas']):.8e}",
        "case.q_inf": f"{float(case['q_inf_Pa']):.6f}",
        "case.s_ref": f"{float(case['ref_area']):.8f}",
        "case.c_ref": f"{float(case['ref_chord']):.8f}",
        "case.x_ref": f"{float(rp[0]):.8f}",
        "case.y_ref": f"{float(rp[1]):.8f}",
        "case.z_ref": f"{float(rp[2]):.8f}",
        "case.y_plus1_centroid": f"{float(case['first_layer_y_m_for_yplus1']):.8e}",
        "case.prism_first_layer": f"{float(case['prism_first_layer_thickness_m']):.8e}",
        "case.max_iters": str(int(max_iters)),
        "case.farfield_mult": f"{float(farfield_mult):.2f}",
        "case.save_sim": "true" if save_sim else "false",
    }
    for k, v in props.items():
        cmd.append(f"-D{k}={v}")
    return cmd


def select_cases(
    manifest: dict[str, Any],
    *,
    case_filter: set[str] | None = None,
    shard: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    cases = list(manifest.get("cases", []))
    if case_filter is not None:
        cases = [c for c in cases if str(c["case_id"]) in case_filter]
    if shard is not None:
        idx, total = shard
        cases = [c for i, c in enumerate(cases) if (i % total) == idx]
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Run STAR-CCM+ S-A RANS batch cases from campaign manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--cases", type=str, default="", help="Comma-separated case_id subset.")
    parser.add_argument("--shard", type=str, default="", help="Shard selector i/N (0 <= i < N).")
    parser.add_argument("--np", dest="np_cores", type=int, default=16, help="MPI ranks per STAR-CCM+ run.")
    parser.add_argument("--starccm-exe", type=str, default="auto", help="STAR-CCM+ executable path or 'auto'.")
    parser.add_argument("--max-iters", type=int, default=2500)
    parser.add_argument("--farfield-mult", type=float, default=40.0)
    parser.add_argument("--resume", action="store_true", help="Skip already-completed cases.")
    parser.add_argument("--save-sim", action="store_true", help="Save .sim checkpoint per case.")
    parser.add_argument("--no-power", action="store_true", help="Omit -power license flag.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sa_dir = args.manifest.resolve().parent
    case_filter = {s.strip() for s in args.cases.split(",") if s.strip()} if args.cases.strip() else None
    shard = _parse_shard(args.shard) if args.shard.strip() else None
    selected = select_cases(manifest, case_filter=case_filter, shard=shard)

    starccm_exe = find_starccm_executable(args.starccm_exe)
    print(
        f"Selected {len(selected)} case(s) from {args.manifest} "
        f"(exe={starccm_exe}, resume={args.resume}, dry_run={args.dry_run}, np={args.np_cores})"
    )

    n_skipped = 0
    n_ok = 0
    n_fail = 0
    for idx, case in enumerate(selected, start=1):
        case_id = str(case["case_id"])
        case_out = args.results_dir / case_id
        if args.resume and _is_case_completed(case_out, case_id):
            print(f"[{idx}/{len(selected)}] SKIP (already complete): {case_id}")
            n_skipped += 1
            continue

        cmd = build_starccm_command(
            case,
            sa_dir=sa_dir,
            results_dir=args.results_dir,
            macro_path=args.macro,
            starccm_exe=starccm_exe,
            np_cores=args.np_cores,
            max_iters=args.max_iters,
            farfield_mult=args.farfield_mult,
            save_sim=args.save_sim,
            power_license=not args.no_power,
        )
        if args.dry_run:
            printable = " ".join(shlex.quote(tok) for tok in cmd)
            print(f"[{idx}/{len(selected)}] DRY-RUN {case_id}: {printable}")
            n_ok += 1
            continue

        case_out.mkdir(parents=True, exist_ok=True)
        log_path = case_out / f"{case_id}_starccm.log"
        t0 = time.perf_counter()
        print(f"[{idx}/{len(selected)}] RUN {case_id} -> {log_path}")
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, check=False)
        elapsed = time.perf_counter() - t0
        if proc.returncode == 0 and _is_case_completed(case_out, case_id):
            print(f"[{idx}/{len(selected)}] OK {case_id} ({elapsed:.1f}s)")
            n_ok += 1
        else:
            print(f"[{idx}/{len(selected)}] FAIL {case_id} (rc={proc.returncode}, {elapsed:.1f}s)")
            n_fail += 1

    print(f"Summary: ok={n_ok}, skipped={n_skipped}, failed={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
