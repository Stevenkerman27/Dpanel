#!/usr/bin/env python3
"""Batch automation launcher for STAR-CCM+ 2602 S-A RANS multi-wing campaign.

Supports:
  --mode by-geometry   Group pending cases by geom_id and warm-start across AoAs (default, 4x fewer meshes!)
  --mode per-case      Invoke STAR-CCM+ separately per snapshot
  --manifest           Path to manifest_100_cases.json
  --cases              Comma-separated subset of case_ids (optional)
  --shard i/N          Deterministic shard selection (0 <= i < N)
  --np                 MPI core count passed to STAR-CCM+ (default: min(24, max(8, cpu_count-4)))
  --starccm-exe        Path/name of starccm+ executable ('auto' detects local Windows install)
  --resume             Reuse matching audited results and mesh receipts; preserve unverified outputs
  --dry-run            Print exact STAR-CCM+ command lines without launching
  --save-sim           Pass -Dcase.save_sim=true to retain .sim checkpoints
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import hashlib
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from panel.solver_config import load_dpanel_solver_config  # noqa: E402
DEFAULT_MANIFEST = SA_DIR / "manifest_100_cases.json"
DEFAULT_MACRO = SA_DIR / "macros" / "RunSaRansCase.java"
DEFAULT_RESULTS_DIR = SA_DIR / "results"
DEFAULT_MESHES_DIR = SA_DIR / "meshes"
DEFAULT_NP = min(16, max(8, (os.cpu_count() or 16) // 2))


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
            cands.extend(base.rglob("starccm+.bat"))
            cands.extend(base.rglob("starccm+.exe"))
    if cands:
        # Strongly prefer star/bin/starccm+.bat over internal lib/.../starccm+.exe
        cands.sort(
            key=lambda p: (
                1 if ("\\star\\bin\\" in str(p).lower() or "/star/bin/" in str(p).lower()) else 0,
                1 if p.suffix.lower() == ".bat" else 0,
                str(p),
            ),
            reverse=True,
        )
        return str(cands[0])
    return "starccm+"


def write_case_properties_file(props_path: Path, props: dict[str, str]) -> Path:
    """Write UTF-8 Java .properties file consumed by RunSaRansCase.java via DPANEL_CASE_PROPS."""
    props_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for k, v in props.items():
        esc = str(v).replace("\\", "\\\\")
        lines.append(f"{k}={esc}")
    props_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return props_path


DEFAULT_CONV_TIER = "dataset"

CONVERGENCE_TIERS: dict[str, dict[str, Any]] = {
    "dataset": {
        "label": "工程建库档",
        "l1_tol_cl": 3.0e-3,
        "l1_tol_cd": 5.0e-4,
        "l1_tol_cmy": 1.5e-3,
        "avg_iters": 30,
        "l1_window_count": 3,
        "chunk_iters": 15,
        "max_iters": 580,
        "std_mult": 5.0,
        "decouple_std_aoa_deg": 10.0,
        "decouple_std_propon": True,
        "phase_avg_samples": 8,
    },
    "precision": {
        "label": "精算基准档",
        "l1_tol_cl": 1.0e-3,
        "l1_tol_cd": 1.0e-4,
        "l1_tol_cmy": 5.0e-4,
        "avg_iters": 50,
        "l1_window_count": 4,
        "chunk_iters": 20,
        "max_iters": 850,
        "std_mult": 3.0,
        "decouple_std_aoa_deg": 90.0,
        "decouple_std_propon": False,
        "phase_avg_samples": 5,
    },
    "screening": {
        "label": "粗糙快筛底线",
        "l1_tol_cl": 5.0e-3,
        "l1_tol_cd": 1.0e-3,
        "l1_tol_cmy": 3.0e-3,
        "avg_iters": 25,
        "l1_window_count": 3,
        "chunk_iters": 15,
        "max_iters": 420,
        "std_mult": 8.0,
        "decouple_std_aoa_deg": 0.0,
        "decouple_std_propon": True,
        "phase_avg_samples": 8,
    },
}


def resolve_conv_tier(tier: str = DEFAULT_CONV_TIER) -> dict[str, Any]:
    key = str(tier or DEFAULT_CONV_TIER).strip().lower()
    if key not in CONVERGENCE_TIERS:
        raise ValueError(f"Unknown convergence tier {tier!r}; expected one of {tuple(CONVERGENCE_TIERS)}")
    return dict(CONVERGENCE_TIERS[key], name=key)


def _common_props(
    case: dict[str, Any],
    *,
    sa_dir: Path,
    conv_tier: str = DEFAULT_CONV_TIER,
    max_iters: int | None = None,
    avg_iters: int | None = None,
    farfield_mult: float,
    wake_spread_deg: float,
    target_cells: int,
    max_cells: int,
    save_sim: bool,
) -> dict[str, str]:
    step_path = (sa_dir / str(case["step_file"])).resolve()
    rp = case["ref_point"]
    target_yp = float(case.get("target_yplus", 1.0))
    y1 = float(case["first_layer_y_m_for_yplus1"])
    h1 = float(case.get("prism_first_layer_thickness_m", 2.0 * target_yp * y1))
    layers = int(case.get("prism_layers", 20))
    stretch = float(case.get("prism_stretch", 1.30))
    extent = float(case.get("airframe_extent_m", max(4.0 * float(case["ref_chord"]), 0.5)))
    tcfg = resolve_conv_tier(conv_tier)
    eff_max_iters = int(tcfg["max_iters"] if max_iters is None else max_iters)
    eff_avg_iters = int(tcfg["avg_iters"] if avg_iters is None else avg_iters)
    props: dict[str, str] = {
        "case.geom_id": str(case["geom_id"]),
        "case.step_path": str(step_path),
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
        "case.airframe_extent": f"{extent:.6f}",
        "case.target_yplus": f"{target_yp:.2f}",
        "case.y_plus1_centroid": f"{y1:.8e}",
        "case.prism_first_layer": f"{h1:.8e}",
        "case.prism_layers": str(layers),
        "case.prism_stretch": f"{stretch:.4f}",
        "case.wake_spread_deg": f"{float(wake_spread_deg):.2f}",
        "case.target_cells": str(int(target_cells)),
        "case.max_cells": str(int(max_cells)),
        "case.conv_tier": str(tcfg["name"]),
        "case.max_iters": str(eff_max_iters),
        "case.l1_tol_cl": f"{float(tcfg['l1_tol_cl']):.8e}",
        "case.l1_tol_cd": f"{float(tcfg['l1_tol_cd']):.8e}",
        "case.l1_tol_cmy": f"{float(tcfg['l1_tol_cmy']):.8e}",
        "case.l1_window_count": str(int(tcfg["l1_window_count"])),
        "case.avg_iters": str(eff_avg_iters),
        "case.chunk_iters": str(int(tcfg["chunk_iters"])),
        "case.l1_std_mult": f"{float(tcfg['std_mult']):.4f}",
        "case.decouple_std_aoa_deg": f"{float(tcfg['decouple_std_aoa_deg']):.2f}",
        "case.decouple_std_propon": "true" if bool(tcfg["decouple_std_propon"]) else "false",
        "case.phase_avg_samples": str(int(tcfg["phase_avg_samples"])),
        "case.farfield_mult": f"{float(farfield_mult):.2f}",
        "case.save_sim": "true" if save_sim else "false",
    }
    if "wake_size_m" in case:
        props["case.wake_size_m"] = f"{float(case['wake_size_m']):.8f}"
    if "wake_dist_m" in case:
        props["case.wake_dist_m"] = f"{float(case['wake_dist_m']):.6f}"
    prop_disks = case.get("prop_disks") or []
    if prop_disks:
        props["case.prop_mesh_count"] = str(len(prop_disks))
        props["case.prop_active"] = "true" if bool(case.get("prop_active", False)) else "false"
        for i, pd in enumerate(prop_disks):
            pfx = f"case.prop.{i}."
            hub = pd["hub_xyz"]
            nt = pd["n_thrust"]
            props[pfx + "name"] = str(pd["name"])
            props[pfx + "sym"] = str(int(pd.get("sym", 1)))
            props[pfx + "half_factor"] = f"{float(pd.get('half_factor', 1.0)):.4f}"
            props[pfx + "hub_x"] = f"{float(hub[0]):.8f}"
            props[pfx + "hub_y"] = f"{float(hub[1]):.8f}"
            props[pfx + "hub_z"] = f"{float(hub[2]):.8f}"
            props[pfx + "nthrust_x"] = f"{float(nt[0]):.8f}"
            props[pfx + "nthrust_y"] = f"{float(nt[1]):.8f}"
            props[pfx + "nthrust_z"] = f"{float(nt[2]):.8f}"
            props[pfx + "outer_r"] = f"{float(pd['outer_r']):.8f}"
            props[pfx + "inner_r"] = f"{float(pd['inner_r']):.8f}"
            props[pfx + "thickness"] = f"{float(pd['thickness']):.8f}"
            props[pfx + "handedness"] = str(pd.get("handedness", "RIGHT_HANDED"))
            props[pfx + "rpm"] = f"{float(pd['rpm']):.6f}"
            props[pfx + "kt"] = f"{float(pd['kt']):.8f}"
            props[pfx + "kq"] = f"{float(pd['kq']):.8f}"
            props[pfx + "eta"] = f"{float(pd['eta']):.6f}"
            props[pfx + "target_thrust_n"] = f"{float(pd['target_thrust_half_n']):.6f}"
            props[pfx + "target_torque_nm"] = f"{float(pd['target_torque_half_nm']):.6f}"
    return props


def _condition_key(case, *, mesh_only=False):
    # Only incidence and per-case IDs are set inside the Java sweep loop.
    ignored = {"case_id", "alpha_deg", "aoa_index"}
    if mesh_only:
        ignored.update(("prop_active", "pure_airframe"))
    return json.dumps({k: v for k, v in case.items() if k not in ignored}, sort_keys=True)


def _mesh_signature(case, args, sa_dir):
    gid = case["geom_id"]
    directory = args.meshes_dir / gid
    sim = (directory / f"{gid}_meshed.sim").stat()
    payload = [_condition_key(case, mesh_only=True), args.farfield_mult,
               args.wake_spread_deg, args.target_cells, args.max_cells,
               sim.st_size, sim.st_mtime_ns]
    for path in (sa_dir / case["step_file"], args.macro, directory / f"{gid}_mesh_audit.json"):
        payload.append(hashlib.sha256(path.read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def _check_mesh(case, args, sa_dir):
    gid = case["geom_id"]
    directory = args.meshes_dir / gid
    stamp = directory / "mesh_signature.json"
    if (not _is_mesh_completed(directory, gid) or not stamp.is_file()
            or json.loads(stamp.read_text(encoding="utf8"))["signature"] != _mesh_signature(case, args, sa_dir)):
        raise ValueError(f"{gid}: unverified or incompatible mesh; keep existing files and mesh in a fresh directory")


def _receipt(case, args, sa_dir):
    payload = [case, resolve_conv_tier(args.conv_tier), args.max_iters, args.avg_iters, args.farfield_mult,
               args.wake_spread_deg, args.target_cells, args.max_cells]
    for f in (args.macro, sa_dir / case["step_file"], sa_dir / case["dpanel_npz"], SA_DIR / "ingest_to_dpanel.py"):
        payload.append(hashlib.sha256(f.read_bytes()).hexdigest())
    if args.use_meshed_sim:
        payload.append(_mesh_signature(case, args, sa_dir))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _can_resume(case, args, sa_dir):
    cid = case["case_id"]
    folder = args.results_dir / cid
    receipt = folder / "accepted_run.json"
    if ((folder / "running.json").exists() or (folder / "failed_run.json").exists()
            or not _is_case_completed(folder, cid) or not receipt.is_file()):
        return False
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    return saved.get("signature") == _receipt(case, args, sa_dir) and all(
        saved.get(name) == hashlib.sha256((folder / (cid + name)).read_bytes()).hexdigest()
        for name in ("_loads.json", "_wall_surface.csv"))


def build_starccm_command(
    case: dict[str, Any],
    *,
    sa_dir: Path,
    results_dir: Path,
    macro_path: Path,
    starccm_exe: str,
    np_cores: int,
    conv_tier: str = DEFAULT_CONV_TIER,
    max_iters: int | None = None,
    avg_iters: int | None = None,
    farfield_mult: float = 30.0,
    wake_spread_deg: float = 5.0,
    target_cells: int = 1_000_000,
    max_cells: int = 3_000_000,
    save_sim: bool = False,
    power_license: bool = True,
    props_out_path: Path | None = None,
) -> list[str]:
    case_id = str(case["case_id"])
    case_out = (results_dir / case_id).resolve()
    cmd: list[str] = [starccm_exe, "-batch", str(macro_path.resolve()), "-np", str(int(np_cores))]
    if power_license:
        cmd.append("-power")
    props = {
        "case.id": case_id,
        "case.out_dir": str(case_out),
        "case.alpha_deg": f"{float(case['alpha_deg']):.6f}",
        **_common_props(
            case, sa_dir=sa_dir, conv_tier=conv_tier, max_iters=max_iters, avg_iters=avg_iters,
            farfield_mult=farfield_mult, wake_spread_deg=wake_spread_deg,
            target_cells=target_cells, max_cells=max_cells, save_sim=save_sim,
        ),
    }
    if props_out_path is not None:
        write_case_properties_file(props_out_path, props)
    return cmd


def build_starccm_geometry_command(
    cases: list[dict[str, Any]],
    *,
    sa_dir: Path,
    results_dir: Path,
    macro_path: Path,
    starccm_exe: str,
    np_cores: int,
    conv_tier: str = DEFAULT_CONV_TIER,
    max_iters: int | None = None,
    avg_iters: int | None = None,
    farfield_mult: float = 30.0,
    wake_spread_deg: float = 5.0,
    target_cells: int = 1_000_000,
    max_cells: int = 3_000_000,
    save_sim: bool = False,
    power_license: bool = True,
    mesh_only: bool = False,
    use_mesa: bool = True,
    mesh_out_dir: Path | None = None,
    premeshed_sim: Path | None = None,
    props_out_path: Path | None = None,
) -> list[str]:
    if len({_condition_key(c, mesh_only=mesh_only) for c in cases}) != 1:
        raise ValueError("A warm-start sweep must have identical non-incidence conditions")
    ordered = sorted(cases, key=lambda c: float(c["alpha_deg"]))
    cmd: list[str] = [starccm_exe]
    if premeshed_sim is not None and not mesh_only:
        cmd.append(str(premeshed_sim.resolve()))
    else:
        cmd.append("-new")
    cmd.extend(["-batch", str(macro_path.resolve()), "-np", str(int(np_cores))])
    if mesh_only and use_mesa:
        cmd.extend(["-graphics", "mesa"])
    if power_license:
        cmd.append("-power")
    props = {
        "case.id_list": ",".join(str(c["case_id"]) for c in ordered),
        "case.alpha_list": ",".join(f"{float(c['alpha_deg']):.6f}" for c in ordered),
        "case.results_root": str(results_dir.resolve()),
        "case.mesh_only": "true" if mesh_only else "false",
        "case.premeshed": "true" if (premeshed_sim is not None and not mesh_only) else "false",
        **_common_props(
            ordered[0], sa_dir=sa_dir, conv_tier=conv_tier, max_iters=max_iters, avg_iters=avg_iters,
            farfield_mult=farfield_mult, wake_spread_deg=wake_spread_deg,
            target_cells=target_cells, max_cells=max_cells, save_sim=save_sim,
        ),
    }
    if mesh_out_dir is not None:
        props["case.mesh_out_dir"] = str(mesh_out_dir.resolve())
    if props_out_path is not None:
        write_case_properties_file(props_out_path, props)
    return cmd


def _is_mesh_completed(mesh_dir: Path, geom_id: str) -> bool:
    audit = mesh_dir / f"{geom_id}_mesh_audit.json"
    sim_f = mesh_dir / f"{geom_id}_meshed.sim"
    return audit.is_file() and audit.stat().st_size > 80 and sim_f.is_file() and sim_f.stat().st_size > 1000


def select_cases(
    manifest: dict[str, Any],
    *,
    case_filter: set[str] | None = None,
    geom_filter: set[str] | None = None,
    fold_filter: int | None = None,
    shard: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    cases = list(manifest.get("cases", []))
    if case_filter is not None:
        cases = [c for c in cases if str(c["case_id"]) in case_filter]
    if geom_filter is not None:
        cases = [
            c for c in cases
            if str(c["geom_id"]) in geom_filter or str(c.get("slot", "")) in geom_filter
        ]
    if fold_filter is not None:
        cases = [c for c in cases if int(c.get("cv_fold", -1)) == int(fold_filter)]
    if shard is not None:
        idx, total = shard
        cases = [c for i, c in enumerate(cases) if (i % total) == idx]
    return cases


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _auto_gate_check(case: dict[str, Any], results_dir: Path, sa_dir: Path) -> dict[str, Any] | None:
    case_id = str(case["case_id"])
    case_out = results_dir / case_id
    if not _is_case_completed(case_out, case_id):
        return None
    try:
        if str(SA_DIR) not in sys.path:
            sys.path.insert(0, str(SA_DIR))
        import ingest_to_dpanel

        res = ingest_to_dpanel.evaluate_case_gates(case, case_out, sa_dir=sa_dir, checking_new_run=True)
        out: dict[str, Any] = {
            "case_id": str(res.get("case_id", case_id)),
            "passed": bool(res.get("passed", False)),
            "gates": res.get("gates", {}),
        }
        if "reason" in res:
            out["reason"] = str(res["reason"])
        if "reported_loads" in res:
            out["reported_loads"] = {k: float(v) for k, v in res["reported_loads"].items()}
        if "reintegrated_loads" in res:
            out["reintegrated_loads"] = {k: float(v) for k, v in res["reintegrated_loads"].items()}
        if "normal_flipped" in res:
            out["normal_flipped"] = bool(res["normal_flipped"])
        return out
    except Exception as exc:
        return {"case_id": case_id, "passed": False, "reason": f"gate_error:{type(exc).__name__}:{exc}", "gates": {}}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run STAR-CCM+ 2602 S-A RANS batch cases from campaign manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--meshes-dir", type=Path, default=DEFAULT_MESHES_DIR)
    parser.add_argument("--mesh-only", action="store_true", help="Generate meshes, audit JSON, and PNG previews ONLY (zero CFD iterations).")
    parser.add_argument("--use-meshed-sim", action="store_true", help="Reuse <meshes_dir>/<geom_id>/<geom_id>_meshed.sim when solving.")
    parser.add_argument("--mode", choices=("by-geometry", "per-case"), default="by-geometry")
    parser.add_argument("--cases", type=str, default="", help="Comma-separated case_id subset.")
    parser.add_argument("--geoms", type=str, default="", help="Comma-separated geom_id or slot (e.g. A01,B01) subset.")
    parser.add_argument("--fold", type=int, default=-1, help="Filter by CV fold 0..4 (-1 = all).")
    parser.add_argument("--shard", type=str, default="", help="Shard selector i/N (0 <= i < N).")
    parser.add_argument("--np", dest="np_cores", type=int, default=DEFAULT_NP, help="MPI ranks per STAR-CCM+ run.")
    parser.add_argument("--starccm-exe", type=str, default="auto", help="STAR-CCM+ executable path or 'auto'.")
    parser.add_argument("--conv-tier", choices=("dataset", "precision", "screening"), default=DEFAULT_CONV_TIER,
                        help="Convergence tier: 'dataset' (default 工程建库档), 'precision' (精算基准档), 'screening' (快筛底线).")
    parser.add_argument("--max-iters", type=int, default=None, help="Optional override for tier max_iters.")
    parser.add_argument("--avg-iters", type=int, default=None, help="Optional override for tier avg_iters.")
    parser.add_argument("--farfield-mult", type=float, default=30.0)
    parser.add_argument("--wake-spread-deg", type=float, default=5.0)
    parser.add_argument("--target-cells", type=int, default=1_000_000)
    parser.add_argument("--max-cells", type=int, default=3_000_000)
    parser.add_argument("--resume", action="store_true", help="Skip already-completed cases/meshes.")
    parser.add_argument("--save-sim", action="store_true", help="Save .sim checkpoint per geometry/case.")
    parser.add_argument("--no-power", action="store_true", help="Omit -power license flag.")
    parser.add_argument("--no-mesa", action="store_true", help="Omit -mesa flag in --mesh-only mode.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sa_dir = args.manifest.resolve().parent
    case_filter = {s.strip() for s in args.cases.split(",") if s.strip()} if args.cases.strip() else None
    geom_filter = {s.strip() for s in args.geoms.split(",") if s.strip()} if args.geoms.strip() else None
    fold_filter = args.fold if args.fold >= 0 else None
    shard = _parse_shard(args.shard) if args.shard.strip() else None
    selected = select_cases(
        manifest,
        case_filter=case_filter,
        geom_filter=geom_filter,
        fold_filter=fold_filter,
        shard=shard,
    )
    starccm_exe = find_starccm_executable(args.starccm_exe)
    eff_mode = "by-geometry" if args.mesh_only else args.mode

    print(
        f"Selected {len(selected)} case(s) from {args.manifest} "
        f"(mode={eff_mode}, conv_tier={args.conv_tier}, mesh_only={args.mesh_only}, use_meshed_sim={args.use_meshed_sim}, "
        f"exe={starccm_exe}, resume={args.resume}, dry_run={args.dry_run}, np={args.np_cores}, max_cells={args.max_cells})"
    )

    if len({c["case_id"] for c in selected}) != len(selected):
        raise ValueError("Duplicate case IDs would overwrite results")
    jobs: list[tuple[str, list[dict[str, Any]]]] = []
    if eff_mode == "by-geometry":
        by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in selected:
            by_g[str(c["geom_id"])].append(c)
        for gid in sorted(by_g.keys()):
            if (args.mesh_only or args.use_meshed_sim) and len({
                _condition_key(c, mesh_only=True) for c in by_g[gid]
            }) > 1:
                raise ValueError(f"{gid}: separate mesh directories required for different flow/mesh settings")
            sweeps = defaultdict(list)
            for case in by_g[gid]:
                sweeps[_condition_key(case, mesh_only=args.mesh_only)].append(case)
            for num, sweep in enumerate(sweeps.values()):
                jobs.append((gid if not num else f"{gid}_sweep{num}", sorted(sweep, key=lambda x: float(x["alpha_deg"]))))
    else:
        for c in selected:
            jobs.append((str(c["case_id"]), [c]))

    n_skipped = 0
    n_ok = 0
    n_fail = 0
    status_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []

    for idx, (job_label, job_cases) in enumerate(jobs, start=1):
        if args.mesh_only:
            mesh_dir = args.meshes_dir / job_label
            if args.resume and not args.dry_run and (mesh_dir / f"{job_label}_meshed.sim").exists():
                _check_mesh(job_cases[0], args, sa_dir)
                print(f"[{idx}/{len(jobs)}] SKIP MESH (already complete): {job_label}")
                n_skipped += 1
                continue
            props_path = mesh_dir / f"{job_label}_mesh_case.properties"
            cmd = build_starccm_geometry_command(
                job_cases,
                sa_dir=sa_dir,
                results_dir=args.results_dir,
                macro_path=args.macro,
                starccm_exe=starccm_exe,
                np_cores=args.np_cores,
                conv_tier=args.conv_tier,
                max_iters=args.max_iters,
                avg_iters=args.avg_iters,
                farfield_mult=args.farfield_mult,
                wake_spread_deg=args.wake_spread_deg,
                target_cells=args.target_cells,
                max_cells=args.max_cells,
                save_sim=False,
                power_license=not args.no_power,
                mesh_only=True,
                use_mesa=not args.no_mesa,
                mesh_out_dir=mesh_dir,
                props_out_path=None if args.dry_run else props_path,
            )
            log_path = mesh_dir / f"{job_label}_mesh_starccm.log"
            if args.dry_run:
                print(f"[{idx}/{len(jobs)}] DRY-RUN MESH {job_label}: " + " ".join(shlex.quote(tok) for tok in cmd))
                n_ok += 1
                continue
            mesh_dir.mkdir(parents=True, exist_ok=True)
            (mesh_dir / "mesh_signature.json").unlink(missing_ok=True)
            run_env = dict(os.environ)
            run_env["DPANEL_CASE_PROPS"] = str(props_path.resolve())
            t0 = time.perf_counter()
            print(f"[{idx}/{len(jobs)}] MESH_ONLY {job_label} -> {log_path}", flush=True)
            with log_path.open("w", encoding="utf-8") as log_f:
                proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=run_env, check=False)
            elapsed = time.perf_counter() - t0
            audit_p = mesh_dir / f"{job_label}_mesh_audit.json"
            if proc.returncode == 0 and _is_mesh_completed(mesh_dir, job_label):
                audit_doc = json.loads(audit_p.read_text(encoding="utf-8"))
                _atomic_write_json(mesh_dir / "mesh_signature.json",
                                   {"signature": _mesh_signature(job_cases[0], args, sa_dir)})
                n_ok += 1
                status_rows.append({"geom_id": job_label, "status": "ok", "audit": audit_doc, "elapsed_sec": round(elapsed, 1)})
                print(
                    f"[{idx}/{len(jobs)}] MESH OK {job_label}: cells={audit_doc['volume_cell_count']:,} "
                    f"wall={audit_doc['wet_wall_face_count']:,} |ny|={audit_doc['symmetry_mean_abs_ny']:.5f} "
                    f"hemiErr={audit_doc['hemisphere_area_rel_err']:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )
            else:
                n_fail += 1
                failed_rows.append({"geom_id": job_label, "status": "mesh_failed", "rc": proc.returncode, "log": str(log_path)})
                print(f"[{idx}/{len(jobs)}] MESH FAIL {job_label} rc={proc.returncode} ({elapsed:.1f}s)", flush=True)
            _atomic_write_json(args.meshes_dir / "mesh_batch_status.json", {
                "ok": n_ok, "skipped": n_skipped, "failed": n_fail, "meshes": status_rows, "failures": failed_rows,
            })
            continue

        if args.use_meshed_sim and not args.dry_run:
            _check_mesh(job_cases[0], args, sa_dir)
        pending = [
            c for c in job_cases
            if not (args.resume and not args.dry_run and _can_resume(c, args, sa_dir))
        ]
        if args.resume and not args.dry_run:
            for c in pending:
                cid = c["case_id"]
                folder = args.results_dir / cid
                if _is_case_completed(folder, cid) and not (folder / "failed_run.json").is_file():
                    raise ValueError(f"{cid}: unverified or changed result; use a fresh results directory")
        if not pending:
            print(f"[{idx}/{len(jobs)}] SKIP (all {len(job_cases)} complete): {job_label}")
            n_skipped += len(job_cases)
            continue
        n_skipped += len(job_cases) - len(pending)

        gid = str(pending[0]["geom_id"])
        cand_sim = args.meshes_dir / gid / f"{gid}_meshed.sim"
        pre_sim = cand_sim if (args.use_meshed_sim and cand_sim.is_file()) else None
        if args.use_meshed_sim and pre_sim is None and not args.dry_run:
            raise FileNotFoundError(cand_sim)

        if eff_mode == "by-geometry":
            props_path = args.results_dir / "_logs" / f"{job_label}_case.properties"
            cmd = build_starccm_geometry_command(
                pending,
                sa_dir=sa_dir,
                results_dir=args.results_dir,
                macro_path=args.macro,
                starccm_exe=starccm_exe,
                np_cores=args.np_cores,
                conv_tier=args.conv_tier,
                max_iters=args.max_iters,
                avg_iters=args.avg_iters,
                farfield_mult=args.farfield_mult,
                wake_spread_deg=args.wake_spread_deg,
                target_cells=args.target_cells,
                max_cells=args.max_cells,
                save_sim=args.save_sim,
                power_license=not args.no_power,
                mesh_out_dir=args.meshes_dir / gid,
                premeshed_sim=pre_sim,
                props_out_path=None if args.dry_run else props_path,
            )
            log_path = args.results_dir / "_logs" / f"{job_label}_starccm.log"
        else:
            props_path = args.results_dir / job_label / f"{job_label}_case.properties"
            cmd = build_starccm_command(
                pending[0],
                sa_dir=sa_dir,
                results_dir=args.results_dir,
                macro_path=args.macro,
                starccm_exe=starccm_exe,
                np_cores=args.np_cores,
                conv_tier=args.conv_tier,
                max_iters=args.max_iters,
                avg_iters=args.avg_iters,
                farfield_mult=args.farfield_mult,
                wake_spread_deg=args.wake_spread_deg,
                target_cells=args.target_cells,
                max_cells=args.max_cells,
                save_sim=args.save_sim,
                power_license=not args.no_power,
                props_out_path=None if args.dry_run else props_path,
            )
            if pre_sim is not None:
                cmd.insert(1, str(pre_sim.resolve()))
                write_case_properties_file(props_path, {
                    "case.id": str(pending[0]["case_id"]),
                    "case.out_dir": str((args.results_dir / str(pending[0]["case_id"])).resolve()),
                    "case.alpha_deg": f"{float(pending[0]['alpha_deg']):.6f}",
                    "case.premeshed": "true",
                    **_common_props(
                        pending[0], sa_dir=sa_dir, conv_tier=args.conv_tier, max_iters=args.max_iters, avg_iters=args.avg_iters,
                        farfield_mult=args.farfield_mult, wake_spread_deg=args.wake_spread_deg,
                        target_cells=args.target_cells, max_cells=args.max_cells, save_sim=args.save_sim,
                    ),
                })
            else:
                cmd.insert(1, "-new")
            log_path = args.results_dir / job_label / f"{job_label}_starccm.log"

        if args.dry_run:
            printable = " ".join(shlex.quote(tok) for tok in cmd)
            print(f"[{idx}/{len(jobs)}] DRY-RUN {job_label} ({len(pending)} cases): {printable}")
            n_ok += len(pending)
            continue

        log_path.parent.mkdir(parents=True, exist_ok=True)
        if str(SA_DIR) not in sys.path:
            sys.path.insert(0, str(SA_DIR))
        from ingest_to_dpanel import result_identity
        identities = {c["case_id"]: result_identity(c, sa_dir) for c in pending}
        idx_attempt = time.time_ns()
        for c in pending:
            folder = args.results_dir / c["case_id"]
            _atomic_write_json(folder / "running.json", {"started_ns": idx_attempt})
            for name in ("accepted_run.json", "failed_run.json", c["case_id"] + "_loads.json", c["case_id"] + "_wall_surface.csv"):
                old = folder / name
                if old.is_file():
                    previous = folder / "previous" / str(idx_attempt)
                    previous.mkdir(exist_ok=True, parents=True)
                    old.rename(previous / name)
        run_env = dict(os.environ)
        run_env["DPANEL_CASE_PROPS"] = str(props_path.resolve())
        t0 = time.perf_counter()
        print(f"[{idx}/{len(jobs)}] RUN {job_label} ({len(pending)} case(s)) -> {log_path}")
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=run_env, check=False)
        elapsed = time.perf_counter() - t0

        job_ok = 0
        for c in pending:
            cid = str(c["case_id"])
            gate = _auto_gate_check(c, args.results_dir, sa_dir)
            if proc.returncode or not gate or not gate.get("passed"):
                _atomic_write_json(args.results_dir / cid / "failed_run.json", {"rc": proc.returncode, "gate": gate})
            if proc.returncode == 0 and gate is not None and bool(gate.get("passed", False)):
                folder = args.results_dir / cid
                hashes = {s: hashlib.sha256((folder / (cid + s)).read_bytes()).hexdigest()
                          for s in ("_loads.json", "_wall_surface.csv")}
                _atomic_write_json(folder / "accepted_run.json", {
                    "signature": _receipt(c, args, sa_dir), "identity": identities[cid], **hashes,
                })
                n_ok += 1
                job_ok += 1
                status_rows.append({"case_id": cid, "geom_id": gid, "status": "passed", "gate": gate})
            elif proc.returncode == 0 and gate is not None:
                n_fail += 1
                failed_rows.append({"case_id": cid, "geom_id": gid, "status": "gate_failed", "rc": proc.returncode, "gate": gate})
            else:
                n_fail += 1
                failed_rows.append({"case_id": cid, "geom_id": gid, "status": "solver_failed", "rc": proc.returncode, "log": str(log_path)})

            (args.results_dir / cid / "running.json").unlink(missing_ok=True)

        print(f"[{idx}/{len(jobs)}] DONE {job_label} rc={proc.returncode} gate_ok={job_ok}/{len(pending)} ({elapsed:.1f}s)")
        _atomic_write_json(args.results_dir / "batch_status.json", {
            "mode": args.mode, "ok": n_ok, "skipped": n_skipped, "failed": n_fail, "cases": status_rows,
        })
        _atomic_write_json(args.results_dir / "failed_cases.json", {"failed": failed_rows})

    print(f"Summary: ok={n_ok}, skipped={n_skipped}, failed={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
