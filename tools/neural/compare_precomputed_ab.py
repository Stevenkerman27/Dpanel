"""Compare v2 vs v3 unified RANS & DPanel precompute manifests (same-input A/B audit).

Produces a structured JSON report quantifying:
  - Per-dataset raw, RANS-valid, clean+L1, clean-L1-failed, valid-VJP, quarantine, and
    transonic-OOD counts across ``prev_v2_manifests/`` and the rebuilt ``v3`` DB;
  - Exact case-level transition table for ``clean_panel_L1_failed`` (newly recovered
    cases vs regressions vs persistent failures), strictly separating denominators;
  - PROWIM external wind-tunnel benchmark L1/VJP coverage delta;
  - Solver config/fingerprint delta and explicit pass/fail check vs the v2 L1 baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fail_key_map(manifest: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in manifest.get("records", []):
        ds = str(row.get("dataset", ""))
        cn = str(row.get("case_name", ""))
        sp = str(row.get("split", ""))
        if not sp and ":" in cn:
            sp = cn.split(":", 1)[0]
        out[(ds, sp, cn)] = row
    return out


def _prowim_summary(prowim_dir: Path) -> dict[str, Any] | None:
    mf_path = prowim_dir / "manifest.json"
    if not mf_path.exists():
        return None
    mf = _load_json(mf_path)
    splits_out: dict[str, Any] = {}
    tot_avail = tot_comp = tot_conv = tot_vjp = 0
    solver_fps: set[str] = set()
    solver_vers: set[str] = set()
    for sp_name, sp in (mf.get("splits") or {}).items():
        cfg = sp.get("config") or {}
        if cfg.get("dpanel_solver_fp"):
            solver_fps.add(str(cfg["dpanel_solver_fp"]))
        if cfg.get("solver_version"):
            solver_vers.add(str(cfg["solver_version"]))
        avail = int(sp.get("total_available", 0))
        comp = int(sp.get("completed", 0))
        conv = sum(int(sh.get("converged", 0)) for sh in sp.get("shards", []))
        vjp = sum(int(sh.get("valid_vjp", 0)) for sh in sp.get("shards", []))
        splits_out[sp_name] = {
            "total_available": avail,
            "completed": comp,
            "converged_L1": conv,
            "valid_vjp": vjp,
            "status_counts": sp.get("status_counts", {}),
        }
        tot_avail += avail
        tot_comp += comp
        tot_conv += conv
        tot_vjp += vjp
    return {
        "dir": str(prowim_dir),
        "solver_versions": sorted(solver_vers),
        "dpanel_solver_fps": sorted(solver_fps),
        "total_available": tot_avail,
        "completed": tot_comp,
        "converged_L1": tot_conv,
        "valid_vjp": tot_vjp,
        "splits": splits_out,
    }


def _fail_status(row: dict[str, Any]) -> str:
    return str(
        row.get("free_wake_status")
        or row.get("panel_status")
        or row.get("status")
        or row.get("reason")
        or "unknown"
    )


def compare_manifests(
    v2_dir: Path,
    v3_dir: Path,
    *,
    prowim_v2_dir: Path | None = None,
    prowim_v3_dir: Path | None = None,
    max_examples: int = 40,
) -> dict[str, Any]:
    v2_u = _load_json(v2_dir / "unified_cv5_manifest.json")
    v3_u = _load_json(v3_dir / "unified_cv5_manifest.json")

    v2_fail_path = v2_dir / "panel_l1_failures_manifest.json"
    v3_fail_path = v3_dir / "panel_l1_failures_manifest.json"
    v2_fails = _fail_key_map(_load_json(v2_fail_path)) if v2_fail_path.exists() else {}
    v3_fails = _fail_key_map(_load_json(v3_fail_path)) if v3_fail_path.exists() else {}

    v2_q_path = v2_dir / "quarantine_manifest.json"
    v3_q_path = v3_dir / "quarantine_manifest.json"
    v2_q = _fail_key_map(_load_json(v2_q_path)) if v2_q_path.exists() else {}
    v3_q = _fail_key_map(_load_json(v3_q_path)) if v3_q_path.exists() else {}

    v2_t_path = v2_dir / "transonic_guard_audit.json"
    v3_t_path = v3_dir / "transonic_guard_audit.json"
    v2_t = _fail_key_map(_load_json(v2_t_path)) if v2_t_path.exists() else {}
    v3_t = _fail_key_map(_load_json(v3_t_path)) if v3_t_path.exists() else {}

    datasets = sorted(
        set((v2_u.get("stats_by_dataset") or {}).keys())
        | set((v3_u.get("stats_by_dataset") or {}).keys())
    )
    per_dataset: dict[str, Any] = {}
    for ds in datasets:
        s2 = (v2_u.get("stats_by_dataset") or {}).get(ds, {})
        s3 = (v3_u.get("stats_by_dataset") or {}).get(ds, {})
        keys = (
            "raw_total",
            "rans_valid_total",
            "clean_and_panel_L1",
            "clean_panel_L1_failed",
            "valid_vjp",
            "quarantined_total",
            "transonic_ood_total",
            "rans_true_shock_count",
            "panel_inviscid_spike_count",
        )
        ds_cmp: dict[str, Any] = {}
        for k in keys:
            a = s2.get(k)
            b = s3.get(k)
            ds_cmp[k] = {
                "v2": a,
                "v3": b,
                "delta": (int(b) - int(a)) if (a is not None and b is not None) else None,
            }
        # Clean-RANS L1 failure transition analysis (exact key match).
        f2 = {k: v for k, v in v2_fails.items() if k[0] == ds}
        f3 = {k: v for k, v in v3_fails.items() if k[0] == ds}
        recovered = sorted(set(f2.keys()) - set(f3.keys()))
        regressed = sorted(set(f3.keys()) - set(f2.keys()))
        persistent = sorted(set(f2.keys()) & set(f3.keys()))

        # Separate any key that moved out into quarantine/transonic from genuine L1 changes.
        rec_moved_qt = [k for k in recovered if (k in v3_q or k in v3_t)]
        rec_true_l1 = [k for k in recovered if k not in v3_q and k not in v3_t]
        reg_from_qt = [k for k in regressed if (k in v2_q or k in v2_t)]
        reg_true_l1 = [k for k in regressed if k not in v2_q and k not in v2_t]

        ds_cmp["l1_failure_transitions"] = {
            "v2_failed_count": len(f2),
            "v3_failed_count": len(f3),
            "newly_recovered_to_L1_count": len(rec_true_l1),
            "recovered_moved_to_quarantine_or_ood": len(rec_moved_qt),
            "regressed_from_L1_to_fail_count": len(reg_true_l1),
            "appeared_from_prior_quarantine_or_ood": len(reg_from_qt),
            "persistent_failed_count": len(persistent),
            "v2_fail_status_counts": dict(Counter(_fail_status(r) for r in f2.values())),
            "v3_fail_status_counts": dict(Counter(_fail_status(r) for r in f3.values())),
            "recovered_status_breakdown_v2": dict(Counter(_fail_status(f2[k]) for k in rec_true_l1)),
            "regressed_status_breakdown_v3": dict(Counter(_fail_status(f3[k]) for k in reg_true_l1)),
            "recovered_examples": [
                {"split": k[1], "case_name": k[2], "v2_status": _fail_status(f2[k])}
                for k in rec_true_l1[:max_examples]
            ],
            "regressed_examples": [
                {"split": k[1], "case_name": k[2], "v3_status": _fail_status(f3[k])}
                for k in reg_true_l1[:max_examples]
            ],
        }
        per_dataset[ds] = ds_cmp

    v2_tot = int(v2_u.get("total_clean_l1_cases", 0))
    v3_tot = int(v3_u.get("total_clean_l1_cases", 0))
    v2_geoms = int(v2_u.get("total_clean_l1_geoms", 0))
    v3_geoms = int(v3_u.get("total_clean_l1_geoms", 0))
    v2_vjp = sum(int((v2_u.get("stats_by_dataset") or {}).get(ds, {}).get("valid_vjp") or 0) for ds in datasets)
    v3_vjp = sum(int((v3_u.get("stats_by_dataset") or {}).get(ds, {}).get("valid_vjp") or 0) for ds in datasets)

    prowim_cmp: dict[str, Any] = {}
    if prowim_v2_dir is not None:
        prowim_cmp["v2"] = _prowim_summary(prowim_v2_dir)
    if prowim_v3_dir is not None:
        prowim_cmp["v3"] = _prowim_summary(prowim_v3_dir)

    return {
        "schema": "dpanel_p3_v2_vs_v3_ab_v1",
        "v2_manifest_dir": str(v2_dir),
        "v3_manifest_dir": str(v3_dir),
        "v2_solver": {
            "precomputed_subdir": v2_u.get("precomputed_subdir", "precomputed_v2"),
            "dpanel_solver_version": v2_u.get("dpanel_solver_version"),
            "dpanel_solver_fp": v2_u.get("dpanel_solver_fp"),
            "dataset_fingerprint": v2_u.get("dataset_fingerprint"),
            "split_hash": v2_u.get("split_hash"),
        },
        "v3_solver": {
            "precomputed_subdir": v3_u.get("precomputed_subdir", "precomputed_v3"),
            "dpanel_solver_version": v3_u.get("dpanel_solver_version"),
            "dpanel_solver_fp": v3_u.get("dpanel_solver_fp"),
            "dataset_fingerprint": v3_u.get("dataset_fingerprint"),
            "split_hash": v3_u.get("split_hash"),
        },
        "overall": {
            "total_clean_l1_cases_v2": v2_tot,
            "total_clean_l1_cases_v3": v3_tot,
            "total_clean_l1_cases_delta": v3_tot - v2_tot,
            "total_clean_l1_geoms_v2": v2_geoms,
            "total_clean_l1_geoms_v3": v3_geoms,
            "total_clean_l1_geoms_delta": v3_geoms - v2_geoms,
            "total_valid_vjp_v2": v2_vjp,
            "total_valid_vjp_v3": v3_vjp,
            "total_valid_vjp_delta": v3_vjp - v2_vjp,
            "meets_v2_clean_l1_baseline": bool(v3_tot >= v2_tot),
        },
        "per_dataset": per_dataset,
        "external_prowim": prowim_cmp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare v2 vs v3 unified precomputed manifests.")
    parser.add_argument("--v2-dir", type=str, required=True, help="Directory holding backed-up v2 unified manifests")
    parser.add_argument("--v3-dir", type=str, required=True, help="Directory holding new v3 unified manifests")
    parser.add_argument("--prowim-v2", type=str, default="", help="Optional PROWIM precomputed_v2 dir")
    parser.add_argument("--prowim-v3", type=str, default="", help="Optional PROWIM precomputed_v3 dir")
    parser.add_argument("--out", type=str, required=True, help="Output JSON report path")
    parser.add_argument("--max-examples", type=int, default=40)
    args = parser.parse_args()

    report = compare_manifests(
        Path(args.v2_dir),
        Path(args.v3_dir),
        prowim_v2_dir=Path(args.prowim_v2) if args.prowim_v2 else None,
        prowim_v3_dir=Path(args.prowim_v3) if args.prowim_v3 else None,
        max_examples=args.max_examples,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ov = report["overall"]
    print(
        f"[ab_report] clean_L1: {ov['total_clean_l1_cases_v2']} -> {ov['total_clean_l1_cases_v3']} "
        f"(delta={ov['total_clean_l1_cases_delta']:+d}) | "
        f"valid_VJP: {ov['total_valid_vjp_v2']} -> {ov['total_valid_vjp_v3']} "
        f"(delta={ov['total_valid_vjp_delta']:+d}) | "
        f"meets_baseline={ov['meets_v2_clean_l1_baseline']} -> {out_path}",
        flush=True,
    )
    for ds, d in report["per_dataset"].items():
        tr = d["l1_failure_transitions"]
        print(
            f"  {ds:14s}: L1 {d['clean_and_panel_L1']['v2']} -> {d['clean_and_panel_L1']['v3']} "
            f"(+{tr['newly_recovered_to_L1_count']} recovered, -{tr['regressed_from_L1_to_fail_count']} regressed, "
            f"{tr['persistent_failed_count']} persistent)",
            flush=True,
        )


if __name__ == "__main__":
    main()
