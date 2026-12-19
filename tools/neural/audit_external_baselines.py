"""Audit DPanel free-wake + flat-plate Cf_base baselines across all P3 datasets and emit joint manifest.

Reports per-dataset solver L1 convergence, exact VJP coverage, active Virtual Sensor
channels, and zero-network physical baseline errors (CL, CD, CMy, Cp, Cf, real taps,
shock-onset guard rate) without touching official test splits unless ``--include-test``
is explicitly requested for solver-health / baseline auditing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from panel.neural import AphynityCorrectionNet, HybridAeroModel, VirtualSensorSuite
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    _record_geom_entity,
    evaluate_model,
    filter_records_by_domain,
    load_multi_dataset_records,
)


def _zero_correction_physics_model(device: torch.device) -> HybridAeroModel:
    """Zero-initialized APHYNITY correction head => pure DPanel + analytic Cf_base baseline."""
    corr = AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,)).to(device)
    model = HybridAeroModel(corr).to(device).eval()
    return model


def _read_precompute_summary(pre_dir: Path, split: str) -> dict | None:
    p = pre_dir / "shards" / split / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _audit_split(
    pre_dir: Path,
    split: str,
    model: HybridAeroModel,
    sensors: VirtualSensorSuite,
    device: torch.device,
    *,
    batch_size: int = 32,
    require_shock_free_max095: bool = False,
) -> dict[str, object] | None:
    split_dir = pre_dir / "shards" / split
    if not (split_dir / "completed_cases.json").exists():
        return None

    recs, stats = _load_shards(
        split_dir, only_converged=True, require_rans=True, return_stats=True, require_manifest=True
    )
    recs_all, stats_all = _load_shards(
        split_dir, only_converged=False, require_rans=False, return_stats=True, require_manifest=True
    )
    summary = _read_precompute_summary(pre_dir, split)

    geoms_all = sorted({_record_geom_entity(r) for r in recs_all})
    geoms_valid = sorted({_record_geom_entity(r) for r in recs})
    out: dict[str, object] = {
        "split": split,
        "dataset_fingerprint": stats.get("dataset_fingerprint"),
        "raw_total_in_summary": int(summary["total_available"]) if summary else int(stats_all["total"]),
        "solved_total": int(stats_all["total"]),
        "valid_L1": int(stats["kept"]),
        "valid_L1_rate": round(float(stats["kept"]) / max(int(stats_all["total"]), 1), 4),
        "valid_VJP": int(stats["valid_vjp"]),
        "valid_VJP_rate_of_L1": round(float(stats["valid_vjp"]) / max(int(stats["kept"]), 1), 4),
        "n_geom_entities_solved": len(geoms_all),
        "n_geom_entities_valid": len(geoms_valid),
        "status_counts": summary.get("status_counts") if summary else None,
        "n_failures": len(summary.get("failures", [])) if summary else None,
        "mean_solve_seconds": (
            round(float(sum(float(r.get("solve_seconds", 0.0)) for r in recs_all) / max(len(recs_all), 1)), 3)
        ),
        "mean_vjp_seconds": (
            round(
                float(
                    sum(float(r.get("vjp_seconds", 0.0)) for r in recs_all if r.get("has_valid_vjp"))
                    / max(int(stats["valid_vjp"]), 1)
                ),
                3,
            )
            if int(stats["valid_vjp"]) > 0
            else None
        ),
    }

    if recs:
        eval_recs = recs
        if require_shock_free_max095:
            eval_recs, flt = filter_records_by_domain(recs, require_shock_free_max095=True)
            out["domain_filter"] = flt
            # Also audit the excluded transonic/supercritical subset for shock-guard verification!
            trans_recs = [r for r in recs if (r.get("meta") or {}).get("shock_free_max095") is False]
            if trans_recs:
                t_loader = DataLoader(
                    PrecomputedAeroDataset(trans_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases
                )
                t_ev = evaluate_model(model, t_loader, sensors, device)
                out["excluded_transonic_shock_guard"] = {
                    "count": t_ev["count"],
                    "shock_rate": t_ev["shock_rate"],
                    "CL_mae": t_ev["CL_mae"],
                    "CD_counts_mae": t_ev["CD_counts_mae"],
                    "taps_rmse": t_ev["taps_rmse"],
                }
        if eval_recs:
            loader = DataLoader(
                PrecomputedAeroDataset(eval_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases
            )
            ev = evaluate_model(model, loader, sensors, device)
            out["physics_baseline"] = {
                "count": ev["count"],
                "valid_counts": ev["valid_counts"],
                "missing_reasons": ev["missing_reasons"],
                "CL_mae": ev["CL_mae"],
                "CD_counts_mae": ev["CD_counts_mae"],
                "CD_counts_p95": ev["CD_counts_p95"],
                "CMy_mae": ev["CMy_mae"],
                "Cp_rmse": ev["Cp_rmse"],
                "Cf_rmse": ev["Cf_rmse"],
                "taps_rmse": ev["taps_rmse"],
                "taps_mae": ev["taps_mae"],
                "shock_rate": ev["shock_rate"],
                "regimes": ev["regimes"],
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit external P3 DPanel baselines and write joint manifest.")
    parser.add_argument("--data-root", type=str, default="/mnt/sda/zyx/Dpanel/data")
    parser.add_argument("--blendednet-split", type=str, default="/mnt/sda/zyx/Dpanel/models/rans_head/20261219_full_blendednet/locked_split_full_val100.json")
    parser.add_argument("--out-report", type=str, required=True)
    parser.add_argument("--out-manifest", type=str, default="")
    parser.add_argument("--include-test", action="store_true", help="Also report solver stats & physics baseline on test splits")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-threads", type=int, default=2)
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    data_root = Path(args.data_root)
    model = _zero_correction_physics_model(dev)
    sensors = VirtualSensorSuite()

    specs = [
        {
            "name": "blendednet",
            "precomputed_dir": data_root / "blendednet" / "precomputed_v2",
            "splits": ["train"] + (["test"] if args.include_test else []),
            "require_shock_free_max095": False,
            "split_file": args.blendednet_split if Path(args.blendednet_split).exists() else None,
        },
        {
            "name": "optiwing3d",
            "precomputed_dir": data_root / "optiwing3d" / "precomputed_v2",
            "splits": ["train", "val"] + (["test"] if args.include_test else []),
            "require_shock_free_max095": True,
        },
        {
            "name": "mf_vortexnet",
            "precomputed_dir": data_root / "mf_vortexnet" / "precomputed_v2",
            "splits": ["train", "val"],
            "require_shock_free_max095": False,
        },
        {
            "name": "double_delta",
            "precomputed_dir": data_root / "double_delta" / "precomputed_v2",
            "splits": ["train"] + (["test"] if args.include_test else []),
            "require_shock_free_max095": False,
            "val_fraction": 0.12,
        },
        {
            "name": "prowim",
            "precomputed_dir": data_root / "wind_tunnel" / "tud_prowim_camb" / "precomputed_v2",
            "splits": ["train", "val"],
            "require_shock_free_max095": False,
        },
    ]

    report: dict[str, object] = {
        "schema": "dpanel_p3_external_baselines_v1",
        "data_root": str(data_root),
        "include_test": bool(args.include_test),
        "datasets": {},
    }
    manifest_entries: list[dict[str, object]] = []

    for sp_cfg in specs:
        name = str(sp_cfg["name"])
        pre_dir = Path(sp_cfg["precomputed_dir"])
        if not (pre_dir / "shards" / "train" / "completed_cases.json").exists():
            report["datasets"][name] = {"status": "not_precomputed", "precomputed_dir": str(pre_dir)}
            continue

        ds_rep: dict[str, object] = {"status": "ready", "precomputed_dir": str(pre_dir), "splits": {}}
        for sp in sp_cfg["splits"]:
            s_out = _audit_split(
                pre_dir,
                sp,
                model,
                sensors,
                dev,
                require_shock_free_max095=bool(sp_cfg["require_shock_free_max095"]),
            )
            if s_out is not None:
                ds_rep["splits"][sp] = s_out
                pb = s_out.get("physics_baseline") or {}
                print(
                    f"[audit:{name}:{sp}] L1={s_out['valid_L1']}/{s_out['solved_total']} "
                    f"({100.0 * s_out['valid_L1_rate']:.1f}%) VJP={s_out['valid_VJP']} | "
                    f"base CL={pb.get('CL_mae')} CD={pb.get('CD_counts_mae')}cts "
                    f"Cp={pb.get('Cp_rmse')} taps={pb.get('taps_rmse')} shock={pb.get('shock_rate')}",
                    flush=True,
                )
        report["datasets"][name] = ds_rep

        m_entry: dict[str, object] = {
            "name": name,
            "precomputed_dir": str(pre_dir),
            "require_shock_free_max095": bool(sp_cfg["require_shock_free_max095"]),
        }
        if sp_cfg.get("split_file"):
            m_entry["split_file"] = str(sp_cfg["split_file"])
        elif "val_fraction" in sp_cfg:
            m_entry["val_fraction"] = float(sp_cfg["val_fraction"])
        manifest_entries.append(m_entry)

    if args.out_manifest.strip():
        mp = Path(args.out_manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps({"schema": "dpanel_p3_joint_manifest_v1", "datasets": manifest_entries}, indent=2), encoding="utf-8")
        # Dry-run strict multi-dataset isolation check (train + val ONLY, official test locked!).
        loaded = load_multi_dataset_records(mp, load_test=False)
        report["joint_manifest_check"] = {
            "manifest_path": str(mp),
            "n_datasets": len(manifest_entries),
            "dataset_fingerprint": loaded["dataset_fingerprint"],
            "split_hash": loaded["split_hash"],
            "train_cases": len(loaded["train_recs"]),
            "val_cases": len(loaded["val_recs"]),
            "train_geoms": len(loaded["train_geoms"]),
            "val_geoms": len(loaded["val_geoms"]),
            "per_dataset_counts": {k: v["final_counts"] for k, v in loaded["load_stats"].items()},
            "isolation_verified": True,
        }
        print(
            f"[audit:joint] VERIFIED {len(manifest_entries)} datasets | "
            f"train={len(loaded['train_recs'])} val={len(loaded['val_recs'])} "
            f"fp={loaded['dataset_fingerprint']} split={loaded['split_hash']}",
            flush=True,
        )

    out_p = Path(args.out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] Report written to {out_p}", flush=True)


if __name__ == "__main__":
    main()
