"""Standalone, append-only final test evaluation entry point for DPanel P3.

Keeps official test evaluation completely isolated from development training and
model selection:
  - Refuses to overwrite existing report files (uses exclusive create ``"x"``);
  - Appends every evaluation event (timestamp, model SHA-256 hashes, dataset
    fingerprint, split hash, accessed split, and reason) to ``test_eval_ledger.jsonl``;
  - Restores APHYNITY ``al_state`` tolerances so constraint violations are evaluated;
  - Reports common L1-valid paired intersection, OOD risk stratification & tail-error
    recall, and optional full-denominator raw-table coverage for panel-free routes (A / D1).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    VirtualSensorSuite,
    face_connected_components,
    face_neighbors_k3,
    surface_geometry_from_xyz,
)
from tools.neural.audit_stage3 import (
    _aggregate_per_geometry,
    _load_model_entry,
    _ood_risk_breakdown,
    _paired_summary,
    _parse_spec_to_entry,
)
from tools.neural.blendednet_io import load_blendednet_cases
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    evaluate_model,
)


@torch.no_grad()
def _eval_raw_coverage_for_entry(
    entry: dict[str, object],
    raw_cases: list,
    mesh_dir: Path,
    l1_case_names: set[str],
    sharded_case_names: set[str],
    device: torch.device,
    *,
    tail_cd_threshold: float = 25.0,
) -> dict[str, object]:
    """Evaluate a panel-free model (direct A or fast D1) over ALL raw cases including L1 failures."""
    kind = str(entry["kind"])
    mod = entry["module"]
    if kind not in ("direct", "fast") or mod is None:
        return {"skipped": f"route kind {kind!r} requires exact DPanel L1 solve"}

    geom_cache: dict[str, object] = {}
    rows_by_group: dict[str, list[dict]] = {
        "L1_valid": [],
        "L1_failed": [],
        "unsharded": [],
        "all_raw": [],
    }
    missing_meshes: list[str] = []

    for c in raw_cases:
        gname = c.geom_name
        if gname not in geom_cache:
            mp = mesh_dir / f"{gname}.npz"
            if not mp.exists():
                missing_meshes.append(gname)
                continue
            npz = np.load(mp)
            xyz = np.asarray(npz["xyz"], dtype=np.float32)
            faces = np.asarray(npz["faces"], dtype=np.int64)
            nbr, nmask = face_neighbors_k3(faces)
            comp = face_connected_components(nbr, nmask)
            g = surface_geometry_from_xyz(
                torch.from_numpy(xyz).to(device),
                torch.from_numpy(faces).to(device),
                neighbors=nbr.to(device=device, dtype=torch.long),
                neighbor_mask=nmask.to(device=device, dtype=torch.bool),
                ref_area=1.0,
                ref_chord=1.0,
                ref_point=(0.0, 0.0, 0.0),
                component_id=comp.to(device=device, dtype=torch.long),
            )
            geom_cache[gname] = g
        g = geom_cache[gname]
        if kind == "direct":
            out = mod(g, float(c.alpha_deg), float(c.mach), float(c.reynolds))
        else:
            out = mod(g, float(c.alpha_deg), float(c.mach), float(c.reynolds), panel_outlet=None)
        pred_cl = float(out["CL"][0].cpu())
        pred_cd = float(out["CD"][0].cpu())
        pred_cm = float(out["CM_y"][0].cpu())
        guards = out["guards"]
        tm_cal = bool(guards.get("trust_monitor_calibrated", "ood_warning" in guards))
        ood_flag = bool(guards["ood_warning"][0].cpu()) if (tm_cal and "ood_warning" in guards) else None
        row = {
            "case_name": c.case_name,
            "geom_name": gname,
            "alpha_deg": float(c.alpha_deg),
            "CL_err": abs(pred_cl - float(c.cl)),
            "CD_counts_err": abs(pred_cd - float(c.cd)) * 1e4,
            "CMy_err": abs(pred_cm - float(c.cmy)),
            "ood": ood_flag,
            "shock": bool(guards["shock_onset_warning"][0].cpu()),
        }
        rows_by_group["all_raw"].append(row)
        if c.case_name in l1_case_names:
            rows_by_group["L1_valid"].append(row)
        elif c.case_name in sharded_case_names:
            rows_by_group["L1_failed"].append(row)
        else:
            rows_by_group["unsharded"].append(row)

    def _summarize(rows: list[dict]) -> dict[str, object]:
        if not rows:
            return {"count": 0}
        cl = np.array([r["CL_err"] for r in rows], dtype=np.float64)
        cd = np.array([r["CD_counts_err"] for r in rows], dtype=np.float64)
        cm = np.array([r["CMy_err"] for r in rows], dtype=np.float64)
        return {
            "count": len(rows),
            "n_geoms": len({r["geom_name"] for r in rows}),
            "CL_mae": float(cl.mean()),
            "CD_counts_mae": float(cd.mean()),
            "CD_counts_p95": float(np.percentile(cd, 95)),
            "CMy_mae": float(cm.mean()),
            "ood_risk": _ood_risk_breakdown(rows, tail_cd_threshold=tail_cd_threshold),
        }

    return {
        "missing_meshes": sorted(set(missing_meshes)),
        "groups": {k: _summarize(v) for k, v in rows_by_group.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Append-only final official test evaluator for DPanel P3.")
    parser.add_argument("--precomputed", type=str, required=True, help="Directory containing shards/test")
    parser.add_argument("--split", type=str, default="test", help="Split name under shards/ (default: test)")
    parser.add_argument("--model-manifest", type=str, default="", help="JSON list of structured model entries")
    parser.add_argument("--models", nargs="*", default=[], help="Optional CLI specs: name=kind[:path1[|path2]]")
    parser.add_argument("--allow-teacher-mismatch", action="store_true")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory for append-only report & ledger")
    parser.add_argument("--run-label", type=str, required=True, help="Unique run tag (refuses overwrite)")
    parser.add_argument("--reason", type=str, default="frozen_final_eval", help="Audit reason recorded in ledger")
    parser.add_argument("--data-root", type=str, default="", help="Optional BlendedNet root for full raw coverage")
    parser.add_argument("--mesh-dir", type=str, default="", help="Optional mesh npz dir for full raw coverage")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    entries: list[dict[str, object]] = []
    if args.model_manifest.strip():
        entries.extend(json.loads(Path(args.model_manifest).read_text(encoding="utf-8")))
    for s in args.models:
        entries.append(_parse_spec_to_entry(s))
    if not entries:
        raise ValueError("Must provide --model-manifest or --models")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"final_eval_{args.split}_{args.run_label}.json"
    if report_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing final evaluation report {report_path}. "
            "Use a new --run-label and document --reason so test access history remains append-only."
        )

    shard_dir = Path(args.precomputed) / "shards" / args.split
    all_sharded, _ = _load_shards(shard_dir, only_converged=False, require_rans=True, return_stats=True)
    l1_recs, l1_stats = _load_shards(shard_dir, only_converged=True, require_rans=True, return_stats=True)
    if not l1_recs:
        raise RuntimeError(f"No L1-valid records found in {shard_dir}")

    loader = DataLoader(
        PrecomputedAeroDataset(l1_recs, seed=99),
        batch_size=args.batch,
        shuffle=False,
        collate_fn=_collate_cases,
    )
    sensors = VirtualSensorSuite()
    loaded_entries = [
        _load_model_entry(e, dev, verify_teacher=(not args.allow_teacher_mismatch)) for e in entries
    ]

    evals: dict[str, dict] = {}
    per_geom: dict[str, dict[str, dict[str, float | int | None]]] = {}
    ood_risk: dict[str, dict] = {}
    model_meta = {str(e["name"]): e["meta"] for e in loaded_entries}

    for entry in loaded_entries:
        name = str(entry["name"])
        kind = str(entry["kind"])
        mod = entry["module"]
        al_obj = entry["al"]
        if kind == "physics":
            dummy = HybridAeroModel(
                AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,))
            ).to(dev).eval()
            res = evaluate_model(dummy, loader, sensors, dev, al=None, use_fast_mode=False, return_per_case=True)
        elif kind == "fast":
            res = evaluate_model(mod, loader, sensors, dev, al=al_obj, use_fast_mode=True, return_per_case=True)
        else:
            res = evaluate_model(mod, loader, sensors, dev, al=al_obj, use_fast_mode=False, return_per_case=True)
        pc = res.pop("per_case")
        evals[name] = res
        per_geom[name] = _aggregate_per_geometry(pc)
        ood_risk[name] = _ood_risk_breakdown(pc)
        fmt = lambda v, f=".4f", sc=1.0: "null" if v is None else format(float(v) * sc, f)
        print(
            f"[final_eval:{args.split}] {name:18s} | CL={fmt(res['CL_mae'])} "
            f"CD={fmt(res['CD_counts_mae'], '.1f')}cts (P95 {fmt(res['CD_counts_p95'], '.1f')}) "
            f"CMy={fmt(res['CMy_mae'])} | Cp={fmt(res['Cp_rmse'])} Cf={fmt(res['Cf_rmse'], '.5f')} "
            f"| ood={fmt(res['ood_rate'], '.1f', 100.0)}% viol={fmt(res['max_constraint_violation'], '.5f')}",
            flush=True,
        )

    paired: dict[str, dict] = {}
    for ref_key in ("physics", "route_a"):
        if ref_key in per_geom:
            paired[f"vs_{ref_key}"] = {
                n: _paired_summary(per_geom[n], per_geom[ref_key])
                for n in per_geom
                if n != ref_key
            }

    raw_coverage: dict[str, object] | None = None
    raw_total_count: int | None = None
    if args.data_root.strip():
        droot = Path(args.data_root)
        mdir = Path(args.mesh_dir) if args.mesh_dir.strip() else (Path(args.precomputed) / "vsp_meshes" / args.split)
        raw_cases = load_blendednet_cases(droot, args.split, only_existing_vtk=False)
        raw_total_count = len(raw_cases)
        l1_names = {str(r["case_name"]) for r in l1_recs}
        sharded_names = {str(r["case_name"]) for r in all_sharded}
        raw_coverage = {
            "raw_table_rows": raw_total_count,
            "sharded_rows": len(sharded_names),
            "l1_valid_rows": len(l1_names),
            "models": {
                str(e["name"]): _eval_raw_coverage_for_entry(e, raw_cases, mdir, l1_names, sharded_names, dev)
                for e in loaded_entries
            },
        }

    ts_utc = datetime.now(timezone.utc).isoformat()
    report = {
        "schema": "dpanel_p3_final_eval_v2",
        "timestamp_utc": ts_utc,
        "split_accessed": args.split,
        "run_label": args.run_label,
        "reason": args.reason,
        "dataset_fingerprint": l1_stats.get("dataset_fingerprint"),
        "denominators": {
            "raw_table_rows": raw_total_count,
            "sharded_rows": len(all_sharded),
            "l1_valid_intersection_rows": len(l1_recs),
            "l1_valid_intersection_geoms": len({r["geom_name"] for r in l1_recs}),
        },
        "load_stats": l1_stats,
        "model_provenance": model_meta,
        "evaluations_l1_intersection": evals,
        "ood_risk_l1_intersection": ood_risk,
        "paired_per_geometry_l1_intersection": paired,
        "full_raw_coverage": raw_coverage,
    }
    with report_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ledger_path = out_dir / "test_eval_ledger.jsonl"
    ledger_row = {
        "timestamp_utc": ts_utc,
        "split_accessed": args.split,
        "run_label": args.run_label,
        "reason": args.reason,
        "report_file": report_path.name,
        "dataset_fingerprint": l1_stats.get("dataset_fingerprint"),
        "models": {
            k: {
                mk: mv
                for mk, mv in v.items()
                if mk in ("kind", "ckpt_sha256", "surrogate_sha256", "correction_sha256", "split_hash")
            }
            for k, v in model_meta.items()
        },
    }
    with ledger_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(ledger_row) + "\n")
    print(f"[final_eval] Appended report {report_path} and ledger {ledger_path}", flush=True)


if __name__ == "__main__":
    main()
