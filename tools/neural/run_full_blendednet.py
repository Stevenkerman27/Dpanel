"""Reproducible full-scale BlendedNet training & blind-test audit pipeline.

Steps (all resumable via existing ``metrics.json`` markers):
  1. Lock a geometry-disjoint ``train/val`` split from ``shards/train`` (never touches
     official ``shards/test`` during training or hyperparameter selection).
  2. Train full-scale baselines:
       - ``route_a``          (DirectAeroNet, 152k, no panel)
       - ``route_c_h1_020``   (Exact free-wake + APHYNITY hybrid_k3, h1_weight=0.20)
       - ``route_c_h1_100``   (Exact free-wake + APHYNITY hybrid_k3, h1_weight=1.00)
  3. Select the winning Route C teacher purely on ``val`` ``best_score``.
  4. Freeze the winning Route C and train ``route_d1_swap``
     (PanelSurrogateNet, full width=92, use_k3, vjp_weight=0.5, swap_weight=1.0).
  5. Run ``tools.neural.audit_stage3`` on ``val`` (including Tier 1/2/3 gradients,
     mesh invariance, OOD risk separation, and plots).
  6. Perform one final blind evaluation on official ``shards/test`` and write
     ``full_blind_test_report.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import torch
from torch.utils.data import DataLoader

from panel.neural import AphynityCorrectionNet, HybridAeroModel, VirtualSensorSuite
from tools.neural.audit_stage3 import (
    _aggregate_per_geometry,
    _load_model_spec,
    _ood_risk_breakdown,
    _paired_summary,
)
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    evaluate_model,
)


def _build_locked_split(precomputed: Path, split_path: Path, *, n_val: int = 100, seed: int = 42) -> dict:
    if split_path.exists():
        return json.loads(split_path.read_text(encoding="utf-8"))
    recs, stats = _load_shards(precomputed / "shards" / "train", only_converged=True, require_rans=True, return_stats=True)
    geoms = sorted({r["geom_name"] for r in recs})
    if len(geoms) < n_val + 50:
        raise RuntimeError(f"Expected >= {n_val + 50} valid geometries in {precomputed}, found {len(geoms)}")
    rng = random.Random(seed)
    shuffled = list(geoms)
    rng.shuffle(shuffled)
    val_geoms = sorted(shuffled[:n_val])
    train_geoms = sorted(shuffled[n_val:])
    payload = {
        "schema": "dpanel_p3_locked_split_v1",
        "seed": seed,
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "load_stats": stats,
    }
    payload["hash"] = hashlib.sha256(
        json.dumps({"train": train_geoms, "val": val_geoms}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _run_step(label: str, cmd: list[str], done_marker: Path, *, force: bool = False) -> None:
    if not force and done_marker.exists():
        print(f"[full] SKIP {label} (exists: {done_marker})", flush=True)
        return
    print(f"\n[full] === RUN {label} ===", flush=True)
    print("[full] CMD:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Full pipeline step {label!r} failed with exit code {res.returncode}")


def _evaluate_blind_test(
    precomputed: Path,
    rans_root: Path,
    surr_root: Path,
    best_c_name: str,
    *,
    batch: int,
    device: torch.device,
) -> dict:
    test_recs, test_stats = _load_shards(
        precomputed / "shards" / "test",
        only_converged=True,
        require_rans=True,
        return_stats=True,
    )
    loader = DataLoader(
        PrecomputedAeroDataset(test_recs, seed=99),
        batch_size=batch,
        shuffle=False,
        collate_fn=_collate_cases,
    )
    sensors = VirtualSensorSuite()
    best_c_ckpt = rans_root / best_c_name / "best.pt"
    specs = [
        "physics=physics",
        f"route_a=direct:{rans_root / 'route_a_direct_s42' / 'best.pt'}",
        f"route_c_h1_020=exact:{rans_root / 'route_c_h1_020_s42' / 'best.pt'}",
        f"route_c_h1_100=exact:{rans_root / 'route_c_h1_100_s42' / 'best.pt'}",
        f"route_d1_swap=fast:{surr_root / 'route_d1_swap_s42' / 'best.pt'}:{best_c_ckpt}",
    ]
    models = [_load_model_spec(s, device) for s in specs]

    print(
        f"\n[full] === BLIND TEST EVAL ({len(test_recs)} L1 cases, "
        f"{len({r['geom_name'] for r in test_recs})} geoms) ===",
        flush=True,
    )
    evals: dict[str, dict] = {}
    per_geom: dict[str, dict[str, dict[str, float]]] = {}
    ood_risk: dict[str, dict] = {}

    for name, kind, mod in models:
        if kind == "physics":
            dummy = HybridAeroModel(
                AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,))
            ).to(device).eval()
            res = evaluate_model(dummy, loader, sensors, device, use_fast_mode=False, return_per_case=True)
        elif kind == "fast":
            res = evaluate_model(mod, loader, sensors, device, use_fast_mode=True, return_per_case=True)
        else:
            res = evaluate_model(mod, loader, sensors, device, use_fast_mode=False, return_per_case=True)

        pc = res.pop("per_case")
        evals[name] = res
        per_geom[name] = _aggregate_per_geometry(pc)
        ood_risk[name] = _ood_risk_breakdown(pc)
        print(
            f"[blind-test] {name:16s} | CL={res['CL_mae']:.4f} CD={res['CD_counts_mae']:.1f}cts "
            f"(P95 {res['CD_counts_p95']:.1f}, p={res['CD_pressure_counts_mae']:.1f}/f={res['CD_friction_counts_mae']:.1f}) "
            f"CMy={res['CMy_mae']:.4f} | Cp={res['Cp_rmse']:.4f} Cf={res['Cf_rmse']:.5f} | ood={100*res['ood_rate']:.1f}%",
            flush=True,
        )

    best_c_key = "route_c_h1_020" if "020" in best_c_name else "route_c_h1_100"
    paired = {
        f"{best_c_key}_vs_route_a": _paired_summary(per_geom[best_c_key], per_geom["route_a"]),
        "route_d1_swap_vs_route_a": _paired_summary(per_geom["route_d1_swap"], per_geom["route_a"]),
        f"route_d1_swap_vs_{best_c_key}": _paired_summary(per_geom["route_d1_swap"], per_geom[best_c_key]),
        "vs_physics": {n: _paired_summary(per_geom[n], per_geom["physics"]) for n in per_geom if n != "physics"},
    }

    report = {
        "schema": "dpanel_p3_full_blind_test_v1",
        "best_c_name": best_c_name,
        "test_load_stats": test_stats,
        "n_test_cases": len(test_recs),
        "n_test_geoms": len({r["geom_name"] for r in test_recs}),
        "evaluations": evals,
        "ood_risk": ood_risk,
        "paired_per_geometry": paired,
    }
    out_path = rans_root / "full_blind_test_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[full] Blind test report written to {out_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-scale BlendedNet training & blind-test audit.")
    parser.add_argument("--precomputed", type=str, required=True)
    parser.add_argument("--rans-out", type=str, required=True)
    parser.add_argument("--surr-out", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--n-val-geoms", type=int, default=100)
    parser.add_argument("--epochs-corr", type=int, default=60)
    parser.add_argument("--epochs-direct", type=int, default=60)
    parser.add_argument("--epochs-surr", type=int, default=45)
    parser.add_argument("--batch-corr", type=int, default=64)
    parser.add_argument("--batch-surr", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--skip-vsp-audits", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    py = sys.executable
    pre = Path(args.precomputed)
    rans_root = Path(args.rans_out)
    surr_root = Path(args.surr_out)
    rans_root.mkdir(parents=True, exist_ok=True)
    surr_root.mkdir(parents=True, exist_ok=True)

    split_path = rans_root / f"locked_split_full_val{args.n_val_geoms}.json"
    split = _build_locked_split(pre, split_path, n_val=args.n_val_geoms, seed=42)
    print(
        f"[full] Locked split {split_path} | hash={split['hash']} | "
        f"train_geoms={len(split['train_geoms'])} val_geoms={len(split['val_geoms'])}",
        flush=True,
    )

    common_corr = [
        "--precomputed", str(pre),
        "--split-file", str(split_path),
        "--no-test",
        "--batch", str(args.batch_corr),
        "--num-threads", str(args.num_threads),
        "--device", args.device,
    ]
    common_surr = [
        "--precomputed", str(pre),
        "--split-file", str(split_path),
        "--no-test",
        "--batch", str(args.batch_surr),
        "--num-threads", str(args.num_threads),
        "--device", args.device,
    ]

    # 1. Full-scale Route A baseline (DirectAeroNet, 152k, no panel)
    out_a = rans_root / "route_a_direct_s42"
    _run_step(
        "route_a_direct_s42",
        [
            py, "-u", "-m", "tools.neural.train_direct", *common_corr,
            "--out", str(out_a), "--width", "92", "--edge-width", "24",
            "--epochs", str(args.epochs_direct), "--lr", "1.8e-3", "--seed", "42",
        ],
        out_a / "metrics.json",
        force=args.force,
    )

    # 2. Full-scale Route C (hybrid_k3 Kirchhoff, h1_weight=0.20 vs 1.00)
    for name, h1w in (("route_c_h1_020_s42", "0.20"), ("route_c_h1_100_s42", "1.0")):
        out_c = rans_root / name
        _run_step(
            name,
            [
                py, "-u", "-m", "tools.neural.train_correction", *common_corr,
                "--out", str(out_c), "--backbone", "hybrid_k3",
                "--width", "64", "--edge-width", "24",
                "--h1-weight", h1w, "--epochs", str(args.epochs_corr), "--lr", "1.5e-3", "--seed", "42",
            ],
            out_c / "metrics.json",
            force=args.force,
        )

    sc_020 = json.loads((rans_root / "route_c_h1_020_s42" / "metrics.json").read_text())["best_score"]
    sc_100 = json.loads((rans_root / "route_c_h1_100_s42" / "metrics.json").read_text())["best_score"]
    best_c_name = "route_c_h1_020_s42" if sc_020 <= sc_100 else "route_c_h1_100_s42"
    best_c_ckpt = rans_root / best_c_name / "best.pt"
    print(f"[full] Selected Route C winner on val: {best_c_name} (h1_020={sc_020:.4f}, h1_100={sc_100:.4f})", flush=True)

    # 3. Full-scale Route D1-Swap (default width=92, use_k3, vjp=0.5, swap=1.0)
    out_d1 = surr_root / "route_d1_swap_s42"
    _run_step(
        "route_d1_swap_s42",
        [
            py, "-u", "-m", "tools.neural.train_surrogate", *common_surr,
            "--out", str(out_d1), "--width", "92", "--use-k3", "--edge-width", "24",
            "--epochs", str(args.epochs_surr), "--lr", "1.5e-3",
            "--vjp-weight", "0.5", "--swap-weight", "1.0",
            "--correction-ckpt", str(best_c_ckpt), "--seed", "42",
        ],
        out_d1 / "metrics.json",
        force=args.force,
    )

    # 4. Unified val audit (with Tier 1/2/3 gradients, mesh invariance, OOD risk, plots)
    audit_cmd = [
        py, "-u", "-m", "tools.neural.audit_stage3",
        "--precomputed", str(pre),
        "--split-file", str(split_path),
        "--models",
        "physics=physics",
        f"route_a=direct:{out_a / 'best.pt'}",
        f"route_c_h1_020=exact:{rans_root / 'route_c_h1_020_s42' / 'best.pt'}",
        f"route_c_h1_100=exact:{rans_root / 'route_c_h1_100_s42' / 'best.pt'}",
        f"route_d1_swap=fast:{out_d1 / 'best.pt'}:{best_c_ckpt}",
        "--out-json", str(rans_root / "full_val_audit_report.json"),
        "--plot-dir", str(rans_root),
        "--batch", str(args.batch_surr),
        "--num-threads", str(args.num_threads),
        "--device", args.device,
    ]
    if args.data_root.strip():
        audit_cmd.extend(["--data-root", args.data_root.strip()])
    if args.skip_vsp_audits:
        audit_cmd.append("--skip-vsp-audits")
    _run_step("full_val_audit", audit_cmd, rans_root / "full_val_audit_report.json", force=args.force)

    # 5. Final blind evaluation on official shards/test
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    _evaluate_blind_test(pre, rans_root, surr_root, best_c_name, batch=args.batch_surr, device=dev)


if __name__ == "__main__":
    main()
