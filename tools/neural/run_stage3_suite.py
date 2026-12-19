"""Reproducible Stage 3 cross-geometry decision matrix runner (100 train / 30 val, free-wake only).

Executes the full Stage 3 comparison on a locked geometry-disjoint split (never touching
official ``test``):
  - Route A: Direct RANS baseline (DirectAeroNet, 2 seeds)
  - Route C: Exact Free-Wake + APHYNITY F_a (hybrid_k3 2 seeds, no_token, cf_only, cp_only,
             additive, no-H1, true heterogeneous sensors)
  - Route D1: Fast cascade F_hat_p + frozen F_a (base Sobolev VJP vs swap-consistent)
  - Route D2: Single-network distilled student (surface+load distill 2 seeds + grad distill)
  - Unified Stage 3 audit: paired per-geom stats, OOD risk, mesh invariance, 3-tier gradients, plots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from tools.neural.training_common import _geometry_split_hash, _load_shards


def _build_locked_split(precomputed: Path, split_path: Path, *, n_val: int = 30, seed: int = 42) -> dict:
    if split_path.exists():
        return json.loads(split_path.read_text(encoding="utf-8"))
    recs, stats = _load_shards(precomputed / "shards" / "train", only_converged=True, require_rans=True, return_stats=True)
    geoms = sorted({r["geom_name"] for r in recs})
    if len(geoms) < n_val + 10:
        raise RuntimeError(f"Expected >= {n_val + 10} valid geometries in {precomputed}, found {len(geoms)}")
    rng = random.Random(seed)
    shuffled = list(geoms)
    rng.shuffle(shuffled)
    val_geoms = sorted(shuffled[:n_val])
    train_geoms = sorted(shuffled[n_val:])
    payload = {
        "schema": "dpanel_p3_locked_split_v2",
        "seed": seed,
        "dataset_fingerprint": stats.get("dataset_fingerprint"),
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "load_stats": stats,
        "hash": _geometry_split_hash(train_geoms, val_geoms, []),
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _run_step(label: str, cmd: list[str], done_marker: Path, *, force: bool = False) -> None:
    if not force and done_marker.exists():
        print(f"[stage3] SKIP {label} (exists: {done_marker})", flush=True)
        return
    print(f"\n[stage3] === RUN {label} ===", flush=True)
    print("[stage3] CMD:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Stage 3 step {label!r} failed with exit code {res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 cross-geometry decision matrix.")
    parser.add_argument("--precomputed", type=str, required=True)
    parser.add_argument("--rans-out", type=str, required=True, help="Output root under models/rans_head/<exp>")
    parser.add_argument("--surr-out", type=str, required=True, help="Output root under models/panel_surrogate/<exp>")
    parser.add_argument("--data-root", type=str, default="", help="Optional BlendedNet extracted root for Tier 2/3 & mesh invariance")
    parser.add_argument("--n-val-geoms", type=int, default=30)
    parser.add_argument("--epochs-corr", type=int, default=80)
    parser.add_argument("--epochs-direct", type=int, default=80)
    parser.add_argument("--epochs-surr", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    pre = Path(args.precomputed)
    rans_root = Path(args.rans_out)
    surr_root = Path(args.surr_out)
    rans_root.mkdir(parents=True, exist_ok=True)
    surr_root.mkdir(parents=True, exist_ok=True)

    split_path = rans_root / "locked_split_100_30.json"
    split = _build_locked_split(pre, split_path, n_val=args.n_val_geoms, seed=42)
    print(
        f"[stage3] Locked split {split_path} | hash={split['hash']} | "
        f"train_geoms={len(split['train_geoms'])} val_geoms={len(split['val_geoms'])}",
        flush=True,
    )

    common = [
        "--precomputed", str(pre),
        "--split-file", str(split_path),
        "--no-test",
        "--batch", str(args.batch),
        "--num-threads", str(args.num_threads),
        "--device", args.device,
    ]

    # 1. Route A: Direct RANS baseline (2 seeds)
    for seed in (42, 43):
        out = rans_root / f"route_a_direct_s{seed}"
        _run_step(
            f"route_a_direct_s{seed}",
            [
                py, "-u", "-m", "tools.neural.train_direct", *common,
                "--out", str(out), "--width", "92", "--edge-width", "24",
                "--epochs", str(args.epochs_direct), "--lr", "1.8e-3", "--seed", str(seed),
            ],
            out / "metrics.json",
            force=args.force,
        )

    # 2. Route C: Exact Free-Wake + APHYNITY F_a (headline 2 seeds + ablations)
    corr_jobs = [
        ("route_c_hybrid_k3_s42", ["--backbone", "hybrid_k3", "--seed", "42"]),
        ("route_c_hybrid_k3_s43", ["--backbone", "hybrid_k3", "--seed", "43"]),
        ("route_c_no_token_s42", ["--backbone", "no_token", "--seed", "42"]),
        ("route_c_cf_only_s42", ["--backbone", "hybrid_k3", "--correct-mode", "cf_only", "--seed", "42"]),
        ("route_c_cp_only_s42", ["--backbone", "hybrid_k3", "--correct-mode", "cp_only", "--seed", "42"]),
        ("route_c_additive_s42", ["--backbone", "hybrid_k3", "--head-mode", "additive", "--seed", "42"]),
        ("route_c_noh1_s42", ["--backbone", "hybrid_k3", "--h1-weight", "0.0", "--seed", "42"]),
        ("route_c_hetero_s42", ["--backbone", "hybrid_k3", "--integral-only-frac", "0.30", "--taps-only-frac", "0.20", "--seed", "42"]),
    ]
    for name, extra in corr_jobs:
        out = rans_root / name
        _run_step(
            name,
            [
                py, "-u", "-m", "tools.neural.train_correction", *common,
                "--out", str(out), "--width", "64", "--edge-width", "24",
                "--epochs", str(args.epochs_corr), "--lr", "1.5e-3", *extra,
            ],
            out / "metrics.json",
            force=args.force,
        )

    # Select headline Route C teacher (seed 42 best of Arm A vs Arm B).
    sc_a = json.loads((rans_root / "route_c_no_token_s42" / "metrics.json").read_text())["best_score"]
    sc_b = json.loads((rans_root / "route_c_hybrid_k3_s42" / "metrics.json").read_text())["best_score"]
    best_c_name = "route_c_hybrid_k3_s42" if sc_b <= sc_a else "route_c_no_token_s42"
    best_c_ckpt = rans_root / best_c_name / "best.pt"
    print(f"[stage3] Selected Route C winner on val: {best_c_name} (ArmA={sc_a:.4f}, ArmB={sc_b:.4f})", flush=True)

    # 3. Route D1: Fast Panel Surrogate F_hat_p + frozen F_a (base Sobolev vs swap-consistent)
    surr_jobs = [
        ("route_d1_base_s42", ["--vjp-weight", "0.5", "--swap-weight", "0.0", "--seed", "42"]),
        ("route_d1_swap_s42", ["--vjp-weight", "0.5", "--swap-weight", "1.0", "--seed", "42"]),
        ("route_d1_swap_s43", ["--vjp-weight", "0.5", "--swap-weight", "1.0", "--seed", "43"]),
    ]
    for name, extra in surr_jobs:
        out = surr_root / name
        _run_step(
            name,
            [
                py, "-u", "-m", "tools.neural.train_surrogate", *common,
                "--out", str(out), "--width", "92", "--use-k3", "--edge-width", "24",
                "--epochs", str(args.epochs_surr), "--lr", "2.0e-3",
                "--correction-ckpt", str(best_c_ckpt), *extra,
            ],
            out / "metrics.json",
            force=args.force,
        )

    # 4. Route D2: Single-network distilled student (surface+load 2 seeds + approx-grad distill)
    d2_jobs = [
        ("route_d2_distill_s42", ["--distill-weight", "0.5", "--grad-distill-weight", "0.0", "--seed", "42"]),
        ("route_d2_distill_s43", ["--distill-weight", "0.5", "--grad-distill-weight", "0.0", "--seed", "43"]),
        ("route_d2_grad_s42", ["--distill-weight", "0.5", "--grad-distill-weight", "0.25", "--seed", "42"]),
    ]
    for name, extra in d2_jobs:
        out = rans_root / name
        _run_step(
            name,
            [
                py, "-u", "-m", "tools.neural.train_direct", *common,
                "--out", str(out), "--width", "92", "--edge-width", "24",
                "--epochs", str(args.epochs_direct), "--lr", "1.8e-3",
                "--teacher-ckpt", str(best_c_ckpt), *extra,
            ],
            out / "metrics.json",
            force=args.force,
        )

    # 5. Unified Stage 3 Audit + 3-Tier Gradients + Mesh Invariance + Plots
    model_specs = [
        "physics=physics",
        f"route_a=direct:{rans_root / 'route_a_direct_s42' / 'best.pt'}",
        f"route_c=exact:{best_c_ckpt}",
        f"route_c_no_token=exact:{rans_root / 'route_c_no_token_s42' / 'best.pt'}",
        f"route_c_cf_only=exact:{rans_root / 'route_c_cf_only_s42' / 'best.pt'}",
        f"route_c_cp_only=exact:{rans_root / 'route_c_cp_only_s42' / 'best.pt'}",
        f"route_c_additive=exact:{rans_root / 'route_c_additive_s42' / 'best.pt'}",
        f"route_c_noh1=exact:{rans_root / 'route_c_noh1_s42' / 'best.pt'}",
        f"route_c_hetero=exact:{rans_root / 'route_c_hetero_s42' / 'best.pt'}",
        f"route_d1_base=fast:{surr_root / 'route_d1_base_s42' / 'best.pt'}:{best_c_ckpt}",
        f"route_d1_swap=fast:{surr_root / 'route_d1_swap_s42' / 'best.pt'}:{best_c_ckpt}",
        f"route_d2_distill=direct:{rans_root / 'route_d2_distill_s42' / 'best.pt'}",
        f"route_d2_grad=direct:{rans_root / 'route_d2_grad_s42' / 'best.pt'}",
    ]
    audit_cmd = [
        py, "-u", "-m", "tools.neural.audit_stage3",
        "--precomputed", str(pre),
        "--split-file", str(split_path),
        "--models", *model_specs,
        "--exact-ref", "route_c",
        "--out-json", str(rans_root / "stage3_audit_report.json"),
        "--plot-dir", str(rans_root),
        "--batch", str(args.batch),
        "--num-threads", str(args.num_threads),
        "--device", args.device,
    ]
    if args.data_root.strip():
        audit_cmd += ["--data-root", args.data_root]
    _run_step("audit_stage3", audit_cmd, rans_root / "stage3_audit_report.json", force=args.force)
    print("[stage3] SUITE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
