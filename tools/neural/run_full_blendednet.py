"""Reproducible full-scale BlendedNet training & validation audit pipeline (never reads official test).

Steps (resumable with strict step-signature invalidation):
  1. Lock a geometry-disjoint ``train/val`` split from ``shards/train`` using the
     unified canonical ``_geometry_split_hash`` (binding ``dataset_fingerprint``,
     ``seed``, and ``n_val``; never touches official ``shards/test``).
  2. Train full-scale baselines:
       - ``route_a_direct_s42``  (DirectAeroNet, 152k, no panel)
       - ``route_c_h1_020_s42``  (Exact free-wake + APHYNITY hybrid_k3, h1_weight=0.20)
       - ``route_c_h1_100_s42``  (Exact free-wake + APHYNITY hybrid_k3, h1_weight=1.00)
  3. Select the winning Route C teacher purely on ``val`` ``best_score``.
  4. Freeze the winning Route C and train ``route_d1_swap_s42``
     (PanelSurrogateNet, full width=92, use_k3, vjp_weight=0.5, swap_weight=1.0).
  5. Write a structured model manifest and run ``tools.neural.audit_stage3`` on ``val``
     with explicit ``--exact-ref`` binding.

Official ``shards/test`` is intentionally NOT evaluated here; once model selection
and calibration are locked, run the separate append-only ``tools.neural.eval_final_test``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from tools.neural.training_common import _geometry_split_hash, _load_shards, file_sha256


def _build_locked_split(
    precomputed: Path,
    split_path: Path,
    *,
    n_val: int = 100,
    seed: int = 42,
    force: bool = False,
) -> dict:
    recs, stats = _load_shards(
        precomputed / "shards" / "train", only_converged=True, require_rans=True, return_stats=True
    )
    dataset_fp = stats.get("dataset_fingerprint")
    if split_path.exists() and not force:
        saved = json.loads(split_path.read_text(encoding="utf-8"))
        saved_fp = saved.get("dataset_fingerprint")
        if (
            saved.get("seed") == seed
            and len(saved.get("val_geoms", [])) == n_val
            and (saved_fp is None or saved_fp == dataset_fp)
        ):
            # Verify unified hash matches the actual train/val lists.
            expected_h = _geometry_split_hash(saved["train_geoms"], saved["val_geoms"], [])
            if saved.get("hash") == expected_h:
                return saved
        raise RuntimeError(
            f"Existing split file {split_path} does not match current dataset/seed/n_val/hash "
            f"(saved_fp={saved_fp!r} vs cur_fp={dataset_fp!r}). Pass --force to rebuild split."
        )

    geoms = sorted({r["geom_name"] for r in recs})
    if len(geoms) < n_val + 50:
        raise RuntimeError(f"Expected >= {n_val + 50} valid geometries in {precomputed}, found {len(geoms)}")
    rng = random.Random(seed)
    shuffled = list(geoms)
    rng.shuffle(shuffled)
    val_geoms = sorted(shuffled[:n_val])
    train_geoms = sorted(shuffled[n_val:])
    payload = {
        "schema": "dpanel_p3_locked_split_v2",
        "seed": seed,
        "n_val": n_val,
        "dataset_fingerprint": dataset_fp,
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "load_stats": stats,
        "hash": _geometry_split_hash(train_geoms, val_geoms, []),
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = split_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, split_path)
    return payload


def _step_signature(label: str, cmd: list[str], extra_inputs: dict[str, object]) -> str:
    payload = {"label": label, "cmd": cmd, "inputs": extra_inputs}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _run_step(
    label: str,
    cmd: list[str],
    done_marker: Path,
    *,
    signature: str,
    force: bool = False,
) -> None:
    sig_path = done_marker.with_suffix(".sig.json")
    if not force and done_marker.exists() and sig_path.exists():
        saved_sig = json.loads(sig_path.read_text(encoding="utf-8")).get("signature")
        if saved_sig == signature:
            print(f"[full] SKIP {label} (verified signature {signature}: {done_marker})", flush=True)
            return
        print(
            f"[full] INVALIDATED {label} (saved sig={saved_sig!r} != current {signature!r}); re-running.",
            flush=True,
        )
    print(f"\n[full] === RUN {label} (sig={signature}) ===", flush=True)
    print("[full] CMD:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Full pipeline step {label!r} failed with exit code {res.returncode}")
    if not done_marker.exists():
        raise RuntimeError(f"Full pipeline step {label!r} did not produce expected artifact {done_marker}")
    tmp_sig = sig_path.with_suffix(".json.tmp")
    tmp_sig.write_text(json.dumps({"label": label, "signature": signature}, indent=2), encoding="utf-8")
    os.replace(tmp_sig, sig_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-scale BlendedNet train/val pipeline (no test access).")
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--skip-vsp-audits", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    pre = Path(args.precomputed)
    rans_root = Path(args.rans_out)
    surr_root = Path(args.surr_out)
    rans_root.mkdir(parents=True, exist_ok=True)
    surr_root.mkdir(parents=True, exist_ok=True)

    split_path = rans_root / f"locked_split_full_val{args.n_val_geoms}.json"
    split = _build_locked_split(pre, split_path, n_val=args.n_val_geoms, seed=args.seed, force=args.force)
    dataset_fp = split.get("dataset_fingerprint")
    split_hash = split["hash"]
    print(
        f"[full] Locked split {split_path} | hash={split_hash} fp={dataset_fp} | "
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
    base_inputs = {"dataset_fp": dataset_fp, "split_hash": split_hash}

    # 1. Full-scale Route A baseline (DirectAeroNet, 152k, no panel)
    out_a = rans_root / f"route_a_direct_s{args.seed}"
    cmd_a = [
        py, "-u", "-m", "tools.neural.train_direct", *common_corr,
        "--out", str(out_a), "--width", "92", "--edge-width", "24",
        "--epochs", str(args.epochs_direct), "--lr", "1.8e-3", "--seed", str(args.seed),
    ]
    _run_step(
        f"route_a_direct_s{args.seed}",
        cmd_a,
        out_a / "metrics.json",
        signature=_step_signature("route_a", cmd_a, base_inputs),
        force=args.force,
    )

    # 2. Full-scale Route C (hybrid_k3 Kirchhoff, h1_weight=0.20 vs 1.00)
    c_names = (f"route_c_h1_020_s{args.seed}", f"route_c_h1_100_s{args.seed}")
    for name, h1w in zip(c_names, ("0.20", "1.0")):
        out_c = rans_root / name
        cmd_c = [
            py, "-u", "-m", "tools.neural.train_correction", *common_corr,
            "--out", str(out_c), "--backbone", "hybrid_k3",
            "--width", "64", "--edge-width", "24",
            "--h1-weight", h1w, "--epochs", str(args.epochs_corr), "--lr", "1.5e-3", "--seed", str(args.seed),
        ]
        _run_step(
            name,
            cmd_c,
            out_c / "metrics.json",
            signature=_step_signature(name, cmd_c, base_inputs),
            force=args.force,
        )

    sc_020 = json.loads((rans_root / c_names[0] / "metrics.json").read_text())["best_score"]
    sc_100 = json.loads((rans_root / c_names[1] / "metrics.json").read_text())["best_score"]
    best_c_name = c_names[0] if sc_020 <= sc_100 else c_names[1]
    best_c_label = "route_c_h1_020" if best_c_name == c_names[0] else "route_c_h1_100"
    best_c_ckpt = rans_root / best_c_name / "best.pt"
    best_c_sha = file_sha256(best_c_ckpt)
    print(
        f"[full] Selected Route C winner on val: {best_c_name} "
        f"(h1_020={sc_020:.4f}, h1_100={sc_100:.4f}, sha={best_c_sha[:12]})",
        flush=True,
    )

    # 3. Full-scale Route D1-Swap (default width=92, use_k3, vjp=0.5, swap=1.0)
    out_d1 = surr_root / f"route_d1_swap_s{args.seed}"
    cmd_d1 = [
        py, "-u", "-m", "tools.neural.train_surrogate", *common_surr,
        "--out", str(out_d1), "--width", "92", "--use-k3", "--edge-width", "24",
        "--epochs", str(args.epochs_surr), "--lr", "1.5e-3",
        "--vjp-weight", "0.5", "--swap-weight", "1.0",
        "--correction-ckpt", str(best_c_ckpt), "--seed", str(args.seed),
    ]
    _run_step(
        f"route_d1_swap_s{args.seed}",
        cmd_d1,
        out_d1 / "metrics.json",
        signature=_step_signature("route_d1_swap", cmd_d1, {**base_inputs, "teacher_sha": best_c_sha}),
        force=args.force,
    )

    # 4. Write structured model manifest & run unified val audit (no test access)
    manifest = [
        {"name": "physics", "kind": "physics"},
        {"name": "route_a", "kind": "direct", "ckpt": str(out_a / "best.pt")},
        {"name": "route_c_h1_020", "kind": "exact", "ckpt": str(rans_root / c_names[0] / "best.pt")},
        {"name": "route_c_h1_100", "kind": "exact", "ckpt": str(rans_root / c_names[1] / "best.pt")},
        {
            "name": "route_d1_swap",
            "kind": "fast",
            "surrogate_ckpt": str(out_d1 / "best.pt"),
            "correction_ckpt": str(best_c_ckpt),
        },
    ]
    manifest_path = rans_root / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ckpt_shas = {
        "route_a": file_sha256(out_a / "best.pt"),
        "route_c_020": file_sha256(rans_root / c_names[0] / "best.pt"),
        "route_c_100": file_sha256(rans_root / c_names[1] / "best.pt"),
        "route_d1_swap": file_sha256(out_d1 / "best.pt"),
    }

    audit_cmd = [
        py, "-u", "-m", "tools.neural.audit_stage3",
        "--precomputed", str(pre),
        "--split-file", str(split_path),
        "--model-manifest", str(manifest_path),
        "--exact-ref", best_c_label,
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
    _run_step(
        "full_val_audit",
        audit_cmd,
        rans_root / "full_val_audit_report.json",
        signature=_step_signature("full_val_audit", audit_cmd, {**base_inputs, "ckpts": ckpt_shas}),
        force=args.force,
    )

    print(
        "\n[full] Train + Val pipeline complete (official test untouched).\n"
        f"[full] When ready for a single append-only final test run, invoke:\n"
        f"  {py} -u -m tools.neural.eval_final_test --precomputed {pre} "
        f"--model-manifest {manifest_path} --out-dir {rans_root} --run-label v1 "
        + (f"--data-root {args.data_root.strip()}" if args.data_root.strip() else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
