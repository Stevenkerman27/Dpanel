"""Unified CLI to precompute DPanel free-wake baselines + exact VJP on external P3 datasets.

All DPanel solving, VJP differentiation, 6D load-preserving surface projection,
content-signature resume checks, and atomic sharding are delegated to
``tools.neural.precompute_engine.precompute_cases``.

Examples on .58 GPU 0:
    python -u -m tools.neural.precompute_external --dataset prowim \\
        --data-root /mnt/sda/zyx/Dpanel/data/wind_tunnel/tud_prowim_camb \\
        --out /mnt/sda/zyx/Dpanel/data/wind_tunnel/tud_prowim_camb/precomputed_v2 \\
        --splits train val --compute-vjp --device cuda

    python -u -m tools.neural.precompute_external --dataset mf_vortexnet \\
        --data-root /mnt/sda/zyx/Dpanel/data/mf_vortexnet \\
        --out /mnt/sda/zyx/Dpanel/data/mf_vortexnet/precomputed_v2 \\
        --splits train val --iterations 30 --core-radius 0.10 --compute-vjp --device cuda

    python -u -m tools.neural.precompute_external --dataset optiwing3d \\
        --data-root /mnt/sda/zyx/Dpanel/data/optiwing3d \\
        --out /mnt/sda/zyx/Dpanel/data/optiwing3d/precomputed_v2 \\
        --splits train val test --compute-vjp --device cuda

    python -u -m tools.neural.precompute_external --dataset double_delta \\
        --data-root /mnt/sda/zyx/Dpanel/data/double_delta \\
        --out /mnt/sda/zyx/Dpanel/data/double_delta/precomputed_v2 \\
        --splits train test --iterations 35 --core-radius 0.15 --compute-vjp --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tools.neural.external_adapters import (
    build_double_delta_specs,
    build_mf_vortexnet_specs,
    build_optiwing3d_specs,
    build_prowim_specs,
)
from tools.neural.precompute_engine import PRECOMPUTE_SCHEMA, precompute_cases

DEFAULT_SOLVER_PRESETS: dict[str, dict[str, object]] = {
    "prowim": {"splits": ["train", "val"], "iterations": 20, "core_radius": 0.08, "shard_size": 32},
    "optiwing3d": {"splits": ["train", "val", "test"], "iterations": 20, "core_radius": 0.08, "shard_size": 64},
    "mf_vortexnet": {"splits": ["train", "val"], "iterations": 30, "core_radius": 0.10, "shard_size": 64},
    "double_delta": {"splits": ["train", "test"], "iterations": 35, "core_radius": 0.15, "shard_size": 64},
}


def precompute_external_dataset(
    dataset: str,
    data_root: Path,
    out_dir: Path,
    splits: list[str],
    *,
    device: str = "cuda",
    wake_mode: str = "free_filament",
    iterations: int | None = None,
    max_nfev: int = 320,
    core_radius: float | None = None,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    shard_size: int | None = None,
    preserve_loads: bool = True,
    compute_vjp: bool = True,
    backfill_vjp: bool = False,
    max_cases: int = 0,
    max_geoms: int = 0,
) -> dict[str, object]:
    preset = DEFAULT_SOLVER_PRESETS[dataset]
    eff_iters = int(preset["iterations"] if iterations is None else iterations)
    eff_core = float(preset["core_radius"] if core_radius is None else core_radius)
    eff_shard = int(preset["shard_size"] if shard_size is None else shard_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "schema": PRECOMPUTE_SCHEMA,
        "dataset": dataset,
        "data_root": str(data_root),
        "splits": {},
    }

    for sp in splits:
        if dataset == "optiwing3d":
            specs, ds_cfg = build_optiwing3d_specs(data_root, sp, max_cases=max_cases)
        elif dataset == "mf_vortexnet":
            specs, ds_cfg = build_mf_vortexnet_specs(data_root, sp, max_cases=max_cases)
        elif dataset == "double_delta":
            specs, ds_cfg = build_double_delta_specs(
                data_root,
                sp,
                mesh_cache_dir=out_dir / "extracted_meshes",
                max_cases=max_cases,
                max_geoms=max_geoms,
            )
        elif dataset == "prowim":
            specs, ds_cfg = build_prowim_specs(data_root, sp, max_cases=max_cases)
        else:
            raise ValueError(f"Unsupported dataset {dataset!r}")

        manifest["splits"][sp] = precompute_cases(
            specs,
            out_dir,
            sp,
            dataset_config=ds_cfg,
            device=device,
            wake_mode=wake_mode,
            iterations=eff_iters,
            max_nfev=max_nfev,
            core_radius=eff_core,
            wake_panels=wake_panels,
            wake_chords=wake_chords,
            shard_size=eff_shard,
            preserve_loads=preserve_loads,
            compute_vjp=compute_vjp,
            vjp_only_converged=True,
            backfill_vjp=backfill_vjp,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[precompute_external:{dataset}] Manifest written to {out_dir / 'manifest.json'}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute DPanel baselines + VJP on external P3 datasets.")
    parser.add_argument("--dataset", choices=tuple(DEFAULT_SOLVER_PRESETS), required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wake-mode", choices=("free_filament", "fixed"), default="free_filament")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--max-nfev", type=int, default=320)
    parser.add_argument("--core-radius", type=float, default=None)
    parser.add_argument("--wake-panels", type=int, default=4)
    parser.add_argument("--wake-chords", type=float, default=4.0)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--no-preserve-loads", action="store_true")
    parser.add_argument("--compute-vjp", action="store_true")
    parser.add_argument("--backfill-vjp", action="store_true")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-geoms", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=2)
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    splits = args.splits if args.splits else list(DEFAULT_SOLVER_PRESETS[args.dataset]["splits"])
    precompute_external_dataset(
        args.dataset,
        Path(args.data_root),
        Path(args.out),
        splits,
        device=args.device,
        wake_mode=args.wake_mode,
        iterations=args.iterations,
        max_nfev=args.max_nfev,
        core_radius=args.core_radius,
        wake_panels=args.wake_panels,
        wake_chords=args.wake_chords,
        shard_size=args.shard_size,
        preserve_loads=(not args.no_preserve_loads),
        compute_vjp=args.compute_vjp,
        backfill_vjp=args.backfill_vjp,
        max_cases=args.max_cases,
        max_geoms=args.max_geoms,
    )


if __name__ == "__main__":
    main()
