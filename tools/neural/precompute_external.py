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
        --splits train val --compute-vjp --device cuda

    python -u -m tools.neural.precompute_external --dataset optiwing3d \\
        --data-root /mnt/sda/zyx/Dpanel/data/optiwing3d \\
        --out /mnt/sda/zyx/Dpanel/data/optiwing3d/precomputed_v2 \\
        --splits train val test --compute-vjp --device cuda

    python -u -m tools.neural.precompute_external --dataset double_delta \\
        --data-root /mnt/sda/zyx/Dpanel/data/double_delta \\
        --out /mnt/sda/zyx/Dpanel/data/double_delta/precomputed_v2 \\
        --splits train test --compute-vjp --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from tools.neural.external_adapters import (
    build_double_delta_specs,
    build_mf_vortexnet_specs,
    build_optiwing3d_specs,
    build_prowim_specs,
)
from tools.neural.precompute_engine import PRECOMPUTE_SCHEMA, merge_worker_splits, precompute_cases

DEFAULT_DATASET_SPLITS: dict[str, dict[str, object]] = {
    "prowim": {"splits": ["train", "val"], "shard_size": 32},
    "optiwing3d": {"splits": ["train", "val", "test"], "shard_size": 64},
    "mf_vortexnet": {"splits": ["train", "val"], "shard_size": 64},
    "double_delta": {"splits": ["train", "test"], "shard_size": 64},
}


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_manifest_safe(manifest_path: Path, *, dataset: str, data_root: str) -> dict[str, object]:
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                if not isinstance(loaded.get("splits"), dict):
                    loaded["splits"] = {}
                return loaded
        except Exception:
            pass
    return {"schema": PRECOMPUTE_SCHEMA, "dataset": dataset, "data_root": data_root, "splits": {}}


def precompute_external_dataset(
    dataset: str,
    data_root: Path,
    out_dir: Path,
    splits: list[str],
    *,
    device: str = "cuda",
    wake_mode: str | None = None,
    iterations: int | None = None,
    max_nfev: int | None = None,
    core_radius: float | None = None,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    shard_size: int | None = None,
    preserve_loads: bool = True,
    compute_vjp: bool = True,
    backfill_vjp: bool = False,
    mesh_cache_dir: Path | None = None,
    max_cases: int = 0,
    max_geoms: int = 0,
    num_workers: int = 1,
    worker_rank: int = 0,
) -> dict[str, object]:
    if wake_mode not in (None, "fixed", "free_filament"):
        raise ValueError("Production labels require wake_mode in ('fixed', 'free_filament')")
    preset = DEFAULT_DATASET_SPLITS[dataset]
    eff_shard = int(preset["shard_size"] if shard_size is None else shard_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    worker_splits: dict[str, object] = {}

    for sp in splits:
        if dataset == "optiwing3d":
            specs, ds_cfg = build_optiwing3d_specs(data_root, sp, max_cases=max_cases)
        elif dataset == "mf_vortexnet":
            specs, ds_cfg = build_mf_vortexnet_specs(data_root, sp, max_cases=max_cases)
        elif dataset == "double_delta":
            dd_cache = mesh_cache_dir if mesh_cache_dir is not None else out_dir / "extracted_meshes"
            specs, ds_cfg = build_double_delta_specs(
                data_root,
                sp,
                mesh_cache_dir=dd_cache,
                max_cases=max_cases,
                max_geoms=max_geoms,
            )
        elif dataset == "prowim":
            specs, ds_cfg = build_prowim_specs(data_root, sp, max_cases=max_cases)
        else:
            raise ValueError(f"Unsupported dataset {dataset!r}")

        target_split = sp
        if int(num_workers) > 1:
            nw = int(num_workers)
            rk = int(worker_rank)
            if not (0 <= rk < nw):
                raise ValueError(f"worker_rank ({rk}) must be in [0, {nw - 1}]")
            uniq_geoms = sorted({s.geom_name for s in specs})
            my_geoms = {g for i, g in enumerate(uniq_geoms) if i % nw == rk}
            specs = [s for s in specs if s.geom_name in my_geoms]
            target_split = f"{sp}_w{rk}"

        worker_splits[sp] = precompute_cases(
            specs,
            out_dir,
            target_split,
            dataset_config=ds_cfg,
            device=device,
            wake_mode=wake_mode,
            iterations=iterations,
            max_nfev=max_nfev,
            core_radius=core_radius,
            wake_panels=wake_panels,
            wake_chords=wake_chords,
            shard_size=eff_shard,
            preserve_loads=preserve_loads,
            compute_vjp=compute_vjp,
            vjp_only_converged=True,
            backfill_vjp=backfill_vjp,
        )

    if int(num_workers) > 1:
        manifest: dict[str, object] = {
            "schema": PRECOMPUTE_SCHEMA,
            "dataset": dataset,
            "data_root": str(data_root),
            "num_workers": int(num_workers),
            "worker_rank": int(worker_rank),
            "splits": worker_splits,
        }
        worker_path = out_dir / f"manifest_w{int(worker_rank)}.json"
        _write_json_atomic(worker_path, manifest)
        print(f"[precompute_external:{dataset}] Worker manifest written to {worker_path}", flush=True)
        return manifest

    manifest_path = out_dir / "manifest.json"
    manifest = _load_manifest_safe(manifest_path, dataset=dataset, data_root=str(data_root))
    splits_map = manifest.get("splits")
    assert isinstance(splits_map, dict)
    splits_map.update(worker_splits)
    _write_json_atomic(manifest_path, manifest)
    print(f"[precompute_external:{dataset}] Manifest written to {manifest_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute DPanel baselines + VJP on external P3 datasets.")
    parser.add_argument("--dataset", choices=tuple(DEFAULT_DATASET_SPLITS), required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wake-mode", choices=("fixed", "free_filament"), default="free_filament")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--max-nfev", type=int, default=None)
    parser.add_argument("--core-radius", type=float, default=None)
    parser.add_argument("--wake-panels", type=int, default=None)
    parser.add_argument("--wake-chords", type=float, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--no-preserve-loads", action="store_true")
    parser.add_argument("--compute-vjp", action="store_true")
    parser.add_argument("--backfill-vjp", action="store_true")
    parser.add_argument("--mesh-cache", type=str, default="", help="Optional cached extracted_meshes dir (double_delta)")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-geoms", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-rank", type=int, default=0)
    parser.add_argument("--merge-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=2)
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    splits = args.splits if args.splits else list(DEFAULT_DATASET_SPLITS[args.dataset]["splits"])
    out_dir = Path(args.out)
    if int(args.merge_workers) > 1:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"
        manifest = _load_manifest_safe(manifest_path, dataset=args.dataset, data_root=str(args.data_root))
        splits_map = manifest.get("splits")
        assert isinstance(splits_map, dict)
        for sp in splits:
            splits_map[sp] = merge_worker_splits(out_dir, sp, int(args.merge_workers))
        _write_json_atomic(manifest_path, manifest)
        print(f"[precompute_external:{args.dataset}] Merged manifest written to {manifest_path}", flush=True)
        return
    mesh_cache_dir = Path(args.mesh_cache) if args.mesh_cache else None
    precompute_external_dataset(
        args.dataset,
        Path(args.data_root),
        out_dir,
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
        mesh_cache_dir=mesh_cache_dir,
        max_cases=args.max_cases,
        max_geoms=args.max_geoms,
        num_workers=args.num_workers,
        worker_rank=args.worker_rank,
    )


if __name__ == "__main__":
    main()
