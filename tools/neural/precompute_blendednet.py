"""Thin BlendedNet adapter calling the dataset-agnostic DPanel precompute engine.

All DPanel meshing, free-wake solving, frozen-wake VJP, load-preserving 6D
projection, fingerprinting, and resumable sharding live in
``tools.neural.precompute_engine``. This file only handles BlendedNet metadata
parsing and OpenVSP sharp-TE mesh export.

Usage on .58 (GPU 0):
    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/mnt/sda/zyx/Dpanel \
        /home/ps/miniconda3/bin/python -u -m tools.neural.precompute_blendednet \
        --data-root /mnt/sda/zyx/Dpanel/data/blendednet/extracted \
        --out /mnt/sda/zyx/Dpanel/data/blendednet/precomputed_v2 \
        --splits train --max-geoms 130 --compute-vjp --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from tools.neural.blendednet_io import (
    DEFAULT_VSP_LIB_REMOTE,
    DEFAULT_VSP_ROOT_REMOTE,
    export_blendednet_loft_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    mesh_export_fingerprint,
    read_blendednet_vtk,
)
from tools.neural.precompute_engine import (
    PRECOMPUTE_SCHEMA,
    AeroCaseSpec,
    file_sha256,
    merge_worker_splits,
    precompute_cases,
    precompute_config_fingerprint as _generic_fingerprint,
)


def precompute_config_fingerprint(
    model_vsp3: Path,
    *,
    tess_w: int,
    sect_tess_u: tuple[int, ...],
    out_cluster: float,
    wake_mode: str | None = None,
    iterations: int | None = None,
    max_nfev: int | None = None,
    core_radius: float | None = None,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    preserve_loads: bool | None = None,
) -> dict[str, object]:
    """Build BlendedNet-bound fingerprint via the generic precompute engine."""
    mesh_fp = mesh_export_fingerprint(
        model_vsp3, tess_w=tess_w, sect_tess_u=sect_tess_u, out_cluster=out_cluster
    )
    return _generic_fingerprint(
        mesh_fp,
        wake_mode=wake_mode,
        iterations=iterations,
        max_nfev=max_nfev,
        core_radius=core_radius,
        wake_panels=wake_panels,
        wake_chords=wake_chords,
        preserve_loads=preserve_loads,
    )


def _load_npz_mesh(path: Path):
    with np.load(path, allow_pickle=False) as npz:
        return (np.asarray(npz["xyz"], dtype=np.float64), np.asarray(npz["faces"], dtype=np.int64),
                {"face_component_id": npz["face_component_id"], "source_key": str(npz["source_key"])})


def precompute_split(
    data_root: Path,
    out_dir: Path,
    split: str,
    *,
    device: str = "cuda",
    wake_mode: str | None = None,
    iterations: int | None = None,
    max_nfev: int | None = None,
    core_radius: float | None = None,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    shard_size: int = 64,
    max_cases: int = 0,
    max_geoms: int = 0,
    vsp_root: str = DEFAULT_VSP_ROOT_REMOTE,
    vsp_lib_dir: str = DEFAULT_VSP_LIB_REMOTE,
    tess_w: int | None = None,
    sect_tess_u: tuple[int, int, int, int] | None = None,
    out_cluster: float | None = None,
    preserve_loads: bool = True,
    overwrite_stale_meshes: bool = False,
    vsp_workers: int = 12,
    mesh_cache_root: Path | None = None,
    compute_vjp: bool = False,
    vjp_only_converged: bool = True,
    num_workers: int = 1,
    worker_rank: int = 0,
) -> dict[str, object]:
    if wake_mode not in (None, "fixed", "free_filament"):
        raise ValueError("Production labels require wake_mode in ('fixed', 'free_filament')")
    cases = load_blendednet_cases(data_root, split, only_existing_vtk=True)
    if max_geoms > 0:
        keep_geoms = set(sorted({c.geom_name for c in cases})[:max_geoms])
        cases = [c for c in cases if c.geom_name in keep_geoms]
    if max_cases > 0:
        cases = cases[:max_cases]
    target_split = split
    if int(num_workers) > 1:
        nw = int(num_workers)
        rk = int(worker_rank)
        if not (0 <= rk < nw):
            raise ValueError(f"worker_rank ({rk}) must be in [0, {nw - 1}]")
        uniq_geoms = sorted({c.geom_name for c in cases})
        my_geoms = {g for i, g in enumerate(uniq_geoms) if i % nw == rk}
        cases = [c for c in cases if c.geom_name in my_geoms]
        target_split = f"{split}_w{rk}"
    if not cases:
        print(f"[precompute:{target_split}] No available VTK cases found under {data_root / split}", flush=True)
        return {"split": target_split, "cases": 0, "shards": []}

    needed_geoms = sorted({c.geom_name for c in cases})
    all_geom_params = load_blendednet_geom_params(data_root, split)
    sub_geom_params = {g: all_geom_params[g] for g in needed_geoms if g in all_geom_params}

    mesh_fp = mesh_export_fingerprint(
        data_root / "model.vsp3",
        tess_w=tess_w,
        sect_tess_u=sect_tess_u,
        out_cluster=out_cluster,
    )
    mesh_cache_dir = (mesh_cache_root if mesh_cache_root is not None else out_dir / "loft_meshes") / split
    vtk_by_geom: dict[str, Path] = {}
    for c in cases:
        vtk_by_geom.setdefault(c.geom_name, c.vtk_path)
    print(
        f"[precompute:{split}] Building/loading {len(sub_geom_params)} native loft_mesh BWB meshes "
        f"(cache={mesh_cache_dir}, workers={vsp_workers}) ...",
        flush=True,
    )
    mesh_paths = export_blendednet_loft_meshes(
        sub_geom_params,
        mesh_cache_dir,
        vtk_paths=vtk_by_geom,
        data_root=data_root,
        split=split,
        model_vsp3=data_root / "model.vsp3",
        workers=vsp_workers,
        overwrite_stale=overwrite_stale_meshes,
        tess_w=tess_w,
        sect_tess_u=sect_tess_u,
        out_cluster=out_cluster,
    )

    loaders = {name: (lambda p=path: _load_npz_mesh(p)) for name, path in mesh_paths.items()}
    specs = [
        AeroCaseSpec(
            dataset="blendednet",
            split=split,
            case_name=c.case_name,
            geom_name=c.geom_name,
            alpha_deg=c.alpha_deg,
            mach=c.mach,
            reynolds=c.reynolds,
            alt_kft=c.alt_kft,
            ref_area=1.0,
            ref_chord=1.0,
            ref_point=(0.0, 0.0, 0.0),
            symmetry=True,
            loads_rans=(c.cl, c.cd, c.cmy),
            integral_mask=(True, True, True),
            mesh_loader=loaders[c.geom_name],
            surface_loader=lambda p=c.vtk_path: read_blendednet_vtk(p),
            surface_content_hash=file_sha256(c.vtk_path),
        )
        for c in cases
    ]

    return precompute_cases(
        specs,
        out_dir,
        target_split,
        dataset_config=mesh_fp,
        device=device,
        wake_mode=wake_mode,
        iterations=iterations,
        max_nfev=max_nfev,
        core_radius=core_radius,
        wake_panels=wake_panels,
        wake_chords=wake_chords,
        shard_size=shard_size,
        preserve_loads=preserve_loads,
        compute_vjp=compute_vjp,
        vjp_only_converged=vjp_only_converged,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute DPanel free-wake baselines on BlendedNet.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wake-mode", choices=("fixed", "free_filament"), default="free_filament")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--max-nfev", type=int, default=None)
    parser.add_argument("--core-radius", type=float, default=None)
    parser.add_argument("--wake-panels", type=int, default=None)
    parser.add_argument("--wake-chords", type=float, default=None)
    parser.add_argument("--tess-w", type=int, default=None)
    parser.add_argument("--out-cluster", type=float, default=None)
    parser.add_argument("--no-preserve-loads", action="store_true", help="Disable constrained LS load-conservative projection")
    parser.add_argument("--overwrite-stale-meshes", action="store_true")
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-geoms", type=int, default=0)
    parser.add_argument("--vsp-workers", type=int, default=12)
    parser.add_argument("--mesh-cache", type=str, default="")
    parser.add_argument("--export-meshes-only", action="store_true")
    parser.add_argument("--compute-vjp", action="store_true", help="Compute exact DPanel d(CL,CDp,CMy)/dxyz on valid L1 solutions")
    parser.add_argument("--num-workers", type=int, default=1, help="Geometry-partitioned worker count")
    parser.add_argument("--worker-rank", type=int, default=0, help="Worker rank in [0, num_workers)")
    parser.add_argument("--merge-workers", type=int, default=0, help="Merge {split}_w{0..W-1} shards into {split} and exit")
    parser.add_argument("--vsp-root", type=str, default=DEFAULT_VSP_ROOT_REMOTE)
    parser.add_argument("--vsp-lib-dir", type=str, default=DEFAULT_VSP_LIB_REMOTE)
    parser.add_argument("--num-threads", type=int, default=2, help="Torch CPU thread cap on shared hosts")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_cache_root = Path(args.mesh_cache) if args.mesh_cache else None

    if args.export_meshes_only:
        data_root = Path(args.data_root)
        for sp in args.splits:
            all_gp = load_blendednet_geom_params(data_root, sp)
            if args.max_geoms > 0:
                keep = sorted(all_gp.keys())[: args.max_geoms]
                all_gp = {k: all_gp[k] for k in keep}
            m_dir = (mesh_cache_root if mesh_cache_root is not None else out_dir / "loft_meshes") / sp
            export_blendednet_loft_meshes(
                all_gp,
                m_dir,
                data_root=data_root,
                split=sp,
                model_vsp3=data_root / "model.vsp3",
                workers=args.vsp_workers,
                overwrite_stale=args.overwrite_stale_meshes,
                tess_w=args.tess_w,
                out_cluster=args.out_cluster,
            )
            print(f"[export_meshes:{sp}] Exported {len(all_gp)} meshes to {m_dir}", flush=True)
        return

    manifest_path = out_dir / "manifest.json"

    def _load_manifest() -> dict:
        if manifest_path.exists():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    if not isinstance(loaded.get("splits"), dict):
                        loaded["splits"] = {}
                    return loaded
            except Exception:
                pass
        return {"schema": PRECOMPUTE_SCHEMA, "data_root": str(args.data_root), "splits": {}}

    def _write_json_atomic(path: Path, payload: dict) -> None:
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)

    if int(args.merge_workers) > 1:
        manifest = _load_manifest()
        for sp in args.splits:
            manifest["splits"][sp] = merge_worker_splits(out_dir, sp, int(args.merge_workers))
        _write_json_atomic(manifest_path, manifest)
        print(f"[precompute] Merged manifest written to {manifest_path}", flush=True)
        return

    worker_splits: dict[str, dict] = {}
    for sp in args.splits:
        worker_splits[sp] = precompute_split(
            Path(args.data_root),
            out_dir,
            sp,
            device=args.device,
            wake_mode=args.wake_mode,
            iterations=args.iterations,
            max_nfev=args.max_nfev,
            core_radius=args.core_radius,
            wake_panels=args.wake_panels,
            wake_chords=args.wake_chords,
            shard_size=args.shard_size,
            max_cases=args.max_cases,
            max_geoms=args.max_geoms,
            vsp_root=args.vsp_root,
            vsp_lib_dir=args.vsp_lib_dir,
            tess_w=args.tess_w,
            out_cluster=args.out_cluster,
            preserve_loads=(not args.no_preserve_loads),
            overwrite_stale_meshes=args.overwrite_stale_meshes,
            vsp_workers=args.vsp_workers,
            mesh_cache_root=mesh_cache_root,
            compute_vjp=args.compute_vjp,
            num_workers=args.num_workers,
            worker_rank=args.worker_rank,
        )
    if int(args.num_workers) > 1:
        worker_manifest = {
            "schema": PRECOMPUTE_SCHEMA,
            "data_root": str(args.data_root),
            "num_workers": int(args.num_workers),
            "worker_rank": int(args.worker_rank),
            "splits": worker_splits,
        }
        worker_path = out_dir / f"manifest_w{int(args.worker_rank)}.json"
        _write_json_atomic(worker_path, worker_manifest)
        print(f"[precompute] Worker manifest written to {worker_path}", flush=True)
    else:
        manifest = _load_manifest()
        manifest["splits"].update(worker_splits)
        _write_json_atomic(manifest_path, manifest)
        print(f"[precompute] Manifest written to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
