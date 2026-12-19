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
from pathlib import Path

import numpy as np
import torch

from tools.neural.blendednet_io import (
    DEFAULT_VSP_LIB_REMOTE,
    DEFAULT_VSP_ROOT_REMOTE,
    export_blendednet_vsp_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    mesh_export_fingerprint,
    read_blendednet_vtk,
)
from tools.neural.precompute_engine import (
    PRECOMPUTE_SCHEMA,
    AeroCaseSpec,
    file_sha256,
    precompute_cases,
    precompute_config_fingerprint as _generic_fingerprint,
)


def precompute_config_fingerprint(
    model_vsp3: Path,
    *,
    tess_w: int,
    sect_tess_u: tuple[int, ...],
    out_cluster: float,
    wake_mode: str,
    iterations: int,
    max_nfev: int,
    core_radius: float,
    wake_panels: int,
    wake_chords: float,
    preserve_loads: bool,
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


def _load_npz_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    npz = np.load(path)
    return np.asarray(npz["xyz"], dtype=np.float64), np.asarray(npz["faces"], dtype=np.int64)


def precompute_split(
    data_root: Path,
    out_dir: Path,
    split: str,
    *,
    device: str = "cuda",
    wake_mode: str = "free_filament",
    iterations: int = 20,
    max_nfev: int = 320,
    core_radius: float = 0.08,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    shard_size: int = 64,
    max_cases: int = 0,
    max_geoms: int = 0,
    vsp_root: str = DEFAULT_VSP_ROOT_REMOTE,
    vsp_lib_dir: str = DEFAULT_VSP_LIB_REMOTE,
    tess_w: int = 25,
    sect_tess_u: tuple[int, int, int, int] = (1, 6, 2, 10),
    out_cluster: float = 0.25,
    preserve_loads: bool = True,
    overwrite_stale_meshes: bool = False,
    vsp_workers: int = 12,
    mesh_cache_root: Path | None = None,
    compute_vjp: bool = False,
    vjp_only_converged: bool = True,
) -> dict[str, object]:
    cases = load_blendednet_cases(data_root, split, only_existing_vtk=True)
    if max_geoms > 0:
        keep_geoms = set(sorted({c.geom_name for c in cases})[:max_geoms])
        cases = [c for c in cases if c.geom_name in keep_geoms]
    if max_cases > 0:
        cases = cases[:max_cases]
    if not cases:
        print(f"[precompute:{split}] No available VTK cases found under {data_root / split}", flush=True)
        return {"split": split, "cases": 0, "shards": []}

    needed_geoms = sorted({c.geom_name for c in cases})
    all_geom_params = load_blendednet_geom_params(data_root, split)
    sub_geom_params = {g: all_geom_params[g] for g in needed_geoms if g in all_geom_params}

    mesh_fp = mesh_export_fingerprint(
        data_root / "model.vsp3", tess_w=tess_w, sect_tess_u=sect_tess_u, out_cluster=out_cluster
    )
    mesh_cache_dir = (mesh_cache_root if mesh_cache_root is not None else out_dir / "vsp_meshes") / split
    print(
        f"[precompute:{split}] Exporting/loading {len(sub_geom_params)} sharp-TE OpenVSP meshes "
        f"(OutCluster={out_cluster}, Tess_W={tess_w}, workers={vsp_workers}) ...",
        flush=True,
    )
    mesh_paths = export_blendednet_vsp_meshes(
        data_root / "model.vsp3",
        sub_geom_params,
        mesh_cache_dir,
        vsp_root=vsp_root,
        vsp_lib_dir=vsp_lib_dir,
        tess_w=tess_w,
        sect_tess_u=sect_tess_u,
        out_cluster=out_cluster,
        workers=vsp_workers,
        overwrite_stale=overwrite_stale_meshes,
    )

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
            mesh_loader=lambda p=mesh_paths[c.geom_name]: _load_npz_mesh(p),
            surface_loader=lambda p=c.vtk_path: read_blendednet_vtk(p),
            surface_content_hash=file_sha256(c.vtk_path)[:16] if c.vtk_path.exists() else None,
        )
        for c in cases
    ]

    return precompute_cases(
        specs,
        out_dir,
        split,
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
    parser.add_argument("--wake-mode", choices=("free_filament", "fixed"), default="free_filament")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--max-nfev", type=int, default=320)
    parser.add_argument("--core-radius", type=float, default=0.08)
    parser.add_argument("--wake-panels", type=int, default=4)
    parser.add_argument("--wake-chords", type=float, default=4.0)
    parser.add_argument("--tess-w", type=int, default=25)
    parser.add_argument("--out-cluster", type=float, default=0.25)
    parser.add_argument("--no-preserve-loads", action="store_true", help="Disable constrained LS load-conservative projection")
    parser.add_argument("--overwrite-stale-meshes", action="store_true")
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-geoms", type=int, default=0)
    parser.add_argument("--vsp-workers", type=int, default=12)
    parser.add_argument("--mesh-cache", type=str, default="")
    parser.add_argument("--export-meshes-only", action="store_true")
    parser.add_argument("--compute-vjp", action="store_true", help="Compute exact DPanel d(CL,CDp,CMy)/dxyz on valid L1 solutions")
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
            m_dir = (mesh_cache_root if mesh_cache_root is not None else out_dir / "vsp_meshes") / sp
            export_blendednet_vsp_meshes(
                data_root / "model.vsp3",
                all_gp,
                m_dir,
                vsp_root=args.vsp_root,
                vsp_lib_dir=args.vsp_lib_dir,
                tess_w=args.tess_w,
                out_cluster=args.out_cluster,
                workers=args.vsp_workers,
                overwrite_stale=args.overwrite_stale_meshes,
            )
            print(f"[export_meshes:{sp}] Exported {len(all_gp)} meshes to {m_dir}", flush=True)
        return

    manifest = {"schema": PRECOMPUTE_SCHEMA, "data_root": str(args.data_root), "splits": {}}
    for sp in args.splits:
        manifest["splits"][sp] = precompute_split(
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
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[precompute] Manifest written to {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
