"""Resumable GPU precomputation of DPanel filament free-wake baselines on BlendedNet.

Exports sharp-TE closed BWB meshes from ``model.vsp3 + geom_params.ini``, runs
6D normal-aware conservative projection of FUN3D ``(cp, cf)`` onto each DPanel
mesh, solves compressible ``solve_filament_free_wake(..., mach=M)`` on CUDA, and
packs compact sharded ``.pt`` datasets + ``manifest.json`` for Phase 2 APHYNITY
training and Arm A/B ablation.

Usage on .58 (GPU 0):
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mnt/sda/zyx/Dpanel \
        /home/ps/miniconda3/bin/python -u -m tools.neural.precompute_blendednet \
        --data-root /mnt/sda/zyx/Dpanel/data/blendednet/extracted \
        --out /mnt/sda/zyx/Dpanel/data/blendednet/precomputed \
        --splits train test --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from panel.neural import compute_exact_panel_load_gradients, face_neighbors_k3, solve_exact_panel_outlet
from tools.neural.blendednet_io import (
    DEFAULT_VSP_LIB_REMOTE,
    DEFAULT_VSP_ROOT_REMOTE,
    build_blendednet_panel_mesh,
    export_blendednet_vsp_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    project_blendednet_rans_to_panel,
    read_blendednet_vtk,
)


def _compute_projected_loads(
    xyz: np.ndarray,
    faces: np.ndarray,
    cp: np.ndarray,
    cf: np.ndarray,
    alpha_deg: float,
) -> tuple[float, float, float]:
    tris = xyz[faces]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm[:, None], 1e-30)
    cf_tan = cf - (cf * normals).sum(axis=1, keepdims=True) * normals
    ff = (-(cp[:, None] * normals) + cf_tan) * areas[:, None]
    net = ff.sum(axis=0)
    mom = np.cross(centers, ff).sum(axis=0)
    rad = np.deg2rad(float(alpha_deg))
    u = np.array([np.cos(rad), 0.0, np.sin(rad)])
    l = np.array([-np.sin(rad), 0.0, np.cos(rad)])
    return float(net @ l), float(net @ u), float(mom[1])


def precompute_split(
    data_root: Path,
    out_dir: Path,
    split: str,
    *,
    device: str = "cuda",
    wake_mode: str = "free_filament",
    iterations: int = 12,
    max_nfev: int = 160,
    core_radius: float = 0.05,
    shard_size: int = 64,
    max_cases: int = 0,
    vsp_root: str = DEFAULT_VSP_ROOT_REMOTE,
    vsp_lib_dir: str = DEFAULT_VSP_LIB_REMOTE,
    tess_w: int = 25,
    sect_tess_u: tuple[int, int, int, int] = (1, 6, 2, 10),
    vsp_workers: int = 12,
    mesh_cache_root: Path | None = None,
    compute_vjp: bool = False,
) -> dict:
    cases = load_blendednet_cases(data_root, split, only_existing_vtk=True)
    if max_cases > 0:
        cases = cases[:max_cases]
    if not cases:
        print(f"[precompute:{split}] No available VTK cases found under {data_root / split}", flush=True)
        return {"split": split, "cases": 0, "shards": []}

    needed_geoms = sorted({c.geom_name for c in cases})
    all_geom_params = load_blendednet_geom_params(data_root, split)
    sub_geom_params = {g: all_geom_params[g] for g in needed_geoms if g in all_geom_params}

    mesh_cache_dir = (mesh_cache_root if mesh_cache_root is not None else out_dir / "vsp_meshes") / split
    print(
        f"[precompute:{split}] Exporting/loading {len(sub_geom_params)} sharp-TE OpenVSP meshes (workers={vsp_workers}) ...",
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
        workers=vsp_workers,
    )

    split_dir = out_dir / "shards" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    index_path = split_dir / "completed_cases.json"
    done_cases: set[str] = set()
    existing_shards: list[dict] = []
    if index_path.exists():
        saved = json.loads(index_path.read_text(encoding="utf-8"))
        done_cases = set(saved.get("completed", []))
        existing_shards = list(saved.get("shards", []))

    pending = [c for c in cases if c.case_name not in done_cases]
    print(
        f"[precompute:{split}] total={len(cases)}, already_done={len(done_cases)}, pending={len(pending)}, "
        f"wake_mode={wake_mode}, device={device}",
        flush=True,
    )

    geom_cache: dict[str, tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, object]] = {}
    failures: list[dict] = []
    buffer: list[dict] = []
    next_shard_idx = len(existing_shards)
    n_converged = 0
    n_solved = 0
    t_start = time.monotonic()

    def _flush_shard() -> None:
        nonlocal next_shard_idx, buffer
        if not buffer:
            return
        shard_name = f"shard_{next_shard_idx:04d}.pt"
        shard_path = split_dir / shard_name
        tmp_path = shard_path.with_suffix(".pt.tmp")
        torch.save(buffer, tmp_path)
        os.replace(tmp_path, shard_path)
        for item in buffer:
            done_cases.add(item["case_name"])
        existing_shards.append(
            {
                "file": shard_name,
                "count": len(buffer),
                "geoms": sorted({item["geom_name"] for item in buffer}),
                "converged": sum(1 for item in buffer if item["converged"]),
            }
        )
        tmp_idx = index_path.with_suffix(".json.tmp")
        tmp_idx.write_text(
            json.dumps({"completed": sorted(done_cases), "shards": existing_shards}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_idx, index_path)
        next_shard_idx += 1
        buffer = []

    for c in pending:
        try:
            if c.geom_name not in geom_cache:
                npz = np.load(mesh_paths[c.geom_name])
                xyz = np.asarray(npz["xyz"], dtype=np.float64)
                faces = np.asarray(npz["faces"], dtype=np.int64)
                nbr, nmask = face_neighbors_k3(faces)
                pmesh = build_blendednet_panel_mesh(xyz, faces)
                geom_cache[c.geom_name] = (xyz, faces, nbr, nmask, pmesh)
            xyz, faces, nbr, nmask, pmesh = geom_cache[c.geom_name]

            vtk_data = read_blendednet_vtk(c.vtk_path)
            cp_rans, cf_rans = project_blendednet_rans_to_panel(vtk_data, xyz, faces)
            proj_cl, proj_cd, proj_cmy = _compute_projected_loads(xyz, faces, cp_rans, cf_rans, c.alpha_deg)

            t0 = time.perf_counter()
            final_mesh, st, _, outlet = solve_exact_panel_outlet(
                pmesh,
                c.alpha_deg,
                mach=c.mach,
                wake_mode=wake_mode,
                iterations=iterations,
                max_nfev=max_nfev,
                core_radius=core_radius,
                assembly_device=device,
                solve_device=device,
            )
            solve_s = time.perf_counter() - t0
            cp_p = outlet.cp[0].detach().cpu().to(torch.float32)
            ue_p = outlet.u_e[0].detach().cpu().to(torch.float32)
            if (
                not bool(torch.isfinite(cp_p).all())
                or not bool(torch.isfinite(ue_p).all())
                or not bool(np.isfinite(cp_rans).all())
                or not bool(np.isfinite(cf_rans).all())
                or not bool(np.isfinite([st["CL"], st["CD_pressure"], st["CM_y"]]).all())
                or float(cp_p.abs().max()) > 500.0
            ):
                raise RuntimeError(
                    f"Non-finite or blown-up outlet (max|cp|={float(cp_p.abs().max()):.1f}, CL={st['CL']})"
                )

            load_grad_xyz = None
            vjp_s = 0.0
            if compute_vjp:
                t_vjp = time.perf_counter()
                try:
                    _, g_xyz, _ = compute_exact_panel_load_gradients(
                        final_mesh,
                        c.alpha_deg,
                        mach=c.mach,
                        wake_mode=wake_mode,
                        max_nfev=max(max_nfev, 320),
                        assembly_device=device,
                        solve_device=device,
                    )
                    vjp_s = time.perf_counter() - t_vjp
                    if bool(torch.isfinite(g_xyz).all()):
                        load_grad_xyz = g_xyz.to(torch.float32)
                except Exception as vjp_exc:
                    vjp_s = time.perf_counter() - t_vjp
                    print(
                        f"[precompute:{split}] INFO VJP skipped {c.case_name} (forward kept): {vjp_exc}",
                        flush=True,
                    )

            conv = bool(st.get("converged", True))
            n_solved += 1
            if conv:
                n_converged += 1

            record = {
                "split": split,
                "case_name": c.case_name,
                "geom_name": c.geom_name,
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
                "reynolds": float(c.reynolds),
                "alt_kft": float(c.alt_kft),
                "xyz": torch.from_numpy(xyz.astype(np.float32)),
                "faces": torch.from_numpy(faces.astype(np.int32)),
                "neighbors": nbr.to(torch.int32),
                "neighbor_mask": nmask.to(torch.bool),
                "cp_panel": cp_p,
                "u_e_panel": ue_p,
                "cp_rans": torch.from_numpy(cp_rans.astype(np.float32)),
                "cf_rans": torch.from_numpy(cf_rans.astype(np.float32)),
                "loads_rans": torch.tensor([c.cl, c.cd, c.cmy], dtype=torch.float32),
                "loads_proj": torch.tensor([proj_cl, proj_cd, proj_cmy], dtype=torch.float32),
                "loads_panel": torch.tensor([st["CL"], st["CD_pressure"], st["CM_y"]], dtype=torch.float32),
                "n_wake_groups": int(len(pmesh.groups)),
                "converged": conv,
                "free_wake_status": str(st.get("free_wake_status", "ok")),
                "free_wake_iterations": int(st.get("free_wake_iterations", 0)),
                "solve_seconds": float(solve_s),
                "vjp_seconds": float(vjp_s),
            }
            if load_grad_xyz is not None:
                record["load_grad_xyz"] = load_grad_xyz
            buffer.append(record)
            if len(buffer) >= shard_size:
                _flush_shard()
            if n_solved % 10 == 0 or n_solved == len(pending):
                elapsed = max(time.monotonic() - t_start, 1e-3)
                rate = n_solved / elapsed
                eta_min = (len(pending) - n_solved) / max(rate, 1e-6) / 60.0
                print(
                    f"[precompute:{split}] {n_solved}/{len(pending)} | conv={n_converged}/{n_solved} "
                    f"({100.0*n_converged/max(n_solved,1):.1f}%) | {rate:.2f} case/s | ETA {eta_min:.1f} min | "
                    f"last={c.case_name} a={c.alpha_deg:.1f} M={c.mach:.2f} CL_p={st['CL']:.4f}/RANS={c.cl:.4f} "
                    f"proj_dCL={proj_cl-c.cl:+.4f}",
                    flush=True,
                )
        except Exception as exc:
            failures.append({"case_name": c.case_name, "geom_name": c.geom_name, "error": repr(exc)})
            print(f"[precompute:{split}] WARN failed {c.case_name} ({c.geom_name}): {exc}", flush=True)

    _flush_shard()
    summary = {
        "split": split,
        "total_available": len(cases),
        "completed": len(done_cases),
        "solved_this_run": n_solved,
        "converged_this_run": n_converged,
        "failures": failures,
        "shards": existing_shards,
    }
    (split_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute DPanel free-wake baselines on BlendedNet.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wake-mode", choices=("free_filament", "fixed"), default="free_filament")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--max-nfev", type=int, default=160)
    parser.add_argument("--core-radius", type=float, default=0.05)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--vsp-workers", type=int, default=12)
    parser.add_argument("--mesh-cache", type=str, default="")
    parser.add_argument("--export-meshes-only", action="store_true")
    parser.add_argument("--compute-vjp", action="store_true", help="Also compute exact DPanel d(CL,CDp,CMy)/dxyz labels")
    parser.add_argument("--vsp-root", type=str, default=DEFAULT_VSP_ROOT_REMOTE)
    parser.add_argument("--vsp-lib-dir", type=str, default=DEFAULT_VSP_LIB_REMOTE)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_cache_root = Path(args.mesh_cache) if args.mesh_cache else None

    if args.export_meshes_only:
        data_root = Path(args.data_root)
        for sp in args.splits:
            gparams = load_blendednet_geom_params(data_root, sp)
            t0 = time.perf_counter()
            mcache = (mesh_cache_root if mesh_cache_root is not None else out_dir / "vsp_meshes") / sp
            export_blendednet_vsp_meshes(
                data_root / "model.vsp3", gparams, mcache,
                vsp_root=args.vsp_root, vsp_lib_dir=args.vsp_lib_dir,
                workers=args.vsp_workers,
            )
            print(f"[export_meshes:{sp}] exported/verified {len(gparams)} meshes in {time.perf_counter()-t0:.1f}s -> {mcache}", flush=True)
        return

    manifest = {"data_root": args.data_root, "wake_mode": args.wake_mode, "splits": {}}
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
            shard_size=args.shard_size,
            max_cases=args.max_cases,
            vsp_root=args.vsp_root,
            vsp_lib_dir=args.vsp_lib_dir,
            vsp_workers=args.vsp_workers,
            mesh_cache_root=mesh_cache_root,
            compute_vjp=args.compute_vjp,
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
