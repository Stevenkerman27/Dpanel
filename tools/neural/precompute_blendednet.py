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
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from panel.neural import (
    compute_exact_panel_load_gradients,
    face_connected_components,
    face_neighbors_k3,
    solve_exact_panel_outlet,
)
from tools.neural.blendednet_io import (
    DEFAULT_VSP_LIB_REMOTE,
    DEFAULT_VSP_ROOT_REMOTE,
    PROJECTION_VERSION,
    build_blendednet_panel_mesh,
    compute_surface_loads_np,
    export_blendednet_vsp_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    mesh_export_fingerprint,
    project_blendednet_rans_to_panel,
    read_blendednet_vtk,
)

PRECOMPUTE_SCHEMA = "dpanel_p3_blendednet_precompute_v2"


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
    mesh_fp = mesh_export_fingerprint(
        model_vsp3, tess_w=tess_w, sect_tess_u=sect_tess_u, out_cluster=out_cluster
    )
    payload: dict[str, object] = {
        "schema": PRECOMPUTE_SCHEMA,
        "mesh_fingerprint": mesh_fp["fingerprint"],
        "mesh_config": mesh_fp,
        "projection_version": PROJECTION_VERSION,
        "preserve_loads": bool(preserve_loads),
        "wake_mode": str(wake_mode),
        "iterations": int(iterations),
        "max_nfev": int(max_nfev),
        "core_radius": round(float(core_radius), 6),
        "wake_panels": int(wake_panels),
        "wake_chords": round(float(wake_chords), 6),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    payload["fingerprint"] = digest
    return payload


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
    res = compute_surface_loads_np(centers, normals, areas, cp, cf, alpha_deg)
    return res["CL"], res["CD"], res["CMy"]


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
) -> dict:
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

    expected_fp = precompute_config_fingerprint(
        data_root / "model.vsp3",
        tess_w=tess_w,
        sect_tess_u=sect_tess_u,
        out_cluster=out_cluster,
        wake_mode=wake_mode,
        iterations=iterations,
        max_nfev=max_nfev,
        core_radius=core_radius,
        wake_panels=wake_panels,
        wake_chords=wake_chords,
        preserve_loads=preserve_loads,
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

    split_dir = out_dir / "shards" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    index_path = split_dir / "completed_cases.json"
    done_cases: set[str] = set()
    existing_shards: list[dict] = []
    if index_path.exists():
        saved = json.loads(index_path.read_text(encoding="utf-8"))
        saved_fp = saved.get("fingerprint")
        if saved_fp != expected_fp["fingerprint"]:
            raise RuntimeError(
                f"Precompute fingerprint mismatch in {split_dir}: saved={saved_fp!r} vs "
                f"expected={expected_fp['fingerprint']!r}. Refusing to mix incompatible shards; "
                "use a fresh --out directory."
            )
        if compute_vjp and not saved.get("compute_vjp", False):
            raise RuntimeError(
                f"Existing shards in {split_dir} were computed with compute_vjp=False; "
                "refusing to silently mix VJP and non-VJP shards. Use a fresh --out directory."
            )
        done_cases = set(saved.get("completed", []))
        existing_shards = list(saved.get("shards", []))
    elif list(split_dir.glob("shard_*.pt")):
        raise RuntimeError(
            f"Found unindexed shard_*.pt files without completed_cases.json fingerprint in {split_dir}."
        )

    pending = [c for c in cases if c.case_name not in done_cases]
    print(
        f"[precompute:{split}] fp={expected_fp['fingerprint']} total={len(cases)}, already_done={len(done_cases)}, "
        f"pending={len(pending)}, wake_mode={wake_mode}, iters={iterations}, preserve_loads={preserve_loads}, "
        f"compute_vjp={compute_vjp}, device={device}",
        flush=True,
    )

    geom_cache: dict[str, tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, object]] = {}
    failures: list[dict] = []
    status_counts: dict[str, int] = {}
    buffer: list[dict] = []
    next_shard_idx = len(existing_shards)
    n_converged = 0
    n_valid_vjp = 0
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
                "valid_vjp": sum(
                    1 for item in buffer if item.get("has_panel_valid", False) and "load_grad_xyz" in item
                ),
            }
        )
        tmp_idx = index_path.with_suffix(".json.tmp")
        tmp_idx.write_text(
            json.dumps(
                {
                    "fingerprint": expected_fp["fingerprint"],
                    "config": expected_fp,
                    "compute_vjp": bool(compute_vjp),
                    "completed": sorted(done_cases),
                    "shards": existing_shards,
                },
                indent=2,
            ),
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
                comp_id = face_connected_components(nbr, nmask)
                pmesh = build_blendednet_panel_mesh(
                    xyz, faces, wake_panels=wake_panels, wake_chords=wake_chords
                )
                geom_cache[c.geom_name] = (xyz, faces, nbr, nmask, comp_id, pmesh)
            xyz, faces, nbr, nmask, comp_id, pmesh = geom_cache[c.geom_name]

            vtk_data = read_blendednet_vtk(c.vtk_path)
            vtk_l = compute_surface_loads_np(
                vtk_data["face_centers"],
                vtk_data["face_normals"],
                vtk_data["face_areas"],
                vtk_data["face_cp"],
                vtk_data["face_cf"],
                c.alpha_deg,
            )
            cp_rans, cf_rans, proj_diag = project_blendednet_rans_to_panel(
                vtk_data, xyz, faces, preserve_loads=preserve_loads, return_diagnostics=True
            )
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

            if wake_mode == "fixed":
                fw_status = "fixed"
                conv = bool(st.get("converged", True))
                panel_valid = conv
            else:
                fw_status = str(st.get("free_wake_status", "unknown"))
                conv = bool(st.get("converged", False))
                panel_valid = bool(conv and fw_status == "completed")

            status_counts[fw_status] = status_counts.get(fw_status, 0) + 1

            load_grad_xyz = None
            vjp_s = 0.0
            if compute_vjp and (panel_valid or not vjp_only_converged):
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
                        if panel_valid:
                            n_valid_vjp += 1
                except Exception as vjp_exc:
                    vjp_s = time.perf_counter() - t_vjp
                    print(
                        f"[precompute:{split}] INFO VJP skipped {c.case_name} (forward kept): {vjp_exc}",
                        flush=True,
                    )

            n_solved += 1
            if panel_valid:
                n_converged += 1

            record = {
                "schema": PRECOMPUTE_SCHEMA,
                "fingerprint": expected_fp["fingerprint"],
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
                "component_id": comp_id.to(torch.int16),
                "cp_panel": cp_p,
                "u_e_panel": ue_p,
                "cp_rans": torch.from_numpy(cp_rans.astype(np.float32)),
                "cf_rans": torch.from_numpy(cf_rans.astype(np.float32)),
                "has_surface_cp": True,
                "has_surface_cf": True,
                "integral_mask": torch.tensor([True, True, True], dtype=torch.bool),
                "loads_rans": torch.tensor([c.cl, c.cd, c.cmy], dtype=torch.float32),
                "loads_vtk": torch.tensor([vtk_l["CL"], vtk_l["CD"], vtk_l["CMy"]], dtype=torch.float32),
                "loads_proj": torch.tensor([proj_cl, proj_cd, proj_cmy], dtype=torch.float32),
                "loads_panel": torch.tensor([st["CL"], st["CD_pressure"], st["CM_y"]], dtype=torch.float32),
                "projection_diag": proj_diag,
                "n_wake_groups": int(len(pmesh.groups)),
                "converged": conv,
                "has_panel_valid": panel_valid,
                "free_wake_status": fw_status,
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
                    f"[precompute:{split}] {n_solved}/{len(pending)} | valid_L1={n_converged}/{n_solved} "
                    f"({100.0*n_converged/max(n_solved,1):.1f}%) | valid_VJP={n_valid_vjp}/{n_solved} | "
                    f"{rate:.2f} case/s | ETA {eta_min:.1f} min | last={c.case_name} a={c.alpha_deg:.1f} "
                    f"M={c.mach:.2f} st={fw_status} proj_dCD={(proj_cd-c.cd)*1e4:+.1f}cts",
                    flush=True,
                )
        except Exception as exc:
            failures.append({"case_name": c.case_name, "geom_name": c.geom_name, "error": repr(exc)})
            print(f"[precompute:{split}] WARN failed {c.case_name} ({c.geom_name}): {exc}", flush=True)

    _flush_shard()
    summary = {
        "schema": PRECOMPUTE_SCHEMA,
        "fingerprint": expected_fp["fingerprint"],
        "config": expected_fp,
        "split": split,
        "total_available": len(cases),
        "completed": len(done_cases),
        "solved_this_run": n_solved,
        "converged_this_run": n_converged,
        "valid_vjp_this_run": n_valid_vjp,
        "status_counts": status_counts,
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
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--max-nfev", type=int, default=320)
    parser.add_argument("--core-radius", type=float, default=0.08)
    parser.add_argument("--wake-panels", type=int, default=4)
    parser.add_argument("--wake-chords", type=float, default=4.0)
    parser.add_argument("--tess-w", type=int, default=25)
    parser.add_argument("--out-cluster", type=float, default=0.25)
    parser.add_argument("--no-preserve-loads", action="store_true", help="Disable constrained LS load-conservative projection (ablation only)")
    parser.add_argument("--overwrite-stale-meshes", action="store_true")
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-geoms", type=int, default=0)
    parser.add_argument("--vsp-workers", type=int, default=12)
    parser.add_argument("--mesh-cache", type=str, default="")
    parser.add_argument("--export-meshes-only", action="store_true")
    parser.add_argument("--compute-vjp", action="store_true", help="Also compute exact DPanel d(CL,CDp,CMy)/dxyz on valid L1 solutions")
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
                tess_w=args.tess_w, out_cluster=args.out_cluster,
                workers=args.vsp_workers, overwrite_stale=args.overwrite_stale_meshes,
            )
            print(f"[export_meshes:{sp}] exported/verified {len(gparams)} meshes in {time.perf_counter()-t0:.1f}s -> {mcache}", flush=True)
        return

    manifest = {"schema": PRECOMPUTE_SCHEMA, "data_root": args.data_root, "wake_mode": args.wake_mode, "splits": {}}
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


if __name__ == "__main__":
    main()
