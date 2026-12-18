"""Dataset-agnostic resumable GPU precomputation engine for DPanel P3.

Runs exact DPanel free-wake / fixed-wake baselines (and optional frozen-wake
exact vertex-coordinate VJP ``d(CL, CDp, CMy)/dxyz``) on ANY closed-surface
aerodynamic dataset (BlendedNet, PROWIM, SHIFT-Wing, MF-VortexNet, or pure
synthetic DPanel geometries without RANS labels).

Each dataset adapter only produces a list of ``AeroCaseSpec`` descriptors
(mesh loader, reference frame, flow conditions, and optional RANS surface or
integral targets); all DPanel meshing, wake solving, VJP differentiation,
load-preserving 6D projection, configuration fingerprinting, and atomic
resumable sharding live in this single shared engine.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from panel.neural import (
    build_panel_mesh,
    compute_exact_panel_load_gradients,
    compute_surface_loads_np,
    face_connected_components,
    face_neighbors_k3,
    project_surface_rans_to_panel,
    solve_exact_panel_outlet,
)

PRECOMPUTE_SCHEMA = "dpanel_p3_precompute_v2"
PROJECTION_VERSION = "6d_area_weighted_v2"


@dataclass
class AeroCaseSpec:
    """Dataset-agnostic description of one aerodynamic case to precompute with DPanel."""

    dataset: str
    split: str
    case_name: str
    geom_name: str
    alpha_deg: float
    mach: float
    reynolds: float
    mesh_loader: Callable[[], tuple[np.ndarray, np.ndarray]]
    alt_kft: float = 0.0
    ref_area: float = 1.0
    ref_chord: float = 1.0
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    symmetry: bool = True
    loads_rans: tuple[float, float, float] | None = None
    integral_mask: tuple[bool, bool, bool] = (True, True, True)
    surface_loader: Callable[[], dict[str, np.ndarray]] | None = None


def precompute_config_fingerprint(
    dataset_config: dict[str, object],
    *,
    wake_mode: str,
    iterations: int,
    max_nfev: int,
    core_radius: float,
    wake_panels: int,
    wake_chords: float,
    preserve_loads: bool,
) -> dict[str, object]:
    """Deterministic fingerprint binding dataset mesh config + DPanel solver config."""
    payload: dict[str, object] = {
        "schema": PRECOMPUTE_SCHEMA,
        "dataset_config": dataset_config,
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


def _compute_panel_projected_loads(
    xyz: np.ndarray,
    faces: np.ndarray,
    cp: np.ndarray,
    cf: np.ndarray,
    alpha_deg: float,
    *,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
) -> tuple[float, float, float]:
    tris = xyz[faces]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm[:, None], 1e-30)
    res = compute_surface_loads_np(
        centers,
        normals,
        areas,
        cp,
        cf,
        alpha_deg,
        ref_area=ref_area,
        ref_chord=ref_chord,
        ref_point=ref_point,
    )
    return res["CL"], res["CD"], res["CMy"]


def precompute_cases(
    cases: list[AeroCaseSpec],
    out_dir: Path,
    split: str,
    *,
    dataset_config: dict[str, object],
    device: str = "cuda",
    wake_mode: str = "free_filament",
    iterations: int = 20,
    max_nfev: int = 320,
    core_radius: float = 0.08,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    shard_size: int = 64,
    preserve_loads: bool = True,
    compute_vjp: bool = False,
    vjp_only_converged: bool = True,
    max_geom_cache: int = 16,
) -> dict[str, object]:
    """Run resumable, fingerprinted DPanel precomputation on generic ``AeroCaseSpec`` items."""
    if not cases:
        print(f"[precompute:{split}] No cases supplied.", flush=True)
        return {"split": split, "cases": 0, "shards": []}

    expected_fp = precompute_config_fingerprint(
        dataset_config,
        wake_mode=wake_mode,
        iterations=iterations,
        max_nfev=max_nfev,
        core_radius=core_radius,
        wake_panels=wake_panels,
        wake_chords=wake_chords,
        preserve_loads=preserve_loads,
    )

    split_dir = Path(out_dir) / "shards" / split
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
    # Group pending cases by geometry to maximize LRU mesh cache hits without breaking determinism.
    pending.sort(key=lambda c: (c.geom_name, c.case_name))
    print(
        f"[precompute:{split}] fp={expected_fp['fingerprint']} total={len(cases)}, "
        f"already_done={len(done_cases)}, pending={len(pending)}, wake_mode={wake_mode}, "
        f"iters={iterations}, core={core_radius}, max_nfev={max_nfev}, "
        f"preserve_loads={preserve_loads}, compute_vjp={compute_vjp}, device={device}",
        flush=True,
    )

    geom_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, object]] = (
        OrderedDict()
    )
    failures: list[dict] = []
    status_counts: dict[str, int] = {}
    buffer: list[dict] = []
    next_shard_idx = len(existing_shards)
    n_converged = 0
    n_valid_vjp = 0
    n_solved = 0
    t_start = time.monotonic()

    def _get_geom_bundle(spec: AeroCaseSpec):
        key = f"{spec.geom_name}|{spec.ref_area:.6g}|{spec.ref_chord:.6g}|{spec.ref_point}|{spec.symmetry}"
        if key in geom_cache:
            geom_cache.move_to_end(key)
            return geom_cache[key]
        xyz, faces = spec.mesh_loader()
        xyz = np.asarray(xyz, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        nbr, nmask = face_neighbors_k3(faces)
        comp_id = face_connected_components(nbr, nmask)
        pmesh = build_panel_mesh(
            xyz,
            faces,
            ref_area=spec.ref_area,
            ref_chord=spec.ref_chord,
            ref_point=spec.ref_point,
            symmetry=spec.symmetry,
            wake_panels=wake_panels,
            wake_chords=wake_chords,
        )
        bundle = (xyz, faces, nbr, nmask, comp_id, pmesh)
        geom_cache[key] = bundle
        while len(geom_cache) > max(1, int(max_geom_cache)):
            geom_cache.popitem(last=False)
        return bundle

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
            xyz, faces, nbr, nmask, comp_id, pmesh = _get_geom_bundle(c)

            cp_rans = cf_rans = proj_diag = None
            vtk_loads_vec = proj_loads_vec = None
            if c.surface_loader is not None:
                surf = c.surface_loader()
                vtk_l = compute_surface_loads_np(
                    surf["face_centers"],
                    surf["face_normals"],
                    surf["face_areas"],
                    surf["face_cp"],
                    surf["face_cf"],
                    c.alpha_deg,
                    ref_area=c.ref_area,
                    ref_chord=c.ref_chord,
                    ref_point=c.ref_point,
                )
                cp_rans, cf_rans, proj_diag = project_surface_rans_to_panel(
                    surf["face_centers"],
                    surf["face_normals"],
                    surf["face_areas"],
                    surf["face_cp"],
                    surf["face_cf"],
                    xyz,
                    faces,
                    ref_point=c.ref_point,
                    preserve_loads=preserve_loads,
                    return_diagnostics=True,
                )
                proj_cl, proj_cd, proj_cmy = _compute_panel_projected_loads(
                    xyz,
                    faces,
                    cp_rans,
                    cf_rans,
                    c.alpha_deg,
                    ref_area=c.ref_area,
                    ref_chord=c.ref_chord,
                    ref_point=c.ref_point,
                )
                vtk_loads_vec = [vtk_l["CL"], vtk_l["CD"], vtk_l["CMy"]]
                proj_loads_vec = [proj_cl, proj_cd, proj_cmy]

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
                or not bool(np.isfinite([st["CL"], st["CD_pressure"], st["CM_y"]]).all())
                or float(cp_p.abs().max()) > 500.0
                or (cp_rans is not None and not bool(np.isfinite(cp_rans).all()))
                or (cf_rans is not None and not bool(np.isfinite(cf_rans).all()))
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

            record: dict[str, object] = {
                "schema": PRECOMPUTE_SCHEMA,
                "fingerprint": expected_fp["fingerprint"],
                "dataset": c.dataset,
                "split": split,
                "case_name": c.case_name,
                "geom_name": c.geom_name,
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
                "reynolds": float(c.reynolds),
                "alt_kft": float(c.alt_kft),
                "ref_area": float(c.ref_area),
                "ref_chord": float(c.ref_chord),
                "ref_point": tuple(float(v) for v in c.ref_point),
                "symmetry": bool(c.symmetry),
                "xyz": torch.from_numpy(xyz.astype(np.float32)),
                "faces": torch.from_numpy(faces.astype(np.int32)),
                "neighbors": nbr.to(torch.int32),
                "neighbor_mask": nmask.to(torch.bool),
                "component_id": comp_id.to(torch.int16),
                "cp_panel": cp_p,
                "u_e_panel": ue_p,
                "has_surface_cp": cp_rans is not None,
                "has_surface_cf": cf_rans is not None,
                "loads_panel": torch.tensor([st["CL"], st["CD_pressure"], st["CM_y"]], dtype=torch.float32),
                "n_wake_groups": int(len(pmesh.groups)),
                "converged": conv,
                "has_panel_valid": panel_valid,
                "free_wake_status": fw_status,
                "free_wake_iterations": int(st.get("free_wake_iterations", 0)),
                "solve_seconds": float(solve_s),
                "vjp_seconds": float(vjp_s),
            }
            if cp_rans is not None and cf_rans is not None:
                record["cp_rans"] = torch.from_numpy(cp_rans.astype(np.float32))
                record["cf_rans"] = torch.from_numpy(cf_rans.astype(np.float32))
                record["loads_vtk"] = torch.tensor(vtk_loads_vec, dtype=torch.float32)
                record["loads_proj"] = torch.tensor(proj_loads_vec, dtype=torch.float32)
                record["projection_diag"] = proj_diag
            if c.loads_rans is not None:
                record["loads_rans"] = torch.tensor(list(c.loads_rans), dtype=torch.float32)
                record["integral_mask"] = torch.tensor(list(c.integral_mask), dtype=torch.bool)
            if load_grad_xyz is not None:
                record["load_grad_xyz"] = load_grad_xyz

            buffer.append(record)
            if len(buffer) >= shard_size:
                _flush_shard()
            if n_solved % 10 == 0 or n_solved == len(pending):
                elapsed = max(time.monotonic() - t_start, 1e-3)
                rate = n_solved / elapsed
                eta_min = (len(pending) - n_solved) / max(rate, 1e-6) / 60.0
                proj_str = ""
                if proj_loads_vec is not None and c.loads_rans is not None:
                    proj_str = f" proj_dCD={(proj_loads_vec[1] - c.loads_rans[1]) * 1e4:+.1f}cts"
                print(
                    f"[precompute:{split}] {n_solved}/{len(pending)} | valid_L1={n_converged}/{n_solved} "
                    f"({100.0 * n_converged / max(n_solved, 1):.1f}%) | valid_VJP={n_valid_vjp}/{n_solved} | "
                    f"{rate:.2f} case/s | ETA {eta_min:.1f} min | last={c.case_name} ({c.geom_name}) "
                    f"a={c.alpha_deg:.1f} M={c.mach:.2f} st={fw_status}{proj_str}",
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
