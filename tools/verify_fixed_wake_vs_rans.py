"""Broad multi-dataset verification of Track 1 fixed-wake DPanel vs True RANS CL, speed, and Cp smoothness.

Evaluates 80 diverse geometries across COCOANet (30), BlendedNet (15), OptiWing3D (10),
Double-Delta (10), and MF-VortexNet (15) using the unified pure-geometry all-sharp-TE
W1 collar pipeline and Riemannian parallel-transport ZZ nodal velocity recovery.

Also provides ``--freeass-local`` to validate 12 diverse procedural freeAss topologies
and measure persistent ``freeass_live_worker`` warm RPC latency.

Run on .58 (GPU 0 only):
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \\
    /home/ps/miniconda3/bin/python -u -m tools.verify_fixed_wake_vs_rans --workers 8 \\
    --out runs/studies/fixed_wake_rans_audit_v1/audit_summary.json

Run freeAss local validation:
  python -u -m tools.verify_fixed_wake_vs_rans --freeass-local \\
    --out runs/studies/fixed_wake_rans_audit_v1/freeass_audit_summary.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from panel.contour_skin import mesh_contour_skin
from panel.neural.exact_bridge import (
    build_panel_mesh,
    panel_state_acceptance,
    solve_exact_panel_outlet,
)
from tools.neural import cocoanet_io as cocoa
from tools.neural.sample_dataset_case import _SamplerState, sample_case_payload

NAMED_COCOA = ("cocoa_761", "cocoa_1469", "cocoa_1496", "cocoa_1578", "cocoa_2277", "cocoa_2280")
ALPHA_TARGETS = (-2.0, 0.0, 2.0, 4.0, 6.0, 8.0)
FREEASS_FAMILIES = (
    "canard_layout",
    "box_joined_wing",
    "v_tail_layout",
    "t_tail_layout",
    "three_surface_layout",
    "twin_boom_bridge",
    "twin_fuselage",
    "flying_wing_pod",
    "pure_flying_wing",
    "conventional_wing_prop",
    "strut_braced_multi_prop",
)


def _count_smooth_cp_flips(mesh, cp_half: np.ndarray, *, ndot_min: float = 0.90, dcp_min: float = 0.35) -> tuple[int, int]:
    """Return ``(smooth_flips, checkerboard_faces)`` on smooth same-DOF half-model interior edges."""
    f_h = int(getattr(mesh, "n_half_faces", None) or len(mesh.faces))
    tri = mesh.xyz[mesh.faces[:f_h]]
    av = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = av / np.maximum(np.linalg.norm(av, axis=1, keepdims=True), 1e-30)
    faces = mesh.faces[:f_h]
    dofs = mesh.dof_face[:f_h]
    emap: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for fi in range(f_h):
        f0, f1, f2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        d0, d1, d2 = int(dofs[fi, 0]), int(dofs[fi, 1]), int(dofs[fi, 2])
        for (gu, du), (gv, dv) in (((f0, d0), (f1, d1)), ((f1, d1), (f2, d2)), ((f2, d2), (f0, d0))):
            if gu < gv:
                emap[(gu, gv)].append((fi, gu, du, gv, dv))
            else:
                emap[(gv, gu)].append((fi, gv, dv, gu, du))
    flips = 0
    smooth_deg = np.zeros(f_h, dtype=np.int32)
    opp_deg = np.zeros(f_h, dtype=np.int32)
    for entries in emap.values():
        if len(entries) != 2:
            continue
        fa, _gau, dau, _gav, dav = entries[0]
        fb, _gbu, dbu, _gbv, dbv = entries[1]
        if dau != dbu or dav != dbv:
            continue
        if float(nrm[fa, 0] * nrm[fb, 0] + nrm[fa, 1] * nrm[fb, 1] + nrm[fa, 2] * nrm[fb, 2]) <= ndot_min:
            continue
        smooth_deg[fa] += 1
        smooth_deg[fb] += 1
        ca, cb = float(cp_half[fa]), float(cp_half[fb])
        if ca * cb < 0.0 and abs(ca - cb) > dcp_min:
            flips += 1
            opp_deg[fa] += 1
            opp_deg[fb] += 1
    checker = int(np.count_nonzero((smooth_deg >= 2) & (opp_deg == smooth_deg)))
    return flips, checker


def _area_weighted_cp_rmse(xyz: np.ndarray, faces: np.ndarray, cp_a: np.ndarray, cp_b: np.ndarray) -> float | None:
    if len(cp_a) != len(faces) or len(cp_b) != len(faces):
        return None
    if not (np.isfinite(cp_a).all() and np.isfinite(cp_b).all()):
        return None
    tri = xyz[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    w_sum = float(np.sum(area))
    if w_sum <= 1e-18:
        return None
    return float(np.sqrt(np.sum(area * (cp_a - cp_b) ** 2) / w_sum))


def _prepare_case_cpu_worker(task: tuple[str, str, str, str, bool]) -> dict:
    """CPU-only worker: cold-mesh/load one RANS geometry without touching CUDA or double-building wakes."""
    os.environ["DPANEL_FORCE_CPU"] = "1"
    ds, gn, cn, data_root_str, force_cold = task
    data_root = Path(data_root_str)
    cold_sec: float | None = None
    cold_ok: bool | None = None
    cold_err: str | None = None

    if force_cold and ds == "cocoanet":
        cid = gn.removeprefix("cocoa_")
        stl = data_root / "cocoanet" / f"case_{cid}" / f"design_{cid}.stl"
        if stl.is_file():
            tc0 = time.perf_counter()
            try:
                pts, fcs = cocoa._half_stl(stl)
                _x_c, _f_c = mesh_contour_skin(pts, fcs)
                cold_sec = round(time.perf_counter() - tc0, 3)
                cold_ok = True
            except Exception as exc:
                cold_sec = round(time.perf_counter() - tc0, 3)
                cold_ok = False
                cold_err = f"{type(exc).__name__}: {exc}"

    t0 = time.perf_counter()
    try:
        from tools.neural.sample_dataset_case import _run_preview_v4

        ns = argparse.Namespace(
            dataset=ds,
            mode="preview_v4",
            data_root=data_root_str,
            manifest="data/unified_rans_v1/unified_cv5_manifest.json",
            models_root="models/rans_head",
            surrogate_models_root="models/panel_surrogate",
            ckpt="",
            surrogate_ckpt="",
            fold=-1,
            geom_name=gn,
            case_name=cn,
            seed=-1,
        )
        pay = _run_preview_v4(
            ns,
            random.Random(0),
            Path(__file__).resolve().parents[1],
            t0,
            state=_SamplerState(),
            include_wake=False,
        )
        dt = time.perf_counter() - t0
        mesh_d = pay["mesh"]
        ci = pay["case_info"]
        loads_true = (pay.get("loads") or {}).get("rans_true") or {}
        cl_rans = loads_true.get("CL")
        cd_rans = loads_true.get("CD")
        cp_true_raw = (pay.get("fields") or {}).get("cp_rans_true")
        cp_true = None if cp_true_raw is None else np.asarray(cp_true_raw, dtype=np.float64)
        xyz = np.asarray(mesh_d["coordinates"], dtype=np.float64)
        faces = np.asarray(mesh_d["faces"], dtype=np.int64)
        return {
            "dataset": ds,
            "geom_name": gn,
            "case_name": cn,
            "mesh_ok": True,
            "mesh_seconds": round(dt, 3),
            "cold_mesh_seconds": cold_sec,
            "cold_mesh_ok": cold_ok,
            "cold_mesh_error": cold_err,
            "n_vertices": int(len(xyz)),
            "n_faces": int(len(faces)),
            "alpha_deg": float(ci["alpha_deg"]),
            "mach": float(ci["mach"]),
            "reynolds": float(ci["reynolds"]),
            "cl_rans": None if cl_rans is None else float(cl_rans),
            "cd_rans": None if cd_rans is None else float(cd_rans),
            "ref_area": float(mesh_d["reference_area"]),
            "ref_chord": float(mesh_d["reference_chord"]),
            "ref_point": tuple(float(v) for v in mesh_d["reference_point"]),
            "xyz": xyz,
            "faces": faces,
            "cp_rans_true": cp_true,
        }
    except Exception as exc:
        return {
            "dataset": ds,
            "geom_name": gn,
            "case_name": cn,
            "mesh_ok": False,
            "mesh_seconds": round(time.perf_counter() - t0, 3),
            "cold_mesh_seconds": cold_sec,
            "cold_mesh_ok": cold_ok,
            "cold_mesh_error": cold_err,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _pick_candidates(data_root: Path, seed: int, counts: dict[str, int]) -> list[tuple[str, str, str]]:
    """Return stratified (dataset, geom_name, case_name) spanning negative/zero/positive alphas."""
    rng = random.Random(seed)
    picks: list[tuple[str, str, str]] = []

    # 1. COCOANet
    c_root = data_root / "cocoanet"
    if counts.get("cocoanet", 0) > 0 and c_root.is_dir():
        rows = [r for r in cocoa.read_cocoanet_catalog(c_root) if float(r["beta_deg"]) == 0.0]
        by_g: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            gid = f"cocoa_{r['case_id']}"
            alpha = float(r["alpha_deg"])
            folder = c_root / f"case_{r['case_id']}"
            if not (folder / f"design_{r['case_id']}.stl").is_file():
                continue
            mac = float((folder / "mac.txt").read_text())
            mach, _ = cocoa._flow(float(r["velocity_magnitude_ms"]), float(r["altitude_m"]), mac)
            if abs(alpha) <= 8.0 and mach <= 0.75:
                by_g[gid].append(dict(r, _mach=mach, _alpha=alpha))
        named = [g for g in NAMED_COCOA if g in by_g]
        rem = sorted(g for g in by_g if g not in named)
        rng.shuffle(rem)
        chosen_g = named + rem[: max(0, counts["cocoanet"] - len(named))]
        for k, gid in enumerate(chosen_g):
            target_a = 4.0 if gid in named else ALPHA_TARGETS[k % len(ALPHA_TARGETS)]
            cands = sorted(by_g[gid], key=lambda r: abs(r["_alpha"] - target_a))
            picks.append(("cocoanet", gid, cocoa.case_name(cands[0])))

    # 2. BlendedNet
    bn_ext = data_root / "blendednet" / "extracted"
    if counts.get("blendednet", 0) > 0 and bn_ext.is_dir():
        from tools.neural.blendednet_io import load_blendednet_cases
        by_g_bn: dict[str, list] = defaultdict(list)
        for sp in ("train", "test"):
            if not (bn_ext / sp / "case_data.dat").is_file():
                continue
            for c in load_blendednet_cases(bn_ext, sp, only_existing_vtk=True):
                if abs(c.alpha_deg) <= 8.0 and c.mach <= 0.75 and c.cd > 0.0:
                    by_g_bn[c.geom_name].append(c)
        g_list = sorted(by_g_bn)
        rng.shuffle(g_list)
        for k, gn in enumerate(g_list[: counts["blendednet"]]):
            target_a = ALPHA_TARGETS[k % len(ALPHA_TARGETS)]
            c_pick = sorted(by_g_bn[gn], key=lambda c: abs(c.alpha_deg - target_a))[0]
            picks.append(("blendednet", gn, str(c_pick.case_name)))

    # 3. OptiWing3D
    ow_dir = data_root / "optiwing3d" / "dpanel_ready"
    if counts.get("optiwing3d", 0) > 0 and ow_dir.is_dir():
        from tools.neural.external_adapters import _stable_bytes_hash16
        by_g_ow: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for sp, fn in (("train", "train_subsonic_m070.npz"), ("val", "validation_subsonic_m070.npz"), ("test", "test_subsonic_m070.npz")):
            p = ow_dir / fn
            if not p.is_file():
                continue
            npz = np.load(p, allow_pickle=True)
            for i in range(len(npz["case_num"])):
                if float(npz["max_local_mach"][i]) >= 0.95:
                    continue
                alpha = float(npz["alpha_deg"][i])
                mach = float(npz["mach"][i])
                if abs(alpha) > 8.0 or mach > 0.75:
                    continue
                cn_i = int(npz["case_num"][i])
                sn_i = int(npz["slice_num"][i])
                c_hash = _stable_bytes_hash16(np.asarray(npz["coords"][i]).astype(np.float32).tobytes())
                gn = f"ow3d_c{cn_i:04d}_s{sn_i:03d}_{c_hash[:6]}"
                cn = f"ow3d_{sp}_c{cn_i:04d}_s{sn_i:03d}_r{i:04d}"
                by_g_ow[gn].append((alpha, cn))
        g_list = sorted(by_g_ow)
        rng.shuffle(g_list)
        for k, gn in enumerate(g_list[: counts["optiwing3d"]]):
            target_a = ALPHA_TARGETS[k % len(ALPHA_TARGETS)]
            _, cn = sorted(by_g_ow[gn], key=lambda t: abs(t[0] - target_a))[0]
            picks.append(("optiwing3d", gn, cn))

    # 4. Double-Delta
    dd_man = data_root / "double_delta" / "dpanel_ready" / "manifest.json"
    if counts.get("double_delta", 0) > 0 and dd_man.is_file():
        dd_data = json.loads(dd_man.read_text(encoding="utf-8"))
        by_g_dd: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for src_sp, sp_data in dd_data["splits"].items():
            canon_sp = "test" if src_sp == "holdout" else str(src_sp)
            for r in sp_data["records"]:
                if str(r.get("scheme", "JST")).upper() != "JST":
                    continue
                alpha = float(r["alpha_deg"])
                mach = float(r["mach"])
                if abs(alpha) <= 15.0 and mach <= 0.75:
                    gn = f"dd_{r['geom_name']}"
                    cn = f"dd_{canon_sp}_{r['case_name']}"
                    by_g_dd[gn].append((alpha, cn))
        g_list = sorted(by_g_dd)
        rng.shuffle(g_list)
        for k, gn in enumerate(g_list[: counts["double_delta"]]):
            target_a = (11.0, 12.0, 13.0, 14.0, 15.0)[k % 5]
            _, cn = sorted(by_g_dd[gn], key=lambda t: abs(t[0] - target_a))[0]
            picks.append(("double_delta", gn, cn))

    # 5. MF-VortexNet
    mfv_man = data_root / "mf_vortexnet" / "dpanel_ready" / "manifest.json"
    if counts.get("mf_vortexnet", 0) > 0 and mfv_man.is_file():
        mfv_data = json.loads(mfv_man.read_text(encoding="utf-8"))
        mfv_dir = mfv_man.parent
        by_g_m: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for sp in ("train", "val"):
            for entry in mfv_data["splits"].get(sp, []):
                gid = str(entry["geom_id"])
                d = np.load(mfv_dir / str(entry["file"]), allow_pickle=True)
                alphas = np.asarray(d["alpha_deg"], dtype=np.float64)
                machs = np.asarray(d["mach"], dtype=np.float64)
                for i in range(len(alphas)):
                    if abs(float(alphas[i])) <= 10.0 and float(machs[i]) <= 0.75:
                        by_g_m[f"mfv_{gid}"].append((float(alphas[i]), f"mfv_{sp}_{gid}_c{i}"))
        g_list = sorted(by_g_m)
        rng.shuffle(g_list)
        for k, gn in enumerate(g_list[: counts["mf_vortexnet"]]):
            target_a = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)[k % 6]
            _, cn = sorted(by_g_m[gn], key=lambda t: abs(t[0] - target_a))[0]
            picks.append(("mf_vortexnet", gn, cn))

    return picks


def _summary_stats(rows: list[dict]) -> dict:
    n_total = len(rows)
    if n_total == 0:
        return {"n_total": 0}
    mesh_ok = [r for r in rows if r.get("mesh_ok")]
    solve_ok = [r for r in mesh_ok if r.get("solve_ok")]
    solve_secs = [float(r["solve_seconds"]) for r in solve_ok if r.get("solve_seconds") is not None]
    mesh_secs = [float(r["mesh_seconds"]) for r in mesh_ok if r.get("mesh_seconds") is not None]
    flips = [int(r["smooth_flips"]) for r in solve_ok if r.get("smooth_flips") is not None]
    checkers = [int(r["checkerboard_faces"]) for r in solve_ok if r.get("checkerboard_faces") is not None]
    cp_rmses = [float(r["cp_rmse_vs_rans"]) for r in solve_ok if r.get("cp_rmse_vs_rans") is not None]
    paired = [
        (float(r["cl_dpanel"]), float(r["cl_rans"]))
        for r in solve_ok
        if r.get("cl_dpanel") is not None and r.get("cl_rans") is not None
        and math.isfinite(float(r["cl_dpanel"])) and math.isfinite(float(r["cl_rans"]))
    ]
    out: dict = {
        "n_total": n_total,
        "mesh_pass": len(mesh_ok),
        "solve_pass": len(solve_ok),
        "mesh_sec_median": round(float(np.median(mesh_secs)), 3) if mesh_secs else None,
        "mesh_sec_p95": round(float(np.percentile(mesh_secs, 95)), 3) if mesh_secs else None,
        "mesh_sec_max": round(float(np.max(mesh_secs)), 3) if mesh_secs else None,
        "solve_sec_median": round(float(np.median(solve_secs)), 3) if solve_secs else None,
        "solve_sec_p95": round(float(np.percentile(solve_secs, 95)), 3) if solve_secs else None,
        "solve_sec_max": round(float(np.max(solve_secs)), 3) if solve_secs else None,
        "flips_total": int(sum(flips)) if flips else 0,
        "flips_median": float(np.median(flips)) if flips else None,
        "flips_max": int(max(flips)) if flips else None,
        "flips_zero_count": int(sum(1 for x in flips if x == 0)) if flips else 0,
        "checkerboard_total": int(sum(checkers)) if checkers else 0,
        "checkerboard_zero_count": int(sum(1 for x in checkers if x == 0)) if checkers else 0,
        "cp_rmse_median": round(float(np.median(cp_rmses)), 4) if cp_rmses else None,
        "failed_cases": [
            {
                "dataset": r["dataset"],
                "geom_name": r["geom_name"],
                "case_name": r["case_name"],
                "stage": "mesh" if not r.get("mesh_ok") else "solve",
                "error": r.get("error") or r.get("solve_status"),
            }
            for r in rows
            if not (r.get("mesh_ok") and r.get("solve_ok"))
        ],
    }
    if len(paired) >= 2:
        xp = np.array([p[0] for p in paired], dtype=np.float64)
        yr = np.array([p[1] for p in paired], dtype=np.float64)
        r_corr = float(np.corrcoef(xp, yr)[0, 1]) if np.std(xp) > 1e-12 and np.std(yr) > 1e-12 else 0.0
        A = np.column_stack((xp, np.ones_like(xp)))
        slope, intercept = np.linalg.lstsq(A, yr, rcond=None)[0]
        ss_res = float(np.sum((yr - xp) ** 2))
        ss_tot = float(np.sum((yr - np.mean(yr)) ** 2))
        out.update(
            n_paired=len(paired),
            cl_pearson_r=round(r_corr, 4),
            cl_r2_lin=round(r_corr * r_corr, 4),
            cl_r2_identity=round(1.0 - ss_res / max(ss_tot, 1e-12), 4),
            cl_slope=round(float(slope), 4),
            cl_intercept=round(float(intercept), 4),
            cl_mae=round(float(np.mean(np.abs(xp - yr))), 4),
            cl_bias=round(float(np.mean(xp - yr)), 4),
        )
    return out


def _run_freeass_local(out_path: Path, device: str) -> None:
    from panel.universal_mesher import freeass_spec_to_geometry3d
    from tools.neural.contour_preview_mesh import from_geometry
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec
    from tools.web.dataset_cases import _load_freeass_cache_payload

    t_all = time.perf_counter()
    cases_spec = [("free_random", 1753742236)] + [(fam, 100 + i) for i, fam in enumerate(FREEASS_FAMILIES)]
    rows: list[dict] = []
    for idx, (fam, seed_i) in enumerate(cases_spec, start=1):
        rec: dict = {"family": fam, "seed": seed_i, "mesh_ok": False, "solve_ok": False}
        t_m0 = time.perf_counter()
        try:
            spec = sample_freeass_aircraft_spec(fam, seed=seed_i)
            geom_id = str(spec.get("geom_id", f"{fam}_s{seed_i}"))
            xyz, faces, meta = from_geometry(freeass_spec_to_geometry3d(spec), return_meta=True)
            dt_m = time.perf_counter() - t_m0
            rec.update(
                geom_name=geom_id,
                mesh_ok=True,
                mesh_seconds=round(dt_m, 3),
                n_vertices=int(len(xyz)),
                n_faces=int(len(faces)),
            )
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["mesh_seconds"] = round(time.perf_counter() - t_m0, 3)
            rows.append(rec)
            print(f"[{idx:02d}/{len(cases_spec)}] {fam}_s{seed_i} MESH_FAIL: {rec['error']}", flush=True)
            continue

        t_s0 = time.perf_counter()
        try:
            pm = build_panel_mesh(
                xyz,
                faces,
                ref_area=float(spec["reference_area"]),
                ref_chord=float(spec["reference_chord"]),
                ref_point=tuple(float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])),
                symmetry=True,
                component_id=meta.get("face_component_id"),
            )
            final_m, st, _, out = solve_exact_panel_outlet(
                pm,
                4.0,
                wake_mode="fixed",
                assembly_device=device,
                solve_device=device,
            )
            dt_s = time.perf_counter() - t_s0
            ok, status, _ = panel_state_acceptance(st, "fixed")
            cp_h = out.cp[0].detach().cpu().numpy()
            flips, checker = _count_smooth_cp_flips(final_m, cp_h)
            per_g = sum(1 for g in final_m.groups if len(g.gamma_y) == g.gamma_hat.shape[1] + 1)
            rec.update(
                solve_ok=bool(ok),
                solve_status=str(status),
                solve_seconds=round(dt_s, 3),
                n_wake_groups=len(final_m.groups),
                n_periodic_groups=int(per_g),
                cl_dpanel=round(float(st["CL"]), 5),
                cl_gamma=round(float(st["CL_gamma"]), 5),
                cp_min=round(float(np.min(cp_h)), 3),
                cp_max=round(float(np.max(cp_h)), 3),
                smooth_flips=int(flips),
                checkerboard_faces=int(checker),
            )
            print(
                f"[{idx:02d}/{len(cases_spec)}] {geom_id} ok={ok}({status}) wg={len(final_m.groups)}(p={per_g}) "
                f"flips={flips}(chk={checker}) CL={rec['cl_dpanel']:+.4f} CLg={rec['cl_gamma']:+.4f} "
                f"mesh={rec['mesh_seconds']:.2f}s solve={dt_s:.2f}s",
                flush=True,
            )
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["solve_seconds"] = round(time.perf_counter() - t_s0, 3)
            print(f"[{idx:02d}/{len(cases_spec)}] {rec.get('geom_name', fam)} SOLVE_FAIL: {rec['error']}", flush=True)
        rows.append(rec)

    # Benchmark persistent freeass_live_worker RPC latency (cold first call vs warm second call)
    t_rpc1 = time.perf_counter()
    p1, _ = _load_freeass_cache_payload("canard_layout", seed=42, track="track1")
    rpc_cold_s = round(time.perf_counter() - t_rpc1, 3)
    t_rpc2 = time.perf_counter()
    p2, _ = _load_freeass_cache_payload("canard_layout", seed=42, track="track1")
    rpc_warm_s = round(time.perf_counter() - t_rpc2, 3)
    t_rpc3 = time.perf_counter()
    p3, _ = _load_freeass_cache_payload("v_tail_layout", seed=43, track="track1")
    rpc_warm_new_s = round(time.perf_counter() - t_rpc3, 3)
    print(
        f"[freeass_rpc] cold={rpc_cold_s:.2f}s warm_same={rpc_warm_s:.2f}s warm_new={rpc_warm_new_s:.2f}s "
        f"(cl_same={p2.get('loads', {}).get('panel_inviscid', {}).get('CL')}, cl_new={p3.get('loads', {}).get('panel_inviscid', {}).get('CL')})",
        flush=True,
    )

    summary = {
        "schema": "freeass_fixed_wake_audit_v1",
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "device": device,
        "n_total": len(rows),
        "mesh_pass": sum(1 for r in rows if r.get("mesh_ok")),
        "solve_pass": sum(1 for r in rows if r.get("solve_ok")),
        "flips_total": int(sum(int(r["smooth_flips"]) for r in rows if r.get("solve_ok"))),
        "flips_zero_count": int(sum(1 for r in rows if r.get("solve_ok") and r.get("smooth_flips") == 0)),
        "checkerboard_total": int(sum(int(r["checkerboard_faces"]) for r in rows if r.get("solve_ok"))),
        "checkerboard_zero_count": int(sum(1 for r in rows if r.get("solve_ok") and r.get("checkerboard_faces") == 0)),
        "rpc_latency": {
            "cold_first_call_s": rpc_cold_s,
            "warm_same_seed_s": rpc_warm_s,
            "warm_new_geom_s": rpc_warm_new_s,
        },
        "cases": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[freeass_audit] DONE in {summary['elapsed_seconds']}s -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out", type=str, default="runs/studies/fixed_wake_rans_audit_v1/audit_summary.json")
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cocoa", type=int, default=30)
    parser.add_argument("--blendednet", type=int, default=15)
    parser.add_argument("--optiwing3d", type=int, default=10)
    parser.add_argument("--double-delta", type=int, default=10)
    parser.add_argument("--mf-vortexnet", type=int, default=15)
    parser.add_argument("--freeass-local", action="store_true")
    args = parser.parse_args()

    out_p = Path(args.out)
    if args.freeass_local:
        _run_freeass_local(out_p, args.device)
        return

    t_all = time.perf_counter()
    data_root = Path(args.data_root)
    counts = {
        "cocoanet": args.cocoa,
        "blendednet": args.blendednet,
        "optiwing3d": args.optiwing3d,
        "double_delta": args.double_delta,
        "mf_vortexnet": args.mf_vortexnet,
    }
    picks = _pick_candidates(data_root, args.seed, counts)
    print(f"[audit] selected {len(picks)} geometries: {counts}", flush=True)

    # Phase 1: Parallel CPU cold-meshing & RANS load extraction
    tasks = [(ds, gn, cn, str(data_root), gn in NAMED_COCOA) for ds, gn, cn in picks]
    t_p1 = time.perf_counter()
    print(f"[audit] Phase 1: parallel CPU meshing ({len(tasks)} cases, workers={args.workers})...", flush=True)
    prepared: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(tasks)))) as pool:
        for res in pool.map(_prepare_case_cpu_worker, tasks):
            prepared.append(res)
            if not res["mesh_ok"]:
                print(f"  MESH_FAIL {res['dataset']}/{res['geom_name']}: {res.get('error')}", flush=True)
            elif res.get("cold_mesh_seconds") is not None:
                print(
                    f"  cold {res['geom_name']}: ok={res['cold_mesh_ok']} {res['cold_mesh_seconds']:.2f}s "
                    f"faces={res['n_faces']}",
                    flush=True,
                )
    print(
        f"[audit] Phase 1 done in {time.perf_counter() - t_p1:.1f}s "
        f"(mesh_pass={sum(1 for r in prepared if r['mesh_ok'])}/{len(prepared)})",
        flush=True,
    )

    # Phase 2: Single-process GPU Track 1 W1 fixed-wake solves
    cold_results = {
        r["geom_name"]: {
            "ok": r["cold_mesh_ok"],
            "seconds": r["cold_mesh_seconds"],
            "n_faces": r.get("n_faces"),
            "error": r.get("cold_mesh_error"),
        }
        for r in prepared
        if r.get("cold_mesh_seconds") is not None
    }
    rows: list[dict] = []
    t_p2 = time.perf_counter()
    print(f"[audit] Phase 2: GPU ({args.device}) Track 1 W1 solves...", flush=True)
    for idx, prep in enumerate(prepared, start=1):
        rec = {k: v for k, v in prep.items() if k not in ("xyz", "faces", "cp_rans_true")}
        if not prep["mesh_ok"]:
            rec["solve_ok"] = False
            rows.append(rec)
            continue

        xyz = prep["xyz"]
        faces = prep["faces"]
        cp_true = prep["cp_rans_true"]
        t_s0 = time.perf_counter()
        try:
            pm = build_panel_mesh(
                xyz,
                faces,
                ref_area=float(prep["ref_area"]),
                ref_chord=float(prep["ref_chord"]),
                ref_point=tuple(float(v) for v in prep["ref_point"]),
                symmetry=True,
            )
            final_m, st, _, out = solve_exact_panel_outlet(
                pm,
                float(prep["alpha_deg"]),
                mach=float(prep["mach"]),
                wake_mode="fixed",
                assembly_device=args.device,
                solve_device=args.device,
            )
            dt_s = time.perf_counter() - t_s0
            ok, status, _ = panel_state_acceptance(st, "fixed")
            cp_h = out.cp[0].detach().cpu().numpy()
            flips, checker = _count_smooth_cp_flips(final_m, cp_h)
            per_g = sum(1 for g in final_m.groups if len(g.gamma_y) == g.gamma_hat.shape[1] + 1)
            cp_rmse = (
                _area_weighted_cp_rmse(xyz, faces, cp_h, cp_true)
                if cp_true is not None
                else None
            )
            rec.update(
                solve_ok=bool(ok),
                solve_status=str(status),
                solve_seconds=round(dt_s, 3),
                n_wake_groups=len(final_m.groups),
                n_periodic_groups=int(per_g),
                cl_dpanel=round(float(st["CL"]), 5),
                cl_gamma=round(float(st["CL_gamma"]), 5),
                cp_min=round(float(np.min(cp_h)), 3),
                cp_max=round(float(np.max(cp_h)), 3),
                cp_rmse_vs_rans=None if cp_rmse is None else round(cp_rmse, 4),
                smooth_flips=int(flips),
                checkerboard_faces=int(checker),
            )
            dcl = (rec["cl_dpanel"] - rec["cl_rans"]) if rec["cl_rans"] is not None else float("nan")
            print(
                f"[{idx:02d}/{len(prepared)}] {rec['dataset']}/{rec['geom_name']} a={rec['alpha_deg']:+.1f} "
                f"M={rec['mach']:.2f} ok={ok}({status}) wg={len(final_m.groups)}(p={per_g}) flips={flips}(chk={checker}) "
                f"CL={rec['cl_dpanel']:+.3f} vs RANS={rec['cl_rans'] if rec['cl_rans'] is not None else 'NA'} "
                f"(d={dcl:+.3f}) solve={dt_s:.2f}s",
                flush=True,
            )
        except Exception as exc:
            rec["solve_ok"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["solve_seconds"] = round(time.perf_counter() - t_s0, 3)
            print(f"[{idx:02d}/{len(prepared)}] {rec['dataset']}/{rec['geom_name']} SOLVE_FAIL: {rec['error']}", flush=True)
        rows.append(rec)
    print(f"[audit] Phase 2 done in {time.perf_counter() - t_p2:.1f}s", flush=True)

    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)

    summary = {
        "schema": "fixed_wake_rans_audit_v1",
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "device": args.device,
        "seed": args.seed,
        "workers": args.workers,
        "cold_mesh_named_cocoanet": cold_results,
        "overall": _summary_stats(rows),
        "attached_combined": _summary_stats([r for r in rows if r["dataset"] in ("cocoanet", "blendednet", "optiwing3d")]),
        "vortex_combined": _summary_stats([r for r in rows if r["dataset"] in ("double_delta", "mf_vortexnet")]),
        "per_dataset": {ds: _summary_stats(ds_rows) for ds, ds_rows in sorted(by_ds.items())},
        "cases": rows,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[audit] DONE in {summary['elapsed_seconds']}s -> {out_p}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
