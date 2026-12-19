"""Unified Stage 3 decision audit: paired cross-geometry metrics, guards, mesh invariance & 3-tier gradients.

Evaluates any combination of P3 routes on the exact same locked geometry split:
  - ``physics``: pure DPanel free-wake Cp + flat-plate Cf baseline (no checkpoint)
  - ``exact:<corr_ckpt>``: Route C (Exact Free-Wake + APHYNITY F_a)
  - ``fast:<surr_ckpt>:<corr_ckpt>``: Route D1 (Fast Surrogate F_hat_p + frozen F_a)
  - ``direct:<direct_ckpt>``: Route A (Direct RANS) or Route D2 (Distilled Single-Net)

Also supports:
  - Paired per-geometry statistics (win-rates, paired deltas, OOD risk stratification);
  - Tier 1 internal AD vs finite-difference check for every route;
  - Tier 2 cross-route physical design-mode directional derivative alignment against
    exact Route C implicit adjoint (via differentiable_exact_panel_outlet);
  - Tier 3 near-neighbor empirical geometry-delta slope check on held-out geometries;
  - Same-geometry mesh-invariance drift test (OutCluster=0.25 vs 0.50, Tess_W=25 vs 33);
  - Publication-grade summary plots written into ``--plot-dir`` (inside ``models/``).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityAugmentedLagrangian,
    AphynityCorrectionNet,
    DirectAeroNet,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_panel_mesh,
    differentiable_exact_panel_outlet,
    face_connected_components,
    face_neighbors_k3,
    integrate_surface_loads,
    panel_state_acceptance,
    solve_exact_panel_outlet,
    surface_geometry_from_xyz,
)
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _build_diff_geom,
    _collate_cases,
    _to_device,
    evaluate_model,
    file_sha256,
    load_split_records,
    restore_al_from_ckpt,
)


def _split_fast_paths(paths_str: str) -> tuple[str, str]:
    """Split ``<surrogate_ckpt>:<corr_ckpt>`` safely even on Windows drive-letter paths (e.g. ``D:/...``)."""
    if "|" in paths_str:
        a, b = paths_str.split("|", 1)
        return a.strip(), b.strip()
    parts = re.split(r"(?<=\.pt):", paths_str, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    parts2 = paths_str.split(":")
    if len(parts2) == 2:
        return parts2[0].strip(), parts2[1].strip()
    raise ValueError(
        f"Cannot unambiguously split fast checkpoint paths {paths_str!r}; "
        "use --model-manifest JSON or separate with '|' (fast:<surr>|<corr>)."
    )


def _load_model_entry(
    entry: dict[str, object],
    device: torch.device,
    *,
    verify_teacher: bool = True,
) -> dict[str, object]:
    """Load one structured model manifest entry and return module, restored AL, and provenance."""
    name = str(entry["name"])
    kind = str(entry["kind"])
    meta: dict[str, object] = {"name": name, "kind": kind}
    if kind == "physics":
        return {"name": name, "kind": "physics", "module": None, "al": None, "meta": meta}

    if kind == "direct":
        p = Path(str(entry["ckpt"]))
        ckpt = torch.load(p, map_location=device, weights_only=False)
        mod = DirectAeroNet(**ckpt["model_config"]).to(device)
        mod.load_state_dict(ckpt["direct_net"])
        mod.eval()
        meta.update(
            {
                "ckpt": str(p),
                "ckpt_sha256": file_sha256(p),
                "split_hash": ckpt.get("split_hash"),
                "dataset_fingerprint": ckpt.get("dataset_fingerprint"),
                "parent_ckpt_sha256": ckpt.get("parent_ckpt_sha256"),
                "best_epoch": ckpt.get("best_epoch"),
            }
        )
        return {"name": name, "kind": "direct", "module": mod, "al": None, "meta": meta}

    if kind == "exact":
        p = Path(str(entry["ckpt"]))
        ckpt = torch.load(p, map_location=device, weights_only=False)
        corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device)
        corr.load_state_dict(ckpt["correction_head"])
        mod = HybridAeroModel(corr).to(device).eval()
        if "trust_monitor" in ckpt:
            mod.trust_monitor.load_state_dict(ckpt["trust_monitor"])
        al = restore_al_from_ckpt(ckpt)
        meta.update(
            {
                "ckpt": str(p),
                "ckpt_sha256": file_sha256(p),
                "split_hash": ckpt.get("split_hash"),
                "dataset_fingerprint": ckpt.get("dataset_fingerprint"),
                "best_epoch": ckpt.get("best_epoch"),
                "al_tolerances": dict(al.tolerances) if al is not None else None,
            }
        )
        return {"name": name, "kind": "exact", "module": mod, "al": al, "meta": meta}

    if kind == "fast":
        sp = Path(str(entry["surrogate_ckpt"]))
        cp = Path(str(entry["correction_ckpt"]))
        s_ckpt = torch.load(sp, map_location=device, weights_only=False)
        c_ckpt = torch.load(cp, map_location=device, weights_only=False)
        s_sha = file_sha256(sp)
        c_sha = file_sha256(cp)
        recorded_parent = s_ckpt.get("parent_ckpt_sha256")
        if verify_teacher and recorded_parent and str(recorded_parent) != c_sha:
            raise ValueError(
                f"Fast model {name!r} surrogate {sp} was trained against teacher sha256={recorded_parent}, "
                f"but paired with {cp} (sha256={c_sha}). Pass --allow-teacher-mismatch to override."
            )
        surr = PanelSurrogateNet(**s_ckpt["model_config"]).to(device)
        surr.load_state_dict(s_ckpt["panel_surrogate"])
        corr = AphynityCorrectionNet(**c_ckpt["model_config"]).to(device)
        corr.load_state_dict(c_ckpt["correction_head"])
        mod = HybridAeroModel(corr, panel_surrogate=surr).to(device).eval()
        if "trust_monitor" in c_ckpt:
            mod.trust_monitor.load_state_dict(c_ckpt["trust_monitor"])
        if "fast_trust_monitor" in s_ckpt:
            mod.fast_trust_monitor.load_state_dict(s_ckpt["fast_trust_monitor"])
        al = restore_al_from_ckpt(c_ckpt)
        meta.update(
            {
                "surrogate_ckpt": str(sp),
                "surrogate_sha256": s_sha,
                "correction_ckpt": str(cp),
                "correction_sha256": c_sha,
                "split_hash": s_ckpt.get("split_hash"),
                "teacher_split_hash": c_ckpt.get("split_hash"),
                "dataset_fingerprint": s_ckpt.get("dataset_fingerprint"),
                "parent_ckpt_sha256": recorded_parent,
                "fast_trust_monitor_loaded": bool("fast_trust_monitor" in s_ckpt),
                "best_epoch": s_ckpt.get("best_epoch"),
                "al_tolerances": dict(al.tolerances) if al is not None else None,
            }
        )
        return {"name": name, "kind": "fast", "module": mod, "al": al, "meta": meta}

    raise ValueError(f"Unknown model kind {kind!r} in manifest entry {entry!r}")


def _parse_spec_to_entry(spec: str) -> dict[str, object]:
    """Parse CLI ``name=kind[:path1[:path2]]`` safely on POSIX and Windows."""
    name, rest = spec.split("=", 1)
    if ":" not in rest:
        return {"name": name, "kind": rest}
    kind, payload = rest.split(":", 1)
    if kind in ("direct", "exact"):
        return {"name": name, "kind": kind, "ckpt": payload}
    if kind == "fast":
        s_path, c_path = _split_fast_paths(payload)
        return {"name": name, "kind": "fast", "surrogate_ckpt": s_path, "correction_ckpt": c_path}
    if kind == "physics":
        return {"name": name, "kind": "physics"}
    raise ValueError(f"Unknown model kind {kind!r} in spec {spec!r}")


def _load_model_spec(spec: str, device: torch.device) -> tuple[str, str, torch.nn.Module | None]:
    """Backward-compatible loader returning ``(name, kind, module)``."""
    loaded = _load_model_entry(_parse_spec_to_entry(spec), device, verify_teacher=False)
    return str(loaded["name"]), str(loaded["kind"]), loaded["module"]


def _mean_non_null(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(np.mean(clean)) if clean else None


def _q95_non_null(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(np.percentile(clean, 95)) if clean else None


def _aggregate_per_geometry(per_case: list[dict]) -> dict[str, dict[str, float | int | None]]:
    by_g: dict[str, list[dict]] = defaultdict(list)
    for r in per_case:
        by_g[r["geom_name"]].append(r)
    out: dict[str, dict[str, float | int | None]] = {}
    for g, rows in sorted(by_g.items()):
        out[g] = {
            "n": len(rows),
            "CL_mae": _mean_non_null([r.get("CL_err") for r in rows]),
            "CD_counts_mae": _mean_non_null([r.get("CD_counts_err") for r in rows]),
            "CMy_mae": _mean_non_null([r.get("CMy_err") for r in rows]),
            "Cp_rmse": _mean_non_null([r.get("Cp_rmse") for r in rows]),
            "Cf_rmse": _mean_non_null([r.get("Cf_rmse") for r in rows]),
        }
    return out


def _ood_risk_breakdown(per_case: list[dict], *, tail_cd_threshold: float = 25.0) -> dict[str, object]:
    """Stratify risk by OOD flag and quantify tail-error recall & accepted miss rate."""
    calibrated = [r for r in per_case if r.get("ood") is not None]
    uncal = [r for r in per_case if r.get("ood") is None]
    acc = [r for r in calibrated if not r["ood"]]
    rej = [r for r in calibrated if r["ood"]]
    n_cal = len(calibrated)

    def _stat(rows: list[dict]) -> dict[str, object]:
        if not rows:
            return {"count": 0, "rate": 0.0 if n_cal > 0 else None}
        cd_vals = [float(r["CD_counts_err"]) for r in rows if r.get("CD_counts_err") is not None]
        n_above = sum(1 for v in cd_vals if v > tail_cd_threshold)
        return {
            "count": len(rows),
            "rate": float(len(rows) / n_cal) if n_cal > 0 else None,
            "CL_mae": _mean_non_null([r.get("CL_err") for r in rows]),
            "CD_counts_mae": _mean_non_null([r.get("CD_counts_err") for r in rows]),
            "CD_counts_p95": _q95_non_null([r.get("CD_counts_err") for r in rows]),
            "CMy_mae": _mean_non_null([r.get("CMy_err") for r in rows]),
            f"above_{int(tail_cd_threshold)}cts_count": n_above,
            f"above_{int(tail_cd_threshold)}cts_rate": float(n_above / len(cd_vals)) if cd_vals else None,
        }

    total_above = sum(
        1 for r in calibrated if r.get("CD_counts_err") is not None and float(r["CD_counts_err"]) > tail_cd_threshold
    )
    flagged_above = sum(
        1 for r in rej if r.get("CD_counts_err") is not None and float(r["CD_counts_err"]) > tail_cd_threshold
    )
    return {
        "calibrated_count": n_cal,
        "uncalibrated_count": len(uncal),
        "tail_cd_threshold_counts": float(tail_cd_threshold),
        "tail_total_count": total_above,
        "tail_flagged_hits": flagged_above,
        "tail_recall": float(flagged_above / total_above) if total_above > 0 else None,
        "accepted": _stat(acc),
        "ood_flagged": _stat(rej),
    }


def _paired_summary(
    per_geom_a: dict[str, dict[str, float | int | None]],
    per_geom_b: dict[str, dict[str, float | int | None]],
) -> dict[str, object]:
    """Compare model A minus model B across shared geometries (negative delta = A better)."""
    shared = sorted(set(per_geom_a) & set(per_geom_b))
    if not shared:
        return {}
    out: dict[str, object] = {"n_geoms": len(shared)}
    for key in ("CL_mae", "CD_counts_mae", "CMy_mae"):
        pairs = [
            (float(per_geom_a[g][key]), float(per_geom_b[g][key]))
            for g in shared
            if per_geom_a[g].get(key) is not None and per_geom_b[g].get(key) is not None
        ]
        if not pairs:
            out[key] = None
            continue
        da = np.array([p[0] for p in pairs], dtype=np.float64)
        db = np.array([p[1] for p in pairs], dtype=np.float64)
        diff = da - db
        out[key] = {
            "n_valid_geoms": len(pairs),
            "mean_delta": float(diff.mean()),
            "median_delta": float(np.median(diff)),
            "iqr_delta": float(np.percentile(diff, 75) - np.percentile(diff, 25)),
            "win_rate_a": float((diff < 0.0).mean()),
        }
    return out


def _tier1_ad_vs_fd(
    models: list[tuple[str, str, torch.nn.Module | None]],
    sample_batch: dict,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Tier 1: Verify internal AD directional derivative matches central finite difference."""
    b = _to_device(sample_batch, device)
    # Take first sample only, smooth sinusoidal perturbation on valid vertices.
    xyz0 = b["xyz"][:1].detach().clone()
    vvalid = b["vert_valid"][:1]
    dx = torch.zeros_like(xyz0)
    dx[0, vvalid[0], 2] = torch.sin(3.14159 * xyz0[0, vvalid[0], 0]) * 0.05
    dx[0, vvalid[0], 0] = 0.02 * xyz0[0, vvalid[0], 1].abs()

    def _sub1(t):
        return t[:1]

    b1 = {
        "geom": surface_geometry_from_xyz(
            xyz0[0, vvalid[0]],
            b["faces"][0, b["geom"].valid[0]],
            neighbors=b["geom"].neighbors[0, b["geom"].valid[0]],
            neighbor_mask=b["geom"].neighbor_mask[0, b["geom"].valid[0]],
            ref_area=float(b["geom"].ref_area[0]),
            ref_chord=float(b["geom"].ref_chord[0]),
            ref_point=tuple(float(v) for v in b["geom"].ref_point[0].tolist()),
            component_id=b["geom"].component_id[0, b["geom"].valid[0]],
        ),
        "faces": b["faces"][:1, b["geom"].valid[0]],
        "outlet": PanelOutlet(cp=_sub1(b["outlet"].cp)[:, b["geom"].valid[0]], u_e=_sub1(b["outlet"].u_e)[:, b["geom"].valid[0]]),
        "alpha_deg": _sub1(b["alpha_deg"]),
        "mach": _sub1(b["mach"]),
        "reynolds": _sub1(b["reynolds"]),
    }
    xyz_c = xyz0[:, vvalid[0]]
    dx_c = dx[:, vvalid[0]]
    eps = 2e-3  # FP32-safe central difference step

    results = {}
    for name, kind, mod in models:
        if mod is None or kind == "physics":
            continue
        mod.eval()
        def _eval_loads(x_in: torch.Tensor) -> torch.Tensor:
            g = _build_diff_geom(b1, x_in)
            if kind == "direct":
                return mod(g, b1["alpha_deg"], b1["mach"], b1["reynolds"])["loads"][0]
            if kind == "fast":
                return mod(g, b1["alpha_deg"], b1["mach"], b1["reynolds"], panel_outlet=None)["loads"][0]
            return mod(g, b1["alpha_deg"], b1["mach"], b1["reynolds"], panel_outlet=b1["outlet"])["loads"][0]

        x_req = xyz_c.detach().clone().requires_grad_(True)
        loads = _eval_loads(x_req)
        ad_dir = []
        for k in range(3):
            (gk,) = torch.autograd.grad(loads[k], x_req, retain_graph=(k < 2))
            ad_dir.append(float((gk * dx_c).sum().detach().cpu()))
        with torch.no_grad():
            lp = _eval_loads(xyz_c + eps * dx_c).cpu().numpy()
            lm = _eval_loads(xyz_c - eps * dx_c).cpu().numpy()
        fd_dir = (lp - lm) / (2.0 * eps)
        ad_arr = np.asarray(ad_dir, dtype=np.float64)
        denom = np.maximum(np.abs(fd_dir), 1e-4)
        rel_err = np.abs(ad_arr - fd_dir) / denom
        results[name] = {
            "ad": [round(float(v), 6) for v in ad_arr],
            "fd": [round(float(v), 6) for v in fd_dir],
            "max_rel_err": float(rel_err.max()),
            "passed": bool(rel_err.max() < 2e-2),
        }
    return results


def _tier2_design_mode_gradients(
    models: list[tuple[str, str, torch.nn.Module | None]],
    val_recs: list[dict],
    data_root: Path,
    device: torch.device,
    *,
    vsp_root: str,
    vsp_lib_dir: str,
    n_geoms: int = 3,
    exact_ref_name: str | None = None,
) -> dict[str, object]:
    """Tier 2: Align directional derivatives along real OpenVSP geom_params.ini shape modes."""
    from tools.neural.blendednet_io import export_blendednet_vsp_meshes, load_blendednet_geom_params

    geom_params = load_blendednet_geom_params(data_root, "train")
    # Pick attached/moderate-alpha cases across distinct val geometries.
    by_g: dict[str, list[dict]] = defaultdict(list)
    for r in val_recs:
        if r["geom_name"] in geom_params and abs(float(r["alpha_deg"])) <= 10.0:
            by_g[r["geom_name"]].append(r)
    chosen_geoms = sorted(by_g.keys())[:n_geoms]
    if not chosen_geoms:
        return {"skipped": "no matching val geometries in geom_params.ini"}

    # Locate exact Route C teacher model explicitly; refuse ambiguity when multiple exact models exist.
    exact_candidates = [(name, mod) for name, kind, mod in models if kind == "exact"]
    if not exact_candidates:
        return {"skipped": "no Route C exact model provided"}
    if exact_ref_name:
        matched = [mod for name, mod in exact_candidates if name == exact_ref_name]
        if not matched:
            raise ValueError(
                f"--exact-ref {exact_ref_name!r} not found among exact models: {[n for n, _ in exact_candidates]}"
            )
        exact_mod = matched[0]
    else:
        if len(exact_candidates) > 1:
            raise ValueError(
                f"Multiple exact models supplied ({[n for n, _ in exact_candidates]}); "
                "pass --exact-ref <name> explicitly to bind the Tier 2 reference teacher."
            )
        exact_ref_name, exact_mod = exact_candidates[0]

    # Select diverse physical planform parameters spanning span (B), chord (C), and sweep (S).
    sample_keys = list(geom_params[chosen_geoms[0]].keys())
    preferred = [k for k in ("B1", "B3", "C2", "C3", "S1", "S3") if k in sample_keys]
    candidate_params = preferred if len(preferred) >= 4 else sample_keys[:6]

    ref_vecs = []
    ref_scaled_vecs = []
    model_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    model_scaled_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    mode_groups: list[str] = []
    mode_records = []
    rejected_modes: list[dict[str, object]] = []
    solve_audits: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for gname in chosen_geoms:
            rec = sorted(by_g[gname], key=lambda r: abs(float(r["alpha_deg"]) - 4.0))[0]
            base_p = dict(geom_params[gname])
            export_dict = {"base": base_p}
            deltas: dict[str, float] = {}
            for pname in candidate_params:
                val0 = float(base_p[pname])
                dp = max(abs(val0) * 0.002, 0.05)
                deltas[pname] = dp
                p_plus = dict(base_p)
                p_plus[pname] = val0 + dp
                p_minus = dict(base_p)
                p_minus[pname] = val0 - dp
                export_dict[f"{pname}__p"] = p_plus
                export_dict[f"{pname}__m"] = p_minus

            mpaths = export_blendednet_vsp_meshes(
                data_root / "model.vsp3",
                export_dict,
                td / gname,
                vsp_root=vsp_root,
                vsp_lib_dir=vsp_lib_dir,
                tess_w=25,
                out_cluster=0.25,
                workers=4,
                overwrite_stale=True,
            )
            base_npz = np.load(mpaths["base"])
            xyz_b = np.asarray(base_npz["xyz"], dtype=np.float64)
            faces_b = np.asarray(base_npz["faces"], dtype=np.int64)
            nbr_b, nmask_b = face_neighbors_k3(faces_b)
            comp_b = face_connected_components(nbr_b, nmask_b)
            faces_b_set = {tuple(sorted(int(v) for v in row)) for row in faces_b}

            # Build real physical mesh tangent vectors dX/dp, aligning welded vertex permutations.
            from scipy.spatial import cKDTree

            modes_dx: list[tuple[str, np.ndarray, float]] = []
            for pname in candidate_params:
                npz_p = np.load(mpaths[f"{pname}__p"])
                npz_m = np.load(mpaths[f"{pname}__m"])
                xp = np.asarray(npz_p["xyz"], dtype=np.float64)
                xm = np.asarray(npz_m["xyz"], dtype=np.float64)
                fp = np.asarray(npz_p["faces"], dtype=np.int64)
                fm = np.asarray(npz_m["faces"], dtype=np.int64)
                if xp.shape != xyz_b.shape or xm.shape != xyz_b.shape:
                    rejected_modes.append({"geom": gname, "param": pname, "reason": "vertex_count_changed"})
                    continue
                _, idx_p = cKDTree(xp).query(xyz_b, k=1)
                _, idx_m = cKDTree(xm).query(xyz_b, k=1)
                if len(np.unique(idx_p)) != len(xyz_b) or len(np.unique(idx_m)) != len(xyz_b):
                    rejected_modes.append({"geom": gname, "param": pname, "reason": "non_bijective_vertex_match"})
                    continue
                inv_p = np.empty_like(idx_p)
                inv_p[idx_p] = np.arange(len(idx_p))
                inv_m = np.empty_like(idx_m)
                inv_m[idx_m] = np.arange(len(idx_m))
                fp_set = {tuple(sorted(int(v) for v in row)) for row in inv_p[fp]}
                fm_set = {tuple(sorted(int(v) for v in row)) for row in inv_m[fm]}
                if fp_set != faces_b_set or fm_set != faces_b_set:
                    rejected_modes.append({"geom": gname, "param": pname, "reason": "face_topology_changed"})
                    continue
                dxdp = (xp[idx_p] - xm[idx_m]) / (2.0 * deltas[pname])
                if float(np.linalg.norm(dxdp)) > 1e-10:
                    modes_dx.append((pname, dxdp, deltas[pname]))
                else:
                    rejected_modes.append({"geom": gname, "param": pname, "reason": "zero_mesh_sensitivity"})
            if not modes_dx:
                continue

            alpha_deg = float(rec["alpha_deg"])
            mach = float(rec["mach"])
            reynolds = float(rec["reynolds"])
            pmesh = build_panel_mesh(
                xyz_b, faces_b,
                ref_area=float(rec.get("ref_area", 1.0)),
                ref_chord=float(rec.get("ref_chord", 1.0)),
                ref_point=tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                symmetry=bool(rec.get("symmetry", True)),
            )
            final_mesh, st_t2, _, _ = solve_exact_panel_outlet(
                pmesh, alpha_deg, mach=mach, wake_mode="free_filament",
                iterations=20, max_nfev=320, core_radius=0.08,
                assembly_device=str(device), solve_device=str(device),
            )
            l1_ok, l1_status, _ = panel_state_acceptance(st_t2, "free_filament")
            solve_audits.append(
                {"geom": gname, "case": rec["case_name"], "l1_valid": l1_ok, "status": l1_status}
            )
            if not l1_ok:
                for pname, _, _ in modes_dx:
                    rejected_modes.append(
                        {"geom": gname, "param": pname, "reason": f"resolve_failed_L1:{l1_status}"}
                    )
                continue

            # 1. Exact Route C coupled implicit-adjoint gradient d(CL, CD, CMy)/dxyz in FP64.
            exact_mod.to(dtype=torch.float64, device="cpu")
            try:
                xyz_req_64 = torch.tensor(xyz_b, dtype=torch.float64, requires_grad=True)
                geom_64, outlet_64, _ = differentiable_exact_panel_outlet(
                    final_mesh, xyz_req_64, alpha_deg, mach=mach, wake_mode="free_filament",
                    max_nfev=320, assembly_device=str(device), solve_device=str(device),
                )
                out_ex64 = exact_mod(geom_64, alpha_deg, mach, reynolds, panel_outlet=outlet_64)
                g_ref = []
                for k in range(3):
                    (gk,) = torch.autograd.grad(out_ex64["loads"][0, k], xyz_req_64, retain_graph=True)
                    g_ref.append(gk.detach().numpy())
                g_ref_arr = np.stack(g_ref, axis=0)  # [3, V, 3]
                zero_cf = torch.zeros_like(outlet_64.u_e)
                inv_l = integrate_surface_loads(outlet_64.cp, zero_cf, geom_64, alpha_deg)["loads"][0]
                g_inv = []
                for k in range(3):
                    (gk,) = torch.autograd.grad(inv_l[k], xyz_req_64, retain_graph=(k < 2))
                    g_inv.append(gk.detach().numpy())
                g_inv_arr = np.stack(g_inv, axis=0)
            finally:
                exact_mod.to(dtype=torch.float32, device=device)

            # 2. Neural models AD gradients d(CL, CD, CMy)/dxyz.
            grad_by_model: dict[str, np.ndarray] = {"physics_inviscid": g_inv_arr}
            faces_t = torch.from_numpy(faces_b).to(device=device, dtype=torch.long)
            nbr_t = nbr_b.to(device=device, dtype=torch.long)
            nmask_t = nmask_b.to(device=device, dtype=torch.bool)
            comp_t = comp_b.to(device=device, dtype=torch.long)
            for name, kind, mod in models:
                if mod is None or kind in ("physics", "exact"):
                    continue
                x_req = torch.tensor(xyz_b, dtype=torch.float32, device=device, requires_grad=True)
                g_m = surface_geometry_from_xyz(
                    x_req, faces_t, neighbors=nbr_t, neighbor_mask=nmask_t,
                    ref_area=float(rec.get("ref_area", 1.0)),
                    ref_chord=float(rec.get("ref_chord", 1.0)),
                    ref_point=tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                    component_id=comp_t,
                )
                if kind == "direct":
                    l_m = mod(g_m, alpha_deg, mach, reynolds)["loads"][0]
                else:
                    l_m = mod(g_m, alpha_deg, mach, reynolds, panel_outlet=None)["loads"][0]
                gm_list = []
                for k in range(3):
                    (gk,) = torch.autograd.grad(l_m[k], x_req, retain_graph=(k < 2))
                    gm_list.append(gk.detach().cpu().numpy().astype(np.float64))
                grad_by_model[name] = np.stack(gm_list, axis=0)

            for pname, dxdp, dp_step in modes_dx:
                v_ref = np.einsum("kvi,vi->k", g_ref_arr, dxdp)
                ref_vecs.append(v_ref)
                ref_scaled_vecs.append(v_ref * dp_step)
                grp = pname[0] if pname else "?"
                mode_groups.append(grp)
                row = {
                    "geom": gname,
                    "case": rec["case_name"],
                    "param": pname,
                    "param_group": grp,
                    "dp_step": float(dp_step),
                    "ref_exact": [float(v) for v in v_ref],
                    "ref_exact_scaled": [float(v) for v in (v_ref * dp_step)],
                }
                for mname, gm_arr in grad_by_model.items():
                    vm = np.einsum("kvi,vi->k", gm_arr, dxdp)
                    model_vecs[mname].append(vm)
                    model_scaled_vecs[mname].append(vm * dp_step)
                    row[mname] = [float(v) for v in vm]
                    row[f"{mname}_scaled"] = [float(v) for v in (vm * dp_step)]
                mode_records.append(row)

    if not ref_vecs:
        return {
            "skipped": "no L1-valid topology-preserving design perturbations produced",
            "solve_audits": solve_audits,
            "rejected_modes": rejected_modes,
        }

    def _summarize_alignment(mat_a: np.ndarray, mat_ref: np.ndarray) -> dict[str, dict[str, float]]:
        ch_stats = {}
        for k, ch in enumerate(("CL", "CD", "CMy")):
            a = mat_a[:, k]
            b = mat_ref[:, k]
            cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
            rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
            sign_ok = float(np.mean(np.sign(a) == np.sign(b)))
            ch_stats[ch] = {"cosine": cos, "rel_l2": rel, "sign_agree": sign_ok}
        return ch_stats

    ref_mat = np.stack(ref_vecs, axis=0)
    ref_scaled_mat = np.stack(ref_scaled_vecs, axis=0)
    uniq_groups = sorted(set(mode_groups))
    summary = {
        "exact_ref": exact_ref_name,
        "note": "Measures consistency against frozen-wake Route C teacher implicit adjoint (NOT RANS ground-truth gradient).",
        "n_modes": int(len(ref_vecs)),
        "solve_audits": solve_audits,
        "rejected_modes": rejected_modes,
        "models": {},
        "models_dimensionless_scaled": {},
        "by_param_group": {},
        "modes": mode_records,
    }
    for mname, vlist in model_vecs.items():
        mat = np.stack(vlist, axis=0)
        mat_s = np.stack(model_scaled_vecs[mname], axis=0)
        summary["models"][mname] = _summarize_alignment(mat, ref_mat)
        summary["models_dimensionless_scaled"][mname] = _summarize_alignment(mat_s, ref_scaled_mat)
        grp_out = {}
        for grp in uniq_groups:
            idxs = [i for i, g in enumerate(mode_groups) if g == grp]
            grp_out[grp] = {
                "n_modes": len(idxs),
                "raw": _summarize_alignment(mat[idxs], ref_mat[idxs]),
                "dimensionless_scaled": _summarize_alignment(mat_s[idxs], ref_scaled_mat[idxs]),
            }
        summary["by_param_group"][mname] = grp_out
    return summary


def _mesh_invariance_audit(
    models: list[tuple[str, str, torch.nn.Module | None]],
    val_recs: list[dict],
    data_root: Path,
    device: torch.device,
    *,
    vsp_root: str,
    vsp_lib_dir: str,
    n_geoms: int = 3,
) -> dict[str, object]:
    """Measure prediction drift when re-meshing identical validation geometries."""
    from tools.neural.blendednet_io import export_blendednet_vsp_meshes, load_blendednet_geom_params

    geom_params = load_blendednet_geom_params(data_root, "train")
    by_g: dict[str, list[dict]] = defaultdict(list)
    for r in val_recs:
        if r["geom_name"] in geom_params and abs(float(r["alpha_deg"])) <= 10.0:
            by_g[r["geom_name"]].append(r)
    chosen = sorted(by_g.keys())[:n_geoms]
    if not chosen:
        return {"skipped": "no matching val geoms"}

    sub_gp = {g: geom_params[g] for g in chosen}
    variants = [
        ("base_w25_oc025", 25, 0.25),
        ("alt_w25_oc050", 25, 0.50),
        ("alt_w33_oc025", 33, 0.25),
    ]
    preds: dict[str, dict[str, dict[str, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    solve_audits: list[dict[str, object]] = []
    valid_by_variant: dict[str, set[str]] = defaultdict(set)

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for vlabel, tw, oc in variants:
            mpaths = export_blendednet_vsp_meshes(
                data_root / "model.vsp3",
                sub_gp,
                td / vlabel,
                vsp_root=vsp_root,
                vsp_lib_dir=vsp_lib_dir,
                tess_w=tw,
                out_cluster=oc,
                workers=4,
                overwrite_stale=True,
            )
            for gname in chosen:
                rec = sorted(by_g[gname], key=lambda r: abs(float(r["alpha_deg"]) - 4.0))[0]
                npz = np.load(mpaths[gname])
                xyz = np.asarray(npz["xyz"], dtype=np.float64)
                faces = np.asarray(npz["faces"], dtype=np.int64)
                nbr, nmask = face_neighbors_k3(faces)
                comp = face_connected_components(nbr, nmask)
                alpha_deg, mach, reynolds = float(rec["alpha_deg"]), float(rec["mach"]), float(rec["reynolds"])
                pmesh = build_panel_mesh(
                    xyz, faces,
                    ref_area=float(rec.get("ref_area", 1.0)),
                    ref_chord=float(rec.get("ref_chord", 1.0)),
                    ref_point=tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                    symmetry=bool(rec.get("symmetry", True)),
                )
                _, st_m, _, outlet_p = solve_exact_panel_outlet(
                    pmesh, alpha_deg, mach=mach, wake_mode="free_filament",
                    iterations=20, max_nfev=320, core_radius=0.08,
                    assembly_device=str(device), solve_device=str(device),
                    dtype=torch.float32, out_device=device,
                )
                l1_ok, l1_status, _ = panel_state_acceptance(st_m, "free_filament")
                solve_audits.append(
                    {"variant": vlabel, "geom": gname, "case": rec["case_name"], "l1_valid": l1_ok, "status": l1_status}
                )
                if l1_ok:
                    valid_by_variant[vlabel].add(gname)
                g_t = surface_geometry_from_xyz(
                    torch.from_numpy(xyz.astype(np.float32)).to(device),
                    torch.from_numpy(faces.astype(np.int64)).to(device),
                    neighbors=nbr.to(device=device, dtype=torch.long),
                    neighbor_mask=nmask.to(device=device, dtype=torch.bool),
                    ref_area=float(rec.get("ref_area", 1.0)),
                    ref_chord=float(rec.get("ref_chord", 1.0)),
                    ref_point=tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                    component_id=comp.to(device=device, dtype=torch.long),
                )
                with torch.no_grad():
                    for name, kind, mod in models:
                        if kind in ("physics", "exact") and not l1_ok:
                            continue
                        if kind == "physics":
                            from panel.neural import build_derived_features
                            d = build_derived_features(g_t, outlet_p, alpha_deg, mach, reynolds)
                            ld = integrate_surface_loads(outlet_p.cp, d.cf_base, g_t, alpha_deg)["loads"][0]
                        elif kind == "direct":
                            ld = mod(g_t, alpha_deg, mach, reynolds)["loads"][0]
                        elif kind == "fast":
                            ld = mod(g_t, alpha_deg, mach, reynolds, panel_outlet=None)["loads"][0]
                        else:
                            ld = mod(g_t, alpha_deg, mach, reynolds, panel_outlet=outlet_p)["loads"][0]
                        preds[name][vlabel][gname] = ld.cpu().numpy()

    out = {"n_geoms_requested": len(chosen), "solve_audits": solve_audits, "models": {}}
    for name, vmap in preds.items():
        m_out = {}
        for vlabel in ("alt_w25_oc050", "alt_w33_oc025"):
            shared_g = sorted(set(vmap.get("base_w25_oc025", {})) & set(vmap.get(vlabel, {})))
            if not shared_g:
                m_out[vlabel] = {"n_valid_geoms": 0, "dCL_mae": None, "dCD_counts_mae": None, "dCMy_mae": None}
                continue
            base = np.stack([vmap["base_w25_oc025"][g] for g in shared_g], axis=0)
            alt = np.stack([vmap[vlabel][g] for g in shared_g], axis=0)
            diff = np.abs(alt - base)
            m_out[vlabel] = {
                "n_valid_geoms": len(shared_g),
                "dCL_mae": float(diff[:, 0].mean()),
                "dCD_counts_mae": float(diff[:, 1].mean() * 1e4),
                "dCMy_mae": float(diff[:, 2].mean()),
            }
        out["models"][name] = m_out
    return out


def _tier3_neighbor_slope_check(
    models: list[tuple[str, str, torch.nn.Module | None]],
    val_recs: list[dict],
    per_case_by_model: dict[str, list[dict]],
    data_root: Path,
) -> dict[str, object]:
    """Tier 3: Compare predicted vs RANS deltas across near-neighbor val geometries at similar (alpha, M)."""
    from tools.neural.blendednet_io import load_blendednet_geom_params

    gp = load_blendednet_geom_params(data_root, "train")
    valid_recs = [r for r in val_recs if r["geom_name"] in gp]
    if len(valid_recs) < 4:
        return {"skipped": "insufficient val records"}

    # Build lookup (case_name -> record index)
    rec_by_case = {r["case_name"]: r for r in valid_recs}
    # Pair cases from different geometries with close (alpha, M)
    pairs = []
    for i, r1 in enumerate(valid_recs):
        for r2 in valid_recs[i + 1 :]:
            if r1["geom_name"] == r2["geom_name"]:
                continue
            if abs(float(r1["alpha_deg"]) - float(r2["alpha_deg"])) <= 1.0 and abs(float(r1["mach"]) - float(r2["mach"])) <= 0.04:
                pairs.append((r1["case_name"], r2["case_name"]))
    if not pairs:
        return {"n_close_pairs": 0, "note": "No cross-geometry pairs within |dalpha|<=1 deg and |dM|<=0.04"}

    model_stats = {}
    for mname, rows in per_case_by_model.items():
        by_case = {r["case_name"]: r for r in rows}
        dp_list, dt_list = [], []
        for c1, c2 in pairs:
            if c1 not in by_case or c2 not in by_case:
                continue
            r1, r2 = by_case[c1], by_case[c2]
            dp_list.append(np.asarray(r2["pred_loads"]) - np.asarray(r1["pred_loads"]))
            dt_list.append(np.asarray(r2["tgt_loads"]) - np.asarray(r1["tgt_loads"]))
        if not dp_list:
            continue
        dp = np.stack(dp_list, axis=0)
        dt = np.stack(dt_list, axis=0)
        ch_out = {}
        for k, ch in enumerate(("CL", "CD", "CMy")):
            scale = 1e4 if ch == "CD" else 1.0
            a, b = dp[:, k], dt[:, k]
            corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 0.0
            ch_out[ch] = {
                "corr": round(corr, 4),
                "sign_agree": round(float(np.mean(np.sign(a) == np.sign(b))), 4),
                "delta_mae": round(float(np.mean(np.abs(a - b)) * scale), 4),
            }
        model_stats[mname] = ch_out

    return {
        "n_close_pairs": len(pairs),
        "criteria": "|dalpha|<=1.0 deg, |dM|<=0.04, distinct val geometries",
        "models": model_stats,
        "note": "BlendedNet samples 1 flow point per (Re, M, alpha); Tier 3 is an empirical cross-geometry delta check rather than an exact fixed-flow RANS adjoint.",
    }


def _generate_plots(report: dict, plot_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    evals = report["evaluations"]
    names = list(evals.keys())
    if not names:
        return

    # 1. Route comparison bar chart (CL, CD, CD P95, CMy + pressure/friction drag)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(names))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(names)))

    axes[0, 0].bar(x, [evals[n]["CL_mae"] or 0.0 for n in names], color=colors)
    axes[0, 0].set_title(f"Val CL MAE ({report.get('n_val_geoms', '?')} held-out geoms)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.3)

    w = 0.35
    axes[0, 1].bar(x - w / 2, [evals[n]["CD_counts_mae"] or 0.0 for n in names], width=w, label="CD MAE", color="#2b6cb0")
    axes[0, 1].bar(x + w / 2, [evals[n]["CD_counts_p95"] or 0.0 for n in names], width=w, label="CD P95", color="#dd6b20")
    axes[0, 1].set_title("Val CD Error (counts)")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.3)

    axes[1, 0].bar(x - w / 2, [evals[n]["CD_pressure_counts_mae"] or 0.0 for n in names], width=w, label="CD_pressure", color="#319795")
    axes[1, 0].bar(x + w / 2, [evals[n]["CD_friction_counts_mae"] or 0.0 for n in names], width=w, label="CD_friction", color="#805ad5")
    axes[1, 0].set_title("Drag Decomposition MAE (counts)")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(x, [evals[n]["CMy_mae"] or 0.0 for n in names], color=colors)
    axes[1, 1].set_title("Val CMy MAE")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_dir / "stage3_route_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Regime-stratified CD & CL plot
    regimes = ["attached_low_M", "high_subsonic_M35", "high_alpha_12deg"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    rx = np.arange(len(regimes))
    bw = 0.75 / max(len(names), 1)
    for i, n in enumerate(names):
        cl_r = [(evals[n]["regimes"].get(rg) or {}).get("CL_mae", 0.0) for rg in regimes]
        cd_r = [(evals[n]["regimes"].get(rg) or {}).get("CD_counts_mae", 0.0) for rg in regimes]
        off = (i - (len(names) - 1) / 2.0) * bw
        axes[0].bar(rx + off, cl_r, width=bw, label=n)
        axes[1].bar(rx + off, cd_r, width=bw, label=n)
    axes[0].set_title("CL MAE by Flow Regime")
    axes[1].set_title("CD MAE (counts) by Flow Regime")
    for ax in axes:
        ax.set_xticks(rx)
        ax.set_xticklabels(["Attached\n(|a|<8, M<0.35)", "High Subsonic\n(M>=0.35)", "High Alpha\n(|a|>=12)"])
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_dir / "stage3_regime_breakdown.png", dpi=160)
    plt.close(fig)

    # 3. Tier 2 derivative cosine alignment plot (if present)
    t2 = report.get("tier2_design_gradients", {})
    if isinstance(t2, dict) and "models" in t2 and t2["models"]:
        mnames = list(t2["models"].keys())
        mx = np.arange(len(mnames))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for k, ch in enumerate(("CL", "CD", "CMy")):
            vals = [t2["models"][m][ch]["cosine"] for m in mnames]
            ax.bar(mx + (k - 1) * 0.25, vals, width=0.25, label=f"d{ch}/dp cosine")
        ax.axhline(0.9, color="gray", linestyle="--", linewidth=1.0, label="0.90 target")
        ax.set_ylim(-0.2, 1.05)
        ax.set_xticks(mx)
        ax.set_xticklabels(mnames, rotation=20, ha="right")
        ax.set_title(f"Tier 2 Real Design-Mode Gradient Alignment vs {t2.get('exact_ref', 'Route C')}")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / "stage3_tier2_gradients.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 unified cross-geometry audit & 3-tier gradient check.")
    parser.add_argument("--precomputed", type=str, required=True)
    parser.add_argument("--split-file", type=str, required=True)
    parser.add_argument("--models", nargs="*", default=[], help="Specs: name=kind[:path1[|path2]]")
    parser.add_argument("--model-manifest", type=str, default="", help="Preferred JSON list of model dicts")
    parser.add_argument("--exact-ref", type=str, default="", help="Explicit exact teacher model name for Tier 2")
    parser.add_argument("--allow-teacher-mismatch", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--plot-dir", type=str, default="")
    parser.add_argument("--data-root", type=str, default="", help="Optional BlendedNet root for Tier 2/3 & mesh invariance")
    parser.add_argument("--vsp-root", type=str, default="/mnt/sda/zyx/Grass/.runtime/openvsp/opt/OpenVSP")
    parser.add_argument("--vsp-lib-dir", type=str, default="/mnt/sda/zyx/Grass/.runtime/openvsp/usr/lib/x86_64-linux-gnu")
    parser.add_argument("--skip-vsp-audits", action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    entries: list[dict[str, object]] = []
    if args.model_manifest.strip():
        entries.extend(json.loads(Path(args.model_manifest).read_text(encoding="utf-8")))
    for s in args.models:
        entries.append(_parse_spec_to_entry(s))
    if not entries:
        raise ValueError("Must provide --model-manifest or --models")

    loaded = load_split_records(
        Path(args.precomputed),
        only_converged=True,
        require_rans=True,
        split_file=Path(args.split_file),
        load_test=False,
    )
    val_recs = loaded["val_recs"]
    val_loader = DataLoader(PrecomputedAeroDataset(val_recs, seed=99), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    sensors = VirtualSensorSuite()

    loaded_entries = [
        _load_model_entry(e, dev, verify_teacher=(not args.allow_teacher_mismatch)) for e in entries
    ]
    models = [(str(e["name"]), str(e["kind"]), e["module"]) for e in loaded_entries]
    model_meta = {str(e["name"]): e["meta"] for e in loaded_entries}

    evals: dict[str, dict] = {}
    per_geom: dict[str, dict[str, dict[str, float | int | None]]] = {}
    per_case_map: dict[str, list[dict]] = {}
    ood_risk: dict[str, dict] = {}

    for entry in loaded_entries:
        name = str(entry["name"])
        kind = str(entry["kind"])
        mod = entry["module"]
        al_obj = entry["al"]
        if kind == "physics":
            dummy = HybridAeroModel(AphynityCorrectionNet(backbone="no_token", width=16, heads=2, layers=1, slices=(4,))).to(dev).eval()
            res = evaluate_model(dummy, val_loader, sensors, dev, al=None, use_fast_mode=False, return_per_case=True)
        elif kind == "fast":
            res = evaluate_model(mod, val_loader, sensors, dev, al=al_obj, use_fast_mode=True, return_per_case=True)
        else:
            res = evaluate_model(mod, val_loader, sensors, dev, al=al_obj, use_fast_mode=False, return_per_case=True)

        pc = res.pop("per_case")
        evals[name] = res
        per_case_map[name] = pc
        per_geom[name] = _aggregate_per_geometry(pc)
        ood_risk[name] = _ood_risk_breakdown(pc)
        fmt = lambda v, f=".4f", sc=1.0: "null" if v is None else format(float(v) * sc, f)
        print(
            f"[audit_stage3] {name:20s} | CL={fmt(res['CL_mae'])} CD={fmt(res['CD_counts_mae'], '.1f')}cts "
            f"(P95 {fmt(res['CD_counts_p95'], '.1f')}, p={fmt(res['CD_pressure_counts_mae'], '.1f')}/f={fmt(res['CD_friction_counts_mae'], '.1f')}) "
            f"CMy={fmt(res['CMy_mae'])} | Cp={fmt(res['Cp_rmse'])} Cf={fmt(res['Cf_rmse'], '.5f')} "
            f"| ood={fmt(res['ood_rate'], '.1f', 100.0)}% viol={fmt(res['max_constraint_violation'], '.5f')}",
            flush=True,
        )

    paired: dict[str, dict] = {}
    for ref_key in ("physics", "route_a"):
        if ref_key in per_geom:
            paired[f"vs_{ref_key}"] = {
                n: _paired_summary(per_geom[n], per_geom[ref_key])
                for n in per_geom
                if n != ref_key
            }

    first_batch = next(iter(val_loader))
    tier1 = _tier1_ad_vs_fd(models, first_batch, dev)

    tier2: dict[str, object] = {"skipped": "no --data-root or --skip-vsp-audits"}
    tier3: dict[str, object] = {"skipped": "no --data-root"}
    mesh_inv: dict[str, object] = {"skipped": "no --data-root or --skip-vsp-audits"}
    if args.data_root.strip():
        droot = Path(args.data_root)
        tier3 = _tier3_neighbor_slope_check(models, val_recs, per_case_map, droot)
        if not args.skip_vsp_audits:
            tier2 = _tier2_design_mode_gradients(
                models,
                val_recs,
                droot,
                dev,
                vsp_root=args.vsp_root,
                vsp_lib_dir=args.vsp_lib_dir,
                exact_ref_name=(args.exact_ref.strip() or None),
            )
            mesh_inv = _mesh_invariance_audit(
                models, val_recs, droot, dev, vsp_root=args.vsp_root, vsp_lib_dir=args.vsp_lib_dir
            )

    report = {
        "schema": "dpanel_p3_stage3_audit_v2",
        "split_hash": loaded["split_hash"],
        "dataset_fingerprint": loaded.get("dataset_fingerprint"),
        "n_val_geoms": len(loaded["val_geoms"]),
        "n_val_cases": len(val_recs),
        "model_provenance": model_meta,
        "evaluations": evals,
        "ood_risk": ood_risk,
        "paired_per_geometry": paired,
        "tier1_ad_vs_fd": tier1,
        "tier2_design_gradients": tier2,
        "tier3_neighbor_check": tier3,
        "mesh_invariance": mesh_inv,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit_stage3] Wrote report to {out_p}", flush=True)
    if args.plot_dir.strip():
        _generate_plots(report, Path(args.plot_dir))
        print(f"[audit_stage3] Wrote plots to {args.plot_dir}", flush=True)


if __name__ == "__main__":
    main()
