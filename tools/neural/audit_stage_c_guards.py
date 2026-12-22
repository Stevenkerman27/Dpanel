"""Stage C audit: Kirchhoff suction saturation, zero-leakage risk guard, and fallback latency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    HybridAeroModel,
    build_derived_features,
    build_panel_mesh,
    feature_mach_index,
    local_isentropic_mach,
    pool_trust_summary,
    shock_onset_guard,
    solve_exact_panel_outlet,
)
from tools.neural.eval_cv5_oof import (
    _evaluate_cv5_suite,
    _load_route_model,
    _load_transonic_shock_records,
)
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _to_device,
    load_unified_cv_records,
)


def _eval_full_guards_on_shock_records(
    mod: torch.nn.Module,
    kind: str,
    recs: list[dict],
    device: torch.device,
    *,
    batch_size: int = 32,
) -> dict[str, object]:
    """Evaluate shock, Mahalanobis OOD, calibrated risk, and combined guard separately on transonic cases."""
    if not recs:
        return {
            "transonic_shock_count": 0,
            "shock_guard_recall": None,
            "ood_recall": None,
            "risk_recall": None,
            "combined_guard_recall": None,
            "reason": "no matched panel-valid transonic shock records",
        }
    loader = DataLoader(PrecomputedAeroDataset(recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
    is_hybrid = isinstance(mod, HybridAeroModel)
    n_tot = n_shock = n_panel_shock = n_ood = n_risk = n_comb = 0
    for raw in loader:
        b = _to_device(raw, device)
        if is_hybrid:
            out = mod(
                b["geom"], b["alpha_deg"], b["mach"], b["reynolds"],
                panel_outlet=None if kind == "fast" else b["outlet"],
            )
            g = out["guards"]
            sh = g["shock_onset_warning"].to(torch.bool).cpu()
            oo = g["ood_warning"].to(torch.bool).cpu() if bool(g.get("trust_monitor_calibrated", False)) else torch.zeros_like(sh)
            rk = g["risk_warning"].to(torch.bool).cpu() if bool(g.get("risk_monitor_calibrated", False)) else torch.zeros_like(sh)
            cb = g["combined_guard_warning"].to(torch.bool).cpu() if "combined_guard_warning" in g else (sh | oo | rk)
            # Record raw panel-outlet shock guard strictly as a separate diagnostic field.
            d_raw = out["derived"]
            sh_panel = shock_onset_guard(d_raw.m_loc, b["geom"].valid, areas=b["geom"].areas, threshold=0.95)["shock_onset_warning"].to(torch.bool).cpu()
        else:
            out = mod(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"])
            g = out["guards"]
            sh = g["shock_onset_warning"].to(torch.bool).cpu()
            oo = g["ood_warning"].to(torch.bool).cpu() if bool(g.get("trust_monitor_calibrated", False)) else torch.zeros_like(sh)
            rk = torch.zeros_like(sh)
            cb = sh | oo
            sh_panel = torch.zeros_like(sh)
        n_tot += int(sh.numel())
        n_shock += int(sh.sum().item())
        n_panel_shock += int(sh_panel.sum().item())
        n_ood += int(oo.sum().item())
        n_risk += int(rk.sum().item())
        n_comb += int(cb.sum().item())
    return {
        "transonic_shock_count": n_tot,
        "shock_guard_recall": float(n_shock / max(n_tot, 1)),
        "panel_q995_shock_recall": (float(n_panel_shock / max(n_tot, 1)) if is_hybrid else None),
        "ood_recall": float(n_ood / max(n_tot, 1)),
        "risk_recall": (float(n_risk / max(n_tot, 1)) if is_hybrid else None),
        "combined_guard_recall": float(n_comb / max(n_tot, 1)),
    }


def _risk_coverage_metrics(
    rows: list[dict],
    score_key: str,
    fallback_rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40),
) -> list[dict[str, object]]:
    """Compute exact selective-prediction Risk-Coverage table across fallback budgets."""
    valid = [r for r in rows if r.get("CD_counts_err") is not None and r.get(score_key) is not None]
    if not valid:
        return []
    cd = np.array([float(r["CD_counts_err"]) for r in valid], dtype=np.float64)
    sc = np.array([float(r[score_key]) for r in valid], dtype=np.float64)
    folds = np.array([int(r.get("fold", 0)) for r in valid], dtype=np.int64)
    n = len(cd)
    gt25 = cd > 25.0
    gt50 = cd > 50.0
    n25 = int(gt25.sum())
    n50 = int(gt50.sum())

    out: list[dict[str, object]] = []
    for p in fallback_rates:
        if p <= 0.0:
            rej = np.zeros(n, dtype=bool)
        else:
            # Strict 4-other-fold threshold determination to avoid using fold_k scores for fold_k threshold.
            rej = np.zeros(n, dtype=bool)
            uniq_f = sorted(set(folds.tolist()))
            if len(uniq_f) >= 2:
                for fk in uniq_f:
                    mask_k = folds == fk
                    thr_k = float(np.quantile(sc[~mask_k], 1.0 - p))
                    rej[mask_k] = sc[mask_k] >= thr_k
            else:
                thr = float(np.quantile(sc, 1.0 - p))
                rej = sc >= thr
        acc = ~rej
        rec25 = float((gt25 & rej).sum() / n25) if n25 > 0 else None
        rec50 = float((gt50 & rej).sum() / n50) if n50 > 0 else None
        out.append(
            {
                "target_fallback": float(p),
                "actual_fallback": float(rej.mean()),
                "n_total": int(n),
                "n_accepted": int(acc.sum()),
                "n_rejected": int(rej.sum()),
                "accepted_CD_counts_mae": (float(cd[acc].mean()) if np.any(acc) else None),
                "accepted_CD_counts_p95": (float(np.percentile(cd[acc], 95)) if np.any(acc) else None),
                "rejected_CD_counts_mae": (float(cd[rej].mean()) if np.any(rej) else None),
                "tail_25cts_base_rate": float(gt25.mean()),
                "tail_25cts_recall": rec25,
                "tail_25cts_miss_rate": ((1.0 - rec25) if rec25 is not None else None),
                "tail_50cts_recall": rec50,
                "tail_50cts_miss_rate": ((1.0 - rec50) if rec50 is not None else None),
            }
        )
    return out


def _operating_point_summary(rows: list[dict], flag_key: str) -> dict[str, object]:
    valid = [r for r in rows if r.get("CD_counts_err") is not None and r.get(flag_key) is not None]
    if not valid:
        return {"count": 0}
    cd = np.array([float(r["CD_counts_err"]) for r in valid], dtype=np.float64)
    flg = np.array([bool(r[flag_key]) for r in valid], dtype=bool)
    acc = ~flg
    gt25 = cd > 25.0
    gt50 = cd > 50.0
    rec25 = float((gt25 & flg).sum() / gt25.sum()) if np.any(gt25) else None
    rec50 = float((gt50 & flg).sum() / gt50.sum()) if np.any(gt50) else None
    return {
        "count": int(len(valid)),
        "flag_rate": float(flg.mean()),
        "overall_CD_counts_mae": float(cd.mean()),
        "accepted_CD_counts_mae": (float(cd[acc].mean()) if np.any(acc) else None),
        "accepted_CD_counts_p95": (float(np.percentile(cd[acc], 95)) if np.any(acc) else None),
        "rejected_CD_counts_mae": (float(cd[flg].mean()) if np.any(flg) else None),
        "tail_25cts_recall": rec25,
        "tail_25cts_miss_rate": ((1.0 - rec25) if rec25 is not None else None),
        "tail_50cts_recall": rec50,
        "tail_50cts_miss_rate": ((1.0 - rec50) if rec50 is not None else None),
    }


def _attach_disagreement_score(fast_rows: list[dict], exact_rows: list[dict]) -> int:
    ex_map = {
        (r["dataset"], r["geom_name"], r["case_name"], int(r["fold"])): r
        for r in exact_rows
    }
    matched = 0
    for r in fast_rows:
        key = (r["dataset"], r["geom_name"], r["case_name"], int(r["fold"]))
        ex = ex_map.get(key)
        if ex is None:
            r["disagreement_cd_cts"] = None
            r["risk_plus_disagree"] = None
            continue
        dcd = abs(float(r["pred_loads"][1]) - float(ex["pred_loads"][1])) * 1e4
        r["disagreement_cd_cts"] = dcd
        rk = r.get("pred_cd_err_counts")
        r["risk_plus_disagree"] = (float(rk) + dcd) if rk is not None else None
        matched += 1
    return matched


@torch.no_grad()
def _benchmark_fallback_latency(
    manifest_path: Path,
    exact_dir: Path,
    surr_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    """Measure real wall-clock Fast Mode forward (batch=1, 32) and live Exact DPanel solve latency."""
    loaded = load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=0, require_rans=True)
    va_recs = loaded["val_recs"]
    mod_fast, _ = _load_route_model(
        "fast",
        exact_dir / "fold_0" / "best.pt",
        device,
        surr_path=surr_dir / "fold_0" / "best.pt",
    )
    mod_ex, _ = _load_route_model("exact", exact_dir / "fold_0" / "best.pt", device)

    ds = PrecomputedAeroDataset(va_recs[:64])
    loader_b1 = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=_collate_cases)
    loader_b32 = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=_collate_cases)
    batches_b1 = [_to_device(raw, device) for raw in loader_b1]
    batches_b32 = [_to_device(raw, device) for raw in loader_b32]

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Warmup
    for b in batches_b1[:5]:
        mod_fast(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
    _sync()
    t0 = time.perf_counter()
    for b in batches_b1:
        mod_fast(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
    _sync()
    fast_b1_ms = 1000.0 * (time.perf_counter() - t0) / max(len(batches_b1), 1)

    for _ in range(3):
        mod_fast(batches_b32[0]["geom"], batches_b32[0]["alpha_deg"], batches_b32[0]["mach"], batches_b32[0]["reynolds"], panel_outlet=None)
    _sync()
    t0 = time.perf_counter()
    for _ in range(10):
        for b in batches_b32:
            mod_fast(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
    _sync()
    fast_b32_ms_per_case = 1000.0 * (time.perf_counter() - t0) / max(10 * 64, 1)

    # F_a-only overhead given exact outlet.
    _sync()
    t0 = time.perf_counter()
    for b in batches_b1:
        mod_ex(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
    _sync()
    fa_only_b1_ms = 1000.0 * (time.perf_counter() - t0) / max(len(batches_b1), 1)

    # Summarize empirical precomputed free-wake solve times across fold_0 validation set.
    emp_ms = [float(r["solve_seconds"]) * 1000.0 for r in va_recs if r.get("solve_seconds") is not None and float(r["solve_seconds"]) > 0.0]
    empirical_solve_stats = (
        {
            "count": len(emp_ms),
            "mean_ms": float(np.mean(emp_ms)),
            "median_ms": float(np.median(emp_ms)),
            "p95_ms": float(np.percentile(emp_ms, 95)),
        }
        if emp_ms
        else None
    )

    # Sample live GPU-accelerated exact DPanel free-wake solver latency across representative datasets.
    solve_ms_samples: list[float] = []
    solve_errors: list[str] = []
    dev_str = str(device)
    seen_ds: set[str] = set()
    warmed_up = False
    for rec in va_recs:
        ds_name = str(rec.get("dataset", ""))
        if ds_name in seen_ds or ds_name not in ("blendednet", "double_delta", "optiwing3d"):
            continue
        seen_ds.add(ds_name)
        try:
            xyz = np.asarray(rec["xyz"], dtype=np.float64)
            faces = np.asarray(rec["faces"], dtype=np.int64)
            panel_mesh = build_panel_mesh(
                xyz,
                faces,
                ref_area=float(rec["ref_area"]),
                ref_chord=float(rec["ref_chord"]),
                ref_point=tuple(float(v) for v in rec["ref_point"]),
                symmetry=bool(rec.get("symmetry", True)),
            )
            if not warmed_up:
                solve_exact_panel_outlet(
                    panel_mesh,
                    float(rec["alpha_deg"]),
                    mach=float(rec["mach"]),
                    wake_mode="free_filament",
                    assembly_device=dev_str,
                    solve_device=dev_str,
                    dtype=torch.float32,
                    out_device=dev_str,
                )
                _sync()
                warmed_up = True
            _sync()
            ts = time.perf_counter()
            solve_exact_panel_outlet(
                panel_mesh,
                float(rec["alpha_deg"]),
                mach=float(rec["mach"]),
                wake_mode="free_filament",
                assembly_device=dev_str,
                solve_device=dev_str,
                dtype=torch.float32,
                out_device=dev_str,
            )
            _sync()
            solve_ms_samples.append(1000.0 * (time.perf_counter() - ts))
        except Exception as exc:
            solve_errors.append(f"{ds_name}:{rec.get('geom_name')}:{type(exc).__name__}:{exc}")

    exact_ms_est = (float(np.mean(solve_ms_samples)) + fa_only_b1_ms) if solve_ms_samples else None
    effective_by_budget = {}
    if exact_ms_est is not None:
        for p in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
            effective_by_budget[f"{int(round(p*100))}pct"] = {
                "p_fallback": p,
                "eff_b1_ms_per_case": fast_b1_ms + p * exact_ms_est,
                "eff_b32_ms_per_case": fast_b32_ms_per_case + p * exact_ms_est,
            }
    return {
        "device": dev_str,
        "fast_b1_ms_per_case": fast_b1_ms,
        "fast_b32_ms_per_case": fast_b32_ms_per_case,
        "fa_only_b1_ms_per_case": fa_only_b1_ms,
        "empirical_precompute_solve": empirical_solve_stats,
        "exact_solve_valid_count": len(solve_ms_samples),
        "exact_solve_ms_samples": solve_ms_samples,
        "exact_solve_errors": solve_errors,
        "exact_total_ms_per_case": exact_ms_est,
        "effective_latency_by_fallback": effective_by_budget,
    }


def _plot_fig1_saturation(
    manifest_path: Path,
    results: list[dict[str, object]],
    v3_dir: Path | None,
    sat_dir: Path,
    surr_dir: Path | None,
    out_path: Path,
    device: torch.device,
) -> None:
    """Plot 5-fold Cp RMSE mean/P95 ablation and worst fold_4 double_delta upper-surface Cp comparison."""
    picked_names = ["route_c_v2", "route_c_v3", "route_c_v3_sat", "route_c_v3_sat_fast"]
    shown = [r for name in picked_names for r in results if str(r["name"]) == name]
    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.45, 1.0, 1.0, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[0, 0])
    fk = np.arange(5)
    width = 0.8 / max(len(shown), 1)
    colors = ["#a0aec0", "#dd6b20", "#2b6cb0", "#38a169"]
    for i, r in enumerate(shown):
        vals = [float(f["Cp_rmse"]) for f in r["folds"]]
        ax0.bar(fk - 0.4 + (i + 0.5) * width, vals, width=width, label=str(r["name"]), color=colors[i % len(colors)])
    ax0.axhline(0.085, color="#e53e3e", ls="--", lw=1.0, label="Gate 0.085")
    ax0.set_xticks(fk)
    ax0.set_xticklabels([f"F{k}" for k in range(5)])
    ax0.set_ylabel("Surface Cp RMSE (linear L2)")
    ax0.set_title("5-Fold Surface Cp RMSE (Spike Check)")
    ax0.legend(fontsize=7.5)
    ax0.grid(axis="y", alpha=0.25)

    # Find worst fold_4 double_delta case by raw |max Cp_panel|.
    loaded4 = load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=4, require_rans=True)
    dd4 = [r for r in loaded4["val_recs"] if r.get("dataset") == "double_delta" and r.get("has_surface_cp", True)]
    if dd4:
        worst = max(dd4, key=lambda r: float(np.max(np.abs(np.asarray(r["cp_panel"], dtype=np.float64)))))
        use_unsat_v3 = v3_dir is not None and (v3_dir / "fold_4" / "best.pt").exists()
        mod_sat, _ = _load_route_model("exact", sat_dir / "fold_4" / "best.pt", device)
        b_raw = _collate_cases([PrecomputedAeroDataset([worst])[0]])
        b = _to_device(b_raw, device)
        with torch.no_grad():
            out_sat = mod_sat(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
            if use_unsat_v3:
                mod_cmp, _ = _load_route_model("exact", v3_dir / "fold_4" / "best.pt", device)
                out_cmp = mod_cmp(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
                cmp_label = "Route C v3 (unsat)"
            elif surr_dir is not None and (surr_dir / "fold_4" / "best.pt").exists():
                mod_cmp, _ = _load_route_model("fast", sat_dir / "fold_4" / "best.pt", device, surr_path=surr_dir / "fold_4" / "best.pt")
                out_cmp = mod_cmp(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
                cmp_label = "Route C v3 Sat (Fast)"
            else:
                out_cmp = out_sat
                cmp_label = "Route C v3 Sat"
        xyz = np.asarray(worst["xyz"], dtype=np.float64)
        faces = np.asarray(worst["faces"], dtype=np.int64)
        n_f = len(faces)
        tris = xyz[faces]
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        upper = normals[:, 2] > 0.0
        tri_u = mtri.Triangulation(xyz[:, 0], xyz[:, 1], faces[upper])

        cp_raw_p = np.asarray(worst["cp_panel"], dtype=np.float64)[upper]
        cp_rans = np.asarray(worst["cp_rans"], dtype=np.float64)[upper]
        cp_p_cmp = out_cmp["cp"][0, :n_f].detach().cpu().numpy()[upper]
        cp_p_sat = out_sat["cp"][0, :n_f].detach().cpu().numpy()[upper]

        vmin = float(np.percentile(cp_rans, 1))
        vmax = float(np.percentile(cp_rans, 99))
        if use_unsat_v3:
            panels = [
                (cp_raw_p, f"Raw DPanel\nmin={cp_raw_p.min():.0f}"),
                (cp_rans, f"RANS Truth\nmin={cp_rans.min():.2f}"),
                (cp_p_cmp, f"{cmp_label}\nRMSE={np.sqrt(np.mean((cp_p_cmp-cp_rans)**2)):.2f}"),
                (cp_p_sat, f"Route C v3 Sat\nRMSE={np.sqrt(np.mean((cp_p_sat-cp_rans)**2)):.2f}"),
            ]
        else:
            panels = [
                (cp_raw_p, f"Raw DPanel\nmin={cp_raw_p.min():.0f}"),
                (cp_rans, f"RANS Truth\nmin={cp_rans.min():.2f}"),
                (cp_p_sat, f"Route C v3 Sat (Exact)\nRMSE={np.sqrt(np.mean((cp_p_sat-cp_rans)**2)):.2f}"),
                (cp_p_cmp, f"{cmp_label}\nRMSE={np.sqrt(np.mean((cp_p_cmp-cp_rans)**2)):.2f}"),
            ]
        for j, (arr, title) in enumerate(panels):
            ax = fig.add_subplot(gs[0, j + 1])
            tc = ax.tripcolor(tri_u, facecolors=np.clip(arr, vmin, vmax), cmap="RdYlBu_r", vmin=vmin, vmax=vmax, shading="flat")
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 3:
                plt.colorbar(tc, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(
            f"Stage C Kirchhoff Suction Saturation — Worst Unseen Fold-4 Double-Delta ({worst['geom_name']}, α={worst['alpha_deg']:.1f}°, M={worst['mach']:.2f})",
            fontsize=11.5,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_guards(
    rc_exact_maha: list[dict],
    rc_exact_risk: list[dict],
    rc_fast_maha: list[dict],
    rc_fast_risk: list[dict],
    rc_fast_rdis: list[dict],
    lat_info: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    def _xs_ys(table: list[dict], key: str):
        return [100.0 * float(r["actual_fallback"]) for r in table], [float(r[key]) for r in table]

    # Panel (a): Accepted CD MAE vs Fallback Rate.
    for lbl, tbl, sty in [
        ("Exact Mahalanobis", rc_exact_maha, "--o"),
        ("Exact CalibratedRisk", rc_exact_risk, "-s"),
        ("Fast Mahalanobis", rc_fast_maha, ":^"),
        ("Fast CalibratedRisk", rc_fast_risk, "-d"),
        ("Fast Risk + |Fast-Exact|", rc_fast_rdis, "-*"),
    ]:
        if tbl:
            xs, ys = _xs_ys(tbl, "accepted_CD_counts_mae")
            axes[0].plot(xs, ys, sty, label=lbl, ms=5)
    axes[0].axhline(9.5, color="#e53e3e", ls="--", lw=0.9, label="Gate 9.5 cts")
    axes[0].set_xlabel("Fallback Rate (%)")
    axes[0].set_ylabel("Accepted CD MAE (counts)")
    axes[0].set_title("Risk-Coverage: Accepted Drag Error")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    # Panel (b): Tail >25 cts and >50 cts Recall.
    for lbl, tbl, key, sty in [
        ("Exact Maha (>25cts)", rc_exact_maha, "tail_25cts_recall", "--o"),
        ("Exact Risk (>25cts)", rc_exact_risk, "tail_25cts_recall", "-s"),
        ("Exact Risk (>50cts)", rc_exact_risk, "tail_50cts_recall", "-^"),
        ("Fast Risk (>25cts)", rc_fast_risk, "tail_25cts_recall", ":d"),
        ("Fast Risk+Dis (>25cts)", rc_fast_rdis, "tail_25cts_recall", "-*"),
    ]:
        if tbl:
            xs = [100.0 * float(r["actual_fallback"]) for r in tbl if r.get(key) is not None]
            ys = [100.0 * float(r[key]) for r in tbl if r.get(key) is not None]
            axes[1].plot(xs, ys, sty, label=lbl, ms=5)
    axes[1].axvline(20.0, color="#718096", ls=":", lw=1.0)
    axes[1].axhline(55.0, color="#e53e3e", ls="--", lw=0.9, label=">25cts Gate 55%")
    axes[1].set_xlabel("Fallback Rate (%)")
    axes[1].set_ylabel("Tail Recall (%)")
    axes[1].set_title("Tail Error (>25 / >50 cts) Recall")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.25)

    # Panel (c): Effective latency Pareto (if exact solve timing available).
    ex_ms = lat_info.get("exact_total_ms_per_case")
    f_b32 = lat_info.get("fast_b32_ms_per_case")
    f_b1 = lat_info.get("fast_b1_ms_per_case")
    if ex_ms is not None and f_b32 is not None and rc_fast_risk:
        xs_l = [float(f_b32) + float(r["actual_fallback"]) * float(ex_ms) for r in rc_fast_risk]
        ys_l = [float(r["accepted_CD_counts_mae"]) for r in rc_fast_risk]
        axes[2].plot(xs_l, ys_l, "-d", label="Fast(b32)+Risk -> Exact", color="#2b6cb0")
        xs_l1 = [float(f_b1) + float(r["actual_fallback"]) * float(ex_ms) for r in rc_fast_risk]
        axes[2].plot(xs_l1, ys_l, "--o", label="Fast(b1)+Risk -> Exact", color="#dd6b20")
        axes[2].set_xlabel("Effective Latency (ms / case, incl. fallback)")
        axes[2].set_ylabel("Accepted CD MAE (counts)")
        axes[2].set_title("Latency-Accuracy Pareto (Real Wall-Clock)")
        axes[2].legend(fontsize=8)
        axes[2].grid(alpha=0.25)
    else:
        axes[2].text(0.5, 0.5, "Exact DPanel timing unavailable", ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_title("Latency-Accuracy Pareto")

    fig.suptitle("Stage C Zero-Leakage Risk Guard & Selective-Fallback Audit (12,290 OOF Cases)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_comparison(results: list[dict[str, object]], out_path: Path) -> None:
    names = [str(r["name"]) for r in results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    for ax, key, title in [
        (axes[0, 0], "CL_mae", "5-Fold OOF CL MAE"),
        (axes[0, 1], "CD_counts_mae", "5-Fold OOF CD MAE (counts)"),
        (axes[1, 0], "Cp_rmse", "5-Fold OOF Surface Cp RMSE (bar=mean, diamond=median)"),
        (axes[1, 1], "taps_rmse", "5-Fold OOF Pressure-Tap Cp RMSE"),
    ]:
        means = [float(r["fold_mean_std"][key]["mean"] or 0.0) for r in results]
        stds = [float(r["fold_mean_std"][key]["std"] or 0.0) for r in results]
        ax.bar(x, means, yerr=stds, capsize=4, color=plt.cm.Set2(np.linspace(0, 0.85, len(names))))
        if key == "Cp_rmse":
            meds = [float(r["fold_mean_std"]["Cp_rmse_median"]["mean"] or 0.0) for r in results]
            ax.plot(x, meds, "D", color="#1a202c", markersize=6, label="Median Cp RMSE", zorder=5)
            ax.legend(fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Stage B vs Stage C — Unified 5-Fold OOF Comparison (4 RANS Datasets)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _run_shock_quantile_sweep(
    manifest_path: Path,
    sat_dir: Path,
    surr_dir: Path,
    shock_recs: list[dict],
    device: torch.device,
    *,
    batch_size: int = 64,
    quantiles: tuple[float, ...] = (0.995, 0.998, 0.999, 1.0),
) -> dict[str, object]:
    """Zero-retraining same-input sweep of shock_onset_guard area_quantile & dual_q999."""
    rule_names = [f"q{q:.3f}" if q < 1.0 else "max" for q in quantiles] + ["dual_q999"]
    out: dict[str, object] = {}

    for kind, label in (("exact", "route_c_v3_sat"), ("fast", "route_c_v3_sat_fast")):
        ts_hits = {rn: 0 for rn in rule_names}
        ts_comb = {rn: 0 for rn in rule_names}
        ts_tot = 0
        sub_att_hits = {rn: 0 for rn in rule_names}
        sub_att_tot = 0
        sub_all_hits = {rn: 0 for rn in rule_names}
        sub_all_tot = 0

        def _eval_batch(mod: HybridAeroModel, b: dict) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
            res = mod(
                b["geom"], b["alpha_deg"], b["mach"], b["reynolds"],
                panel_outlet=None if kind == "fast" else b["outlet"],
            )
            g = res["guards"]
            fv = str(getattr(mod, "feature_version", "v3"))
            mach_b = res["derived"].global_cond[:, feature_mach_index(fv)]
            m_hat = local_isentropic_mach(res["cp"], mach_b)
            m_pan = res["derived"].m_loc
            flags: dict[str, torch.Tensor] = {}
            for q, rn in zip(quantiles, rule_names[:-1]):
                flags[rn] = shock_onset_guard(
                    m_hat, b["geom"].valid, areas=(None if q >= 1.0 else b["geom"].areas),
                    area_quantile=q, threshold=0.95,
                )["shock_onset_warning"].to(torch.bool).cpu()
            d_hat = shock_onset_guard(m_hat, b["geom"].valid, areas=b["geom"].areas, area_quantile=0.999, threshold=0.95)["shock_onset_warning"].to(torch.bool).cpu()
            d_pan = shock_onset_guard(m_pan, b["geom"].valid, areas=b["geom"].areas, area_quantile=0.999, threshold=0.98)["shock_onset_warning"].to(torch.bool).cpu()
            flags["dual_q999"] = d_hat | d_pan
            oo = g["ood_warning"].to(torch.bool).cpu() if bool(g.get("trust_monitor_calibrated", False)) else torch.zeros_like(d_hat)
            rk = g["risk_warning"].to(torch.bool).cpu() if bool(g.get("risk_monitor_calibrated", False)) else torch.zeros_like(d_hat)
            return flags, oo, rk

        ts_loader = DataLoader(PrecomputedAeroDataset(shock_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
        for k in range(5):
            s_ckpt = (surr_dir / f"fold_{k}" / "best.pt") if kind == "fast" else None
            mod, _ = _load_route_model(kind, sat_dir / f"fold_{k}" / "best.pt", device, surr_path=s_ckpt)
            for raw in ts_loader:
                b = _to_device(raw, device)
                flags, oo, rk = _eval_batch(mod, b)
                bsz = int(oo.numel())
                ts_tot += bsz
                for rn in rule_names:
                    ts_hits[rn] += int(flags[rn].sum().item())
                    ts_comb[rn] += int((flags[rn] | oo | rk).sum().item())

            loaded = load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=k, require_rans=True)
            va_loader = DataLoader(PrecomputedAeroDataset(loaded["val_recs"]), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
            for raw in va_loader:
                b = _to_device(raw, device)
                flags, _, _ = _eval_batch(mod, b)
                aa = b["alpha_deg"].cpu()
                mm = b["mach"].cpu()
                att_m = (aa.abs() < 8.0) & (mm < 0.35)
                sub_all_tot += int(aa.numel())
                sub_att_tot += int(att_m.sum().item())
                for rn in rule_names:
                    sub_all_hits[rn] += int(flags[rn].sum().item())
                    sub_att_hits[rn] += int(flags[rn][att_m].sum().item())

        out[label] = {
            "transonic_eval_count": ts_tot,
            "subsonic_all_count": sub_all_tot,
            "subsonic_attached_count": sub_att_tot,
            "rules": {
                rn: {
                    "transonic_754_shock_recall": float(ts_hits[rn] / max(ts_tot, 1)),
                    "transonic_754_combined_recall": float(ts_comb[rn] / max(ts_tot, 1)),
                    "subsonic_attached_shock_far": float(sub_att_hits[rn] / max(sub_att_tot, 1)),
                    "subsonic_all_12290_shock_rate": float(sub_all_hits[rn] / max(sub_all_tot, 1)),
                }
                for rn in rule_names
            },
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C full 5-fold saturation & guard audit.")
    parser.add_argument("--unified-manifest", type=str, required=True)
    parser.add_argument("--route-a-dir", type=str, default="")
    parser.add_argument("--route-c-v2-dir", type=str, default="")
    parser.add_argument("--route-c-v3-dir", type=str, default="")
    parser.add_argument("--route-c-v3-sat-dir", type=str, required=True)
    parser.add_argument("--surrogate-v3-sat-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--sweep-only", action="store_true", help="Run only the fast shock_quantile_sweep")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    mp = Path(args.unified_manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    shock_recs, shock_raw_cnt = _load_transonic_shock_records(mp, manifest)

    if args.sweep_only:
        sw = _run_shock_quantile_sweep(
            mp, Path(args.route_c_v3_sat_dir), Path(args.surrogate_v3_sat_dir),
            shock_recs, dev, batch_size=args.batch,
        )
        print(json.dumps(sw, indent=2), flush=True)
        sum_path = out_dir / "stage_c_audit_summary.json"
        if sum_path.exists():
            payload = json.loads(sum_path.read_text(encoding="utf-8"))
            payload["shock_quantile_sweep"] = sw
            sum_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            (out_dir / "shock_quantile_sweep.json").write_text(json.dumps(sw, indent=2), encoding="utf-8")
        return

    suites = []
    if args.route_a_dir.strip():
        suites.append((Path(args.route_a_dir), "direct", None, "route_a_v3"))
    if args.route_c_v2_dir.strip():
        suites.append((Path(args.route_c_v2_dir), "exact", None, "route_c_v2"))
    if args.route_c_v3_dir.strip():
        suites.append((Path(args.route_c_v3_dir), "exact", None, "route_c_v3"))
    suites.extend([
        (Path(args.route_c_v3_sat_dir), "exact", None, "route_c_v3_sat"),
        (Path(args.route_c_v3_sat_dir), "fast", Path(args.surrogate_v3_sat_dir), "route_c_v3_sat_fast"),
    ])

    results = []
    rows_by_name: dict[str, list[dict]] = {}
    for run_dir, kind, surr_dir, label in suites:
        res = _evaluate_cv5_suite(
            mp, run_dir, kind, dev,
            surr_dir=surr_dir,
            batch_size=args.batch,
            shock_recs=shock_recs,
            shock_raw_count=shock_raw_cnt,
        )
        res["name"] = label
        # Re-run separated shock/ood/risk/combined guard recall on transonic cases for Stage C models.
        if label in ("route_c_v3_sat", "route_c_v3_sat_fast") and shock_recs:
            sg_folds = []
            for k in range(5):
                s_ckpt = (surr_dir / f"fold_{k}" / "best.pt") if (kind == "fast" and surr_dir is not None) else None
                mod, _ = _load_route_model(kind, run_dir / f"fold_{k}" / "best.pt", dev, surr_path=s_ckpt)
                sg_k = _eval_full_guards_on_shock_records(mod, kind, shock_recs, dev, batch_size=args.batch)
                sg_k["fold"] = k
                sg_folds.append(sg_k)
            res["stage_c_transonic_guards"] = {
                "raw_transonic_audit_count": shock_raw_cnt,
                "matched_panel_valid_count": sg_folds[0]["transonic_shock_count"],
                "shock_guard_recall_mean": float(np.mean([f["shock_guard_recall"] for f in sg_folds])),
                "panel_q995_shock_recall_mean": float(np.mean([f["panel_q995_shock_recall"] for f in sg_folds if f["panel_q995_shock_recall"] is not None])),
                "ood_recall_mean": float(np.mean([f["ood_recall"] for f in sg_folds])),
                "risk_recall_mean": float(np.mean([f["risk_recall"] for f in sg_folds if f["risk_recall"] is not None])),
                "combined_guard_recall_mean": float(np.mean([f["combined_guard_recall"] for f in sg_folds])),
                "per_fold": sg_folds,
            }
        rows_by_name[label] = res.pop("_oof_rows")
        res.pop("_prowim_rows", None)
        results.append(res)

    ex_rows = rows_by_name["route_c_v3_sat"]
    fa_rows = rows_by_name["route_c_v3_sat_fast"]
    n_dis = _attach_disagreement_score(fa_rows, ex_rows)

    rc_ex_maha = _risk_coverage_metrics(ex_rows, "maha_dist")
    rc_ex_risk = _risk_coverage_metrics(ex_rows, "pred_cd_err_counts")
    rc_fa_maha = _risk_coverage_metrics(fa_rows, "maha_dist")
    rc_fa_risk = _risk_coverage_metrics(fa_rows, "pred_cd_err_counts")
    rc_fa_rdis = _risk_coverage_metrics(fa_rows, "risk_plus_disagree")

    def _breakdown(rows: list[dict], score_key: str) -> dict[str, object]:
        by_ds = {
            ds: _risk_coverage_metrics([r for r in rows if r["dataset"] == ds], score_key, (0.0, 0.20))
            for ds in sorted({r["dataset"] for r in rows})
        }
        by_reg = {
            "attached_low_M": _risk_coverage_metrics([r for r in rows if abs(r["alpha_deg"]) < 8.0 and r["mach"] < 0.35], score_key, (0.0, 0.20)),
            "high_subsonic_M35": _risk_coverage_metrics([r for r in rows if r["mach"] >= 0.35], score_key, (0.0, 0.20)),
            "high_alpha_12deg": _risk_coverage_metrics([r for r in rows if abs(r["alpha_deg"]) >= 12.0], score_key, (0.0, 0.20)),
        }
        return {"by_dataset": by_ds, "by_regime": by_reg}

    lat_info = _benchmark_fallback_latency(mp, Path(args.route_c_v3_sat_dir), Path(args.surrogate_v3_sat_dir), dev)
    sw_res = _run_shock_quantile_sweep(
        mp, Path(args.route_c_v3_sat_dir), Path(args.surrogate_v3_sat_dir),
        shock_recs, dev, batch_size=args.batch,
    )

    guard_audit = {
        "paired_disagreement_count": n_dis,
        "exact_operating_points": {
            "shock": _operating_point_summary(ex_rows, "shock"),
            "ood": _operating_point_summary(ex_rows, "ood"),
            "risk_25cts": _operating_point_summary(ex_rows, "risk"),
            "combined": _operating_point_summary(ex_rows, "combined_guard"),
        },
        "fast_operating_points": {
            "shock": _operating_point_summary(fa_rows, "shock"),
            "ood": _operating_point_summary(fa_rows, "ood"),
            "risk_25cts": _operating_point_summary(fa_rows, "risk"),
            "combined": _operating_point_summary(fa_rows, "combined_guard"),
        },
        "risk_coverage": {
            "exact_mahalanobis": rc_ex_maha,
            "exact_calibrated_risk": rc_ex_risk,
            "fast_mahalanobis": rc_fa_maha,
            "fast_calibrated_risk": rc_fa_risk,
            "fast_risk_plus_disagreement": rc_fa_rdis,
        },
        "exact_risk_breakdown_20pct": _breakdown(ex_rows, "pred_cd_err_counts"),
        "fast_risk_breakdown_20pct": _breakdown(fa_rows, "pred_cd_err_counts"),
        "fallback_latency": lat_info,
    }

    payload = {
        "schema": "dpanel_p3_stage_c_audit_v1",
        "unified_manifest": str(mp),
        "transonic_raw_count": shock_raw_cnt,
        "transonic_matched_panel_valid": len(shock_recs),
        "models": results,
        "guard_audit": guard_audit,
        "shock_quantile_sweep": sw_res,
    }
    (out_dir / "stage_c_audit_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _plot_fig1_saturation(
        mp,
        results,
        Path(args.route_c_v3_dir) if args.route_c_v3_dir.strip() else None,
        Path(args.route_c_v3_sat_dir),
        Path(args.surrogate_v3_sat_dir),
        out_dir / "fig1_suction_saturation_double_delta.png",
        dev,
    )
    _plot_fig2_guards(
        rc_ex_maha, rc_ex_risk, rc_fa_maha, rc_fa_risk, rc_fa_rdis, lat_info,
        out_dir / "fig2_guard_risk_coverage_fallback.png",
    )
    _plot_fig3_comparison(results, out_dir / "fig3_cv5_stage_c_comparison.png")

    print("[audit_stage_c] DONE ->", out_dir / "stage_c_audit_summary.json", flush=True)


if __name__ == "__main__":
    main()
