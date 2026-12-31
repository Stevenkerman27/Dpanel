"""Aggregate 5-fold OOF metrics, zero-shot PROWIM benchmark, shock-guard recall & unseen plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    DEFAULT_SHOCK_MACH_THRESHOLD,
    AphynityCorrectionNet,
    DirectAeroNet,
    HybridAeroModel,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_derived_features,
    pool_trust_summary,
    shock_onset_guard,
)
from tools.neural.train_surrogate import evaluate_surrogate
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    _to_device,
    evaluate_model,
    load_unified_cv_records,
)


def _load_route_model(kind: str, ckpt_path: Path, device: torch.device, surr_path: Path | None = None) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if kind == "direct":
        mod = DirectAeroNet(**ckpt["model_config"]).to(device)
        mod.load_state_dict(ckpt["direct_net"])
        mod.eval()
        return mod, ckpt
    if kind in ("exact", "fast"):
        corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device)
        corr.load_state_dict(ckpt["correction_head"])
        surr = None
        s_ckpt = None
        if kind == "fast":
            if surr_path is None:
                raise ValueError("fast kind requires surr_path")
            s_ckpt = torch.load(surr_path, map_location=device, weights_only=False)
            surr = PanelSurrogateNet(**s_ckpt["model_config"]).to(device)
            surr.load_state_dict(s_ckpt["panel_surrogate"])
        mod = HybridAeroModel(corr, panel_surrogate=surr).to(device).eval()
        if "trust_monitor" in ckpt:
            mod.trust_monitor.load_state_dict(ckpt["trust_monitor"])
        if "risk_monitor" in ckpt:
            mod.risk_monitor.load_state_dict(ckpt["risk_monitor"])
        if s_ckpt is not None and "fast_trust_monitor" in s_ckpt:
            mod.fast_trust_monitor.load_state_dict(s_ckpt["fast_trust_monitor"])
        if s_ckpt is not None and "fast_risk_monitor" in s_ckpt:
            mod.fast_risk_monitor.load_state_dict(s_ckpt["fast_risk_monitor"])
        if s_ckpt is not None:
            ckpt["surr_train_geoms"] = s_ckpt.get("train_geoms", [])
        return mod, ckpt
    raise ValueError(f"Unknown kind {kind!r}")


def _mean_non_null(vals: list[float | None]) -> float | None:
    arr = [float(v) for v in vals if v is not None]
    return float(np.mean(arr)) if arr else None


def _q95_non_null(vals: list[float | None]) -> float | None:
    arr = [float(v) for v in vals if v is not None]
    return float(np.percentile(arr, 95)) if arr else None


def _median_non_null(vals: list[float | None]) -> float | None:
    arr = [float(v) for v in vals if v is not None]
    return float(np.median(arr)) if arr else None


def _summarize_rows(rows: list[dict]) -> dict[str, object]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    tail_rows = [r for r in rows if r.get("ood") is not None and r.get("CD_counts_err") is not None]
    tail_gt25 = [r for r in tail_rows if float(r["CD_counts_err"]) > 25.0]
    tail_hit = [r for r in tail_gt25 if r["ood"]]
    acc = [r for r in tail_rows if not r["ood"]]
    return {
        "count": n,
        "valid_CL": sum(1 for r in rows if r.get("has_CL")),
        "valid_CD": sum(1 for r in rows if r.get("has_CD")),
        "valid_CMy": sum(1 for r in rows if r.get("has_CMy")),
        "valid_surface_cp": sum(1 for r in rows if r.get("has_surface_cp")),
        "valid_surface_cf": sum(1 for r in rows if r.get("has_surface_cf")),
        "CL_mae": _mean_non_null([r.get("CL_err") for r in rows]),
        "CD_counts_mae": _mean_non_null([r.get("CD_counts_err") for r in rows]),
        "CD_counts_p95": _q95_non_null([r.get("CD_counts_err") for r in rows]),
        "CMy_mae": _mean_non_null([r.get("CMy_err") for r in rows]),
        "Cp_rmse": _mean_non_null([r.get("Cp_rmse") for r in rows]),
        "Cp_rmse_median": _median_non_null([r.get("Cp_rmse") for r in rows]),
        "Cp_rmse_p95": _q95_non_null([r.get("Cp_rmse") for r in rows]),
        "Cf_rmse": _mean_non_null([r.get("Cf_rmse") for r in rows]),
        "tap_cp_rmse": _mean_non_null([r.get("tap_cp_rmse") for r in rows]),
        "baseline_CL_mae": _mean_non_null([r.get("base_CL_err") for r in rows]),
        "baseline_CD_counts_mae": _mean_non_null([r.get("base_CD_counts_err") for r in rows]),
        "baseline_CMy_mae": _mean_non_null([r.get("base_CMy_err") for r in rows]),
        "ood_rate": (float(sum(1 for r in tail_rows if r["ood"]) / len(tail_rows)) if tail_rows else None),
        "tail_25cts_recall": (float(len(tail_hit) / len(tail_gt25)) if tail_gt25 else None),
        "accepted_CD_counts_mae": _mean_non_null([r.get("CD_counts_err") for r in acc]),
        "shock_rate": float(np.mean([1.0 if r.get("shock") else 0.0 for r in rows])),
    }


def _load_transonic_shock_records(manifest_path: Path, manifest: dict) -> tuple[list[dict], int]:
    """Load genuine RANS transonic-shock cases listed in ``transonic_guard_audit.json``."""
    audit_path = Path(manifest.get("transonic_guard_audit_path") or (manifest_path.parent / "transonic_guard_audit.json"))
    if not audit_path.exists():
        return [], 0
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not rows:
        return [], 0
    want_by_ds_sp: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for row in rows:
        ds = str(row["dataset"])
        sp = str(row.get("orig_split", "train"))
        cn_raw = str(row["case_name"])
        cn_clean = cn_raw[len(sp) + 1 :] if cn_raw.startswith(f"{sp}:") else cn_raw
        want_by_ds_sp.setdefault((ds, sp), set()).update({
            (str(row["geom_name"]), cn_raw),
            (str(row["geom_name"]), cn_clean),
        })

    data_root = manifest_path.parent.parent
    sub = str(manifest.get("precomputed_subdir", "precomputed_v2"))
    matched: list[dict] = []
    for (ds, sp), targets in sorted(want_by_ds_sp.items()):
        shard_dir = data_root / ds / sub / "shards" / sp
        if not (shard_dir / "completed_cases.json").exists():
            shard_dir = data_root / ds / "precomputed_v2" / "shards" / sp
        if not (shard_dir / "completed_cases.json").exists():
            continue
        recs = _load_shards(shard_dir, only_converged=False, require_rans=False)
        for r in recs:
            key = (str(r["geom_name"]), str(r["case_name"]))
            if key in targets and bool(r.get("has_panel_valid", r.get("converged", False))):
                r_copy = dict(r)
                r_copy["dataset"] = ds
                matched.append(r_copy)
    return matched, len(rows)


@torch.no_grad()
def _eval_shock_guard_on_records(
    mod: torch.nn.Module,
    kind: str,
    recs: list[dict],
    device: torch.device,
    *,
    batch_size: int = 32,
) -> dict[str, object]:
    if not recs:
        return {
            "transonic_shock_count": 0,
            "shock_guard_recall": None,
            "ood_recall": None,
            "combined_shock_or_ood_recall": None,
            "reason": "no matched panel-valid transonic shock records found",
        }
    is_hybrid = isinstance(mod, HybridAeroModel)
    loader = DataLoader(PrecomputedAeroDataset(recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
    n_tot = 0
    n_shock = 0
    n_legacy_max = 0
    n_ood = 0
    n_risk = 0
    n_comb = 0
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
            sh_leg = shock_onset_guard(out["derived"].m_loc, b["geom"].valid, threshold=DEFAULT_SHOCK_MACH_THRESHOLD)["shock_onset_warning"].to(torch.bool).cpu()
        else:
            out = mod(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"])
            g = out["guards"]
            sh = g["shock_onset_warning"].to(torch.bool).cpu()
            oo = g["ood_warning"].to(torch.bool).cpu() if bool(g.get("trust_monitor_calibrated", False)) else torch.zeros_like(sh)
            rk = torch.zeros_like(sh)
            cb = g["combined_guard_warning"].to(torch.bool).cpu() if "combined_guard_warning" in g else (sh | oo)
            sh_leg = shock_onset_guard(
                build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version=str(getattr(mod, "feature_version", "v5"))).m_loc,
                b["geom"].valid, threshold=DEFAULT_SHOCK_MACH_THRESHOLD,
            )["shock_onset_warning"].to(torch.bool).cpu()
        n_tot += int(sh.numel())
        n_shock += int(sh.sum().item())
        n_legacy_max += int(sh_leg.sum().item())
        n_ood += int(oo.sum().item())
        n_risk += int(rk.sum().item())
        n_comb += int(cb.sum().item())
    return {
        "transonic_shock_count": n_tot,
        "shock_guard_recall": float(n_shock / max(n_tot, 1)),
        "legacy_raw_max_panel_mach_recall": float(n_legacy_max / max(n_tot, 1)),
        "ood_recall": float(n_ood / max(n_tot, 1)),
        "risk_recall": (float(n_risk / max(n_tot, 1)) if is_hybrid else None),
        "combined_shock_or_ood_recall": float(n_comb / max(n_tot, 1)),
    }


def _evaluate_cv5_suite(
    manifest_path: Path,
    run_dir: Path,
    kind: str,
    device: torch.device,
    *,
    surr_dir: Path | None = None,
    batch_size: int = 32,
    shock_recs: list[dict] | None = None,
    shock_raw_count: int = 0,
) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sensors = VirtualSensorSuite()
    all_oof_rows: list[dict] = []
    fold_summaries: list[dict[str, object]] = []
    prowim_evals: list[dict[str, object]] = []
    shock_guard_evals: list[dict[str, object]] = []
    prowim_per_fold_rows: list[list[dict]] = []

    prowim_recs: list[dict] = []
    pw_info = manifest.get("external_benchmarks", {}).get("prowim")
    if pw_info:
        pw_root = Path(pw_info["precomputed_dir"]) / "shards"
        for sp in pw_info.get("splits", ["train", "val"]):
            if (pw_root / sp / "completed_cases.json").exists():
                prowim_recs.extend(_load_shards(pw_root / sp, only_converged=True, require_rans=True))
    pw_loader = DataLoader(PrecomputedAeroDataset(prowim_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases) if prowim_recs else None

    for k in range(5):
        f_ckpt = run_dir / f"fold_{k}" / "best.pt"
        if not f_ckpt.exists():
            raise FileNotFoundError(f"Missing fold checkpoint: {f_ckpt}")
        s_ckpt = (surr_dir / f"fold_{k}" / "best.pt") if (kind == "fast" and surr_dir is not None) else None
        mod, ckpt_meta = _load_route_model(kind, f_ckpt, device, surr_path=s_ckpt)
        if int(ckpt_meta.get("cv_fold", -1)) != k:
            raise ValueError(f"Checkpoint {f_ckpt} cv_fold={ckpt_meta.get('cv_fold')} != {k}")

        loaded = load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=k, require_rans=(kind != "fast"))
        val_geom_set = set(loaded.get("val_geoms", []))
        corr_leak = set(ckpt_meta.get("train_geoms", [])) & val_geom_set
        if corr_leak:
            raise ValueError(
                f"Cross-fold geometry leakage in {f_ckpt}: {len(corr_leak)} train_geoms appear in fold_{k} val_geoms "
                f"(sample={sorted(corr_leak)[:5]})"
            )
        surr_leak = set(ckpt_meta.get("surr_train_geoms", [])) & val_geom_set
        if surr_leak:
            raise ValueError(
                f"Cross-fold geometry leakage in surrogate for fold_{k}: {len(surr_leak)} surr_train_geoms appear in "
                f"val_geoms (sample={sorted(surr_leak)[:5]})"
            )
        va_loader = DataLoader(PrecomputedAeroDataset(loaded["val_recs"]), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
        ev = evaluate_model(mod, va_loader, sensors, device, use_fast_mode=(kind == "fast"), return_per_case=True)
        for row in ev["per_case"]:
            row["fold"] = k
            all_oof_rows.append(row)
        fold_summaries.append(
            {
                "fold": k,
                "best_epoch": ckpt_meta.get("best_epoch"),
                "count": ev["count"],
                "CL_mae": ev["CL_mae"],
                "CD_counts_mae": ev["CD_counts_mae"],
                "CD_counts_p95": ev["CD_counts_p95"],
                "CMy_mae": ev["CMy_mae"],
                "Cp_rmse": ev["Cp_rmse"],
                "Cp_rmse_median": _median_non_null([r.get("Cp_rmse") for r in ev["per_case"]]),
                "Cp_rmse_p95": _q95_non_null([r.get("Cp_rmse") for r in ev["per_case"]]),
                "Cf_rmse": ev["Cf_rmse"],
                "taps_rmse": ev["taps_rmse"],
                "ood_rate": ev["ood_rate"],
                "by_dataset": ev["by_dataset"],
            }
        )
        if pw_loader is not None:
            pev = evaluate_model(mod, pw_loader, sensors, device, use_fast_mode=(kind == "fast"), return_per_case=True)
            prowim_per_fold_rows.append(pev["per_case"])
            prowim_evals.append(
                {
                    "fold": k,
                    "count": pev["count"],
                    "CL_mae": pev["CL_mae"],
                    "CD_counts_mae": pev["CD_counts_mae"],
                    "baseline_CL_mae": pev["baseline_CL_mae"],
                    "baseline_CD_counts_mae": pev["baseline_CD_counts_mae"],
                }
            )
        if shock_recs:
            sg = _eval_shock_guard_on_records(mod, kind, shock_recs, device, batch_size=batch_size)
            sub_rows = [r for r in ev["per_case"] if abs(r["alpha_deg"]) < 8.0 and r["mach"] < 0.35]
            sg["fold"] = k
            sg["raw_transonic_audit_count"] = shock_raw_count
            sg["subsonic_attached_count"] = len(sub_rows)
            sg["subsonic_attached_shock_far"] = (
                float(np.mean([1.0 if r.get("shock") else 0.0 for r in sub_rows])) if sub_rows else None
            )
            sg["subsonic_attached_ood_far"] = (
                float(np.mean([1.0 if r.get("ood") else 0.0 for r in sub_rows if r.get("ood") is not None]))
                if any(r.get("ood") is not None for r in sub_rows)
                else None
            )
            shock_guard_evals.append(sg)
        print(
            f"[oof:{run_dir.name}:fold_{k}] CL={ev['CL_mae']:.4f} CD={ev['CD_counts_mae']:.2f}cts "
            f"Cp={ev['Cp_rmse']:.4f} Cf={ev['Cf_rmse']:.5f} taps={ev['taps_rmse']:.4f} ood={100.0*(ev['ood_rate'] or 0):.1f}%",
            flush=True,
        )

    def _ms(key: str) -> dict[str, float | None]:
        vals = [float(f[key]) for f in fold_summaries if f.get(key) is not None]
        if not vals:
            return {"mean": None, "std": None}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    by_ds = {
        ds_name: _summarize_rows([r for r in all_oof_rows if r["dataset"] == ds_name])
        for ds_name in sorted({r["dataset"] for r in all_oof_rows})
    }
    by_regime = {
        "attached_low_M": _summarize_rows([r for r in all_oof_rows if abs(r["alpha_deg"]) < 8.0 and r["mach"] < 0.35]),
        "high_subsonic_M35": _summarize_rows([r for r in all_oof_rows if r["mach"] >= 0.35]),
        "high_alpha_12deg": _summarize_rows([r for r in all_oof_rows if abs(r["alpha_deg"]) >= 12.0]),
    }

    pw_summary = None
    if prowim_evals:
        pw_summary = {
            "count": prowim_evals[0]["count"],
            "CL_mae_mean": float(np.mean([p["CL_mae"] for p in prowim_evals])),
            "CL_mae_std": float(np.std([p["CL_mae"] for p in prowim_evals], ddof=1)) if len(prowim_evals) > 1 else 0.0,
            "CD_counts_mae_mean": float(np.mean([p["CD_counts_mae"] for p in prowim_evals])),
            "CD_counts_mae_std": float(np.std([p["CD_counts_mae"] for p in prowim_evals], ddof=1)) if len(prowim_evals) > 1 else 0.0,
            "baseline_CL_mae": prowim_evals[0]["baseline_CL_mae"],
            "baseline_CD_counts_mae": prowim_evals[0]["baseline_CD_counts_mae"],
            "per_fold": prowim_evals,
        }

    sg_summary = None
    if shock_guard_evals:
        sg_summary = {
            "raw_transonic_audit_count": shock_raw_count,
            "matched_panel_valid_count": shock_guard_evals[0]["transonic_shock_count"],
            "shock_guard_recall_mean": float(np.mean([s["shock_guard_recall"] for s in shock_guard_evals if s["shock_guard_recall"] is not None])),
            "combined_shock_or_ood_recall_mean": float(np.mean([s["combined_shock_or_ood_recall"] for s in shock_guard_evals if s["combined_shock_or_ood_recall"] is not None])),
            "subsonic_attached_shock_far_mean": _mean_non_null([s.get("subsonic_attached_shock_far") for s in shock_guard_evals]),
            "subsonic_attached_ood_far_mean": _mean_non_null([s.get("subsonic_attached_ood_far") for s in shock_guard_evals]),
            "per_fold": shock_guard_evals,
        }

    res = {
        "name": f"{run_dir.name}_{kind}" if kind == "fast" else run_dir.name,
        "run_dir": str(run_dir),
        "surr_dir": str(surr_dir) if surr_dir is not None else "",
        "kind": kind,
        "pooled_oof": _summarize_rows(all_oof_rows),
        "fold_mean_std": {k: _ms(k) for k in ("CL_mae", "CD_counts_mae", "CD_counts_p95", "CMy_mae", "Cp_rmse", "Cp_rmse_median", "Cp_rmse_p95", "Cf_rmse", "taps_rmse", "ood_rate")},
        "by_dataset": by_ds,
        "by_regime": by_regime,
        "folds": fold_summaries,
        "prowim_zero_shot": pw_summary,
        "shock_guard_audit": sg_summary,
    }
    res["_oof_rows"] = all_oof_rows
    res["_prowim_rows"] = prowim_per_fold_rows
    return res


def _evaluate_surrogate_cv5(
    manifest_path: Path,
    surr_dir: Path,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> dict[str, object]:
    folds = []
    for k in range(5):
        ckpt_path = surr_dir / f"fold_{k}" / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing surrogate fold checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if int(ckpt.get("cv_fold", -1)) != k:
            raise ValueError(f"Surrogate checkpoint {ckpt_path} cv_fold={ckpt.get('cv_fold')} != {k}")
        model = PanelSurrogateNet(**ckpt["model_config"]).to(device)
        model.load_state_dict(ckpt["panel_surrogate"])
        model.eval()
        loaded = load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=k, require_rans=False)
        va_loader = DataLoader(PrecomputedAeroDataset(loaded["val_recs"]), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
        vm = evaluate_surrogate(model, va_loader, device)
        vm["fold"] = k
        vm["best_epoch"] = ckpt.get("best_epoch")
        vm["count"] = len(loaded["val_recs"])
        # Attach swap delta from fold metrics.json if present.
        m_json = surr_dir / f"fold_{k}" / "metrics.json"
        if m_json.exists():
            mj = json.loads(m_json.read_text(encoding="utf-8"))
            sw_blk = mj.get("val_dual_mode_swap") or mj.get("swap_eval") or {}
            if "swap_delta_fast_vs_exact" in sw_blk:
                vm["swap_delta"] = sw_blk["swap_delta_fast_vs_exact"]
        folds.append(vm)
        print(
            f"[surr-oof:fold_{k}] cp={vm['cp_rmse']:.4f} main={vm['cp_main_rmse']:.4f} "
            f"u={vm['u_e_rmse']:.4f} CL={vm['CL_mae']:.4f} CDp={vm['CDp_counts_mae']:.2f}cts "
            f"vjp_cos={vm.get('vjp_cos_CL', 0):.3f}/{vm.get('vjp_cos_CDp', 0):.3f}/{vm.get('vjp_cos_CMy', 0):.3f}",
            flush=True,
        )

    def _ms(key: str) -> dict[str, float | None]:
        vals = [float(f[key]) for f in folds if f.get(key) is not None]
        if not vals:
            return {"mean": None, "std": None}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    keys = ("cp_rmse", "cp_main_rmse", "u_e_rmse", "CL_mae", "CDp_counts_mae", "CMy_mae",
            "vjp_cos_CL", "vjp_cos_CDp", "vjp_cos_CMy", "vjp_rel_l2")
    summary = {
        "schema": "dpanel_p3_surrogate_cv5_oof_v1",
        "surr_dir": str(surr_dir),
        "total_oof_cases": sum(int(f["count"]) for f in folds),
        "total_vjp_cases": sum(int(f.get("vjp_count", 0)) for f in folds),
        "note": "VJP metrics measure frozen-wake DPanel teacher consistency, NOT RANS gradient accuracy.",
        "fold_mean_std": {k: _ms(k) for k in keys},
        "folds": folds,
    }
    (surr_dir / "surrogate_cv5_oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot 2x2 surrogate OOF summary.
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    fk = [f"F{f['fold']}" for f in folds]
    x = np.arange(len(folds))
    axes[0].bar(x - 0.18, [f["cp_main_rmse"] for f in folds], width=0.35, label="Cp main RMSE", color="#2b6cb0")
    axes[0].bar(x + 0.18, [f["u_e_rmse"] for f in folds], width=0.35, label="u_e RMSE", color="#38a169")
    axes[0].set_xticks(x); axes[0].set_xticklabels(fk); axes[0].set_title("Field RMSE (OOF)"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - 0.18, [f["CDp_counts_mae"] for f in folds], width=0.35, label="CDp MAE (cts)", color="#dd6b20")
    axes[1].set_xticks(x); axes[1].set_xticklabels(fk); axes[1].set_title("Inviscid CDp MAE (OOF)"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)

    if all("vjp_cos_CL" in f for f in folds):
        axes[2].plot(x, [f["vjp_cos_CL"] for f in folds], "-o", label="cos(dCL/dX)")
        axes[2].plot(x, [f["vjp_cos_CDp"] for f in folds], "-s", label="cos(dCDp/dX)")
        axes[2].plot(x, [f["vjp_cos_CMy"] for f in folds], "-^", label="cos(dCMy/dX)")
        axes[2].set_ylim(-0.1, 1.05)
        axes[2].set_xticks(x); axes[2].set_xticklabels(fk); axes[2].set_title("Frozen-Wake Teacher VJP Cosine"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.25)
    fig.suptitle("PanelSurrogateNet v3 (Route D1-Swap) — Unified 5-Fold OOF Summary", fontsize=12)
    fig.tight_layout()
    fig.savefig(surr_dir / "fig_surrogate_cv5_oof.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return summary


def _plot_oof_comparison(results: list[dict[str, object]], out_dir: Path) -> None:
    if not results:
        return
    names = [str(r["name"]) for r in results]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    x = np.arange(len(names))

    for ax, key, title in [
        (axes[0, 0], "CL_mae", "5-Fold OOF CL MAE"),
        (axes[0, 1], "CD_counts_mae", "5-Fold OOF CD MAE (counts)"),
        (axes[1, 0], "Cp_rmse", "5-Fold OOF Surface Cp RMSE"),
        (axes[1, 1], "Cf_rmse", "5-Fold OOF Surface Cf RMSE"),
    ]:
        means = [float(r["fold_mean_std"][key]["mean"] or 0.0) for r in results]
        stds = [float(r["fold_mean_std"][key]["std"] or 0.0) for r in results]
        ax.bar(x, means, yerr=stds, capsize=4, color=plt.cm.Set2(np.linspace(0, 0.8, len(names))))
        if key == "Cp_rmse":
            meds = [float(r["fold_mean_std"].get("Cp_rmse_median", {}).get("mean") or 0.0) for r in results]
            ax.plot(x, meds, "D", color="#1a202c", markersize=6, label="Median Cp RMSE", zorder=5)
            ax.legend(fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Unified 5-Fold Cross-Validation OOF Comparison (4 RANS Datasets)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cv5_oof_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    ds_list = sorted({d for r in results for d in r["by_dataset"]})
    if ds_list:
        fig, ax = plt.subplots(figsize=(12, 5))
        w = 0.8 / max(len(results) + 1, 2)
        xs = np.arange(len(ds_list))
        base_cd = [float(results[0]["by_dataset"][d]["baseline_CD_counts_mae"] or 0.0) for d in ds_list]
        ax.bar(xs - 0.4 + 0.5 * w, base_cd, width=w, label="Physics Baseline", color="#a0aec0")
        for idx, r in enumerate(results):
            vals = [float(r["by_dataset"][d]["CD_counts_mae"] or 0.0) for d in ds_list]
            ax.bar(xs - 0.4 + (idx + 1.5) * w, vals, width=w, label=str(r["name"]))
        ax.set_xticks(xs)
        ax.set_xticklabels(ds_list)
        ax.set_ylabel("CD MAE (counts)")
        ax.set_title("5-Fold OOF CD MAE by Dataset (Physics vs Learned Routes)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_cv5_by_dataset_cd.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


@torch.no_grad()
def _plot_unseen_surfaces(
    manifest_path: Path,
    results: list[dict[str, object]],
    out_dir: Path,
    device: torch.device,
) -> None:
    """Plot upper-surface Cp_panel, RANS Cp, Route C v3 Pred Cp, and |Cf| delta on unseen fold-0 OOF geoms."""
    # Prefer exact route_c_v3 if present, otherwise first exact route.
    picked = next((r for r in results if r["kind"] == "exact" and "v3" in str(r["name"])), None)
    if picked is None:
        picked = next((r for r in results if r["kind"] == "exact"), None)
    if picked is None:
        return

    mod, _ = _load_route_model("exact", Path(str(picked["run_dir"])) / "fold_0" / "best.pt", device)
    loaded = load_unified_cv_records(manifest_path, cv_mode="five_fold", fold=0, require_rans=True)
    # Pick 1 clean moderate-alpha unseen OOF case per surface dataset (+ optiwing3d if dense surface missing).
    chosen: list[tuple[str, dict]] = []
    for ds_name in ("blendednet", "double_delta", "optiwing3d"):
        cands = [r for r in loaded["val_recs"] if str(r.get("dataset")) == ds_name and "cp_rans" in r]
        if not cands:
            cands = [r for r in loaded["val_recs"] if str(r.get("dataset")) == ds_name]
        if not cands:
            continue
        cands.sort(key=lambda r: abs(float(r["alpha_deg"]) - 6.0))
        chosen.append((ds_name, cands[0]))
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 4, figsize=(16, 3.6 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[None, :]

    for row_i, (ds_name, rec) in enumerate(chosen):
        b = _to_device(_collate_cases([PrecomputedAeroDataset([rec])[0]]), device)
        out = mod(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
        xyz = rec["xyz"].numpy()
        faces = rec["faces"].numpy()
        normals = b["geom"].normals[0].cpu().numpy()
        centers = b["geom"].centers[0].cpu().numpy()
        upper = normals[:, 2] > 0.1
        f_up = faces[upper]
        tri = mtri.Triangulation(xyz[:, 0], xyz[:, 1], f_up)

        cp_pan = b["outlet"].cp[0].cpu().numpy()[upper]
        cp_pred = out["cp"][0].cpu().numpy()[upper]
        has_cp = "cp_rans" in rec
        cp_rans = rec["cp_rans"].numpy()[upper] if has_cp else np.zeros_like(cp_pred)
        cf_pred = np.linalg.norm(out["cf"][0].cpu().numpy()[upper], axis=-1)
        has_cf = "cf_rans" in rec
        cf_rans = np.linalg.norm(rec["cf_rans"].numpy()[upper], axis=-1) if has_cf else np.zeros_like(cf_pred)

        vmin_cp, vmax_cp = np.percentile(cp_rans if has_cp else cp_pred, [2, 98])
        vmin_cp = min(float(vmin_cp), -0.5)
        vmax_cp = max(float(vmax_cp), 0.5)

        panels = [
            (cp_pan, f"{ds_name}: DPanel Cp_panel\n(a={rec['alpha_deg']:.1f}°, M={rec['mach']:.2f})", "RdBu_r", vmin_cp, vmax_cp),
            (cp_rans if has_cp else cp_pred, ("De-aliased RANS Cp" if has_cp else "Tap-only: Pred Cp"), "RdBu_r", vmin_cp, vmax_cp),
            (cp_pred, f"{picked['name']} Pred Cp", "RdBu_r", vmin_cp, vmax_cp),
            (cf_pred - cf_rans if has_cf else cf_pred, ("Pred |Cf| - RANS |Cf|" if has_cf else "Pred |Cf|"), "coolwarm" if has_cf else "viridis", -0.004 if has_cf else 0.0, 0.004 if has_cf else 0.01),
        ]
        for col_i, (vals, title, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row_i, col_i]
            tc = ax.tripcolor(tri, facecolors=vals, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=9)
            ax.tick_params(labelsize=7)
            fig.colorbar(tc, ax=ax, fraction=0.046, pad=0.03)
        # Keep centers ref implicit for sanity; tight layout below.
        _ = centers

    fig.suptitle(f"Unseen Fold-0 OOF Upper-Surface Comparisons ({picked['name']})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cv5_unseen_surfaces.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_unseen_polars(
    results: list[dict[str, object]],
    out_dir: Path,
) -> None:
    """Plot 2x2 fixed-(Re, M) unseen OOF polars + zero-shot PROWIM wind-tunnel polar."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.0))
    colors = ["#e53e3e", "#3182ce", "#2f855a", "#805ad5", "#dd6b20"]

    # Choose best-populated fixed-(Re, M) geometry trajectory from each dataset using first route's OOF rows.
    ref_rows = results[0]["_oof_rows"]
    panels = [("blendednet", axes[0, 0]), ("double_delta", axes[0, 1]), ("mf_vortexnet", axes[1, 0])]
    for ds_name, ax in panels:
        groups: dict[tuple[str, float, float], list[dict]] = {}
        for r in ref_rows:
            if r["dataset"] == ds_name and r.get("tgt_loads") and r["tgt_loads"][1] is not None:
                key = (r["geom_name"], round(float(r["mach"]), 2), round(float(np.log10(max(r["reynolds"], 1.0))), 1))
                groups.setdefault(key, []).append(r)
        if not groups:
            ax.set_title(f"{ds_name}: no multi-alpha OOF polar")
            continue
        best_key = max(groups, key=lambda k: len({round(r["alpha_deg"], 1) for r in groups[k]}))
        gn, m_r, lre_r = best_key
        sub_ref = sorted(groups[best_key], key=lambda r: r["alpha_deg"])
        ax.plot([r["alpha_deg"] for r in sub_ref], [r["tgt_loads"][1] * 1e4 for r in sub_ref], "ko-", lw=1.8, markersize=4, label="RANS Truth")
        for idx, res in enumerate(results):
            sub = sorted(
                [
                    r for r in res["_oof_rows"]
                    if r["dataset"] == ds_name
                    and r["geom_name"] == gn
                    and round(float(r["mach"]), 2) == m_r
                    and round(float(np.log10(max(r["reynolds"], 1.0))), 1) == lre_r
                ],
                key=lambda r: r["alpha_deg"],
            )
            if sub:
                ax.plot(
                    [r["alpha_deg"] for r in sub],
                    [r["pred_loads"][1] * 1e4 for r in sub],
                    "-", marker=".", color=colors[idx % len(colors)], lw=1.3, label=str(res["name"]),
                )
        ax.set_xlabel("alpha (deg)")
        ax.set_ylabel("CD (counts)")
        ax.set_title(f"Unseen {ds_name} ({gn}, M={m_r:.2f}, logRe={lre_r:.1f})")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    # Bottom-right: Zero-shot PROWIM wind-tunnel polar (fold 0-4 averaged prediction vs WT truth).
    ax_pw = axes[1, 1]
    pw_ref = results[0].get("_prowim_rows") or []
    if pw_ref and pw_ref[0]:
        g_pw: dict[str, list[dict]] = {}
        for r in pw_ref[0]:
            if r.get("tgt_loads") and r["tgt_loads"][1] is not None:
                g_pw.setdefault(r["geom_name"], []).append(r)
        if g_pw:
            gn_pw = max(g_pw, key=lambda g: len(g_pw[g]))
            sub_wt = sorted(g_pw[gn_pw], key=lambda r: r["alpha_deg"])
            ax_pw.plot([r["alpha_deg"] for r in sub_wt], [r["tgt_loads"][1] * 1e4 for r in sub_wt], "ks-", lw=1.8, markersize=4, label="PROWIM WT")
            for idx, res in enumerate(results):
                p_folds = res.get("_prowim_rows") or []
                if not p_folds:
                    continue
                by_a: dict[float, list[float]] = {}
                for fr in p_folds:
                    for r in fr:
                        if r["geom_name"] == gn_pw:
                            by_a.setdefault(round(float(r["alpha_deg"]), 2), []).append(float(r["pred_loads"][1]) * 1e4)
                xs = sorted(by_a)
                ys = [float(np.mean(by_a[a])) for a in xs]
                ax_pw.plot(xs, ys, "-", marker=".", color=colors[idx % len(colors)], lw=1.3, label=str(res["name"]))
            ax_pw.set_xlabel("alpha (deg)")
            ax_pw.set_ylabel("CD (counts)")
            ax_pw.set_title(f"Zero-Shot PROWIM Wind-Tunnel ({gn_pw})")
            ax_pw.legend(fontsize=7)
            ax_pw.grid(alpha=0.25)
    else:
        ax_pw.set_title("Zero-Shot PROWIM: no records loaded")

    fig.suptitle("Unseen OOF & Zero-Shot Wind-Tunnel Drag Polars (5-Fold CV)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cv5_unseen_polars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 5-fold CV OOF models, shock guard & PROWIM benchmark.")
    parser.add_argument("--unified-manifest", type=str, required=True)
    parser.add_argument("--spec", action="append", required=True, help="kind:run_dir[:surr_dir]")
    parser.add_argument("--eval-surrogate-dir", type=str, default="", help="Optional Route D1 5-fold dir to evaluate inviscid + VJP OOF")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    mp = Path(args.unified_manifest)
    manifest = json.loads(mp.read_text(encoding="utf-8"))

    shock_recs, shock_raw_count = _load_transonic_shock_records(mp, manifest)
    print(f"[eval_cv5_oof] Loaded {len(shock_recs)}/{shock_raw_count} panel-valid transonic shock audit records", flush=True)

    results = []
    for sp in args.spec:
        parts = sp.split(":")
        kind = parts[0]
        r_dir = Path(parts[1])
        s_dir = Path(parts[2]) if len(parts) > 2 else None
        results.append(
            _evaluate_cv5_suite(
                mp, r_dir, kind, dev, surr_dir=s_dir, batch_size=args.batch,
                shock_recs=shock_recs, shock_raw_count=shock_raw_count,
            )
        )

    _plot_oof_comparison(results, out_dir)
    _plot_unseen_surfaces(mp, results, out_dir, dev)
    _plot_unseen_polars(results, out_dir)

    serializable = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (out_dir / "cv5_oof_summary.json").write_text(json.dumps({"models": serializable}, indent=2), encoding="utf-8")

    if args.eval_surrogate_dir.strip():
        _evaluate_surrogate_cv5(mp, Path(args.eval_surrogate_dir), dev, batch_size=args.batch)

    print(f"[eval_cv5_oof] Saved summary & plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
