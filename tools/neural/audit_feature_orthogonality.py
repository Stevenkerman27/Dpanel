"""Non-redundancy, VIF, and Zhang & Drela (2022) Group-Lasso column-L2 audit for features_v3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    VirtualSensorSuite,
    build_derived_features,
    surface_h1_norm,
)
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _to_device,
    load_unified_cv_records,
)

FEATURE_NAMES_V3 = [
    # geom (12)
    "dx_mid", "y_rel", "z_mid", "n_x", "n_y", "n_z",
    "xi_hat", "log_c_loc", "tc_loc", "cos_lam_le", "kappa_H", "psi_crease",
    # phys (9)
    "asinh_cp", "u_e_out", "asinh_dcp_s1", "asinh_dcp_t2",
    "psi_sonic", "xi_stag_hat", "cp_rec", "asinh_stratford", "kappa_aniso",
    # global cond (3)
    "sin_alpha", "mach", "log_re_inf",
]


def _weighted_corr_and_vif(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, list[float]]:
    wn = w / max(float(w.sum()), 1e-30)
    mu = (wn[:, None] * x).sum(axis=0)
    xc = x - mu[None, :]
    var = (wn[:, None] * (xc * xc)).sum(axis=0)
    std = np.sqrt(np.maximum(var, 1e-12))
    xs = xc / std[None, :]
    corr = (xs * wn[:, None]).T @ xs
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    # Regularized inverse just in case of near-collinearity; report exact diagonal when cond ok.
    inv_c = np.linalg.pinv(corr, rcond=1e-10)
    vifs = [float(inv_c[i, i]) for i in range(corr.shape[0])]
    return corr, vifs


def _collect_feature_matrix(
    recs: list[dict],
    device: torch.device,
    *,
    max_cases: int = 2000,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    if max_cases > 0 and len(recs) > max_cases:
        idxs = np.linspace(0, len(recs) - 1, max_cases).astype(int).tolist()
        sub = [recs[i] for i in idxs]
    else:
        sub = recs
    loader = DataLoader(PrecomputedAeroDataset(sub), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
    xs, ws = [], []
    with torch.no_grad():
        for raw in loader:
            b = _to_device(raw, device)
            d = build_derived_features(
                b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v3"
            )
            valid = b["geom"].valid
            cond_exp = d.global_cond[:, None, :].expand(-1, d.geom_features.shape[1], -1)
            x_all = torch.cat((d.geom_features, d.phys_features, cond_exp), dim=-1)
            # Normalize per-case area weights so large-area geometries do not dominate statistics.
            a = b["geom"].areas * valid.float()
            an = a / a.sum(dim=1, keepdim=True).clamp_min(1e-12)
            # Subsample up to 256 faces per batch for compact memory footprint.
            xf = x_all[valid].cpu().numpy().astype(np.float64)
            wf = an[valid].cpu().numpy().astype(np.float64)
            if len(xf) > 8192:
                pick = np.linspace(0, len(xf) - 1, 8192).astype(int)
                xf, wf = xf[pick], wf[pick]
            xs.append(xf)
            ws.append(wf)
    return np.vstack(xs), np.concatenate(ws)


def _group_lasso_audit(
    recs: list[dict],
    device: torch.device,
    *,
    gammas: tuple[float, ...] = (0.0, 1e-4, 1e-3, 3e-3),
    epochs: int = 12,
    batch_size: int = 32,
) -> list[dict[str, object]]:
    """Zhang & Drela (2022) first-layer column-L2 Group-Lasso sparsity audit."""
    ds = PrecomputedAeroDataset(recs)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_cases)
    fit_loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
    sensors = VirtualSensorSuite()
    results: list[dict[str, object]] = []

    # Fit shared input normalizers once on train fold.
    in_sum = in_sq = p_sum = p_sq = None
    cnt = 0
    with torch.no_grad():
        for raw in fit_loader:
            b = _to_device(raw, device)
            d = build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v3")
            v = b["geom"].valid
            ce = d.global_cond[:, None, :].expand(-1, d.geom_features.shape[1], -1)
            xr = torch.cat((d.geom_features, d.phys_features, ce), dim=-1)[v].double()
            pr = d.phys_features[v].double()
            if in_sum is None:
                in_sum, in_sq, p_sum, p_sq = xr.sum(0), xr.square().sum(0), pr.sum(0), pr.square().sum(0)
            else:
                in_sum += xr.sum(0); in_sq += xr.square().sum(0)
                p_sum += pr.sum(0); p_sq += pr.square().sum(0)
            cnt += int(xr.shape[0])
    in_mean = (in_sum / max(cnt, 1)).float()
    in_std = torch.sqrt((in_sq / max(cnt, 1) - (in_sum / max(cnt, 1)).square()).clamp_min(1e-6)).float()
    p_mean = (p_sum / max(cnt, 1)).float()
    p_std = torch.sqrt((p_sq / max(cnt, 1) - (p_sum / max(cnt, 1)).square()).clamp_min(1e-6)).float()

    for g in gammas:
        torch.manual_seed(42)
        corr = AphynityCorrectionNet(backbone="hybrid_k3", width=48, heads=4, layers=2, slices=(12, 6), feature_version="v3").to(device)
        corr.in_mean.copy_(in_mean.to(device))
        corr.in_std.copy_(in_std.to(device))
        corr.phys_mean.copy_(p_mean.to(device))
        corr.phys_std.copy_(p_std.to(device))
        model = HybridAeroModel(corr).to(device)
        opt = torch.optim.AdamW(corr.parameters(), lr=2e-3, weight_decay=0.0)
        final_loss = 0.0
        for _ in range(epochs):
            tot_list = []
            for raw in loader:
                b = _to_device(raw, device)
                opt.zero_grad()
                out = model(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
                sens = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"])
                data_l = sum(v for k, v in sens["losses"].items() if sens["active"].get(k, False))
                h1 = surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"])["h1"]
                # First-layer column L2 norm per input feature channel.
                w0 = corr.preprocess[0].weight  # [2*W, D_in]
                gl = torch.sqrt((w0 * w0).sum(dim=0) + 1e-12).sum()
                loss = data_l + 0.05 * h1 + float(g) * gl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(corr.parameters(), 2.0)
                opt.step()
                tot_list.append(float(data_l.detach().cpu()))
            final_loss = float(np.mean(tot_list))
        with torch.no_grad():
            col_l2 = torch.linalg.vector_norm(corr.preprocess[0].weight, dim=0).cpu().numpy().tolist()
        results.append(
            {
                "gamma": float(g),
                "final_data_loss": final_loss,
                "col_l2": {name: round(val, 5) for name, val in zip(FEATURE_NAMES_V3, col_l2)},
            }
        )
        print(f"[group-lasso] gamma={g:.0e} data_loss={final_loss:.4f} min_col={min(col_l2):.4f} max_col={max(col_l2):.4f}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit features_v3 correlation, VIF, and Group-Lasso column norms.")
    parser.add_argument("--unified-manifest", type=str, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=2000)
    parser.add_argument("--group-lasso-epochs", type=int, default=12)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    loaded = load_unified_cv_records(Path(args.unified_manifest), cv_mode="one_fold_overfit", fold=args.fold)
    x_mat, w_vec = _collect_feature_matrix(loaded["train_recs"], dev, max_cases=args.max_cases)
    corr, vifs = _weighted_corr_and_vif(x_mat, w_vec)

    # Identify top off-diagonal correlations.
    d = len(FEATURE_NAMES_V3)
    pairs = []
    for i in range(d):
        for j in range(i + 1, d):
            pairs.append((abs(float(corr[i, j])), float(corr[i, j]), FEATURE_NAMES_V3[i], FEATURE_NAMES_V3[j]))
    pairs.sort(reverse=True)
    max_abs_r = pairs[0][0]
    max_vif = max(vifs)
    top_pairs = [{"r": round(r, 4), "abs_r": round(ar, 4), "f1": a, "f2": b} for ar, r, a, b in pairs[:15]]
    vif_map = {name: round(v, 3) for name, v in zip(FEATURE_NAMES_V3, vifs)}
    print(f"[orth-audit] max|r|={max_abs_r:.4f} ({pairs[0][2]} vs {pairs[0][3]}) | max_VIF={max_vif:.3f}", flush=True)
    for tp in top_pairs[:8]:
        print(f"  pair: {tp['f1']:16s} vs {tp['f2']:16s} r={tp['r']:+.4f}", flush=True)

    gl_res = []
    if args.group_lasso_epochs > 0:
        gl_res = _group_lasso_audit(loaded["train_recs"], dev, epochs=args.group_lasso_epochs)

    report = {
        "schema": "dpanel_p3_feature_orthogonality_v3",
        "feature_names": FEATURE_NAMES_V3,
        "n_samples_faces": int(len(x_mat)),
        "max_abs_r": float(max_abs_r),
        "max_vif": float(max_vif),
        "passed_r_lt_085": bool(max_abs_r < 0.85),
        "passed_vif_lt_8": bool(max_vif < 8.0),
        "top_pairs": top_pairs,
        "vif": vif_map,
        "group_lasso": gl_res,
    }
    (out_dir / "feature_orthogonality_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot correlation heatmap + VIF bar + Group-Lasso column norms.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1.35, 0.9, 1.0]})
    im = axes[0].imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[0].set_xticks(range(d))
    axes[0].set_xticklabels(FEATURE_NAMES_V3, rotation=90, fontsize=7)
    axes[0].set_yticks(range(d))
    axes[0].set_yticklabels(FEATURE_NAMES_V3, fontsize=7)
    axes[0].set_title(f"features_v3 Correlation (max|r|={max_abs_r:.3f})")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    y_pos = np.arange(d)
    axes[1].barh(y_pos, vifs, color=["#e53e3e" if v >= 8.0 else "#2b6cb0" for v in vifs])
    axes[1].axvline(8.0, color="r", linestyle="--", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(FEATURE_NAMES_V3, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("VIF")
    axes[1].set_title(f"Variance Inflation Factor (max={max_vif:.2f})")
    axes[1].grid(axis="x", alpha=0.25)

    if gl_res:
        for row in gl_res:
            vals = [row["col_l2"][n] for n in FEATURE_NAMES_V3]
            axes[2].plot(vals, y_pos, "-o", markersize=3, lw=1.2, label=f"gamma={row['gamma']:.0e}")
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(FEATURE_NAMES_V3, fontsize=7)
        axes[2].invert_yaxis()
        axes[2].set_xlabel("First-layer column L2 norm")
        axes[2].set_title("Zhang & Drela (2022) Group-Lasso Audit")
        axes[2].legend(fontsize=7)
        axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_feature_orthogonality_v3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
