"""Plot training curves from ``metrics.json`` inside ``models/{panel_surrogate,rans_head}/<exp>``.

Follows the workspace artifact policy: training scripts save structured metrics JSON
only, while this module generates PNG figures strictly inside the corresponding
experiment folder under ``models/``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _collect_runs(exp_dir: Path) -> list[tuple[str, dict]]:
    direct = exp_dir / "metrics.json"
    if direct.exists():
        return [(exp_dir.name, json.loads(direct.read_text(encoding="utf-8")))]
    runs: list[tuple[str, dict]] = []
    for sub in sorted(exp_dir.iterdir()):
        mp = sub / "metrics.json"
        if sub.is_dir() and mp.exists():
            runs.append((sub.name, json.loads(mp.read_text(encoding="utf-8"))))
    if not runs:
        raise FileNotFoundError(f"No metrics.json found under {exp_dir}")
    return runs


def plot_experiment(exp_dir: Path, *, kind: str = "auto") -> Path:
    runs = _collect_runs(exp_dir)
    if kind == "auto":
        sample_val = runs[0][1]["history"][0]["val"]
        kind = "rans_head" if "CD_counts_mae" in sample_val else "panel_surrogate"

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    if kind == "rans_head":
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), constrained_layout=True)
        for name, data in runs:
            hist = data["history"]
            ep = [r["epoch"] for r in hist]
            axes[0].plot(ep, [r["val"]["CL_mae"] for r in hist], label=name, linewidth=1.9)
            axes[1].plot(ep, [r["val"]["CD_counts_mae"] for r in hist], label=name, linewidth=1.9)
            axes[2].plot(ep, [r["val"]["Cp_rmse"] for r in hist], label=name, linewidth=1.9)
        axes[0].set_ylabel("CL MAE")
        axes[0].set_title("Validation CL MAE")
        axes[1].set_ylabel("CD MAE (counts)")
        axes[1].set_title("Validation CD MAE")
        axes[2].set_ylabel("Surface Cp RMSE")
        axes[2].set_title("Validation Surface Cp RMSE")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.legend(fontsize=8.2)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), constrained_layout=True)
        for name, data in runs:
            hist = data["history"]
            ep = [r["epoch"] for r in hist]
            axes[0].plot(ep, [r["val"]["cp_rmse"] for r in hist], label=name, linewidth=1.9)
            axes[1].plot(ep, [r["val"]["CL_mae"] for r in hist], label=name, linewidth=1.9)
            if "vjp_cos_CL" in hist[0]["val"]:
                axes[2].plot(ep, [r["val"]["vjp_cos_CL"] for r in hist], label=f"{name} CL", linewidth=1.9)
                axes[2].plot(ep, [r["val"]["vjp_cos_CDp"] for r in hist], linestyle="--", label=f"{name} CDp", linewidth=1.6)
            else:
                axes[2].plot(ep, [r["val"]["u_e_rmse"] for r in hist], label=name, linewidth=1.9)
        axes[0].set_ylabel("Cp RMSE")
        axes[0].set_title("Validation Cp RMSE")
        axes[1].set_ylabel("Inviscid CL MAE")
        axes[1].set_title("Validation CL MAE")
        axes[2].set_ylabel("VJP Cosine / u_e RMSE")
        axes[2].set_title("Geometry Gradient Alignment")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.legend(fontsize=8.2)

    out_path = exp_dir / "training_curves.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render training curves strictly inside models/ experiment dir.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--kind", choices=("auto", "rans_head", "panel_surrogate"), default="auto")
    args = parser.parse_args()
    out = plot_experiment(Path(args.exp_dir), kind=args.kind)
    print(f"[plot_training] saved -> {out}")


if __name__ == "__main__":
    main()
