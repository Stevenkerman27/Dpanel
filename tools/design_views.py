"""Orthographic inspection sheets drawn directly from the solver meshes."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .design_library import DESIGNS, PRESETS, design_mesh


LABELS = {
    "crm": ("类 CRM 客机", "共形机身、后掠主翼与平尾"),
    "bwb": ("翼身融合", "厚中心段与外翼连续放样"),
    "joined_wing": ("联翼", "前后翼在翼尖以短圆钝段相连"),
    "box_wing": ("箱翼", "上下翼由圆钝端板闭合"),
    "twin_tail": ("双垂尾", "独立平尾，两端上折为垂尾"),
    "downstream_body": ("下游钝体", "独立椭球，距平直尾迹 0.08 c"),
}
INK, MUTED, RIDGE = "#153446", "#526f7d", "#e05418"
VIEWS = {"轴测": (148., 30.), "俯视": (0., 90.), "后视": (0., 0.), "侧视": (90., 0.)}


def _draw(ax, mesh, view, detailed):
    a, b = np.deg2rad(VIEWS[view])
    right = np.array([np.sin(a), np.cos(a), 0.])
    up = np.array([-np.cos(a)*np.sin(b), np.sin(a)*np.sin(b), np.cos(b)])
    camera = np.array([right, up, np.cross(right, up)]).T
    projected = mesh.xyz @ camera
    tri = projected[mesh.faces]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    order = np.argsort(tri[:, :, 2].mean(1))
    order = order[normal[order, 2] > 1e-10]
    light = np.maximum(0., normal[order] @ [-.32, .64, .70])
    colors = np.array([.17, .37, .47])+light[:, None]*[.54, .50, .44]
    ax.add_collection(PolyCollection(tri[order, :, :2], facecolors=colors,
                                     edgecolors="#1c4356a0", linewidth=.32 if detailed else .22))
    for g in mesh.groups:
        ridge = g.wake_xyz[g.wake_attachment_nodes] @ camera
        width = 1.8 if detailed else 1.3
        if g.contact_pairs is None:
            ax.plot(*ridge[:, :2].T, color=RIDGE, lw=width)
        else:
            k = len(g.te_pairs)//2
            for side in (ridge[:k+1], ridge[-k-1:]):
                ax.plot(*side[:, :2].T, color=RIDGE, lw=width)
            ax.plot(*ridge[k:-k, :2].T, color="#962897", lw=width, linestyle="--")
    ax.set_aspect("equal")
    ax.margins(.05)
    ax.axis("off")


def _plate(models, out, n):
    detail = len(models) == 1
    height = 8 if detail else 14
    fig = Figure(figsize=(15, height), facecolor="#f8fafb")
    title = LABELS[next(iter(models))][0] if detail else "对称构型库"
    fig.text(.032, 1-.53/height, title, fontsize=22, color=INK, weight="bold")
    fig.text(.966, 1-.48/height, f"全展网格   /   {n}   /   橙线为后缘，紫色虚线为壁面连接（含遮挡段）",
             fontsize=12, color=RIDGE, ha="right")
    grid = fig.add_gridspec(2 if detail else len(models), 2 if detail else 4,
                            left=.035 if detail else .205, right=.974,
                            top=1-1.2/height, bottom=.04, hspace=.16, wspace=.05)
    for i, (name, mesh) in enumerate(models.items()):
        label, note = LABELS[name]
        meta = f"{len(mesh.faces)} 个三角面     /     {len(mesh.groups)} 张尾迹"
        if detail:
            fig.text(.034, .884, note+"     ·     "+meta, fontsize=12, color=MUTED)
        else:
            box = grid[i, 0].get_position(fig)
            y = (box.y0+box.y1)/2
            fig.text(.032, y+.024, label, fontsize=16, color=INK, weight="bold")
            fig.text(.032, y-.004, note, fontsize=10, color=MUTED)
            fig.text(.032, y-.032, meta, fontsize=10, color=MUTED)
            fig.add_artist(Line2D([.032, .968], [box.y1+.01]*2, color="#ccdbe2", lw=.75))
        for j, view in enumerate(VIEWS):
            slot = grid[j//2, j%2] if detail else grid[i, j]
            ax = fig.add_subplot(slot)
            _draw(ax, mesh, view, detail)
            if detail or i == 0:
                bounds = slot.get_position(fig)
                fig.text((bounds.x0+bounds.x1)/2, bounds.y1+(.003 if detail else .022),
                         view, color=INK, fontsize=12, ha="center")
    fig.savefig(out, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *DESIGNS], default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int)
    parser.add_argument("--config", choices=PRESETS, default="design")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    names = DESIGNS if args.case == "all" else [args.case]
    models = {name: design_mesh(name, n=args.n, config=args.config) for name in names}
    label = f"n = {args.n}" if args.n else args.config
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "DejaVu Sans"]
    with rc_context({"font.family": next(f for f in fonts if f in available)}):
        if len(models) > 1:
            _plate(models, args.out/"overview.png", label)
        for name, mesh in models.items():
            _plate({name: mesh}, args.out/f"{name}.png", label)


if __name__ == "__main__":
    main()
