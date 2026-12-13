"""Compare residuals against remaining load drift on the same mesh."""
from dataclasses import replace

import numpy as np

from panel.p1_steady_free_wake import _wake_mesh
from .material_equilibrium import biplane, equilibrium


def sample(h):
    sheets = list(h["wakes"].values())

    def mean(key, power=2):
        return float(np.average([w[key]**power for w in sheets],
                                weights=[w["area"] for w in sheets])**(1/power))

    return dict(i=h["iteration"], CL=h["CL"], CD=h["CD_pressure"],
                raw=max(h["raw_map_residual"].values()),
                slip=mean("area_normal_slip_rms"), jump=mean("area_cp_jump_rms"),
                abs_slip=mean("area_mean_abs_slip", 1), abs_jump=mean("area_mean_abs_jump", 1),
                legacy_slip=max(w["normal_slip_rms"] for w in sheets),
                legacy_jump=max(w["wake_cp_jump_rms"] for w in sheets),
                valid=all(h["equilibrium_checks"][k] for k in ("inner", "contacts", "mobile")))


def tip_share(value):
    area = energy = tip_area = tip_energy = 0.
    for g in value["mesh"].groups:
        w = _wake_mesh(g)
        s = g.material_station
        tip = np.isin(s[g.wake_faces], [s.min(), s.max()]).any(axis=1)
        slip = np.einsum("ij,ij->i", w.normals, value["face_velocity"][g.name])
        e = w.areas*slip**2
        area += w.areas.sum()
        tip_area += w.areas[tip].sum()
        energy += e.sum()
        tip_energy += e[tip].sum()
    return dict(area_fraction=float(tip_area/area),
                slip_squared_fraction=float(tip_energy/energy) if energy else None)


def run(name, mesh, angles, steps=40):
    rows = []
    for alpha in angles:
        v = equilibrium(mesh, alpha, iterations=steps, geometry_tol=1e-6,
                        transport="edge", stop_at_map=True)
        trace = [sample(h) for h in v["history"]]
        end = trace[-1]
        failed = sorted({k for h in v["history"] for k in ("inner", "contacts", "mobile")
                         if not h["equilibrium_checks"][k]})
        rows.append(dict(alpha=alpha, status=v["status"], trace=trace, tip=tip_share(v),
                         failed=failed, last_guard=v["history"][-1].get(
                             "orientation_backtracking", {}).get("reason")))
        print(name, alpha, v["status"], end["i"], "map %.2g CL %.7f CD %.7f" %
              (end["raw"], end["CL"], end["CD"]), flush=True)
    return dict(name=name, panels=len(mesh.faces), rows=rows)


def flip_strip(mesh, *, outer):
    """Swap the diagonal of paired extruded triangles on mirrored strips."""
    groups = []
    for g in mesh.groups:
        faces = g.wake_faces.copy()
        s = g.material_station
        stations = np.unique(s)
        j = 0 if outer else len(stations)//2-1
        for pair in faces.reshape(-1, 2, 3):
            if s[pair].min() not in (stations[j], stations[-2-j]):
                continue
            # Recover oriented boundary a,b,c,d from either diagonal.
            a, b = pair[0, :2]
            c, d = pair[1, 1:]
            if pair[0, 2] == c:
                pair[:] = [[a, b, d], [b, c, d]]
            else:
                pair[:] = [[a, b, c], [a, c, d]]
        groups.append(replace(g, wake_faces=faces))
    return replace(mesh, groups=tuple(groups))


def residuals():
    from .concept_sweep import FREE_ANGLES, tapered_wing
    from panel.loft_mesh import PRESETS
    base = biplane(6, 8)
    angles = (4, 12, 20)
    dense = biplane(10, 8)
    return report([run("base", base, FREE_ANGLES),
            run("tip", flip_strip(base, outer=True), angles),
            run("inner", flip_strip(base, outer=False), angles),
            run("stream", biplane(6, 12), angles),
            run("taper10", tapered_wing(PRESETS["design"]), angles),
            run("dense", dense, (12, 20)),
            run("dense_tip", flip_strip(dense, outer=True), (12, 20)),
            run("dense_inner", flip_strip(dense, outer=False), (12, 20))])


def reference(row):
    trace = row["trace"]
    return (row["status"] == "completed" and trace[-1]["raw"] < 1e-6
            and all(x["valid"] for x in trace)
            and all(np.ptp([x[k] for x in trace[-3:]]) < 1e-5 for k in ("CL", "CD")))


def stops(row):
    """Evaluate only past and current observations when choosing a stop."""
    t = row["trace"]
    first = {}
    for i, x in enumerate(t):
        if not x["valid"]:
            break
        if i == 0:
            continue
        stable = i >= 3 and all(np.ptp([s[k] for s in t[i-3:i+1]]) < limit
                                for k, limit in (("CL", .001), ("CD", .0001)))
        mapped = x["raw"] < .002
        signals = dict(area=max(x["slip"], x["jump"]) < .01, map=mapped,
                       loads=stable, both=stable and mapped)
        for key, passed in signals.items():
            if passed:
                first.setdefault(key, i)
    return first


def report(results):
    from scipy.stats import spearmanr
    bases = {c["name"]: {r["alpha"]: r for r in c["rows"]} for c in results}
    for cfg in results:
        for row in cfg["rows"]:
            t = row["trace"]
            end = t[-1]
            row["reference"] = reference(row)
            row["first"] = stops(row)
            if not row["reference"]:
                continue
            row["drift"] = {
                gate: {k: max(abs(x[k]-t[i][k]) for x in t[i:]) for k in ("CL", "CD")}
                for gate, i in row["first"].items()}
            row["rank"] = {}
            for k in ("CL", "CD"):
                err = [abs(x[k]-end[k]) for x in t[1:-1]]
                row["rank"][k] = {
                    key: float(spearmanr([x[key] for x in t[1:-1]], err).statistic)
                    for key in ("raw", "slip", "jump", "abs_slip", "abs_jump",
                                "legacy_slip", "legacy_jump")}
            ref = bases["dense" if cfg["name"].startswith("dense") else "base"][row["alpha"]]
            if cfg["name"] in ("tip", "inner", "stream", "dense_tip", "dense_inner") and reference(ref):
                row["delta_base"] = {k: end[k]-ref["trace"][-1][k] for k in ("CL", "CD")}
    return results


def plot(row, out):
    import matplotlib.pyplot as plt

    if not row["reference"]:
        raise ValueError("No settled reference for this trajectory")
    t = row["trace"]
    with plt.rc_context({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
        fig.suptitle(f'双翼  {row["alpha"]}°   |   自由尾迹迭代', fontsize=15)
        left, right = axes
        left.set_title("全尾迹面积加权 RMS")
        right.set_title("相对同网格末步的绝对差")
        for key, name, load, color in (("slip", "法向滑移", "CL", "#006b78"),
                                       ("jump", "跨片压差", "CD", "#b34919")):
            left.plot([s[key] for s in t], ".-", color=color, label=name)
            right.semilogy([abs(s[load]-t[-1][load]) for s in t[:-1]], ".-",
                           color=color, label="升力 CL" if load == "CL" else "压力 CD")
        left.axhline(.01, lw=1, color="gray", linestyle=":")
        for ax in axes:
            if "both" in row["first"]:
                i = row["first"]["both"]
                ax.axvline(i, linestyle="--", color="#585875", label=f"联合判据：第 {i} 步")
            ax.set(xlabel="迭代步", xlim=(0, len(t)-1))
            ax.grid(axis="y", alpha=.2)
            ax.legend(frameon=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=155)
        plt.close(fig)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.case.read_text(encoding="utf-8"))["results"][0]
    plot(next(r for r in base["rows"] if r["alpha"] == args.alpha), args.out)
