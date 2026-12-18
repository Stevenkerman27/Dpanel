"""Re-evaluate the P3 pilot checkpoints. Read-only inputs; never touches official test labels."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch

from panel.neural import (
    AphynityCorrectionNet, HybridAeroModel, PanelOutlet, PanelSurrogateNet, VirtualSensorSuite,
    face_neighbors_k3, integrate_surface_loads, surface_geometry_from_xyz,
)
from tools.neural.train_correction import PrecomputedAeroDataset, _collate_cases, _to_device

ROOT = Path(__file__).resolve().parents[2]
HEAD = ROOT / "models/rans_head/20261218_blendednet_overfit_28/v2_kirchhoff_armB_crease_h1/best.pt"
SURR = ROOT / "models/panel_surrogate/20261218_blendednet_vjp_overfit_16_k3/k3_vjp0p5/best.pt"
DATA = "data/blendednet/"
MESHES = DATA + "precomputed/vsp_meshes/train/"
PILOT = "runs/p3_overfit/{}/shards/train/shard_0000.pt"


def inputs(source):
    if source == "-":
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as tf:
            return {m.name: tf.extractfile(m).read() for m in tf if m.isfile()}
    root = Path(source)
    paths = [root / PILOT.format(name) for name in ("pre", "pre_vjp16_v2")]
    paths.append(root / DATA / "extracted/train/case_data.dat")
    paths.extend((root / MESHES).glob("geom_*.npz"))
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in paths}


def restore(device):
    head, sur = [torch.load(p, map_location="cpu", weights_only=True) for p in (HEAD, SURR)]
    corr = AphynityCorrectionNet(**head["model_config"])
    corr.load_state_dict(head["correction_head"])
    fp = PanelSurrogateNet(**sur["model_config"])
    fp.load_state_dict(sur["panel_surrogate"])
    model = HybridAeroModel(corr, panel_surrogate=fp)
    model.trust_monitor.load_state_dict(head["trust_monitor"])
    return model.to(device).eval().requires_grad_(False)


def stats(diff):
    d = diff.detach().double().cpu().abs() * torch.tensor([1., 1e4, 1.])
    return dict(n=len(d), mae=d.mean(0).tolist(), p95=d.quantile(.95, dim=0).tolist(),
                max=d.amax(0).tolist(), cd_gt25=int((d[:, 1] > 25).sum()))


def subsets(diff, masks):
    return {k: stats(diff[m]) for k, m in masks.items() if m.any()}


@torch.no_grad()
def replay(model, recs, vjp, dev):
    batch = PrecomputedAeroDataset(recs)
    b = _to_device(_collate_cases([batch[i] for i in range(len(batch))]), dev)
    g, a, t = b["geom"], b["alpha_deg"], b["targets"]
    args = (g, a, b["mach"], b["reynolds"])
    ex = model(*args, panel_outlet=b["outlet"])
    fa = model(*args)
    target = t["integral_loads"]
    panel = integrate_surface_loads(ex["cp_panel"], ex["cf_base"], g, a)
    pr = integrate_surface_loads(t["surface_cp"], t["surface_cf"], g, a)
    seen = {r["case_name"] for r in vjp}
    common = torch.tensor([r["case_name"] in seen for r in recs], device=dev)
    ok = torch.tensor([r["converged"] for r in recs], device=dev)
    masks = dict(all=torch.ones_like(ok), converged=ok, failed=~ok, high_alpha=a.abs() >= 12,
                 both_seen=common, only_head_seen=~common)
    report = dict(status=dict(Counter(r["free_wake_status"] for r in recs)),
                  high_alpha_converged=int((masks["high_alpha"] & ok).sum()),
                  mean_solve_s=float(np.mean([r["solve_seconds"] for r in recs])),
                  vjp_available=sum("load_grad_xyz" in r for r in vjp),
                  vjp_converged=sum(r["converged"] for r in vjp))
    for k, diff in dict(projection=pr["loads"]-target, base=panel["loads"]-target,
                        exact=ex["loads"]-target, fast=fa["loads"]-target,
                        swap=fa["loads"]-ex["loads"]).items():
        report[k] = subsets(diff, masks)
    for name, out in [("exact", ex), ("fast", fa)]:
        w = g.areas / g.areas.sum(1, keepdim=True)
        cp = ((out["cp"] - t["surface_cp"]).square() * w).sum(1).sqrt()
        report[name]["surface"] = dict(cp_rmse=float(cp.mean()),
            cp_seen=float(cp[common].mean()), shock=int(out["guards"]["shock_onset_warning"].sum()),
            ood=int(out["guards"]["ood_warning"].sum()))
    report["sensor_losses"] = {k: float(v) for k, v in VirtualSensorSuite().evaluate(
        ex["cp"], ex["cf"], g, a, t)["losses"].items()}
    cf_n = (t["surface_cf"] * g.normals).sum(-1)
    report["cf_rmse_floor"] = float(((cf_n.square() * w).sum(1) / 3).sqrt().mean())
    return report


def tensor_meshes(files, rows):
    meshes = {}
    for key in {r[1] for r in rows}:
        with np.load(io.BytesIO(files[MESHES + key + ".npz"])) as m:
            faces = torch.tensor(m["faces"], dtype=torch.long)
            meshes[key] = (torch.tensor(m["xyz"], dtype=torch.float64), faces, *face_neighbors_k3(faces))
    return meshes


def stack(meshes, rows, dev):
    data = [torch.stack(ts).to(dev) for ts in zip(*(meshes[r[1]] for r in rows))]
    data[0] = data[0].float()
    cond = torch.tensor([[float(r[i]) for i in (5, 4, 3, 8, 7, 9)] for r in rows], device=dev)
    return (*data, *cond[:, :3].unbind(1), cond[:, 3:])


def predict(model, data):
    xyz, faces, nbr, mask, alpha, mach, re, _ = data
    geom = surface_geometry_from_xyz(xyz, faces, neighbors=nbr, neighbor_mask=mask)
    return model(geom, alpha, mach, re)


@torch.no_grad()
def generalize(model, files, train, dev):
    table = files[DATA + "extracted/train/case_data.dat"].decode().splitlines()
    rows = [s.split() for s in table if s.strip() and not s.startswith("#")]
    counts = Counter((r[1], r[3], r[4]) for r in rows)
    held = [r for r in rows if r[1] not in train]
    meshes = tensor_meshes(files, held)
    result = []
    for i in range(0, len(held), 64):
        data = stack(meshes, held[i:i+64], dev)
        out = predict(model, data)
        guards = out["guards"]
        result.append(torch.column_stack((out["loads"]-data[-1], data[-4], data[-3],
                      guards["ood_warning"], guards["shock_onset_warning"], out["CD"])).cpu())
    tab = torch.cat(result)
    if not torch.isfinite(tab).all():
        raise RuntimeError("Nonfinite held-out predictions")
    attached = (tab[:, 3].abs() < 8) & (tab[:, 4] < .35)
    pass_guard = (tab[:, 5:7] == 0).all(1)
    groups = dict(all=torch.ones_like(attached), attached_proxy=attached, high_alpha=tab[:, 3].abs() >= 12,
                  guard_ok=pass_guard, attached_guard_ok=attached & pass_guard)
    report = dict(train_rows=len(rows), max_mach=max(float(r[4]) for r in rows),
                  max_same_geom_re_mach=max(counts.values()), unseen_geometries=len(meshes),
                  ood=int(tab[:, 5].sum()), shock=int(tab[:, 6].sum()),
                  negative_cd=int((tab[:, 7] < 0).sum()),
                  **subsets(tab[:, :3], groups))
    return report, meshes, held


def benchmark(model, meshes, held, dev):
    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    timings = {}
    for b in (1, 64):
        data = stack(meshes, held[:b], dev)
        x = data[0].requires_grad_(True)
        for vjp in (False, True):
            samples = []
            for _ in range(25):
                sync()
                t0 = time.perf_counter()
                with torch.set_grad_enabled(vjp):
                    out = predict(model, data)
                    if vjp:
                        grad, = torch.autograd.grad(out["loads"].sum(), x)
                sync()
                samples.append(1000 * (time.perf_counter() - t0))
            if vjp and not torch.isfinite(grad).all():
                raise RuntimeError("Nonfinite geometry VJP")
            timings[f"B{b}_{'vjp' if vjp else 'forward'}_ms"] = np.percentile(samples[5:], [50, 95]).tolist()
    return timings


def exact_sample(model, meshes, held, dev, count):
    from panel.neural import solve_exact_panel_outlet
    from tools.neural.blendednet_io import build_blendednet_panel_mesh

    selected = {}
    for r in held:
        if abs(float(r[5])) < 8 and float(r[4]) < .35:
            selected.setdefault(r[1], r)
    rows = list(selected.values())[:count]
    records = []
    for row in rows:
        xyz, f = meshes[row[1]][:2]
        a, m, re = map(float, (row[5], row[4], row[3]))
        data = stack(meshes, [row], dev)
        with torch.no_grad():
            fast = predict(model, data)
        t0 = time.perf_counter()
        mesh = build_blendednet_panel_mesh(xyz.double().numpy(), f.numpy())
        _, state, _, outlet = solve_exact_panel_outlet(
            mesh, a, mach=m, iterations=12, max_nfev=160, core_radius=.05,
            assembly_device=str(dev), solve_device=str(dev))
        with torch.no_grad():
            outlet = PanelOutlet(outlet.cp.to(data[0]), outlet.u_e.to(data[0]))
            g = surface_geometry_from_xyz(data[0], data[1], neighbors=data[2], neighbor_mask=data[3])
            exact = model(g, a, m, re, panel_outlet=outlet)
            base = integrate_surface_loads(outlet.cp, exact["cf_base"], g, a)
        errors = {k: (out["loads"]-data[-1])[0].cpu().tolist()
                  for k, out in (("fast", fast), ("exact", exact), ("base", base))}
        records.append(dict(case=row[0], geom=row[1], passed=state["converged"],
                            seconds=time.perf_counter()-t0, errors=errors,
                            exact_ood=bool(exact["guards"]["ood_warning"])))
    good = torch.tensor([r["passed"] for r in records])
    results = {k: subsets(torch.tensor([r["errors"][k] for r in records]),
                           dict(all=torch.ones_like(good), converged=good)) for k in ("fast", "exact", "base")}
    return dict(records=records, **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["pilot", "all"], default="all")
    parser.add_argument("--source", default="-", help="DPanel data checkout or - for tar stream")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--exact-sample", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    dev = torch.device(args.device)
    files = inputs(args.source)
    recs, vjp = [torch.load(io.BytesIO(files[PILOT.format(s)]), map_location="cpu", weights_only=True)
                 for s in ("pre", "pre_vjp16_v2")]
    assert (len(recs), len(vjp)) == (28, 16)
    model = restore(dev)
    report = dict(device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
                  torch_version=str(torch.__version__), order=["CL", "CD_counts", "CMy"],
                  weights={p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (HEAD, SURR)},
                  pilot=replay(model, recs, vjp, dev))
    if args.case == "all":
        train = {r["geom_name"] for r in recs + vjp}
        report["held"], meshes, held = generalize(model, files, train, dev)
        report["timing_p50_p95"] = benchmark(model, meshes, held, dev)
        report["cache"] = {}
        for key in sorted(train):
            x = np.load(io.BytesIO(files[MESHES + key + ".npz"]))["xyz"]
            old = next(r["xyz"] for r in recs if r["geom_name"] == key)
            report["cache"][key] = dict(matches_pilot=bool(torch.equal(torch.tensor(x).float(), old)))
        if args.exact_sample > 0:
            report["sample"] = exact_sample(model, meshes, held, dev, args.exact_sample)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out, report.get("held", {}).get("all"), report.get("timing_p50_p95"))


if __name__ == "__main__":
    main()
