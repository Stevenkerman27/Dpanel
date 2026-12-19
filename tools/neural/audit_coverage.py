"""Replay frozen BlendedNet A/D1 on train-table validation and excluded geometries.

Read a trusted project tar stream from stdin, in memory. Never load official test.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from panel.neural import (
    AphynityCorrectionNet, DirectAeroNet, HybridAeroModel, PanelSurrogateNet,
    face_connected_components, face_neighbors_k3, surface_geometry_from_xyz,
)
from tools.neural.training_common import _geometry_split_hash


def read_inputs():
    checkpoints, hashes, meshes, status, table = {}, {}, {}, {}, {}
    fp = set()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            path = Path(entry.name)
            if 'test' in path.parts:
                raise ValueError('Train data only')
            raw = archive.extractfile(entry).read()
            if path.name == "best.pt":
                key = path.parent.name
                hashes[key] = hashlib.sha256(raw).hexdigest()
                checkpoints[key] = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            elif path.name == "case_data.dat":
                hashes[path.name] = hashlib.sha256(raw).hexdigest()
                for line in raw.decode().splitlines():
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    case, geom, _, re, mach, alpha, beta, cd, cl, cm = line.split()
                    if case in table or float(beta) != 0:
                        raise ValueError(case)
                    table[case] = (geom, float(alpha), float(mach), float(re), float(cl), float(cd), float(cm))
            elif path.suffix == ".npz":
                with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                    meshes[path.stem] = (z["xyz"], z["faces"])
            elif path.name.startswith("shard_") and path.suffix == ".pt":
                for rec in torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True):
                    case = rec["case_name"]
                    if case in status or rec["split"] != "train" or case not in table:
                        raise ValueError(case)
                    geom, a, m, re, *loads = table[case]
                    if ((geom, a, m, re) != tuple(rec[k] for k in ("geom_name", "alpha_deg", "mach", "reynolds"))
                            or not torch.equal(rec["loads_rans"], torch.tensor(loads))):
                        raise ValueError(f"Changed case: {case}")
                    fp.add(rec["fingerprint"])
                    ok = rec["converged"] and rec["has_panel_valid"] and rec["free_wake_status"] == "completed"
                    status[case] = ("L1" if ok else "failed", float(rec["loads_proj"][1]),
                                    float(rec["loads_vtk"][1]))
            elif path.name == "completed_cases.json":
                index = json.loads(raw)
            elif path.name == "locked_split_full_val100.json":
                split = json.loads(raw)
    if set(status) != set(index["completed"]) or fp != {index["fingerprint"]}:
        raise ValueError("Incomplete or inconsistent shard stream")
    hashes["precompute"] = index["fingerprint"]
    return checkpoints, hashes, meshes, status, table, split


def restore(ckpts, split, device):
    train, val = set(split["train_geoms"]), set(split["val_geoms"])
    key = _geometry_split_hash(list(train), list(val), [])
    if train & val or any(c["split_hash"] != key for c in ckpts.values()):
        raise ValueError("Inconsistent split")
    a, c, d = (ckpts[k] for k in ("route_a_direct_s42", "route_c_h1_020_s42", "route_d1_swap_s42"))
    if Path(d["correction_ckpt"]).parent.name != "route_c_h1_020_s42":
        raise ValueError("Wrong teacher")
    direct = DirectAeroNet(**a["model_config"])
    direct.load_state_dict(a["direct_net"])
    corr = AphynityCorrectionNet(**c["model_config"])
    corr.load_state_dict(c["correction_head"])
    surr = PanelSurrogateNet(**d["model_config"])
    surr.load_state_dict(d["panel_surrogate"])
    fast = HybridAeroModel(corr, panel_surrogate=surr)
    fast.trust_monitor.load_state_dict(c["trust_monitor"])
    fast.fast_trust_monitor.load_state_dict(d["fast_trust_monitor"])
    if not (direct.trust_monitor.fitted and fast.fast_trust_monitor.fitted):
        raise ValueError("Uncalibrated guards")
    return {"A": direct.eval().to(device), "D1": fast.eval().to(device)}, key


def summary(rows):
    if not rows:
        return {"n": 0}
    x = np.array(rows)
    return dict(n=len(x), CL=float(x[:, 0].mean()), CD_counts=float(x[:, 1].mean()),
                CD_p95=float(np.quantile(x[:, 1], .95)), CMy=float(x[:, 2].mean()),
                ood=int(x[:, 3].sum()), shock=int(x[:, 4].sum()),
                above25=int((x[:, 1] > 25).sum()),
                missed25=int(((x[:, 1] > 25) & (x[:, 3] == 0)).sum()))

@torch.no_grad()
def run(device):
    checkpoints, hashes, meshes, status, table, split = read_inputs()
    models, key = restore(checkpoints, split, device)
    train, val = set(split["train_geoms"]), set(split["val_geoms"])
    solved = {table[k][0] for k, s in status.items() if s[0] == "L1"}
    if train | val != solved:
        raise ValueError("This replay assumes the full split of all L1 geometries")
    cases = [k for k, r in table.items() if r[0] not in train]
    groups = {k: status.get(k, ("missing",))[0] if table[k][0] in val else "outside" for k in cases}
    result = dict(hashes=hashes, device=str(device), split_hash=key, train_rows=len(table),
                  counts=dict(Counter(groups.values())), shard_rows=len(status),
                  geometries_outside=len({r[0] for r in table.values()} - train - val),
                  best_epochs={n: c["best_epoch"] for n, c in checkpoints.items()},
                  teacher_val=checkpoints["route_c_h1_020_s42"]["val_metrics"])
    result["projection"] = {}
    for group in ["all", "high_alpha"]:
        subset = [k for k in cases if groups[k] == "L1" and (group == "all" or abs(table[k][1]) >= 12)]
        gaps = np.array([[abs(status[k][1] - status[k][2]), abs(status[k][1] - table[k][5])] for k in subset]) * 1e4
        result["projection"][group] = dict(n=len(subset), projected_vtk_max=float(gaps[:, 0].max()),
                                            projected_table_mae=float(gaps[:, 1].mean()),
                                            projected_table_p95=float(np.quantile(gaps[:, 1], .95)))
    predictions = {n: {} for n in models}
    missing = []
    for geom in sorted({table[k][0] for k in cases}):
        keys = [k for k in cases if table[k][0] == geom]
        if geom not in meshes:
            missing.extend(keys)
            continue
        xyz, faces = meshes[geom]
        nbr, mask = face_neighbors_k3(faces)
        comp = face_connected_components(nbr, mask)
        coords = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        g = surface_geometry_from_xyz(coords.expand(len(keys), -1, -1), torch.as_tensor(faces, dtype=torch.long, device=device),
                                      neighbors=nbr, neighbor_mask=mask, component_id=comp)
        x = torch.tensor([table[k][1:] for k in keys], dtype=torch.float32, device=device)
        for name, model in models.items():
            out = model(g, x[:, 0], x[:, 1], x[:, 2])
            err = (out["loads"] - x[:, 3:]).abs()
            err[:, 1] *= 1e4
            guard = out["guards"]
            rows = torch.column_stack((err, guard["ood_warning"], guard["shock_onset_warning"])).cpu().numpy()
            if not np.isfinite(rows).all():
                raise ValueError(f"Nonfinite: {name} {geom}")
            predictions[name].update(zip(keys, rows))
    result["missing_mesh"] = missing
    for name, pred in predictions.items():
        buckets = {s: [v for k, v in pred.items() if groups[k] == s] for s in set(groups.values())}
        buckets["val_all"] = [v for k, v in pred.items() if table[k][0] in val]
        buckets["val_high"] = [v for k, v in pred.items() if table[k][0] in val and abs(table[k][1]) >= 12]
        result[name] = {s: summary(rows) for s, rows in buckets.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["val"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print({k: v for k, v in result.items() if k not in ("teacher_val", "hashes")})


if __name__ == "__main__":
    main()
