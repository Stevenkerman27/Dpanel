"""Audit lift trends in committed fixed-wake RANS shards, including in-flight folds."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from tools.neural.precompute_engine import file_sha256, valid_panel_teacher, valid_teacher_vjp


def _records(root: Path, fold: str):
    merged = root / fold / "completed_cases.json"
    indexes = [merged] if merged.is_file() else sorted(root.glob(f"{fold}_w*/completed_cases.json"))
    fingerprints = set()
    for index in indexes:
        doc = json.loads(index.read_text(encoding="utf-8"))
        fingerprints.add(doc["fingerprint"])
        if len(fingerprints) != 1 or doc["config"]["wake_mode"] != "fixed":
            raise ValueError(f"Incompatible worker shard index: {index}")
        for shard in doc["shards"]:
            path = index.parent / shard["file"]
            if file_sha256(path) != shard["sha256"]:
                raise ValueError(f"Invalid shard checksum: {path}")
            yield from torch.load(path, map_location="cpu", weights_only=True)


def audit(root: Path, fold: int):
    plan = json.loads((root / "fold_plan.json").read_text(encoding="utf-8"))
    key = f"fold_{fold}"
    pending = set(plan["folds"][key])
    sources = defaultdict(Counter)
    labels = defaultdict(list)
    for name in pending:
        sources[plan["case_meta"][name]["dataset"]]["planned"] += 1
    for r in _records(root / "shards", key):
        name = r["case_name"]
        meta = plan["case_meta"][name]
        ds, geom = r["dataset"], r["geom_name"]
        if name not in pending or (meta["dataset"], meta["geom_name"], meta["fold"]) != (ds, geom, fold):
            raise ValueError(f"Repeated or misplaced case: {name}")
        pending.remove(name)
        counts = sources[ds]
        counts["written"] += 1
        if not valid_panel_teacher(r, "fixed"):
            counts["invalid_teacher"] += 1
            continue
        counts["teacher"] += 1
        counts["gradient"] += int(valid_teacher_vjp(r, "fixed"))
        if "loads_rans" not in r or not r["integral_mask"][0]:
            continue
        pair = float(r["loads_panel"][0]), float(r["loads_rans"][0])
        if not np.isfinite(pair).all():
            raise ValueError(f"Nonfinite lift: {name}")
        counts["paired_lift"] += 1
        powered = bool((r.get("meta") or {}).get("prop_active"))
        labels[ds, geom, powered].append((r["alpha_deg"], r["mach"], *pair))
    groups = []
    for (ds, geom, powered), rows in sorted(labels.items()):
        a, m, cp, cr = np.asarray(rows).T
        group = dict(dataset=ds, geometry=geom, powered=powered, paired_lift=len(rows),
                     mach_range=[float(m.min()), float(m.max())], alpha_range=[float(a.min()), float(a.max())],
                     cl_mae=float(np.abs(cp-cr).mean()), max_abs_error=float(np.abs(cp-cr).max()))
        # Observed trends, not partial derivatives: Mach, Re and power can vary.
        if np.ptp(a) > 0:
            centered = a-a.mean()
            slopes = centered @ np.stack((cp, cr), axis=1) / (centered @ centered)
            group.update(panel_trend_per_degree=float(slopes[0]), rans_trend_per_degree=float(slopes[1]))
        groups.append(group)
    return dict(fold=fold, by_dataset=dict(sorted(sources.items())), unwritten=sorted(pending),
                lift_by_geometry=sorted(groups, key=lambda g: -g["cl_mae"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Precompute root containing fold_plan.json")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.case, args.fold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["by_dataset"], indent=2))


if __name__ == "__main__":
    main()
