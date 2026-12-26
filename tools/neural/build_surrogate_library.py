"""Build half-model fixed-wake targets from geometry families and shared flight anchors."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import random

import torch

from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
from tools.neural.build_track1_cv5 import _write_unified_manifest
from tools.neural.freeass_sampler import ALL_FREEASS_FAMILIES, sample_freeass_aircraft_spec
from tools.neural.precompute_engine import TRAINING_WAKE_MODE, AeroCaseSpec, merge_worker_splits, precompute_cases


def make_plan(families, per_family, alphas, machs, vjp_angles, seed):
    rng = random.Random(seed)
    geometry = {}
    cases = {}
    folds = {f"fold_{i}": [] for i in range(5)}
    for family_idx, family in enumerate(sorted(set(families))):
        for i in range(per_family):
            shape = sample_freeass_aircraft_spec(family, seed=rng.randrange(1, 2_147_483_646))
            geom = shape["geom_id"]
            if geom in geometry:
                raise ValueError(f"Duplicate generated geometry: {geom}")
            geometry[geom] = shape
            fold = (family_idx + i) % 5
            for j, mach in enumerate(sorted(set(machs))):
                for k, alpha in enumerate(sorted(set(alphas))):
                    name = f"{geom}_m{j}_a{k}"
                    cases[name] = dict(dataset="synthetic_dpanel", geom_name=geom, geom_entity=geom,
                                       fold=fold, alpha=alpha, mach=mach, shape_gradient=alpha in vjp_angles)
                    folds[f"fold_{fold}"].append(name)
    return dict(schema="dpanel_surrogate_sample_plan_v1", n_folds=5, seed=seed,
                wake_mode=TRAINING_WAKE_MODE, geometry=geometry, case_meta=cases, folds=folds)


def _mesh(shape):
    return mesh_geometry_universal(freeass_spec_to_geometry3d(shape), half_model=True, return_meta=True)


def _produce_group(out, plan, fold, names, rank, device):
    torch.set_num_threads(2)
    specs = []
    for name in names:
        case = plan["case_meta"][name]
        geom = case["geom_name"]
        shape = plan["geometry"][geom]
        specs.append(AeroCaseSpec(
            dataset=case["dataset"], split=f"fold_{fold}", case_name=name, geom_name=geom,
            mesh_loader=partial(_mesh, shape), alpha_deg=case["alpha"], mach=case["mach"], reynolds=2e6,
            ref_area=shape["reference_area"], ref_chord=shape["reference_chord"], ref_point=tuple(shape["reference_point"]),
            extra_meta=dict(geom_entity=geom, family=shape["family"], sampler=shape["sampler_source"]),
            shape_gradient_target=case["shape_gradient"],
        ))
    key = f"fold_{fold}" if rank is None else f"fold_{fold}_w{rank}"
    # Gmsh sessions are per process; no mesh or factorization sharing across worker boundaries.
    return precompute_cases(specs, out, key, dataset_config={"builder": plan["schema"], "fold": fold},
                            wake_mode=TRAINING_WAKE_MODE, compute_vjp=any(c["shape_gradient"] for c in plan["case_meta"].values()),
                            device=device, prefetch_workers=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--families", nargs="+", choices=ALL_FREEASS_FAMILIES,
                   default=[f for f in ALL_FREEASS_FAMILIES if f != "free_random"])
    p.add_argument("--per-family", type=int, default=5)
    p.add_argument("--alphas", nargs="+", type=float, default=[-4., 0., 4., 8., 12.])
    p.add_argument("--machs", nargs="+", type=float, default=[0.15, 0.35, 0.55])
    p.add_argument("--vjp-angles", nargs="+", type=float, default=[])
    p.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    if (args.per_family < 1 or args.workers < 1 or any(not 0 <= m <= .7 for m in args.machs)
            or any(not -90 < a < 90 for a in args.alphas) or not set(args.vjp_angles) <= set(args.alphas)):
        p.error("Invalid geometry/flow budget or gradient angles outside forward anchors")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fold_plan.json"
    settings = dict(families=sorted(set(args.families)), per_family=args.per_family, alphas=sorted(set(args.alphas)),
                    machs=sorted(set(args.machs)), vjp_angles=sorted(set(args.vjp_angles)), seed=args.seed)
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("settings") != settings:
            p.error("Changing the sample plan requires a new output directory")
    else:
        plan = make_plan(**settings)
        plan["settings"] = settings
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        tmp.replace(path)
    print(f"[surrogate] {len(plan['geometry'])} geometries, {len(plan['case_meta'])} forward labels planned", flush=True)
    if args.plan_only:
        return
    built = []
    for fold in dict.fromkeys(args.folds):
        names = plan["folds"][f"fold_{fold}"]
        if not names:
            continue
        geoms = dict.fromkeys(plan["case_meta"][n]["geom_name"] for n in names)
        nworkers = min(len(geoms), args.workers)
        if nworkers == 1:
            _produce_group(out, plan, fold, names, None, args.device)
        else:
            owner = {g: i % nworkers for i, g in enumerate(geoms)}
            groups = [[] for _ in range(nworkers)]
            for n in names:
                groups[owner[plan["case_meta"][n]["geom_name"]]].append(n)
            with ProcessPoolExecutor(max_workers=nworkers, mp_context=mp.get_context("spawn")) as pool:
                jobs = [pool.submit(_produce_group, out, plan, fold, group, i, args.device) for i, group in enumerate(groups)]
                for job in jobs:
                    job.result()
            merge_worker_splits(out, f"fold_{fold}", nworkers)
        built.append(fold)
    _write_unified_manifest(out, plan, built_folds=built, seed=args.seed)


if __name__ == "__main__":
    main()
