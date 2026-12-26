"""Build half-model fixed-wake targets from geometry families and shared flight anchors."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random

import torch

from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
from tools.neural.build_track1_cv5 import _write_unified_manifest
from tools.neural.freeass_sampler import ALL_FREEASS_FAMILIES, ARCHETYPE_FAMILIES, sample_freeass_aircraft_spec
from tools.neural.precompute_engine import TRAINING_WAKE_MODE, AeroCaseSpec, precompute_cases


POLICY = "freeass_balanced_sobol_v1"
SEED = 42
N_FOLDS = 5


def _digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def production_plan(batches):
    """Each block adds one aircraft of every family to each fold, never reshuffling a prefix."""
    if batches < 1:
        raise ValueError("Expected a positive cumulative batch budget")
    geometry, cases = {}, {}
    folds = {f"fold_{k}": [] for k in range(N_FOLDS)}
    # Independent streams avoid aliasing the Sobol sequence with alternating layouts.
    streams = [torch.quasirandom.SobolEngine(3, scramble=True, seed=SEED + i)
               for i in range(len(ARCHETYPE_FAMILIES))]
    seen = set()
    for block in range(batches):
        for i, family in enumerate(ARCHETYPE_FAMILIES):
            for fold, (u, v, w) in enumerate(streams[i].draw(N_FOLDS, dtype=torch.float64).tolist()):
                slot = block * N_FOLDS + fold
                seed = SEED + slot * len(ARCHETYPE_FAMILIES) + i
                shape = sample_freeass_aircraft_spec(family, seed=seed)
                if shape["sampler_source"] != "freeass_teacher_live" or shape["family"] != family:
                    raise RuntimeError("Generate the production plan with live freeAss; no template substitution")
                geom = shape["geom_id"]
                key = _digest([shape["scale_m"], shape["components"]])
                if geom in geometry or key in seen:
                    raise ValueError(f"Duplicate aircraft in production plan: {geom}")
                seen.add(key)
                geometry[geom] = shape
                # Constant-M slope and paired 4 degree Mach contrast. The remaining
                # angles broaden coverage without another matrix factorization.
                mach = .7 * u
                points = ((.25, -4.), (.25, 4.), (.25, 12.),
                          (mach, -10. + 14. * v), (mach, 4.), (mach, 4. + 16. * w))
                vjp_slot = (block + i + fold) % len(points)
                for j, (m, a) in enumerate(points):
                    name = f"{geom}_p{j}"
                    cases[name] = dict(dataset="synthetic_dpanel", geom_name=geom, geom_entity=geom,
                                       fold=fold, batch=block, alpha=a, mach=m, shape_gradient=j == vjp_slot)
                    folds[f"fold_{fold}"].append(name)
    return dict(schema=POLICY, n_folds=N_FOLDS, seed=SEED, batches=batches,
                wake_mode=TRAINING_WAKE_MODE, geometry=geometry, case_meta=cases, folds=folds)


def freeze_production_plan(path, batches=None):
    """A compute node only needs the frozen JSON. An extension must reproduce the entire old prefix."""
    old = None
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        checksum = old.pop("plan_sha256", None)
        if old.get("schema") != POLICY or checksum != _digest(old):
            raise ValueError("Wrong production policy or damaged plan; use a separate directory")
        if batches is None or batches == old["batches"]:
            return old
        if batches < old["batches"]:
            raise ValueError("Cannot shrink a frozen production plan")
    plan = production_plan(1 if batches is None else batches)
    if old is not None:
        for field in ("geometry", "case_meta"):
            if any(plan[field].get(k) != v for k, v in old[field].items()):
                raise ValueError("Existing geometry or flow changed; refusing to extend")
        for fold, names in old["folds"].items():
            if plan["folds"][fold][:len(names)] != names:
                raise ValueError("Existing fold changed; refusing to extend")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(plan, plan_sha256=_digest(plan)), allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return plan


def make_plan(families, per_family, alphas, machs, vjp_angles, seed):
    """Custom diagnostic grid only; keep the old CLI reproducible."""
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


def _produce_group(out, plan, fold, names, device):
    torch.set_num_threads(2)
    specs = []
    loaders = {}
    for name in names:
        case = plan["case_meta"][name]
        geom = case["geom_name"]
        shape = plan["geometry"][geom]
        if geom not in loaders:
            loaders[geom] = partial(_mesh, shape)
        specs.append(AeroCaseSpec(
            dataset=case["dataset"], split=f"fold_{fold}", case_name=name, geom_name=geom,
            mesh_loader=loaders[geom], alpha_deg=case["alpha"], mach=case["mach"], reynolds=2e6,
            ref_area=shape["reference_area"], ref_chord=shape["reference_chord"], ref_point=tuple(shape["reference_point"]),
            extra_meta=dict(geom_entity=geom, family=shape["family"], sampler=shape["sampler_source"]),
            shape_gradient_target=case["shape_gradient"],
        ))
    key = f"fold_{fold}"
    # Gmsh sessions are per process; no mesh or factorization sharing across worker boundaries.
    return precompute_cases(specs, out, key, dataset_config={"builder": plan["schema"], "fold": fold},
                            wake_mode=TRAINING_WAKE_MODE, compute_vjp=any(c["shape_gradient"] for c in plan["case_meta"].values()),
                            device=device, prefetch_workers=0, shard_size=24)


def _custom_plan(args, path):
    args.per_family = 5 if args.per_family is None else args.per_family
    args.families = args.families or ARCHETYPE_FAMILIES
    args.alphas = args.alphas or [-4., 0., 4., 8., 12.]
    args.machs = args.machs or [.15, .35, .55]
    args.vjp_angles = args.vjp_angles or []
    args.seed = SEED if args.seed is None else args.seed
    if (args.per_family < 1 or any(not 0 <= m <= .7 for m in args.machs)
            or any(not -90 < a < 90 for a in args.alphas) or not set(args.vjp_angles) <= set(args.alphas)):
        raise ValueError("Invalid diagnostic grid or gradient angles outside forward anchors")
    settings = dict(families=sorted(set(args.families)), per_family=args.per_family, alphas=sorted(set(args.alphas)),
                    machs=sorted(set(args.machs)), vjp_angles=sorted(set(args.vjp_angles)), seed=args.seed)
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("settings") != settings:
            raise ValueError("Changing the sample plan requires a new output directory")
        return plan
    plan = make_plan(**settings)
    plan["settings"] = settings
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    tmp.replace(path)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batches", type=int, help="Cumulative production budget; default: resume or one block")
    diagnostic = p.add_argument_group("Custom diagnostic grid (not production)")
    diagnostic.add_argument("--families", nargs="+", choices=ALL_FREEASS_FAMILIES)
    diagnostic.add_argument("--per-family", type=int)
    diagnostic.add_argument("--alphas", nargs="+", type=float)
    diagnostic.add_argument("--machs", nargs="+", type=float)
    diagnostic.add_argument("--vjp-angles", nargs="+", type=float)
    p.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    p.add_argument("--workers", type=int, default=4)
    diagnostic.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    custom = any(x is not None for x in (args.families, args.per_family, args.alphas, args.machs, args.vjp_angles, args.seed))
    if args.workers < 1 or (custom and args.batches is not None):
        p.error("Use positive workers and keep production batches separate from custom diagnostics")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fold_plan.json"
    plan = _custom_plan(args, path) if custom else freeze_production_plan(path, args.batches)
    print(f"[surrogate] {plan['schema']}: {len(plan['geometry'])} geometries, "
          f"{len(plan['case_meta'])} forward labels planned", flush=True)
    if args.plan_only:
        return
    # One writer per fold permits verified append and restart regardless of worker count.
    built = [k for k in dict.fromkeys(args.folds) if plan['folds'][f'fold_{k}']]
    if not built:
        p.error('No cases in the requested folds')
    with ProcessPoolExecutor(max_workers=min(args.workers, len(built)), mp_context=mp.get_context('spawn')) as pool:
        jobs = []
        for fold in built:
            names = plan['folds'][f'fold_{fold}']
            rows = {n: plan["case_meta"][n] for n in names}
            geoms = {r["geom_name"] for r in rows.values()}
            subset = dict(schema=plan["schema"], case_meta=rows,
                          geometry={g: plan["geometry"][g] for g in geoms})
            jobs.append(pool.submit(_produce_group, out, subset, fold, names, args.device))
        for job in jobs:
            job.result()
    _write_unified_manifest(out, plan, built_folds=built, seed=plan['seed'])


if __name__ == "__main__":
    main()
