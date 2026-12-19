"""Small CPU counterexamples for P3. Inspect observations, not a golden failure count."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil

import torch

from panel.neural import (
    build_derived_features, build_panel_mesh, face_connected_components,
    integrate_surface_loads, solve_exact_panel_outlet,
)
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings
from tools.neural.precompute_engine import AeroCaseSpec, precompute_cases
from tools.neural.training_common import PrecomputedAeroDataset, _collate_cases, _load_shards


def compare_components(wing):
    mesh = combine_wings([wing, wing], origins=[(0, 0, 0), (2, 0, .5)])
    _, state, geom, outlet = solve_exact_panel_outlet(mesh, 4, mach=.2, wake_mode="fixed")
    comp = face_connected_components(geom.neighbors[0], geom.neighbor_mask[0])
    result = {"inner_success": bool(state["nonlinear"]["success"])}
    for name, g in (("bridge", geom), ("explicit_components", replace(geom, component_id=comp[None]))):
        d = build_derived_features(g, outlet, 4, .2, 2e6)
        loads = integrate_surface_loads(outlet.cp, d.cf_base, g, 4)
        result[name] = dict(rear_re_x_median=float(d.re_x[0, comp == 1].median()),
                            CD_friction_counts=float(loads["CD_friction"][0] * 1e4))
    return result


def check_records(wing, folder):
    sample = AeroCaseSpec("probe", "train", "c", "g", 18., .4, 2e6,
                          lambda: (wing.xyz, wing.faces), loads_rans=(0., 0., 0.))
    opts = dict(dataset_config={}, device="cpu", wake_mode="fixed", max_nfev=1)
    mesh = build_panel_mesh(wing.xyz, wing.faces)
    _, state, geom, outlet = solve_exact_panel_outlet(mesh, 18, mach=.4, wake_mode="fixed", max_nfev=1)
    precompute_cases([sample], folder, "train", **opts)
    shards = folder / "shards/train"
    result = dict(inner_success=bool(state["nonlinear"]["success"]),
                  pressure_rms=state["pressure_kutta_rms"],
                  activity=state["group_results"][0]["wake_activity"],
                  accepted=len(_load_shards(shards)))
    try:
        precompute_cases([replace(sample, alpha_deg=3.)], folder, "train", **opts)
        result["resumed_alpha"] = [r["alpha_deg"] for r in _load_shards(shards)]
    except (ValueError, RuntimeError) as exc:
        result["resume_rejected"] = str(exc)

    # Independent sparse-label fixture: no dense Cp or loads are available.
    rec = dict(geom_name="wing", case_name="tap", alpha_deg=18., mach=.4, reynolds=2e6,
               xyz=torch.tensor(mesh.xyz), faces=torch.tensor(mesh.faces),
               neighbors=geom.neighbors[0], neighbor_mask=geom.neighbor_mask[0],
               cp_panel=outlet.cp[0], u_e_panel=outlet.u_e[0],
               tap_face_idx=torch.tensor([[1]]), tap_weights=torch.ones(1, 1),
               tap_cp=torch.tensor([-.42]), tap_mask=torch.tensor([True]))
    ds = PrecomputedAeroDataset([rec])
    targets = _collate_cases([ds[0]])["targets"]
    result["active_after_collation"] = {k: int(v.sum()) for k, v in targets.items()
                                        if "mask" in k or k.startswith("has_")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    wing = make_wing(chord_panels=4, span_panels=4, span=4., wake_panels=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.out.parent / "synthetic_probe"
    scratch.mkdir(exist_ok=False)
    try:
        report = {"components": compare_components(wing), "records": check_records(wing, scratch)}
    finally:
        shutil.rmtree(scratch)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report)


if __name__ == "__main__":
    main()
