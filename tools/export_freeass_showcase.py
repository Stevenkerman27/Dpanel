"""Export 10 diverse read-only aircraft fixtures from freeAss into cases/freeass_showcase/.

Zero writes occur inside freeAss. Each exported JSON is 100% self-contained
(fuselage superellipse parameters, wing multi-section 18D Kulfan CST airfoils,
world frames, symmetry flags, attachment topology, propulsor metadata, and
reference area/chord/moment origin) so DPanel can mesh and solve any aircraft
with zero runtime import dependency on freeAss.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

# Enforce zero bytecode writes inside external read-only freeAss repository.
sys.dont_write_bytecode = True

import numpy as np
import torch

from tools.neural.freeass_sampler import (
    ALL_FREEASS_FAMILIES,
    compute_reference_geometry_from_components,
)

SHOWCASE_FAMILIES: tuple[str, ...] = ALL_FREEASS_FAMILIES


def _to_plain(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().to(torch.float64).numpy() if val.is_floating_point() else val.detach().cpu().numpy()
        return arr.tolist() if arr.ndim > 0 else arr.item()
    if isinstance(val, np.ndarray):
        return val.tolist() if val.ndim > 0 else val.item()
    if isinstance(val, (np.floating, np.integer)):
        return val.item()
    if isinstance(val, dict):
        return {str(k): _to_plain(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_plain(v) for v in val]
    return val


def _compute_reference_quantities(asm: dict[str, Any], scale_m: float) -> tuple[float, float, list[float]]:
    """Compute physical full-span horizontal reference area, MAC, and quarter-chord moment origin."""
    s_total = 0.0
    mac_num = 0.0
    x_num = 0.0
    z_num = 0.0
    for comp in asm["components"]:
        if int(comp["type"]) != 1:
            continue
        g = comp["geometry"]
        le = np.asarray(_to_plain(g["le_world"]), dtype=np.float64)
        ch = np.asarray(_to_plain(g["chord"]), dtype=np.float64)
        fr = np.asarray(_to_plain(g["frame_world"]), dtype=np.float64)
        sym = int(comp["sym"])
        if sym == 0:
            continue  # Skip center vertical fins from horizontal lifting area
        mult = 2.0 if sym == 1 else 1.0
        for i in range(len(ch) - 1):
            dy_horiz = abs(float(le[i + 1, 1] - le[i, 1]))
            # Skip near-vertical winglets/fins from reference planform area
            ds_seg = float(np.linalg.norm(le[i + 1] - le[i]))
            if ds_seg < 1e-8 or (dy_horiz / ds_seg) < 0.35:
                continue
            c0, c1 = float(ch[i]), float(ch[i + 1])
            ds_area = mult * 0.5 * (c0 + c1) * dy_horiz
            c_mac = (2.0 / 3.0) * (c0 * c0 + c0 * c1 + c1 * c1) / max(c0 + c1, 1e-9)
            x_mid = 0.5 * (float(le[i, 0]) + float(le[i + 1, 0])) + 0.25 * 0.5 * (c0 + c1)
            z_mid = 0.5 * (float(le[i, 2]) + float(le[i + 1, 2]))
            s_total += ds_area
            mac_num += ds_area * c_mac
            x_num += ds_area * x_mid
            z_num += ds_area * z_mid

    if s_total <= 1e-6:
        s_total = max(0.2 * scale_m * scale_m, 1e-3)
        c_ref = max(0.15 * scale_m, 1e-2)
        ref_pt = [0.25 * c_ref, 0.0, 0.0]
    else:
        c_ref = max(mac_num / s_total, 1e-3)
        ref_pt = [float(x_num / s_total), 0.0, float(z_num / s_total)]
    return float(s_total), float(c_ref), ref_pt


def _export_one(family: str, rec: dict[str, Any]) -> dict[str, Any]:
    asm = rec["assembly"]
    scale_m = float(_to_plain(rec["scale_m"]))
    comps: list[dict[str, Any]] = []
    n_fus = n_wing = n_prop = 0
    for c in asm["components"]:
        ct = int(c["type"])
        if ct == 0:
            n_fus += 1
        elif ct == 1:
            n_wing += 1
        elif ct == 2:
            n_prop += 1
        comps.append(
            {
                "slot": int(c["slot"]),
                "type": ct,
                "sym": int(c["sym"]),
                "parent": int(c["parent"]),
                "tip_parent": int(c["tip_parent"]),
                "prop_end": int(c.get("prop_end", 0)),
                "role": str(c.get("role", "component")),
                "geometry": _to_plain(c["geometry"]),
            }
        )
    s_ref, c_ref, ref_pt = compute_reference_geometry_from_components(comps, scale_m)
    return {
        "schema": "dpanel.freeass_aircraft.v1",
        "family": family,
        "source_seed": 20261223,
        "scale_m": scale_m,
        "reference_area": s_ref,
        "reference_chord": c_ref,
        "reference_point": ref_pt,
        "counts": {"fuselages": n_fus, "wings": n_wing, "propulsors": n_prop},
        "components": comps,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export read-only freeAss aircraft fixtures.")
    parser.add_argument("--freeass-root", type=str, default="D:/3D/Projects/freeAss")
    parser.add_argument("--out-dir", type=str, default=str(repo_root / "cases" / "freeass_showcase"))
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    freeass_root = Path(args.freeass_root)
    if not freeass_root.is_dir():
        raise FileNotFoundError(f"freeAss root not found: {freeass_root}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(freeass_root))
    import util  # type: ignore
    from data.assembly_teacher_dataset import sample_teacher_record  # type: ignore

    cfg = dict(util.ASSEMBLY_TEACHER_DATA_CONFIG)
    rng = random.Random(int(args.seed))
    index: list[dict[str, Any]] = []

    for i, fam in enumerate(SHOWCASE_FAMILIES):
        rec = sample_teacher_record(i, fam, "test", rng, cfg)
        payload = _export_one(fam, rec)
        payload["source_seed"] = int(args.seed)
        out_path = out_dir / f"{fam}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        index.append(
            {
                "family": fam,
                "file": out_path.name,
                "scale_m": round(payload["scale_m"], 4),
                "reference_area": round(payload["reference_area"], 4),
                "reference_chord": round(payload["reference_chord"], 4),
                "counts": payload["counts"],
            }
        )
        print(
            f"[export_freeass] {fam:26s} scale={payload['scale_m']:.2f}m "
            f"S={payload['reference_area']:.3f} c={payload['reference_chord']:.3f} "
            f"fus={payload['counts']['fuselages']} wing={payload['counts']['wings']} "
            f"prop={payload['counts']['propulsors']}"
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "dpanel.freeass_showcase_manifest.v1",
                "seed": int(args.seed),
                "source_project": str(freeass_root).replace("\\", "/"),
                "families": index,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[export_freeass] wrote {len(index)} fixtures to {out_dir}")


if __name__ == "__main__":
    main()
