"""Replay a frozen freeAss sweep and re-enter its own unmodified positive-y triangles."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from panel.universal_mesher import Geometry3D, freeass_spec_to_geometry3d, mesh_geometry_universal


def _mesh(geometry):
    xyz, faces, meta = mesh_geometry_universal(geometry, half_model=True, return_meta=True)
    if (not len(faces) or not np.isfinite(xyz).all() or xyz[:, 1].min() < -1.e-8
            or not meta["half_model"] or not meta["half_stats"]["watertight"]):
        raise ValueError("Invalid half surface")
    return xyz, faces


def _roundtrip(job):
    key, spec, expected = job
    row = dict(key=key, expected_faces=expected)
    if spec is None:
        from tools.neural.external_adapters import naca4_section
        y = np.linspace(0., 2., 81)
        geometry = Geometry3D.from_planform(y, np.zeros_like(y), np.ones_like(y), lambda u: naca4_section("0012", u))
    else:
        geometry = freeass_spec_to_geometry3d(spec)
    row["solids"] = len(geometry.bodies)
    try:
        xyz, faces = _mesh(geometry)
        row["native_faces"] = len(faces)
        # No STL conversion, rescaling, clipping, inferred components, or meshing hints.
        _, remeshed = _mesh(Geometry3D.from_surface(xyz, faces))
        row["surface_faces"] = len(remeshed)
    except ValueError as exc:
        row["error"] = str(exc)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    specs = json.loads(args.specs.read_text(encoding="utf8"))
    cases = json.loads(args.baseline.read_text(encoding="utf8"))["family_sweeps"]["cases"]
    jobs = {}
    for case in cases:
        key = f'{case["family"]}:{case["seed"]}'
        spec = specs[key]
        if (key in jobs or spec["sampler_source"] != case["sampler_source"]
                or spec["family"] != case["family"] or spec["source_seed"] != case["seed"]):
            raise ValueError(f"Duplicate or mismatched frozen spec: {key}")
        jobs[key] = (key, spec, case["n_faces"])
    if not jobs or args.workers < 2:
        parser.error("Provide a nonempty baseline and at least two workers")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        control, *rows = pool.map(_roundtrip, [("rectangular_wing", None, None), *jobs.values()])
    summary = dict(cases=len(rows), native=sum("native_faces" in r for r in rows),
                   matched_counts=sum(r.get("native_faces") == r["expected_faces"] for r in rows),
                   reentered=sum("surface_faces" in r for r in rows),
                   failures=Counter(r["error"] for r in rows if "error" in r))
    with args.out.open("x", encoding="utf8") as out:
        json.dump(dict(summary=summary, control=control, cases=rows), out, indent=2)
    print(summary, control)


if __name__ == "__main__":
    main()
