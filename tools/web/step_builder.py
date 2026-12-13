"""Build wing.step and trailing_edge.json in a fresh interpreter.

gmsh.initialize() installs a SIGINT handler and therefore refuses to run in a
worker thread ("signal only works in main thread of the main interpreter"),
while the browser workbench builds inside an HTTP request thread.  So the CAD
step runs as its own process, which also keeps a gmsh crash away from the
server.  The child writes build.json; the parent only adds the display mesh.
"""
import argparse
import json
import math
import pathlib
import sys

from tools.web import geometry
from tools.web import params as params_module


def main(argv=None):
    parser = argparse.ArgumentParser(description="DPanel wing STEP builder")
    parser.add_argument("--params", required=True, help="JSON file of raw parameters")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--bodies", help="JSON list of fuselage parts (optional)")
    parser.add_argument("--wings", help="JSON list of lifting surfaces with optional origins")
    parser.add_argument("--count", type=int, default=41)
    args = parser.parse_args(argv)

    raw = json.loads(pathlib.Path(args.params).read_text(encoding="utf-8"))
    params, clamped = params_module.normalise(raw)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bodies = []
    if args.bodies:
        bodies = json.loads(pathlib.Path(args.bodies).read_text(encoding="utf-8")) or []
    wings = json.loads(pathlib.Path(args.wings).read_text(encoding="utf-8")) if args.wings else [
        dict(params=raw, origin=[0., 0., 0.])]
    mesh = dict(vertices=[], faces=[])
    groups, features, steps = [], [], []
    for i, wing in enumerate(wings):
        wing_params, clipped = params_module.normalise(wing["params"])
        clamped.extend(clipped)
        origin = [float(v) for v in wing["origin"]]
        if len(origin) != 3 or origin[1] != 0. or not all(math.isfinite(v) for v in origin):
            raise ValueError("Lifting surface placement requires finite x and z and y=0")
        wing.update(params=wing_params, origin=origin)
        name = "wing" if i == 0 else f"wing_{i}"
        steps.append(geometry.write_step(out / f"{name}.step", wing_params, args.count, origin))
        ref = params_module.reference(wing_params)
        points = [[a+b for a, b in zip(p, origin)] for p in geometry.trailing_edge_points(wing_params)]
        groups.append(dict(name=name, points=points, chord=ref["chord"], reference_area=ref["area"]))
        leading = [[a+b for a, b in zip(section["upper"][0], origin)]
                   for section in geometry.section_data(wing_params)]
        features.append(dict(name="leading_edge" if i == 0 else f"{name}_leading_edge",
                             points=leading, target_ratio=.5, radius_chords=.12))
        view = geometry.display_mesh(wing_params, count=args.count)
        offset = len(mesh["vertices"])
        mesh["vertices"].extend([[a+b for a, b in zip(p, origin)] for p in view["vertices"]])
        mesh["faces"].extend([[v+offset for v in face] for face in view["faces"]])
        if len(wings) == 1:
            mesh = dict(view, vertices=mesh["vertices"])
    info = dict(steps[0], volume=sum(step["volume"] for step in steps),
                sections=sum(step["sections"] for step in steps))
    body_info = geometry.write_body_step(out / "body.step", bodies) if bodies else None
    reference = params_module.reference(params)
    origin = wings[0]["origin"]
    reference["point"] = [a+b for a,b in zip(reference["point"], origin)]
    declaration = dict(points=groups[0]["points"], chord=reference["chord"],
                       reference_area=reference["area"], origin=origin)
    if len(groups) > 1:
        declaration["groups"] = groups
    (out / "trailing_edge.json").write_text(json.dumps(declaration), encoding="utf-8")
    features = dict(schema="dpanel.mesh_features.v1", units="m", features=features)
    (out / "mesh_features.json").write_text(json.dumps(features), encoding="utf-8")
    files = dict(step=str(out / "wing.step"),
                 trailing_edge=str(out / "trailing_edge.json"),
                 mesh_features=str(out / "mesh_features.json"))
    if body_info:
        files["body"] = str(out / "body.step")
    payload = dict(params=params, bodies=bodies, clamped=clamped,
                   reference=reference, wings=wings,
                   stations=(params["grass_sections"] if "grass_sections" in params
                             else params_module.full_stations(params)),
                   trailing_edge=groups[0]["points"],
                   step=info, body=body_info, files=files, mesh_features=features,
                   mesh=mesh)
    (out / "build.json").write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps(dict(volume=info["volume"], sections=info["sections"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
