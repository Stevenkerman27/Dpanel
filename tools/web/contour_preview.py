"""Isolated STEP tessellation and contour mesh for the workbench preview."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def step_skin(paths):
    import gmsh
    import numpy as np
    from panel.universal_mesher import _gmsh_isolated_model

    with _gmsh_isolated_model(gmsh, "preview_step"):
        occ = gmsh.model.occ
        solids = [ent for path in paths for ent in occ.importShapes(str(path.resolve())) if ent[0] == 3]
        if not solids:
            raise ValueError("STEP does not contain a closed solid")
        if len(solids) > 1:
            solids, _ = occ.fuse(solids[:1], solids[1:])
        bounds = np.array([occ.getBoundingBox(*ent) for ent in solids])
        lo, hi = bounds[:, :3].min(axis=0), bounds[:, 3:].max(axis=0)
        scale = float((hi-lo).max())
        cut_tol = 1e-7*scale
        lower = lo-scale
        upper = hi+scale
        box = occ.addBox(lower[0], 0., lower[2], upper[0]-lower[0], upper[1], upper[2]-lower[2])
        half, _ = occ.intersect(solids, [(3, box)])
        if not half:
            raise ValueError("STEP has no positive-y exterior")
        occ.synchronize()
        for key, value in (
            ("Mesh.MeshSizeFromPoints", 0), ("Mesh.MeshSizeExtendFromBoundary", 0),
            ("Mesh.MeshSizeFromCurvature", 40), ("Mesh.MeshSizeMin", scale/2800.),
            ("Mesh.MeshSizeMax", scale/77.), ("Mesh.Algorithm", 6),
        ):
            gmsh.option.setNumber(key, value)
        gmsh.model.mesh.generate(2)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        points = coords.reshape(-1, 3)[order]
        wall = []
        for dim, tag in gmsh.model.getBoundary(half, combined=True, oriented=False):
            if dim != 2:
                continue
            _, nodes = gmsh.model.mesh.getElementsByType(2, tag)
            faces = np.searchsorted(tags[order], nodes.reshape(-1, 3))
            if len(faces) and not np.all(np.abs(points[faces, 1]) <= cut_tol):
                wall.append(faces)
        if not wall:
            raise ValueError("No sampled exterior surfaces")
        points[np.abs(points[:, 1]) <= cut_tol, 1] = 0.
        return points, np.vstack(wall)


def main():
    from panel.contour_skin import mesh_contour_skin

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--target-faces", type=int, required=True)
    args = parser.parse_args()
    points, faces = mesh_contour_skin(*step_skin(args.step), target_faces=args.target_faces)
    args.out.write_text(json.dumps(dict(
        schema="dpanel.mesh_inspection.v1", geometry=args.name, method="gmsh_contour_metric",
        half_model=True, coordinates=points.tolist(), faces=faces.tolist(),
    ), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
