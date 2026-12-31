"""Read-only previews of raw external surface datasets (COCOANet), independent of teacher shards."""
from pathlib import Path

import numpy as np

from panel.neural import project_surface_rans_to_panel
from tools.neural import cocoanet_io as cocoa
from tools.neural.audit_cocoanet import _clip_positive, _loads, stl_meta_cached
from tools.neural.contour_preview_mesh import load_dataset_mesh, mesh_contour_skin


def _catalog(root, dataset, cache=None):
    del cache
    if dataset != "cocoanet":
        raise ValueError(f"Unsupported raw preview dataset: {dataset!r}")
    return [(f"cocoa_{r['case_id']}", cocoa.case_name(r), r)
            for r in cocoa.read_cocoanet_catalog(root) if float(r["beta_deg"]) == 0]


def _cocoa_field(folder, r, xyz, faces, area, chord, *, bounds_m=None):
    run = r["run_id"]
    results = folder / f"results_{run}"
    if run == "1" and not results.is_dir():
        results = folder / "results"
    paths = [p for p in results.glob("alpha_*/surfaces/surface_farfield_body.vtp")
             if abs(float(p.parents[1].name[6:])-float(r["alpha_deg"])) <= 1e-6]
    if len(paths) != 1:
        raise ValueError("COCOANet wall missing or ambiguous")
    if bounds_m is None:
        _, lo_m, hi_m = stl_meta_cached(folder / f"design_{r['case_id']}.stl")
    else:
        lo_m, hi_m = bounds_m
    wall = cocoa._load_wall(paths[0], lo_m, hi_m)
    raw = np.column_stack((wall["points"], wall["cp"], wall["cf"]))
    force, moment, _, _ = _loads(_clip_positive(raw[wall["faces"]]))
    a = np.radians(float(r["alpha_deg"]))
    cl, cd = 2/area * (np.array([[-np.sin(a), np.cos(a)], [np.cos(a), np.sin(a)]]) @ force[[0, 2]])
    cp, cf = project_surface_rans_to_panel(
        wall["face_centers"], wall["face_normals"], wall["face_areas"], wall["face_cp"], wall["face_cf"],
        xyz, faces, src_points=wall["points"], src_faces=wall["faces"], src_point_cp=wall["cp"],
        src_point_cf=wall["cf"], ref_point=(0., 0., 0.), preserve_loads=True)
    return cp, cf, (cl, cd, 2*moment[1]/(area*chord))


def sample(root: Path, dataset, rng, geom_name, case_name, cache):
    if dataset != "cocoanet":
        raise ValueError(f"Unsupported raw preview dataset: {dataset!r}")
    rows = _catalog(root, dataset, cache=cache)
    choices = [(g, n, r) for g, n, r in rows if (not geom_name or g == geom_name)
               and (not case_name or n == case_name)]
    if not choices or (case_name and len(choices) != 1):
        raise ValueError(f"Unknown or ambiguous {dataset} case: {geom_name} / {case_name}")
    geom, name, row = rng.choice(choices)
    folder = root / f"case_{row['case_id']}"
    stl = folder / f"design_{row['case_id']}.stl"
    area, chord = (float((folder / fn).read_text()) for fn in ("reference_area_m2.txt", "mac.txt"))
    stl_sha, lo_m, hi_m = stl_meta_cached(stl)
    cocoa_bounds = (lo_m, hi_m)
    xyz, faces = load_dataset_mesh(
        "cocoanet",
        geom, stl_sha,
        lambda: mesh_contour_skin(*cocoa._half_stl(stl)),
    )
    cases = []
    for g, n, r in rows:
        if g != geom:
            continue
        mach, re = cocoa._flow(float(r["velocity_magnitude_ms"]), float(r["altitude_m"]), chord)
        cases.append(dict(case_name=n, geom_name=g, dataset=dataset, split_label="raw", fold=None,
                          alpha_deg=float(r["alpha_deg"]), mach=float(mach), reynolds=float(re)))
    current = next(c for c in cases if c["case_name"] == name)
    cf_cache = cache.setdefault("cocoa_fields", {})
    cf_key = (str(folder), str(row["run_id"]), f"{float(row['alpha_deg']):.6f}", stl_sha)
    hit_cf = cf_cache.get(cf_key)
    if hit_cf is None:
        hit_cf = _cocoa_field(folder, row, xyz, faces, area, chord, bounds_m=cocoa_bounds)
        if len(cf_cache) >= 8:
            cf_cache.pop(next(iter(cf_cache)))
        cf_cache[cf_key] = hit_cf
    cp, cf, loads = hit_cf
    note = "原始 RANS 壁面 · 力矩参考 STL 原点"
    return dict(dataset=dataset, geom_name=geom, case_name=name, split_label="raw",
                alpha_deg=current["alpha_deg"], mach=current["mach"], reynolds=current["reynolds"],
                xyz=xyz, faces=faces, ref_area=area, ref_chord=chord, ref_point=(0., 0., 0.),
                cp_proj=cp, cf_proj=cf, loads_true=loads, geom_cases=sorted(cases, key=lambda c: c["alpha_deg"]),
                export_mode=note)
