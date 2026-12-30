"""Read-only previews of external datasets, independent of teacher shards."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from panel.neural import project_surface_rans_to_panel
from panel.universal_mesher import Geometry3D
from tools.neural import cocoanet_io as cocoa
from tools.neural.audit_cocoanet import _clip_positive, _loads, stl_meta_cached
from tools.neural.contour_preview_mesh import from_geometry, load_dataset_mesh, mesh_contour_skin


def _uav_airfoil_map(root: Path, cache: dict) -> dict[int, np.ndarray]:
    path = root / "uav_aid_1000_wing_airfoils.csv"
    sig = (path, path.stat().st_mtime_ns)
    hit = cache.get("uav_foils_map")
    if hit is not None and hit[0] == sig:
        return hit[1]
    raw: dict[int, dict[int, list[tuple[float, float]]]] = {}
    with path.open(newline="", encoding="utf8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            wid = int(row[0])
            aid = int(row[1])
            if aid not in (1, 2, 3):
                continue
            raw.setdefault(wid, {1: [], 2: [], 3: []})[aid].append((float(row[2]), float(row[3])))
    foil_map: dict[int, np.ndarray] = {}
    for wid, parts in raw.items():
        if all(len(parts[i]) == 401 for i in (1, 2, 3)):
            arr = np.asarray([parts[i] for i in (1, 2, 3)], dtype=np.float64)
            if np.isfinite(arr).all():
                foil_map[wid] = arr
    cache["uav_foils_map"] = (sig, foil_map)
    return foil_map


def _uav_span_stations(r: dict) -> np.ndarray:
    b1, b2 = float(r["b_1"]), float(r["b_2"])
    chord = np.array([float(r[f"c_{i}"]) for i in (1, 2, 3)], dtype=np.float64)
    s_full = float(r["FullPlanformSurface"])
    if not (b1 > 0.0 and b2 > 0.0 and np.all(chord > 0.0) and s_full > 0.0):
        raise ValueError("Non-positive UAV-AID planform dimensions")
    s_cum = (chord[0] + chord[1]) * b1 + (chord[1] + chord[2]) * (b2 - b1)
    s_seg = (chord[0] + chord[1]) * b1 + (chord[1] + chord[2]) * b2
    if b2 > b1 and np.isclose(s_cum, s_full, rtol=1e-3):
        return np.array([0.0, b1, b2], dtype=np.float64)
    if np.isclose(s_seg, s_full, rtol=1e-3):
        return np.array([0.0, b1, b1 + b2], dtype=np.float64)
    raise ValueError("Inconsistent UAV-AID span and planform surface")


def _catalog(root, dataset, cache=None):
    if dataset == "cocoanet":
        return [(f"cocoa_{r['case_id']}", cocoa.case_name(r), r)
                for r in cocoa.read_cocoanet_catalog(root) if float(r["beta_deg"]) == 0]
    foil_map = _uav_airfoil_map(root, cache if cache is not None else {})
    out = []
    with (root / "uav_aid_1000_wing_polars.csv").open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            wid = int(r["Wing_ID"])
            if wid not in foil_map:
                continue
            try:
                _uav_span_stations(r)
            except (KeyError, ValueError):
                continue
            out.append((f"uav_{wid}", f"uav_{wid}_a{r['AoA']}", r))
    return out


def _uav_geometry(root, r, cache):
    wid = int(r["Wing_ID"])
    foil_map = _uav_airfoil_map(root, cache)
    if wid not in foil_map:
        raise ValueError(f"Missing UAV-AID airfoil coordinates for Wing_ID={wid}")
    curves = foil_map[wid]
    y = _uav_span_stations(r)
    chord = np.array([float(r[f"c_{i}"]) for i in (1, 2, 3)], dtype=np.float64)

    def angles(name):
        return np.radians([float(r[f"{name}_{i}"]) for i in (1, 2)], dtype=np.float64)

    # Clean minor B-GAN upper/lower crossover before scaling & twisting.
    xu0, zu0 = curves[:, 200::-1, 0], curves[:, 200::-1, 1]
    xl0, zl0 = curves[:, 200:, 0], curves[:, 200:, 1]
    xm = np.clip(0.5 * (xu0 + xl0), 0.0, 1.0)
    zm = 0.5 * (zu0 + zl0)
    min_ht = 2.5e-4 * np.sin(np.pi * xm)
    ht = np.maximum(0.5 * (zu0 - zl0), min_ht)
    zu_c, zl_c = zm + ht, zm - ht
    zu_c[:, 0] = zl_c[:, 0] = zm[:, 0]
    zu_c[:, -1] = zl_c[:, -1] = zm[:, -1]

    # Reconstruct 3D stations using quarter-chord sweep and quarter-chord twist.
    xc4 = 0.25 * chord[0] + np.r_[0.0, np.cumsum(np.diff(y) * np.tan(angles("sweep")))]
    z0 = np.r_[0.0, np.cumsum(np.diff(y) * np.tan(angles("dihedral")))]
    theta = np.r_[0.0, angles("twist")][:, None]
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx_u = xu0 * chord[:, None] - 0.25 * chord[:, None]
    dz_u = zu_c * chord[:, None]
    dx_l = xl0 * chord[:, None] - 0.25 * chord[:, None]
    dz_l = zl_c * chord[:, None]
    xx_u = xc4[:, None] + dx_u * cos_t + dz_u * sin_t
    zz_u = z0[:, None] - dx_u * sin_t + dz_u * cos_t
    xx_l = xc4[:, None] + dx_l * cos_t + dz_l * sin_t
    zz_l = z0[:, None] - dx_l * sin_t + dz_l * cos_t
    return Geometry3D.from_sections(y, xx_u, zz_u, xx_l, zz_l)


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
    cocoa_mode = dataset == "cocoanet"
    rows = _catalog(root, dataset, cache=cache)
    choices = [(g, n, r) for g, n, r in rows if (not geom_name or g == geom_name)
               and (not case_name or n == case_name)]
    if not choices or (case_name and len(choices) != 1):
        raise ValueError(f"Unknown or ambiguous {dataset} case: {geom_name} / {case_name}")
    geom, name, row = rng.choice(choices)
    cocoa_bounds = None
    if cocoa_mode:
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
    else:
        area, chord = float(row["FullPlanformSurface"]), float(row["MAC"])
        wid = int(row["Wing_ID"])
        foil_map = _uav_airfoil_map(root, cache)
        geom_sig = {
            k: str(row.get(k, ""))
            for k in ("Wing_ID", "b_1", "b_2", "c_1", "c_2", "c_3", "sweep_1", "sweep_2",
                      "dihedral_1", "dihedral_2", "twist_1", "twist_2", "FullPlanformSurface")
        }
        h = hashlib.sha256(json.dumps(geom_sig, sort_keys=True).encode("utf-8"))
        if wid in foil_map:
            h.update(foil_map[wid].tobytes())
        src_key = h.hexdigest()[:16]
        xyz, faces = load_dataset_mesh(
            "uav_aid",
            f"uav_{wid}",
            src_key,
            lambda: from_geometry(_uav_geometry(root, row, cache)),
        )
    cases = []
    for g, n, r in rows:
        if g != geom:
            continue
        mach, re = (cocoa._flow(float(r["velocity_magnitude_ms"]), float(r["altitude_m"]), chord)
                    if cocoa_mode else (float(r["Ma"]), float(r["Re"])))
        cases.append(dict(case_name=n, geom_name=g, dataset=dataset, split_label="raw", fold=None,
                          alpha_deg=float(r["alpha_deg" if cocoa_mode else "AoA"]), mach=float(mach),
                          reynolds=float(re)))
    current = next(c for c in cases if c["case_name"] == name)
    if cocoa_mode:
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
    else:
        cm_raw = row.get("Cm_0", "")
        cm_val = float(cm_raw) if cm_raw not in ("", None) else float("nan")
        cm_opt = cm_val if np.isfinite(cm_val) else None
        cp, cf, loads = None, None, (float(row["CL"]), float(row["CD"]), cm_opt)
        flag = "收敛" if row["ConvergedAoAFlag"].lower() == "true" else "未收敛"
        note = f"近似重建 (c/4 后掠与扭转) · 原表{flag} · Cm₀ {row['Cm_0']} / Cm_c4 {row['Cm_c4']} (力矩参考根前缘原点)"
    return dict(dataset=dataset, geom_name=geom, case_name=name, split_label="raw",
                alpha_deg=current["alpha_deg"], mach=current["mach"], reynolds=current["reynolds"],
                xyz=xyz, faces=faces, ref_area=area, ref_chord=chord, ref_point=(0., 0., 0.),
                cp_proj=cp, cf_proj=cf, loads_true=loads, geom_cases=sorted(cases, key=lambda c: c["alpha_deg"]),
                export_mode=note)
