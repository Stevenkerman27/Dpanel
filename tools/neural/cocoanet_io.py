"""Turn the existing COCOANet wall exports into positive-y training cases."""
from __future__ import annotations

from collections import defaultdict
import csv
from functools import partial
import json
import os
from pathlib import Path

import numpy as np

from panel.universal_mesher import mesh_exposed_skin
from tools.neural.audit_cocoanet import _half_stl, _read_vtp, _stl_vertices
from tools.neural.mesh_cache import (
    dataset_mesh_cache_dir,
    load_cached_mesh,
    save_cached_mesh_atomic,
)
from tools.neural.precompute_engine import AeroCaseSpec, file_sha256


def read_cocoanet_catalog(root):
    with (root / "dataset_samples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {(r["case_id"], r["run_id"]) for r in rows}
    if len(ids) != len(rows) or not rows or any(not all(x.isdecimal() for x in key) for key in ids):
        raise ValueError("Invalid or duplicate COCOANet run IDs")
    return rows


def case_name(row):
    return f"cocoa_{row['case_id']}_r{row['run_id']}"


def _flow(speed, altitude, chord):
    # COCOANet catalog provides speed and altitude; use ISA/Sutherland in the troposphere.
    if not (speed > 0 and -500 <= altitude <= 11_000 and chord > 0):
        raise ValueError("COCOANet flow outside the supported atmosphere")
    t = 288.15 - 0.0065 * altitude
    rho = 101325.0 * (t / 288.15)**5.25588 / (287.05287 * t)
    mu = 1.458e-6 * t**1.5 / (t + 110.4)
    return speed / np.sqrt(1.4 * 287.05287 * t), rho * speed * chord / mu


def _load_wall(path, lower, upper):
    xyz, faces, cp, cf = _read_vtp(path)
    if (faces.min() < 0 or faces.max() >= len(xyz) or len(cp) != len(xyz)
            or len(cf) != len(xyz) or not np.isfinite(xyz).all()
            or not np.isfinite(cp).all() or not np.isfinite(cf).all()):
        raise ValueError("Invalid COCOANet wall field")
    extent = upper - lower
    ratio = extent[0] / np.ptp(xyz[:, 0])
    offset = lower - ratio * xyz.min(0)
    if (not np.isfinite(ratio) or ratio <= 0 or
            np.max(np.abs(np.ptp(xyz, axis=0) * ratio - extent)) > 5e-5 * extent.max()
            or abs(offset[1]) > 5e-5 * extent.max()):
        raise ValueError("COCOANet field and geometry frames disagree")
    offset[1] = 0.0  # preserve the exact symmetry plane rather than align its rounding noise
    xyz = xyz * ratio + offset
    tri = xyz[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    if not (length > 0).all():
        raise ValueError("Degenerate COCOANet wall triangle")
    return dict(points=xyz, faces=faces, cp=cp, cf=cf, face_centers=tri.mean(1),
                face_normals=cross / length[:, None], face_areas=0.5*length,
                face_cp=cp[faces].mean(1), face_cf=cf[faces].mean(1))


def _mesh_job(job):
    geom, stl, cache, fp = job
    try:
        src_key = file_sha256(stl)
        if load_cached_mesh(cache, source_key=src_key, meshing_fp=fp) is None:
            points, faces = _half_stl(stl)
            x, f, meta = mesh_exposed_skin(points, faces, half_model=True, return_meta=True)
            save_cached_mesh_atomic(
                cache, x, f, source_key=src_key, meshing_fp=fp, components=meta["face_component_id"]
            )
        return geom, None
    except (OSError, ValueError, RuntimeError) as exc:
        return geom, repr(exc)


def _cached_mesh(path):
    with np.load(path, allow_pickle=False) as f:
        comp = f["components"] if "components" in f else f["face_component_id"]
        return f["xyz"], f["faces"], {"face_component_id": comp}


def build_cocoanet_specs(root, audit_path, names, fold, meshing_fp, *, pool=None):
    """Use independently integrated native wall loads, not the catalog's unknown moment origin."""
    wanted = [r for r in read_cocoanet_catalog(root) if case_name(r) in names]
    if not wanted:
        return [], []
    with audit_path.open(encoding="utf-8") as f:
        audits = {}
        for line in f:
            row = json.loads(line)
            key = row["case_id"], row["run_id"]
            if key in audits:
                raise ValueError(f"Duplicate COCOANet raw audit: {key}")
            audits[key] = row

    by_geom = defaultdict(list)
    for row in wanted:
        by_geom[row["case_id"]].append(row)
    stls = {g: root / f"case_{g}" / f"design_{g}.stl" for g in by_geom}
    cache_dir, eff_fp = dataset_mesh_cache_dir(root.parent, "cocoanet", meshing_fp=meshing_fp)
    caches = {g: cache_dir / f"{file_sha256(p)}.npz" for g, p in stls.items() if p.is_file()}
    jobs = list({caches[g]: (g, stls[g], caches[g], eff_fp) for g in caches}.values())
    mesh_errors = {caches[g]: error for g, error in (pool.map(_mesh_job, jobs) if pool else []) if error}
    failures, specs = [], []
    for geom, rows in by_geom.items():
        geom_name = f"cocoa_{geom}"
        folder = stls[geom].parent
        cache = caches.get(geom)
        if cache is None or not cache.is_file():
            failures.append(dict(dataset="cocoanet", geom_name=geom_name, orig_split="raw",
                                 error=mesh_errors.get(cache, "Missing COCOANet source or prepared mesh")))
            continue
        vertices = _stl_vertices(stls[geom])
        mesh_loader = partial(_cached_mesh, cache)
        lower, upper = vertices.min(0).astype(float)/1000, vertices.max(0).astype(float)/1000
        s_ref, mac = (float((folder / name).read_text()) for name in ("reference_area_m2.txt", "mac.txt"))
        for row in rows:
            name, run = case_name(row), row["run_id"]
            try:
                audit = audits.get((geom, run))
                if not audit or "error" in audit:
                    raise ValueError("No successful native wall audit")
                if not np.allclose([s_ref, mac], [audit["reference_area_m2"], audit["raw_mac"]]):
                    raise ValueError("Reference geometry has changed since raw wall audit")
                alpha = float(row["alpha_deg"])
                altitude = float(row["altitude_m"])
                mach, re = _flow(float(row["velocity_magnitude_ms"]), altitude, mac)
                if float(row["beta_deg"]) != 0 or not (0 <= mach <= 0.7):
                    raise ValueError("Not a symmetric subsonic training case")
                rel = Path(audit["path"])
                if (rel.parents[3].name != folder.name or
                        abs(float(rel.parents[1].name.removeprefix("alpha_")) - alpha) > 1e-6):
                    raise ValueError("Wall audit geometry or angle does not match the catalog")
                result = rel.parents[2].name
                if result != f"results_{run}" and not (run == "1" and result == "results"):
                    raise ValueError("Wall audit run does not match the catalog")
                wall = folder / result / rel.parents[1].name / "surfaces" / "surface_farfield_body.vtp"
                stat = wall.stat()
                labels = tuple(float(row[key]) + float(audit[key_d]) for key, key_d in
                               zip(("CL", "CD", "CMy"), ("CL_error", "CD_error", "CMy_stl_zero_error")))
                if not (np.isfinite([s_ref, mac, mach, re, *labels]).all() and s_ref > 0):
                    raise ValueError("Invalid COCOANet loads or references")
                specs.append(AeroCaseSpec(
                    dataset="cocoanet", split=fold, case_name=name, geom_name=geom_name,
                    alpha_deg=alpha, mach=float(mach), reynolds=float(re), alt_kft=altitude / 304.8,
                    ref_area=s_ref, ref_chord=mac, ref_point=(0.0, 0.0, 0.0), loads_rans=labels,
                    mesh_loader=mesh_loader, surface_loader=partial(_load_wall, wall, lower, upper),
                    surface_content_hash=f"{stat.st_size}:{stat.st_mtime_ns}",
                    extra_meta=dict(geom_entity=geom_name, raw_run=run, moment_origin="stl_origin_m",
                                    rans_load_source="native_positive_wall_integrated", flow_source="catalog_speed_altitude_isa",
                                    source_convergence="not_independently_verified",
                                    catalog_CD_error=audit["CD_error"], force_asymmetry=audit["force_asymmetry"]),
                ))
            except (OSError, ValueError, KeyError) as exc:
                failures.append(dict(dataset="cocoanet", geom_name=geom_name, orig_split="raw",
                                     case_name=name, error=repr(exc)))
    return specs, failures
