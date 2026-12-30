"""Audit raw COCOANet tractions and symmetric reduction without admitting training labels."""
import argparse
import base64
import csv
import json
import time
import zlib
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
from pathlib import Path
import threading
from xml.etree import ElementTree as ET

import numpy as np

from panel.half_surface_mesh import clip_positive as _clip_positive
from panel.skin_mesh import clip_exterior


def _decode(elem):
    encoded = "".join(elem.text.split())
    blocks = int(np.frombuffer(base64.b64decode(encoded[:8]), "<u4", count=1)[0])
    split = ((blocks + 3) * 4 + 2) // 3 * 4
    header = np.frombuffer(base64.b64decode(encoded[:split]), "<u4")
    compressed = base64.b64decode(encoded[split:])
    parts = []
    pos = 0
    for size in header[3:].tolist():
        parts.append(zlib.decompress(compressed[pos:pos + size]))
        pos += size
    if pos != len(compressed) or len(header) != blocks + 3:
        raise ValueError("Unexpected compressed array layout")
    dtype = {"Float32": "<f4", "Float64": "<f8", "Int64": "<i8", "Int32": "<i4"}
    return np.frombuffer(b"".join(parts), dtype=dtype[elem.attrib["type"]])


def _read_vtp(path):
    xml = ET.parse(path).getroot()
    if (xml.get("byte_order"), xml.get("header_type"), xml.get("compressor")) != (
            "LittleEndian", "UInt32", "vtkZLibDataCompressor"):
        raise ValueError("Expected COCOANet VTK encoding")
    piece = xml.find("PolyData/Piece")
    def read(section, name):
        return _decode(piece.find(f"{section}/DataArray[@Name='{name}']"))
    if not (np.diff(read("Polys", "offsets"), prepend=0) == 3).all():
        raise ValueError("Non-triangle surface")
    xyz = read("Points", "Points").reshape(-1, 3).astype(float)
    tri = read("Polys", "connectivity").reshape(-1, 3)
    cp = read("PointData", "cp").astype(float)
    cf = np.column_stack([read("PointData", "cf_" + c) for c in "xyz"]).astype(float)
    return xyz, tri, cp, cf


def _loads(v):
    a, b, c = v[:, 0, :3], v[:, 1, :3], v[:, 2, :3]
    n = np.cross(b - a, c - a) * .5
    area = np.linalg.norm(n, axis=1)
    fields = v[:, :, 3:].mean(1)
    force = -n * fields[:, :1] + area[:, None] * fields[:, 1:]
    # Exact first moment for linear traction over a triangle.
    moment = np.cross((a + b + c) / 4., force).sum(0)
    for i in range(3):
        df = -n * v[:, i, 3:4] + area[:, None] * v[:, i, 4:]
        moment += np.cross(v[:, i, :3], df).sum(0) / 12.
    return force.sum(0), moment, float((n * a).sum() / 3), float(area.sum())


def _half_stl(path):
    """Positive-y input for the standard mesher; no force, case or flow metadata."""
    raw_tris = _stl_vertices(path).reshape(-1, 3, 3)
    pos_mask = raw_tris[:, :, 1].max(axis=1) > 0.0
    if not np.any(pos_mask):
        raise ValueError("No positive side of the surface")
    triangles = raw_tris[pos_mask].astype(np.float64) * 1.e-3
    xyz, faces = clip_exterior(triangles)
    if not len(faces) or (np.diff(np.sort(faces, axis=1), axis=1) == 0).any():
        raise ValueError("Degenerate clipped triangle")
    return xyz, faces


_STL_META_LOCK = threading.Lock()
_STL_META_CACHE: OrderedDict[tuple[str, int, int], tuple[str, np.ndarray, np.ndarray]] = OrderedDict()
_STL_META_MAX = 256


def stl_meta_cached(path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    """Return ``(sha256_hex, lower_m, upper_m)`` cached by ``(resolved_path, size, mtime_ns)``."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), int(st.st_size), int(st.st_mtime_ns))
    with _STL_META_LOCK:
        hit = _STL_META_CACHE.get(key)
        if hit is not None:
            _STL_META_CACHE.move_to_end(key)
            return hit[0], hit[1].copy(), hit[2].copy()
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    verts = _stl_vertices(p)
    lower = verts.min(axis=0).astype(np.float64) * 1.e-3
    upper = verts.max(axis=0).astype(np.float64) * 1.e-3
    with _STL_META_LOCK:
        _STL_META_CACHE[key] = (sha, lower, upper)
        _STL_META_CACHE.move_to_end(key)
        while len(_STL_META_CACHE) > _STL_META_MAX:
            _STL_META_CACHE.popitem(last=False)
    return sha, lower.copy(), upper.copy()


def _mesh_probe(path):
    from panel.universal_mesher import Geometry3D, _check_manifold_stats, mesh_geometry_universal

    report = {"case_id": path.parent.name[5:], "mesh_generated": False}
    try:
        xyz, faces = _half_stl(path)
        report["source_faces"] = len(faces)
        # Separate source defects from mesher limitations. Probe every readable input.
        report["source_stats"] = _check_manifold_stats(xyz, faces, allow_y0_boundary=True)
        a, b, c = xyz[faces].transpose(1, 0, 2)
        report["source_volume_m3"] = float(np.sum(a * np.cross(b-a, c-a)) / 6.)
        t0 = time.perf_counter()
        geometry = Geometry3D.from_surface(xyz, faces)
        x, f, meta = mesh_geometry_universal(geometry, half_model=True, return_meta=True)
        if (not len(f) or not np.isfinite(x).all() or x[:, 1].min() < -1.e-8
                or not meta.get("half_model")
                or not _check_manifold_stats(x, f, allow_y0_boundary=True)["watertight"]):
            raise ValueError("Invalid positive-y mesh")
        from panel.mesh_quality import compute_mesh_quality_metrics
        report.update(mesh_generated=True, panel_faces=len(f), seconds=time.perf_counter()-t0,
                      method=meta["method"], reduction=meta.get("reduction"),
                      rejected_passes=meta.get("rejected_passes", []), final_budget=meta.get("final_budget"),
                      area_ratio=meta.get("area_ratio"), volume_ratio=meta.get("volume_ratio"),
                      quality=compute_mesh_quality_metrics(x, f))
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def _stl_vertices(path):
    with path.open("rb") as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), "little")
    if not count or path.stat().st_size != 84 + count * 50:
        raise ValueError("Expected a binary STL with matching triangle count")
    return np.memmap(path, dtype=[("n", "<f4", 3), ("p", "<f4", (3, 3)), ("attr", "<u2")],
                     mode="r", offset=84)["p"].reshape(-1, 3)


def _audit(job):
    path, row = job
    folder = path.parents[3]
    name = folder.name[5:]
    report = {"path": str(path), "case_id": name, "training_approved": False,
              "run_id": row["run_id"] if row else None}
    try:
        if not row or not abs(float(row["alpha_deg"]) - float(path.parents[1].name[6:])) <= 1e-6:
            raise ValueError("No matching run and angle")
        if not np.isfinite([float(row[k]) for k in ("CL", "CD", "CMy", "velocity_magnitude_ms", "altitude_m")]).all():
            raise ValueError("Invalid catalog values")
        if float(row["beta_deg"]) != 0:
            raise ValueError("Nonzero sideslip")
        xyz, tri, cp, cf = _read_vtp(path)
        fields = np.column_stack((xyz, cp, cf))
        if (not np.isfinite(fields).all() or tri.min() < 0 or tri.max() >= len(xyz)
                or xyz[:, 1].min() >= 0 or xyz[:, 1].max() <= 0):
            raise ValueError("Invalid surface")
        # Full raw integration is a diagnostic only. No full-model export.
        raw = fields[tri]
        full, moment, volume, area = _loads(raw)
        if volume <= 0:
            raise ValueError("Inverted or zero signed volume")
        half, m_half, _, half_area = _loads(_clip_positive(raw))
        angle = np.radians(float(row["alpha_deg"]))
        rot = np.array([[-np.sin(angle), np.cos(angle)], [np.cos(angle), np.sin(angle)]])
        observed = np.array([float(row["CL"]), float(row["CD"])])
        force = rot @ full[[0, 2]]
        restored = rot @ (2 * half[[0, 2]])
        delta = (restored - force) / max(np.linalg.norm(force), 1e-12)
        # Scale-free angle consistency: do not infer S_ref from labels.
        residual = np.abs(force[0]*observed[1] - force[1]*observed[0])
        report.update(
            half_area_fraction=half_area / area, force_asymmetry=float(np.linalg.norm(delta)),
            force_direction_sine=float(residual / max(np.linalg.norm(observed)*np.linalg.norm(force), 1e-12)),
            moment_y_asymmetry=float(abs(m_half[1]*2 - moment[1]) / max(np.linalg.norm(force), 1e-12)),
            crosses_y0=int(np.count_nonzero((raw[:, :, 1].min(1)<0) & (raw[:, :, 1].max(1)>0))),
        )
        stl = folder / f"design_{name}.stl"
        if not stl.is_file():
            report["pending"] = "geometry"
            return report
        vertices = _stl_vertices(stl)
        lower = vertices.min(axis=0).astype(float) * 1e-3
        ext = vertices.max(axis=0).astype(float) * 1e-3 - lower
        scale = ext[0] / np.ptp(xyz[:, 0])
        offset = lower - scale * xyz.min(axis=0)
        report.update(extent_error=float(np.max(np.abs(np.ptp(xyz, axis=0) * scale / ext - 1))),
                      metres_per_unit=float(scale))
        s_file, c_file = folder / "reference_area_m2.txt", folder / "mac.txt"
        if not s_file.is_file() or not c_file.is_file():
            report["pending"] = "reference"
            return report
        s_ref, mac = float(s_file.read_text()), float(c_file.read_text())
        if not (np.isfinite([s_ref, mac]).all() and s_ref > 0 and mac > 0):
            raise ValueError("Invalid references")
        # Both origins are diagnostics. Never choose a reference by fitting a label.
        factor = scale**2 / s_ref
        for prefix, f, m, mult in (("full_", full, moment, 1.), ("", half, m_half, 2.)):
            cl, cd = mult * factor * (rot @ f[[0, 2]])
            cm = mult * factor * m[1] * scale / mac
            cm_stl = cm + mult * factor * np.cross(offset, f)[1] / mac
            report[prefix + "CL_error"] = float(cl - observed[0])
            report[prefix + "CD_error"] = float(cd - observed[1])
            report[prefix + "CMy_vtp_zero_error"] = float(cm - float(row["CMy"]))
            report[prefix + "CMy_stl_zero_error"] = float(cm_stl - float(row["CMy"]))
        report.update(raw_mac=mac, reference_area_m2=s_ref, pending="check_mac_units_origin_and_flow")
    except Exception as exc:
        report["error"] = str(exc)
    return report


def _summarize(rows, surfaces, meshes):
    """Reconcile independent audits with the catalog, including every failed attempt."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row)

    def key(r):
        return r["case_id"], r["run_id"]

    if not rows or len(set(map(key, rows))) != len(rows):
        raise ValueError("Empty or duplicate catalog")
    if Counter(map(key, rows)) != Counter(map(key, surfaces)):
        raise ValueError("Need one surface audit per catalog run")
    if Counter(m["case_id"] for m in meshes) != Counter(groups.keys()):
        raise ValueError("Need one mesh audit per catalog geometry")
    if any(r.get("training_approved") is not False for r in surfaces):
        raise ValueError("Expected diagnostic-only surface audits")

    pairs = Counter(total=0, same_speed=0, same_altitude=0, angle_only=0)
    for group in groups.values():
        for a, b in combinations(group, 2):
            same_speed = float(a["velocity_magnitude_ms"]) == float(b["velocity_magnitude_ms"])
            same_altitude = float(a["altitude_m"]) == float(b["altitude_m"])
            pairs["total"] += 1
            pairs["same_speed"] += int(same_speed)
            pairs["same_altitude"] += int(same_altitude)
            pairs["angle_only"] += int(same_speed and same_altitude and
                                       float(a["beta_deg"]) == float(b["beta_deg"]) and
                                       float(a["alpha_deg"]) != float(b["alpha_deg"]))

    metrics = [prefix + field + "_error" for prefix in ("full_", "")
               for field in ("CL", "CD", "CMy_stl_zero", "CMy_vtp_zero")]
    metrics.extend(["force_asymmetry", "extent_error"])
    measured = [r for r in surfaces if "error" not in r and
                all(k in r and np.isfinite(r[k]) for k in metrics)]
    stats = {}
    if measured:
        for k in metrics:
            values = np.abs([r[k] for r in measured])
            worst = measured[values.argmax()]
            stats[k] = dict(median=float(np.median(values)), p95=float(np.quantile(values, .95)),
                            maximum=float(values.max()), case_id=worst["case_id"], run_id=worst["run_id"])
    generated = {m["case_id"] for m in meshes if m["mesh_generated"] and "error" not in m}
    outliers = [r for r in measured if r["force_asymmetry"] > .01]
    angle_ranges = [[float(r["alpha_deg"]) for r in g] for g in groups.values()]
    return dict(
        catalog_runs=len(rows), geometries=len(groups), multi_run_geometries=sum(
            len(g) > 1 for g in groups.values()), pairs=dict(pairs),
        cross_zero_geometries=sum(min(a) < 0 < max(a) for a in angle_ranges),
        measured_runs=len(measured), incomplete_runs=len(rows) - len(measured),
        measured_geometries=len({r["case_id"] for r in measured}),
        absolute_diagnostics=stats, asymmetry_above_1pct=len(outliers),
        geometries_above_1pct=len({r["case_id"] for r in outliers}),
        full_drag_above_10_counts=sum(abs(r["full_CD_error"]) > .001 for r in measured),
        half_drag_above_10_counts=sum(abs(r["CD_error"]) > .001 for r in measured),
        clipped_geometries=sum("source_faces" in m for m in meshes),
        source_topology_checked=sum("source_stats" in m for m in meshes),
        source_topology_passed=sum(m.get("source_stats", {}).get("watertight", False)
                                   and m["source_volume_m3"] > 0 for m in meshes),
        generated_geometries=len(generated),
        measured_runs_with_mesh=sum(r["case_id"] in generated for r in measured),
        mesh_failures=dict(Counter(m.get("error", "unknown") for m in meshes
                                   if m["case_id"] not in generated)),
        training_approved=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--geometry-only", action="store_true", help="Probe the universal half mesher once per shape")
    modes.add_argument("--summarize", nargs=2, type=Path, metavar=("SURFACES", "MESHES"),
                       help="Reconcile complete JSONL audits against the CSV without re-reading raw fields")
    args = parser.parse_args()
    with (args.data / "dataset_samples.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    catalog = {(r["case_id"], r["run_id"]): r for r in rows}
    if not rows or len(catalog) != len(rows):
        raise ValueError("Empty catalog or duplicate run IDs")
    if args.summarize:
        if args.limit is not None or args.out.resolve() in {p.resolve() for p in args.summarize}:
            parser.error("Use full audit files and a separate summary output")

        def read(path):
            with path.open(encoding="utf8") as src:
                return [json.loads(line) for line in src]

        summary = _summarize(rows, *map(read, args.summarize))
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
        return
    if args.geometry_only:
        paths = [args.data / f"case_{name}" / f"design_{name}.stl"
                 for name in sorted({r["case_id"] for r in rows})][:args.limit]
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", encoding="utf8") as out:
            passed = 0
            for result in pool.map(_mesh_probe, paths):
                passed += int(result["mesh_generated"])
                print(json.dumps(result, allow_nan=False), file=out, flush=True)
        print(f"Generated {passed}/{len(paths)} positive-y meshes. No training admission.")
        return
    jobs = []
    for path in sorted(args.data.glob("case_*/results*/alpha_*/surfaces/surface_farfield_body.vtp"))[:args.limit]:
        key = (path.parents[3].name[5:], path.parents[2].name.removeprefix("results_"))
        if key[1] == "results":
            key = (key[0], "1")
        jobs.append((path, catalog.get(key)))
    if args.limit is None:
        ids = {(r["case_id"], r["run_id"]) for _, r in jobs if r is not None}
        if len(jobs) != len(catalog) or ids != catalog.keys():
            raise ValueError(f"Need one surface per catalog row: {len(ids)} matched, "
                             f"{len(jobs)} files, {len(catalog)} rows")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", encoding="utf8") as out:
        for result in pool.map(_audit, jobs):
            errors += int("error" in result or "CD_error" not in result)
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
    print(f"Inspected {len(jobs)} surface files / {len(rows)} catalog rows. No training admission.")
    if errors:
        raise SystemExit(f"Failed or missing inputs for {errors} surfaces, see {args.out}")


if __name__ == "__main__":
    main()
