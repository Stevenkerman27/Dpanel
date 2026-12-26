"""Audit raw COCOANet tractions and symmetric reduction without admitting training labels."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import base64
import csv
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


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


def _clip_positive(vertices):
    """Clip triangles including every linear vertex field. Do not cap y=0."""
    y = vertices[:, :, 1]
    whole = (y.min(axis=1) >= 0) & (y.max(axis=1) > 0)
    parts = [vertices[whole]]
    crossing = vertices[(y.min(axis=1) < 0) & (y.max(axis=1) > 0)]
    for count in (1, 2):
        inside = crossing[:, :, 1] >= 0
        sel = crossing[inside.sum(1) == count]
        if not len(sel):
            continue
        # Rotate, preserving winding, so that a is the lone inside/outside node.
        start = ((sel[:, :, 1] >= 0) == (count == 1)).argmax(axis=1)
        a, b, c = (sel[np.arange(len(sel)), (start + i) % 3] for i in range(3))

        def cut(v):
            out = a + (v - a) * (a[:, 1] / (a[:, 1] - v[:, 1]))[:, None]
            out[:, 1] = 0.
            return out
        ab, ac = cut(b), cut(c)
        if count == 1:
            parts.append(np.stack((a, ab, ac), axis=1))
        else:
            parts.append(np.stack((ab, b, c), axis=1)[b[:, 1] > 0])
            parts.append(np.stack((ab, c, ac), axis=1)[c[:, 1] > 0])
    return np.concatenate(parts)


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


def _audit(job):
    path, row = job
    folder = path.parents[3]
    name = folder.name[5:]
    report = {"path": str(path), "case_id": name, "training_approved": False}
    try:
        if not row or abs(float(row["alpha_deg"]) - float(path.parents[1].name[6:])) > 1e-6:
            raise ValueError("No matching run and angle")
        if float(row["beta_deg"]) != 0:
            raise ValueError("Nonzero sideslip")
        report["run_id"] = row["run_id"]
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
        vertices = np.memmap(stl, dtype=[("n","<f4",3),("p","<f4",(3,3)),("attr","<u2")],
                             mode="r",offset=84)["p"].reshape(-1, 3)
        ext = np.ptp(vertices, axis=0).astype(float) * 1e-3
        scale = ext[0] / np.ptp(xyz[:, 0])
        report.update(extent_error=float(np.max(np.abs(np.ptp(xyz, axis=0) * scale / ext - 1))),
                      metres_per_unit=float(scale))
        s_file, c_file = folder / "reference_area_m2.txt", folder / "mac.txt"
        if not s_file.is_file() or not c_file.is_file():
            report["pending"] = "reference"
            return report
        s_ref, mac = float(s_file.read_text()), float(c_file.read_text())
        if not (np.isfinite([s_ref, mac]).all() and s_ref > 0 and mac > 0):
            raise ValueError("Invalid references")
        cl, cd = restored * scale**2 / s_ref
        report.update(CL_error=float(cl - observed[0]), CD_error=float(cd - observed[1]),
                      raw_mac=mac, pending="check_mac_units_origin_and_flow")
    except Exception as exc:
        report["error"] = str(exc)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    with (args.data / "dataset_samples.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    catalog = {(r["case_id"], r["run_id"]): r for r in rows}
    if len(catalog) != len(rows):
        raise ValueError("Duplicate run IDs in catalog")
    jobs = []
    for path in sorted(args.data.glob("case_*/results*/alpha_*/surfaces/surface_farfield_body.vtp"))[:args.limit]:
        key = (path.parents[3].name[5:], path.parents[2].name.removeprefix("results_"))
        if key[1] == "results":
            key = (key[0], "1")
        jobs.append((path, catalog.get(key)))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", encoding="utf8") as out:
        for result in pool.map(_audit, jobs):
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
    print(f"Inspected {len(jobs)} surface files / {len(rows)} catalog rows. No training admission.")


if __name__ == "__main__":
    main()
