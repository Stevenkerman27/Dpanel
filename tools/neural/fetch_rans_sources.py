"""Fetch compact RANS inputs only. No volumes, model pickles, or second cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

COCOA = "210068b62a4678a3bcfb9a87926bcec44e6416f9"
UAV = "171ffb6b73b51e9a3654b7870e253bf737b7335c"
REPO = "ShapeBench/COCOANet"
GIB = 1 << 30


def download(root: Path, proxy: str | None, workers: int, limit: int, reserve: int, surfaces: str):
    root.mkdir(parents=True, exist_ok=True)
    op = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy}) if proxy else urllib.request.ProxyHandler())
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{COCOA}?blobs=true"
    with op.open(url, timeout=45) as fh:
        meta = json.load(fh)
    if meta["sha"] != COCOA:
        raise ValueError("COCOANet revision mismatch")
    files = {}
    by_geometry = {}
    for item in meta["siblings"]:
        name = item["rfilename"]
        if not (name == "dataset_samples.csv" or re.fullmatch(
            r"case_\d+/(design_\d+\.stl|reference_area/(?:mac|reference_area_m2)\.txt|results(_\d+)?/alpha_[-+.0-9eE]+/surfaces/surface_farfield_body\.vtp)", name
        )):
            continue
        if name.endswith(".vtp"):
            by_geometry.setdefault(name.split("/")[0], []).append(name)
        files[name] = item
    selected = ["dataset_samples.csv"]
    for depth in range(max(map(len, by_geometry.values()))):
        for geo, names in by_geometry.items():
            if depth == 0:
                selected.extend(f"{geo}/reference_area/{field}" for field in ("mac.txt", "reference_area_m2.txt"))
                if surfaces != "references":
                    selected.append(f"{geo}/design_{geo.split('_')[1]}.stl")
            if surfaces != "references" and depth < len(names) and (surfaces == "all" or depth == 0):
                selected.append(names[depth])
    if len(by_geometry) != 401 or sum(map(len, by_geometry.values())) != 3513:
        raise ValueError("Unexpected geometry or surface count")
    tasks = []
    for kind in (() if surfaces == "references" else ("polars", "airfoils")):
        name = f"uav_aid_1000_wing_{kind}.csv"
        host = "media.githubusercontent.com/media" if kind == "airfoils" else "raw.githubusercontent.com"
        info = {"size": 57877149, "lfs": {"sha256": "9ddca87453361e02c255e21775d663decaf58d95536b9213aeebfbf61a43b76f"}} if kind == "airfoils" else None
        tasks.append((root / "uav_aid" / name, f"https://{host}/GiorgosEfrem/uav-aid/{UAV}/data/{name}", info))
    if surfaces == "references":
        selected = selected[1:]
    for name in selected:
        # The two top-level aliases in the source are absent for most cases.
        # Use the canonical remote paths and keep one local copy next to the STL.
        local = name.replace("/reference_area/", "/")
        tasks.append((root / "cocoanet" / local, f"https://huggingface.co/datasets/{REPO}/resolve/{COCOA}/{quote(name)}", files[name]))
    csv_cap = 128 << 20
    budget = sum(t[2]["size"] if t[2] else csv_cap for t in tasks)
    if budget > limit or shutil.disk_usage(root).free < reserve + budget:
        raise RuntimeError("Download exceeds budget or reserved free space")
    print(f"{len(tasks)} objects; capped at {budget:,} bytes; volume files excluded", flush=True)

    def fetch(task):
        path, uri, info = task
        path.parent.mkdir(parents=True, exist_ok=True)
        n = info["size"] if info else csv_cap
        lfs = info.get("lfs") if info else None

        def valid(p):
            if not info:
                with p.open(encoding="utf8") as f:
                    rows = csv.reader(f)
                    header = next(rows, [])
                    if "Wing_ID" not in header:
                        return False
                    k = header.index("Wing_ID")
                    ids = [r[k] for r in rows]
                    return len(set(ids)) == 1000 and len(ids) == 10438
            if p.stat().st_size != n:
                return False
            h = hashlib.sha256() if lfs else hashlib.sha1(f"blob {n}\0".encode())
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest() == (lfs["sha256"] if lfs else info["blobId"])

        tmp = path.with_suffix(path.suffix + ".part")
        if path.is_file():
            if valid(path):
                return path.stat().st_size
            raise ValueError(f"Existing file requires inspection: {path}")
        for attempt in range(5):
            if shutil.disk_usage(root).free < reserve + workers * csv_cap:
                raise RuntimeError("Reserve reached")
            try:
                with op.open(uri, timeout=50) as fh, tmp.open("wb") as dst:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        if dst.tell() + len(chunk) > n:
                            raise ValueError("Object exceeds size bound")
                        dst.write(chunk)
                if not valid(tmp):
                    raise ValueError("Integrity check failed")
                os.replace(tmp, path)
                return path.stat().st_size
            except (OSError, ValueError) as exc:
                tmp.unlink(missing_ok=True)
                if attempt == 4:
                    print(f"Failed {path}: {type(exc).__name__} {getattr(exc, 'code', '')}", flush=True)
                    return 0
                time.sleep(20 if getattr(exc, "code", 0) == 429 else 2 ** attempt)

    total = failures = 0
    for start in range(0, len(tasks), 24):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n in pool.map(fetch, tasks[start:start + 24]):
                total += n
                failures += int(n == 0)
        print(f"Checked {min(start + 24, len(tasks))}/{len(tasks)}; bytes={total}; failures={failures}", flush=True)
        if failures >= 8:
            raise RuntimeError("Repeated download failures; resume after checking connectivity")
    if failures:
        raise RuntimeError(f"{failures} missing objects; rerun to resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proxy")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--limit-gib", type=int, default=55)
    parser.add_argument("--reserve-gib", type=int, default=512)
    parser.add_argument("--surfaces", choices=["references", "first", "all"], default="all")
    args = parser.parse_args()
    download(args.out, args.proxy, args.workers, args.limit_gib * GIB, args.reserve_gib * GIB, args.surfaces)
