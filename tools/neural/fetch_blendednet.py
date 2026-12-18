"""Resumable multi-threaded HTTP Range downloader for BlendedNet (Harvard Dataverse).

Supports two modes:
  1. ``--mode full``: Downloads the complete ``BlendedNet Dataset - Released.zip``
     (22.96 GiB, file ID 11905766) using concurrent HTTP Range workers with automatic
     S3 presigned-URL refresh and chunk-level resume, then optionally extracts.
  2. ``--mode range-subset``: Uses ``_zip_toc.json`` (local header offsets inside the
     remote ZIP) to directly pull a pilot subset (e.g. ``--split test`` or
     ``--max-geoms 50``) in minutes without waiting for the entire 23 GiB archive.

Usage on .58:
    HTTP_PROXY=http://192.168.3.43:7890 HTTPS_PROXY=http://192.168.3.43:7890 \
        python -m tools.neural.fetch_blendednet --out /mnt/sda/zyx/Dpanel/data/blendednet \
        --mode full --workers 16 --extract
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import struct
import threading
import time
import urllib.request
import zipfile
import zlib

DATAVERSE_FILE_ID = "11905766"
DATAVERSE_URL = f"https://dataverse.harvard.edu/api/access/datafile/{DATAVERSE_FILE_ID}"
EXPECTED_ZIP_BYTES = 24_657_626_421
USER_AGENT = "curl/8.5.0"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_s3_url(proxy: str | None = None, *, timeout: float = 30.0) -> str:
    """Resolve the current S3 presigned URL from Harvard Dataverse (must use curl UA)."""
    handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(DATAVERSE_URL, headers={"User-Agent": USER_AGENT})
    try:
        resp = opener.open(req, timeout=timeout)
        return resp.geturl()
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            loc = exc.headers.get("Location")
            if loc:
                return loc
        raise


class _SignedUrlManager:
    """Thread-safe holder that refreshes the S3 redirect URL periodically or on 403."""

    def __init__(self, proxy: str | None, refresh_seconds: float = 900.0) -> None:
        self.proxy = proxy
        self.refresh_seconds = float(refresh_seconds)
        self._lock = threading.Lock()
        self._url = ""
        self._ts = 0.0

    def get(self, force_refresh: bool = False) -> str:
        now = time.monotonic()
        with self._lock:
            if force_refresh or not self._url or (now - self._ts) > self.refresh_seconds:
                self._url = resolve_s3_url(self.proxy)
                self._ts = time.monotonic()
            return self._url


def _fetch_range(
    url_mgr: _SignedUrlManager,
    start: int,
    end: int,
    *,
    proxy: str | None = None,
    retries: int = 8,
    timeout: float = 90.0,
) -> bytes:
    """Download inclusive byte range ``[start, end]`` with retries & S3 URL refresh."""
    expected = end - start + 1
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    opener = urllib.request.build_opener(*handlers)
    force_refresh = False
    last_err: Exception | None = None

    for attempt in range(retries):
        try:
            url = url_mgr.get(force_refresh=force_refresh)
            force_refresh = False
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
            )
            with opener.open(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) == expected:
                return data
            last_err = IOError(f"Short range read: got {len(data)}, expected {expected}")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (400, 403):
                force_refresh = True
        except Exception as exc:
            last_err = exc
        time.sleep(min(2.0 ** attempt, 30.0))

    raise RuntimeError(f"Failed to download range {start}-{end} after {retries} retries: {last_err}")


def download_full_zip(
    out_dir: Path,
    *,
    proxy: str | None,
    workers: int = 16,
    chunk_mb: int = 32,
    extract: bool = False,
) -> Path:
    """Download the full 22.96 GiB ZIP with chunk-level resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "BlendedNet_Released.zip"
    state_path = out_dir / "BlendedNet_Released.zip.progress.json"

    chunk_bytes = int(chunk_mb) * 1024 * 1024
    total_bytes = EXPECTED_ZIP_BYTES
    n_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes

    completed: set[int] = set()
    if state_path.exists():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        if saved.get("chunk_bytes") == chunk_bytes and saved.get("total_bytes") == total_bytes:
            completed = set(int(i) for i in saved.get("completed", []))

    if not zip_path.exists() or zip_path.stat().st_size != total_bytes:
        with open(zip_path, "wb" if not zip_path.exists() else "r+b") as f:
            f.truncate(total_bytes)

    pending = [i for i in range(n_chunks) if i not in completed]
    print(
        f"[BlendedNet full] total={total_bytes/1e9:.2f} GB, chunks={n_chunks} ({chunk_mb} MiB), "
        f"already_done={len(completed)}, remaining={len(pending)}, workers={workers}",
        flush=True,
    )

    if pending:
        url_mgr = _SignedUrlManager(proxy)
        write_lock = threading.Lock()
        t_start = time.monotonic()
        bytes_this_run = 0

        def _worker(chunk_idx: int) -> tuple[int, int]:
            start = chunk_idx * chunk_bytes
            end = min(start + chunk_bytes - 1, total_bytes - 1)
            buf = _fetch_range(url_mgr, start, end, proxy=proxy)
            with write_lock:
                with open(zip_path, "r+b") as f:
                    f.seek(start)
                    f.write(buf)
                completed.add(chunk_idx)
                tmp = state_path.with_suffix(".json.tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "total_bytes": total_bytes,
                            "chunk_bytes": chunk_bytes,
                            "n_chunks": n_chunks,
                            "completed": sorted(completed),
                        }
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp, state_path)
            return chunk_idx, len(buf)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, idx) for idx in pending]
            done_since_log = 0
            for fut in as_completed(futures):
                _, sz = fut.result()
                bytes_this_run += sz
                done_since_log += 1
                if done_since_log >= 4 or len(completed) == n_chunks:
                    done_since_log = 0
                    elapsed = max(time.monotonic() - t_start, 1e-3)
                    rate_mbs = bytes_this_run / (1024 * 1024) / elapsed
                    rem_bytes = (n_chunks - len(completed)) * chunk_bytes
                    eta_min = (rem_bytes / (1024 * 1024)) / max(rate_mbs, 1e-6) / 60.0
                    pct = 100.0 * len(completed) / n_chunks
                    print(
                        f"[BlendedNet full] {len(completed)}/{n_chunks} ({pct:.1f}%) | "
                        f"{rate_mbs:.2f} MiB/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

    # Verify ZIP central directory integrity.
    with zipfile.ZipFile(zip_path, "r") as zf:
        n_entries = len(zf.namelist())
    print(f"[BlendedNet full] Verified ZIP integrity: {n_entries} entries", flush=True)

    if extract:
        dest = out_dir / "extracted"
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[BlendedNet full] Extracting to {dest} (resumable, upstream-CRC tolerant) ...", flush=True)
        extracted = 0
        skipped = 0
        bad_entries: list[dict] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            for idx, info in enumerate(infos):
                if info.is_dir():
                    (dest / info.filename).mkdir(parents=True, exist_ok=True)
                    continue
                target = dest / info.filename
                if target.exists() and target.stat().st_size == info.file_size:
                    skipped += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".tmp")
                try:
                    with zf.open(info, "r") as src, open(tmp, "wb") as dst:
                        while buf := src.read(1024 * 1024):
                            dst.write(buf)
                    os.replace(tmp, target)
                    extracted += 1
                except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
                    if tmp.exists():
                        tmp.unlink()
                    bad_entries.append({"name": info.filename, "offset": info.header_offset, "error": str(exc)})
                    print(f"[BlendedNet full] WARN skipped corrupted ZIP entry {info.filename}: {exc}", flush=True)
                if (idx + 1) % 2000 == 0 or idx + 1 == len(infos):
                    print(
                        f"[BlendedNet full] extract {idx + 1}/{len(infos)} | extracted={extracted} "
                        f"skipped={skipped} bad={len(bad_entries)}",
                        flush=True,
                    )
        summary_path = out_dir / "extract_summary.json"
        summary_path.write_text(
            json.dumps({"total": len(infos), "extracted": extracted, "skipped": skipped, "bad": bad_entries}, indent=2),
            encoding="utf-8",
        )
        print(f"[BlendedNet full] Extraction complete -> {dest} (bad={len(bad_entries)})", flush=True)
    return zip_path


def download_range_subset(
    out_dir: Path,
    *,
    proxy: str | None,
    split: str = "train",
    max_geoms: int = 30,
    workers: int = 12,
) -> Path:
    """Extract a pilot subset directly from remote ZIP using ``_zip_toc.json`` HTTP Ranges."""
    toc_path = out_dir / "_zip_toc.json"
    if not toc_path.exists():
        raise FileNotFoundError(f"Missing {toc_path}; run recon or full download first")
    toc = json.loads(toc_path.read_text(encoding="utf-8"))
    toc_map = {item["name"]: item for item in toc}

    dest = out_dir / "pilot_extract"
    dest.mkdir(parents=True, exist_ok=True)
    url_mgr = _SignedUrlManager(proxy)

    def _extract_entry(name: str) -> tuple[str, int]:
        out_file = dest / name
        entry = toc_map[name]
        if out_file.exists() and out_file.stat().st_size == int(entry["size"]):
            return name, 0
        offset = int(entry["offset"])
        csize = int(entry["csize"])
        # Read 30-byte local header + filename/extra buffer + compressed payload.
        hdr = _fetch_range(url_mgr, offset, offset + 29, proxy=proxy)
        sig, _, _, method, _, _, _, _, _, fname_len, extra_len = struct.unpack("<IHHHHHIIIHH", hdr)
        if sig != 0x04034B50:
            raise ValueError(f"Bad local ZIP signature for {name}: {hex(sig)}")
        data_start = offset + 30 + fname_len + extra_len
        comp = _fetch_range(url_mgr, data_start, data_start + csize - 1, proxy=proxy)
        raw = comp if method == 0 else zlib.decompress(comp, -zlib.MAX_WBITS)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_file.with_suffix(out_file.suffix + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, out_file)
        return name, len(comp)

    # First ensure metadata files + model.vsp3 are extracted.
    meta_names = [
        "README.txt",
        "model.vsp3",
        f"{split}/case_data.dat",
        f"{split}/geom_params.ini",
    ]
    for m in meta_names:
        if m in toc_map:
            _extract_entry(m)

    # Select all cases belonging to the first ``max_geoms`` geometries.
    case_dat = dest / split / "case_data.dat"
    selected_geoms: list[str] = []
    geom_set: set[str] = set()
    vtk_names: list[str] = []
    for line in case_dat.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        case_name, geom_name = parts[0], parts[1]
        if geom_name not in geom_set:
            if max_geoms > 0 and len(selected_geoms) >= max_geoms:
                continue
            geom_set.add(geom_name)
            selected_geoms.append(geom_name)
        entry_name = f"{split}/vtk/{case_name}.vtk"
        if entry_name in toc_map:
            vtk_names.append(entry_name)

    total_csize = sum(int(toc_map[n]["csize"]) for n in vtk_names)
    print(
        f"[BlendedNet pilot] split={split}, geoms={len(selected_geoms)}, cases={len(vtk_names)}, "
        f"compressed={total_csize/(1024*1024):.1f} MiB, workers={workers}",
        flush=True,
    )
    t0 = time.monotonic()
    dl_bytes = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_extract_entry, n) for n in vtk_names]
        for fut in as_completed(futs):
            _, nbytes = fut.result()
            dl_bytes += nbytes
            done += 1
            if done % 25 == 0 or done == len(vtk_names):
                dt = max(time.monotonic() - t0, 1e-3)
                rate = dl_bytes / (1024 * 1024) / dt
                print(
                    f"[BlendedNet pilot] {done}/{len(vtk_names)} cases | {rate:.2f} MiB/s",
                    flush=True,
                )
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BlendedNet dataset from Harvard Dataverse.")
    parser.add_argument("--out", type=str, required=True, help="Output directory (e.g. /mnt/sda/zyx/Dpanel/data/blendednet)")
    parser.add_argument("--mode", choices=("full", "range-subset"), default="full")
    parser.add_argument("--proxy", type=str, default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-mb", type=int, default=32)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--max-geoms", type=int, default=30)
    args = parser.parse_args()

    proxy = args.proxy.strip() or None
    out_dir = Path(args.out)
    if args.mode == "full":
        download_full_zip(out_dir, proxy=proxy, workers=args.workers, chunk_mb=args.chunk_mb, extract=args.extract)
    else:
        download_range_subset(
            out_dir, proxy=proxy, split=args.split, max_geoms=args.max_geoms, workers=args.workers
        )


if __name__ == "__main__":
    main()
