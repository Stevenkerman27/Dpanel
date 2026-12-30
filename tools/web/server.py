"""Minimal HTTP server for the browser workbench (no third-party deps).

  python -m tools.web.server --port 8765

The server only shells into the repository's own modules; it never writes outside
`runs/web`.
"""
from __future__ import annotations

import os

# Prevent OpenBLAS/MKL/OMP from committing gigabytes of per-core thread arenas
# inside the lightweight HTTP server process; heavy solves run in subprocesses.
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import argparse
from collections import OrderedDict
import json
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import benchmarks
from . import compute_devices
from . import params as params_module
from . import pipeline

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
MESH_STUDY = HERE.parents[1] / "runs" / "studies" / "unified_mesh"
MAX_CACHED_JOBS = 16
JOBS: OrderedDict[str, pipeline.Job] = OrderedDict()
LOCK = threading.Lock()
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}


def _devices(refresh=False):
    """Compute device choices (local CPU/CUDA + configured remote GPU nodes)."""
    return compute_devices.discover_devices(
        refresh=refresh, default_local_threads=pipeline.SOLVE_THREADS)


def _job(job_id):
    with LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            JOBS.move_to_end(job_id)
        return job


def _put_job(job):
    """Store a job in the bounded LRU cache without evicting running jobs."""
    job_id = job.run_dir.name
    with LOCK:
        JOBS[job_id] = job
        JOBS.move_to_end(job_id)
        if len(JOBS) <= MAX_CACHED_JOBS:
            return
        for old_id in list(JOBS.keys()):
            if len(JOBS) <= MAX_CACHED_JOBS:
                break
            if old_id == job_id:
                continue
            if getattr(JOBS[old_id], "state", None) not in ("meshing", "solving"):
                JOBS.pop(old_id, None)


def _cleanup_runtime(server):
    """Stop active job subprocesses, persistent sampler workers, and HTTP socket."""
    with LOCK:
        jobs = list(JOBS.values())
    for job in jobs:
        job.cancel.set()
        proc = getattr(job, "proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    ds_mod = sys.modules.get("tools.web.dataset_cases")
    if ds_mod is not None and hasattr(ds_mod, "shutdown_sampler_workers"):
        try:
            ds_mod.shutdown_sampler_workers()
        except Exception:
            pass
    server.server_close()


def _mesh_samples():
    return {path.stem: path for folder in ("inspect", "web_inspection")
            for path in sorted((MESH_STUDY / folder).glob("*.json"))
            if re.fullmatch(r"[a-zA-Z0-9_-]+", path.stem) and not path.is_symlink()}


def _preview_contour_mesh(job, target_faces):
    steps = sorted(job.run_dir.glob("wing*.step"))
    if not steps:
        raise ValueError("请先生成 STEP 几何，或在下拉框选择一个已验证的网格样例。")
    body = job.run_dir / "body.step"
    if body.is_file():
        steps.append(body)
    with tempfile.TemporaryDirectory(prefix="contour_", dir=job.run_dir) as tmp:
        out = Path(tmp) / "wall.json"
        log = Path(tmp) / "worker.log"
        cmd = [sys.executable, "-B", "-m", "tools.web.contour_preview",
               "--step", *map(str, steps), "--out", str(out),
               "--name", job.run_dir.name, "--target-faces", str(target_faces)]
        with log.open("w", encoding="utf-8") as f:
            try:
                worker = subprocess.run(cmd, cwd=pipeline.ROOT, stdout=f, stderr=subprocess.STDOUT,
                                        env=dict(pipeline.ENV, PYTHONIOENCODING="utf-8"), timeout=90)
            except subprocess.TimeoutExpired as exc:
                raise ValueError("网格预览超过 90 秒，请降低面数再试。") from exc
        if worker.returncode:
            lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            raise ValueError(lines[-1] if lines else "新网格生成失败")
        return out.read_bytes()


class Handler(BaseHTTPRequestHandler):
    server_version = "DPanelWorkbench/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name):
        target = (STATIC / name).resolve()
        if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
            self._send(404, {"error": "not found: " + name})
            return
        self._send(200, target.read_bytes(), TYPES.get(target.suffix, "application/octet-stream"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._static("index.html")
            return
        if path == "/review/wake":
            page = pipeline.RUNS / "wake_review" / "index.html"
            if page.is_file():
                self._send(200, page.read_bytes(), TYPES[".html"])
            else:
                self._send(404, "请在项目环境运行 python -m tools.export_wake_review 生成结果页。", "text/plain; charset=utf-8")
            return
        if path.startswith("/static/"):
            self._static(path[len("/static/"):])
            return
        if path == "/api/schema":
            self._send(200, dict(params=params_module.SCHEMA,
                                 grass_defaults=params_module.GRASS_DEFAULTS,
                                 body_params=params_module.BODY_SCHEMA,
                                 body_defaults=params_module.normalise_body({})[0],
                                 defaults=params_module.normalise({})[0],
                                 reference=params_module.reference(params_module.normalise({})[0]),
                                 runs=str(pipeline.RUNS), devices=_devices(),
                                 benchmarks=benchmarks.list_benchmarks(),
                                 solve_threads=pipeline.SOLVE_THREADS,
                                 cpu_count=os.cpu_count() or 1))
            return
        if path == "/api/benchmarks":
            self._send(200, dict(benchmarks=benchmarks.list_benchmarks()))
            return
        if path == "/api/mesh-inspection":
            name = parse_qs(parsed.query).get("sample", [""])[0]
            samples = _mesh_samples()
            if not name:
                self._send(200, {"samples": sorted(samples)})
            elif name in samples:
                self._send(200, samples[name].read_bytes())
            else:
                self._send(404, {"error": "没有这个网格样例"})
            return
        if path == "/api/devices":
            refresh = parse_qs(parsed.query).get("refresh", ["0"])[0] in ("1", "true", "yes")
            self._send(200, dict(devices=_devices(refresh=refresh)))
            return
        if path == "/api/runs":
            self._send(200, dict(runs=pipeline.list_runs()))
            return
        if path == "/api/run":
            run_id = parse_qs(parsed.query).get("id", [""])[0]
            try:
                record = pipeline.load_run(run_id)
                job = pipeline.Job(pipeline.RUNS / run_id)
                job.build = record["build"]
                job.mesh_info = record["mesh_info"]
                job.mesh_options = record["mesh_options"]
                job.result = record["result"]
                job.log = record["log"]
                job.readonly = bool(record.get("readonly"))
                job.state = "done" if job.result else ("meshed" if record["mesh"] else "built")
                _put_job(job)
                self._send(200, record)
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            return
        if path == "/api/job":
            job = _job(parse_qs(parsed.query).get("id", [""])[0])
            if job is None:
                self._send(404, {"error": "unknown job"})
                return
            self._send(200, dict(id=job.run_dir.name, state=job.state, error=job.error,
                                 log=job.log, result=job.result, readonly=bool(getattr(job, "readonly", False)),
                                 build=job.build, mesh_info=job.mesh_info,
                                 mesh_options=job.mesh_options,
                                 elapsed=time.time() - job.started))
            return
        if path == "/api/mesh":
            job = _job(parse_qs(parsed.query).get("id", [""])[0])
            if job is None:
                self._send(404, {"error": "unknown job"})
                return
            surface = job.run_dir / "mesh" / "surface.json"
            if not surface.is_file():
                self._send(404, {"error": "mesh not ready"})
                return
            data = json.loads(surface.read_text(encoding="utf-8"))
            self._send(200, dict(coordinates=data.get("coordinates") or [],
                                 faces=data.get("faces") or [],
                                 wake_faces=data.get("wake_faces") or [],
                                 wake_strands=data.get("wake_strands") or [],
                                 wake_panels=len(data.get("wake_faces") or []),
                                 trailing_edges=data.get("trailing_edges") or [],
                                 mirror=data.get("mirror", True),
                                 size=(job.mesh_options or {}).get("size"),
                                 sizes=(job.mesh_options or {}).get("sizes"),
                                 alpha=(job.mesh_options or {}).get("alpha"),
                                 preset=(job.mesh_options or {}).get("preset"),
                                 multi_meshes=(job.mesh_info or {}).get("multi_meshes"),
                                 size_label=(job.mesh_info or {}).get("size_label"),
                                 wake_groups=(job.mesh_info or {}).get("wake_groups")))
            return
        self._send(404, {"error": "not found: " + path})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            self._send(400, {"error": "invalid JSON: %s" % exc})
            return
        path = urlparse(self.path).path
        try:
            if path == "/api/mesh-inspection":
                from panel.contour_skin import MAX_WALL_FACES

                job = _job(str(body.get("job", "")))
                if job is None:
                    raise ValueError("请先生成几何。")
                target = body.get("target_faces")
                if type(target) is not int or not 500 <= target <= MAX_WALL_FACES:
                    raise ValueError(f"目标半模面数必须是 500–{MAX_WALL_FACES} 的整数")
                self._send(200, _preview_contour_mesh(job, target))
                return
            if path == "/api/design":
                job = pipeline.new_job()
                record = pipeline.load_design(job, body)
                _put_job(job)
                self._send(200, record)
                return
            if path == "/api/benchmark":
                job = pipeline.new_job()
                record = pipeline.load_benchmark(job, body)
                _put_job(job)
                self._send(200, record)
                return
            if path == "/api/unlock":
                source_job = _job(str(body.get("job", "")))
                if source_job is None:
                    self._send(404, {"error": "unknown job"})
                    return
                if source_job.state in ("meshing", "solving"):
                    self._send(409, {"error": "job already running"})
                    return
                fresh, record = pipeline.unlock_job(source_job)
                _put_job(fresh)
                self._send(200, record)
                return
            if path == "/api/build":
                job = pipeline.new_job()
                payload = pipeline.build(job, body)
                _put_job(job)
                self._send(200, dict(job=job.run_dir.name, **payload))
                return
            if path == "/api/mesh":
                job = _job(str(body.get("job", "")))
                if job is None:
                    self._send(404, {"error": "unknown job"})
                    return
                if getattr(job, "readonly", False):
                    self._send(409, {"error": "当前为只读对照结果，请先点击「基于此几何新建计算」"})
                    return
                if job.state in ("meshing", "solving"):
                    self._send(409, {"error": "job already running"})
                    return
                job.cancel.clear()
                job.error = None
                job.state = "meshing"
                thread = threading.Thread(target=pipeline.run_mesh, args=(job, body), daemon=True)
                thread.start()
                self._send(200, dict(job=job.run_dir.name, state=job.state))
                return
            if path == "/api/solve":
                job = _job(str(body.get("job", "")))
                if job is None:
                    self._send(404, {"error": "unknown job"})
                    return
                if getattr(job, "readonly", False):
                    self._send(409, {"error": "当前为只读对照结果，请先点击「基于此几何新建计算」"})
                    return
                if job.state in ("meshing", "solving"):
                    self._send(409, {"error": "job already running"})
                    return
                raw_size = body.get("sizes") if "sizes" in body else body.get("size", 0.3)
                specs = benchmarks.parse_size_list(raw_size)
                requested_size = specs[0]
                requested_alpha = float(body.get("alpha", 4.0))
                target = compute_devices.parse_device_id(body.get("device", "cpu"))
                if target["kind"] == "remote":
                    max_threads = int(target["host"].get("max_ncpu", 16))
                    default_threads = int(target["host"].get("default_ncpu", 2))
                else:
                    max_threads = os.cpu_count() or 1
                    default_threads = pipeline.SOLVE_THREADS
                ncpu = int(body.get("ncpu", default_threads))
                if not 1 <= ncpu <= max_threads:
                    raise ValueError("CPU 线程数必须在 1 到 %d 之间" % max_threads)
                body["ncpu"] = ncpu
                if not job.mesh_info or not job.mesh_options:
                    self._send(409, {"error": "请先生成计算网格"})
                    return
                if not pipeline.mesh_matches(job, requested_size, requested_alpha, sizes=specs):
                    self._send(409, {"error": "网格设置已变化，请重新生成网格"})
                    return
                job.cancel.clear()
                job.error = None
                job.state = "solving"
                thread = threading.Thread(target=pipeline.run_job, args=(job, body), daemon=True)
                thread.start()
                self._send(200, dict(job=job.run_dir.name, state=job.state))
                return
            if path == "/api/cancel":
                job = _job(str(body.get("job", "")))
                if job is None:
                    self._send(404, {"error": "unknown job"})
                    return
                job.cancel.set()
                self._send(200, dict(job=job.run_dir.name, state=job.state, cancelled=True))
                return
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc),
                             "traceback": traceback.format_exc()[-4000:]})
            return
        self._send(404, {"error": "not found: " + path})


def main(argv=None):
    parser = argparse.ArgumentParser(description="DPanel browser workbench")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    pipeline.RUNS.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    shutdown_started = threading.Event()

    def _request_shutdown(signum, _frame):
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig_name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _request_shutdown)
            except (OSError, ValueError):
                pass
    print("workbench: http://%s:%d  (runs: %s)" % (args.host, args.port, pipeline.RUNS), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _cleanup_runtime(server)


if __name__ == "__main__":
    main()
