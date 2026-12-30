"""Job pipeline: parameters -> STEP -> half surface -> solve -> summary."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import compute_devices
from . import geometry
from . import params as params_module

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "web"
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
SOLVE_THREADS = min(16, max(4, (os.cpu_count() or 1) // 2))
def list_runs():
    runs = []
    if not RUNS.is_dir():
        return runs
    for run_dir in sorted(RUNS.glob("????????-??????-??????"), reverse=True):
        if run_dir.is_dir() and (run_dir / "params.json").is_file() and (run_dir / "build.json").is_file():
            runs.append(dict(id=run_dir.name))
    return runs


def load_run(run_id):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", str(run_id)):
        raise ValueError("无效的运行记录编号")
    run_dir = (RUNS / run_id).resolve()
    if run_dir.parent != RUNS.resolve():
        raise ValueError("无效的运行记录路径")
    required = ("params.json", "bodies.json", "build.json")
    if any(not (run_dir / name).is_file() for name in required):
        raise ValueError("运行记录缺少必要文件：" + str(run_id))
    try:
        data = dict(
            id=run_dir.name,
            params=json.loads((run_dir / "params.json").read_text(encoding="utf-8")),
            bodies=json.loads((run_dir / "bodies.json").read_text(encoding="utf-8")),
            build=json.loads((run_dir / "build.json").read_text(encoding="utf-8")),
            mesh_info=json.loads((run_dir / "mesh_info.json").read_text(encoding="utf-8"))
                if (run_dir / "mesh_info.json").is_file() else None,
            mesh_options=json.loads((run_dir / "mesh_options.json").read_text(encoding="utf-8"))
                if (run_dir / "mesh_options.json").is_file() else None,
            mesh=json.loads((run_dir / "mesh" / "surface.json").read_text(encoding="utf-8"))
                if (run_dir / "mesh" / "surface.json").is_file() else None,
            result=json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                if (run_dir / "summary.json").is_file() else None,
        )
        logs = []
        for name in ("build.log", "mesh.log", "solve.log", "opt.log", "grass.log"):
            path = run_dir / name
            if path.is_file():
                logs.extend(line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())
        data["log"] = logs
        if data["mesh"]:
            data["mesh"] = dict(coordinates=data["mesh"].get("coordinates") or [],
                                faces=data["mesh"].get("faces") or [],
                                wake_faces=data["mesh"].get("wake_faces") or [],
                                wake_strands=data["mesh"].get("wake_strands") or [],
                                wake_panels=len(data["mesh"].get("wake_faces") or []),
                                trailing_edges=data["mesh"].get("trailing_edges") or [],
                                mirror=data["mesh"].get("mirror", True),
                                size=(data["mesh_options"] or {}).get("size"),
                                sizes=(data["mesh_options"] or {}).get("sizes"),
                                multi_meshes=(data["mesh_info"] or {}).get("multi_meshes"),
                                alpha=(data["mesh_options"] or {}).get("alpha"))
        if data["mesh_info"] is None and data["mesh"]:
            data["mesh_info"] = dict(panels=len(data["mesh"]["faces"]),
                                      wake_panels=data["mesh"]["wake_panels"],
                                      vertices=len(data["mesh"]["coordinates"]))
        if data["mesh_options"] is None:
            result = data["result"] or {}
            options = result.get("options") or {}
            if "size" in options and "alpha" in options:
                data["mesh_options"] = dict(size=options["size"], alpha=options["alpha"])
            elif "mesh_size" in result and "alpha" in result:
                data["mesh_options"] = dict(size=result["mesh_size"], alpha=result["alpha"])
        data["readonly"] = bool((data.get("result") or {}).get("readonly"))
        return data
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("运行记录文件无法读取：%s" % exc) from exc


class Cancelled(RuntimeError):
    """Raised when the user cancels a running job."""


class Job:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.log = []
        self.state = "built"
        self.result = None
        self.mesh_info = None
        self.mesh_options = None
        self.error = None
        self.build = None
        self.readonly = False
        self.cancel = threading.Event()
        self.proc = None
        self.started = time.time()
        self.finished = None

    def say(self, message):
        self.log.append("[%s] %s" % (time.strftime("%H:%M:%S"), message))
        if len(self.log) > 500:
            del self.log[:250]

    def check(self):
        if self.cancel.is_set():
            raise Cancelled("用户取消")


def new_job():
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS / (stamp + "-" + uuid.uuid4().hex[:6])
    run_dir.mkdir(parents=True, exist_ok=False)
    return Job(run_dir)


from .params import plain as _plain


def split_parts(payload):
    """Read the lifting surfaces in reference order, followed by fuselages.

    Backwards compatible: a bare parameter dictionary (the original API) is one
    wing part with no bodies.
    """
    payload = payload or {}
    parts = payload.get("parts") if isinstance(payload, dict) else None
    if not parts:
        raw = (payload.get("params") if isinstance(payload, dict) else payload) or {}
        return [dict(params=raw, origin=[0., 0., 0.])], []
    wings = [part for part in parts if str(part.get("kind", "wing")) == "wing"]
    bodies = [part for part in parts if str(part.get("kind")) == "body"]
    unknown = [part for part in parts
               if str(part.get("kind", "wing")) not in ("wing", "body")]
    if unknown:
        raise ValueError("未知的部件类型: " + ", ".join(str(p.get("kind")) for p in unknown))
    if not wings:
        raise ValueError("至少需要一个升力面")
    return ([dict(params=wing.get("params") or wing, origin=wing.get("origin", [0., 0., 0.]))
             for wing in wings], [body.get("params") or body for body in bodies])


def build(job, payload, count=41):
    """Write STEP + TE declaration and return the display mesh payload."""
    wings, raw_bodies = split_parts(payload)
    params, clamped = params_module.normalise(wings[0]["params"])
    bodies = []
    for item in raw_bodies:
        body, body_clamped = params_module.normalise_body(item)
        bodies.append(body)
        clamped.extend(body_clamped)
    if clamped:
        job.say("参数超出范围，已截断: " + ", ".join(clamped))
    job.say("构建 OCC 实体 ...")
    # gmsh 只能在主线程 initialize（它装 SIGINT handler），而这里跑在 HTTP 线程，
    # 所以建体走子进程。子进程 stdout 同样落文件（沙箱禁止管道 stdio）。
    params_path = job.run_dir / "params.json"
    params_path.write_text(json.dumps(wings[0]["params"]), encoding="utf-8")
    wings_path = job.run_dir / "wings.json"
    wings_path.write_text(json.dumps(wings), encoding="utf-8")
    bodies_path = job.run_dir / "bodies.json"
    bodies_path.write_text(json.dumps(bodies), encoding="utf-8")
    log_path = job.run_dir / "build.log"
    command = [sys.executable, "-m", "tools.web.step_builder",
               "--params", str(params_path), "--wings", str(wings_path), "--bodies", str(bodies_path),
               "--out", str(job.run_dir), "--count", str(int(count))]
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        job.proc = subprocess.Popen(command, cwd=str(ROOT),
                                    env=dict(ENV, PYTHONIOENCODING="utf-8"),
                                    stdout=fh, stderr=subprocess.STDOUT)
        job.proc.wait()
        code = job.proc.returncode
    job.proc = None
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        raise RuntimeError("建体失败 (exit %s): %s" % (code, " | ".join(tail[-6:])))
    payload = json.loads((job.run_dir / "build.json").read_text(encoding="utf-8"))
    payload["clamped"] = clamped or payload.get("clamped") or []
    info = payload["step"]
    job.say("STEP 已写出: 体积 %.4f m^3, %d 个截面" % (info["volume"], info["sections"]))
    mesh = payload.get("mesh") or geometry.display_mesh(params, count=count)
    if bodies:
        body_mesh = geometry.body_display_mesh(bodies)
        offset = len(mesh["vertices"])
        mesh["vertices"].extend(body_mesh["vertices"])
        mesh["faces"].extend([[index + offset for index in face] for face in body_mesh["faces"]])
        mesh["bodies"] = len(bodies)
    payload = _plain(dict(payload, parts=dict(wing=params, wings=payload["wings"], bodies=bodies), mesh=mesh))
    (job.run_dir / "build.json").write_text(json.dumps(payload), encoding="utf-8")
    job.build = payload
    job.state = "built"
    return payload


def _forward(job, log_path, emitted):
    """Relay freshly written log lines of the mesh subprocess into the job log."""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    while emitted[0] < len(lines):
        line = lines[emitted[0]].strip()
        emitted[0] += 1
        # Gmsh dumps one "Label 'Shapes/...'" line per STEP entity; that is pure noise.
        if line and "Label 'Shapes/" not in line and "Open CASCADE STEP translator" not in line:
            job.say("  " + line[:160])


def mesh_surface(job, params, size, alpha_deg, ncpu=8):
    """Run `panel.cad_half` on the built STEP solid.

    `panel/cad_half.py` works on geometry normalized by the reference chord, so
    the physical mesh size / far-field radius have to be divided by that chord
    before they are passed on the command line.
    """
    out = job.run_dir / "mesh"
    if out.exists():
        shutil.rmtree(out)
    wings = (job.build or {}).get("parts", {}).get("wings") or []
    if ("grass_sections" in params and not (job.run_dir / "body.step").exists()
            and len(wings) <= 1 and not any(wings[0]["origin"] if wings else [])):
        out.mkdir(parents=True)
        source = job.run_dir / "grass_mesh_input.json"
        source.write_text(json.dumps(params, allow_nan=False), encoding="utf-8")
        surface = out / "surface.json"
        command = [sys.executable, "-m", "tools.web.grass_mesh_runner",
                   "--input", str(source), "--out", str(surface), "--size", str(size)]
        job.say("GRASS 固定拓扑网格: size=%g m，前缘余弦加密" % float(size))
        code, log = _spawn(job, command, job.run_dir / "mesh.log")
        if code != 0 or not surface.is_file():
            lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            raise RuntimeError("GRASS 网格失败: " + " | ".join(lines[-6:]))
        data = json.loads(surface.read_text(encoding="utf-8"))
        return surface, dict(panels=len(data["faces"]), wake_panels=len(data["wake_faces"]),
                             vertices=len(data["coordinates"]), mesh_type="grass_fixed_topology")
    chord = params_module.reference(params)["chord"]
    mesh = (job.build or {}).get("mesh") or {}
    points = mesh.get("vertices") or geometry.trailing_edge_points(params)
    reach = max(abs(v) for point in points for v in point) / chord
    size_norm = float(size) / chord
    radius_norm = 1.5 * reach + 4.0 * size_norm
    far_norm = 0.3 * radius_norm
    command = [sys.executable, "-m", "panel.cad_half",
               "--wing-cad", str(job.run_dir / "wing.step"),
               "--trailing-edge", str(job.run_dir / "trailing_edge.json"),
               "--mesh-features", str(job.run_dir / "mesh_features.json"),
               "--out", str(out), "--size", "%g" % size_norm,
               "--far-size", "%g" % far_norm, "--radius", "%g" % radius_norm,
               "--wake-length", "10",
               "--alpha-deg", "%g" % float(alpha_deg), "--ncpu", str(int(ncpu))]
    body_step = job.run_dir / "body.step"
    if body_step.exists():
        command[command.index("--alpha-deg"):command.index("--alpha-deg")] = [
            "--body-cad", str(body_step)]
    job.say("网格划分: size=%g m (%g 弦), alpha=%g, 远场半径=%g 弦"
            % (float(size), size_norm, float(alpha_deg), radius_norm))
    job.say("前缘局部加密: 目标尺寸 0.5 倍，影响半径 0.12c")
    # 子进程的 stdout 必须落到文件: 本机沙箱禁止管道 stdio（spawn 会 EPERM）。
    log_path = job.run_dir / "mesh.log"
    emitted = [0]
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        job.proc = subprocess.Popen(command, cwd=str(ROOT),
                                    env=dict(ENV, PYTHONIOENCODING="utf-8"),
                                    stdout=fh, stderr=subprocess.STDOUT)
        while job.proc.poll() is None:
            if job.cancel.is_set():
                job.proc.kill()
                job.proc.wait()
                job.proc = None
                raise Cancelled("用户取消")
            _forward(job, log_path, emitted)
            time.sleep(0.5)
        code = job.proc.returncode
    job.proc = None
    _forward(job, log_path, emitted)
    lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    tail = lines[-8:]
    if code != 0:
        raise RuntimeError("cad_half 失败 (exit %s): %s" % (code, " | ".join(tail[-6:])))
    surface = out / "surface.json"
    if not surface.exists():
        raise RuntimeError("cad_half 未写出 surface.json: " + " | ".join(tail[-6:]))
    data = json.loads(surface.read_text(encoding="utf-8"))
    panels = len(data.get("faces") or [])
    wake = len(data.get("wake_faces") or [])
    job.say("网格完成: 壁面 %d 面板, 尾迹 %d 面板" % (panels, wake))
    return surface, dict(panels=panels, wake_panels=wake, wake_groups=len(data.get("wake_groups") or [data]),
                         vertices=len(data.get("coordinates") or []))


CRASH_HINT = ("求解进程发生原生异常，已自动重试；"
              "若仍失败，请保留运行日志并检查数值运行库。")
# Exit codes seen when the solver's native code takes the interpreter down.
CRASH_CODES = (-1073741819, 3221225477, -1073741571, 3221225725, 139)


def _exit_text(code):
    """Readable name for the abnormal exit codes seen on Windows."""
    if code in (-1073741819, 3221225477):
        return "0xC0000005 访问冲突"
    if code in (-1073741571, 3221225725):
        return "0xC00000FD 栈溢出"
    if code is not None and code < 0:
        return "0x%08X" % (code & 0xFFFFFFFF)
    return str(code)


def _spawn(job, command, log_path):
    """Run one child process, forwarding its log; return (exit code, log path)."""
    emitted = [0]
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        job.proc = subprocess.Popen(command, cwd=str(ROOT),
                                    env=dict(ENV, PYTHONIOENCODING="utf-8"),
                                    stdout=fh, stderr=subprocess.STDOUT)
        while job.proc.poll() is None:
            if job.cancel.is_set():
                job.proc.kill()
                job.proc.wait()
                job.proc = None
                raise Cancelled("用户取消")
            _forward(job, log_path, emitted)
            time.sleep(0.3)
        code = job.proc.returncode
    job.proc = None
    _forward(job, log_path, emitted)
    return code, log_path


def solve(job, surface, wake, alpha, iterations, reference, attempts=6,
          ncpu=SOLVE_THREADS, kutta="production", assembly_device="cpu", sensitivity=False,
          alphas=None, anderson_m=4, core_radius=.035, diffusion=.04, amr=None, mach=0.0,
          disks=None, near_wake_mode=None, solve_subdir="solve"):
    """Run the solve in a local child process or on a remote SSH GPU server.

    Isolation keeps the HTTP server alive when a native dependency crashes.
    Each retry starts from the same surface file; deterministic runtime defects
    still require repairing the dependency (see README).
    """
    target = compute_devices.parse_device_id(assembly_device)
    if target["kind"] == "remote":
        directory = job.run_dir / solve_subdir
        log_path = job.run_dir / f"{solve_subdir}.log"
        return compute_devices.run_remote_solve(
            job, target, surface, directory, log_path,
            wake=wake, alpha=alpha, iterations=iterations, reference=reference,
            ncpu=ncpu, kutta=kutta, sensitivity=sensitivity, alphas=alphas,
            anderson_m=anderson_m, core_radius=core_radius, diffusion=diffusion,
            amr=amr, mach=mach, disks=disks, forward_fn=_forward, cancelled_exc=Cancelled,
        )
    last = None
    for attempt in range(attempts):
        if attempt:
            job.say("求解进程崩溃（%s），第 %d 次重试" % (_exit_text(last), attempt))
            time.sleep(0.5)
        directory = job.run_dir / (solve_subdir if attempt == 0 else f"{solve_subdir}_retry{attempt}")
        log_path = job.run_dir / (f"{solve_subdir}.log" if attempt == 0 else f"{solve_subdir}_retry{attempt}.log")
        if attempt == 0:
            (directory / "partial_result.json").unlink(missing_ok=True)
        command = [sys.executable, "-m", "tools.web.solve_runner",
                   "--surface", str(surface), "--out", str(directory),
                   "--wake", wake, "--alpha", "%g" % float(alpha),
                   "--iterations", str(int(iterations)),
                   "--reference", json.dumps(reference or {}),
                   "--wall-formulation", "galerkin", "--ncpu", str(ncpu),
                   "--assembly-device", target["assembly_device"],
                   "--solve-device", target["solve_device"],
                   "--kutta", kutta]
        if alphas is not None:
            command.extend(["--fields", "--alphas", *map(str, alphas)])
        if float(mach) != 0.0:
            command.extend(["--mach", "%g" % float(mach)])
        if disks:
            command.extend(["--disks", json.dumps(disks)])
        if wake != "fixed":
            command.extend(["--anderson-m", str(anderson_m), "--core-radius", str(core_radius),
                            "--diffusion", str(diffusion)])
            if wake == "free_filament" and near_wake_mode:
                command.extend(["--near-wake-mode", str(near_wake_mode)])
        if amr:
            command.extend(["--amr", json.dumps(amr)])
        if sensitivity:
            command.append("--sensitivity")
        if attempt == 0:
            job.say("求解进程启动: wake=%s, alpha=%g, 闭合=%s, 装配=%s, CPU 线程=%d"
                    % (wake, float(alpha), kutta, assembly_device.upper(), ncpu))
        code, log_path = _spawn(job, command, log_path)
        result_path = directory / "result.json"
        if code == 0 and result_path.exists():
            return json.loads(result_path.read_text(encoding="utf-8"))
        lines = [line.strip() for line in
                 log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        if code not in CRASH_CODES:
            raise RuntimeError("求解进程异常退出 (exit %s)：%s"
                               % (code, " | ".join(lines[-4:])))
        last = code
    raise RuntimeError("求解进程连续 %d 次崩溃 (exit %s %s)，已放弃。%s"
                       % (attempts, last, _exit_text(last), CRASH_HINT))


def load_design(job, options):
    from tools.design_library import DESIGNS, design_mesh
    name = options.get("name")
    if name not in DESIGNS:
        raise ValueError("未知设计构型")
    # This low-cost surface is only a visual preview; the solver mesh is built
    # later from the user's selected resolution in run_mesh().
    preview = design_mesh(name, config="screen", wake_panels=1)
    job.build = dict(design=dict(name=name),
                     mesh=dict(vertices=preview.xyz.tolist(), faces=preview.faces.tolist()),
                     reference=dict(area=preview.reference_area, chord=preview.reference_chord,
                                    point=preview.reference_point.tolist()))
    job.mesh_info = None
    job.mesh_options = None
    job.result = None
    job.state = "built"
    job.log = []
    job.say("已加载设计几何：%s；设置网格尺寸后点击「生成网格」" % name)
    for key, value in {"params": {}, "bodies": [], "build": job.build,
                       "mesh_info": None, "mesh_options": None}.items():
        (job.run_dir/(key+".json")).write_text(json.dumps(value), encoding="utf-8")
    record = load_run(job.run_dir.name)
    record["log"] = list(job.log)
    return record


def load_benchmark(job, options):
    """Load a preset benchmark geometry or randomly sampled dataset case into a Web job."""
    from tools.web.benchmarks import load_benchmark_record
    from tools.web.dataset_cases import is_dataset_bench_id, load_dataset_case_record

    bench_id = str(options.get("id") or "")
    raw_track = options.get("track")
    track = str(raw_track).strip().lower() if raw_track not in (None, "") else None
    if is_dataset_bench_id(bench_id):
        raw_seed = options.get("seed")
        seed = int(raw_seed) if raw_seed not in (None, "", -1) else None
        raw_fold = options.get("fold")
        fold = int(raw_fold) if raw_fold not in (None, "", -1) else None
        case_name = str(options.get("case_name") or "").strip() or None
        geom_name = str(options.get("geom_name") or "").strip() or None
        raw_mode = options.get("mode")
        mode = str(raw_mode).strip().lower() if raw_mode not in (None, "") else None
        mesh_stub, meta, surface_dict, result_dict, logs = load_dataset_case_record(
            bench_id, seed=seed, case_name=case_name, geom_name=geom_name, fold=fold, track=track, mode=mode
        )
        design = dict(
            name=bench_id,
            kind="dataset",
            readonly=True,
            design_name=meta.get("dataset"),
            geom_name=meta.get("geom_name"),
            case_name=meta.get("case_name"),
        )
        job.build = dict(
            design=design,
            mesh=dict(vertices=mesh_stub["coordinates"], faces=mesh_stub["faces"]),
            reference=dict(
                area=float(mesh_stub["reference_area"]),
                chord=float(mesh_stub["reference_chord"]),
                point=list(mesh_stub["reference_point"]),
            ),
        )
        mesh_dir = job.run_dir / "mesh"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        (mesh_dir / "surface.json").write_text(json.dumps(surface_dict), encoding="utf-8")
        mesh_info = dict(
            panels=len(mesh_stub["faces"]),
            vertices=len(mesh_stub["coordinates"]),
            wake_groups=int(result_dict.get("wake_groups") or 0),
            wake_panels=int(result_dict.get("wake_panels") or len(surface_dict.get("wake_faces") or [])),
            reference_area=float(mesh_stub["reference_area"]),
            mesh_type="dataset",
            tag=meta.get("tag"),
            size_label=meta.get("size_label"),
        )
        mesh_options = dict(
            size=meta.get("size_label") or "dataset",
            sizes=[meta.get("size_label") or "dataset"],
            alpha=float(result_dict.get("alpha", 0.0)),
        )
        res = dict(result_dict)
        res["readonly"] = True
        res["mesh_info"] = mesh_info
        job.readonly = True
        job.mesh_info = mesh_info
        job.mesh_options = mesh_options
        job.result = res
        job.state = "done"
        job.log = list(logs)
        for key, value in {
            "params": {},
            "bodies": [],
            "build": job.build,
            "mesh_info": mesh_info,
            "mesh_options": mesh_options,
            "summary": res,
        }.items():
            (job.run_dir / (key + ".json")).write_text(json.dumps(value), encoding="utf-8")
        (job.run_dir / "solve.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
        record = load_run(job.run_dir.name)
        record["log"] = list(job.log)
        record["readonly"] = True
        return record

    mesh, meta, surface_dict, result_dict, logs = load_benchmark_record(bench_id, track=track)
    design = dict(
        name=bench_id,
        kind="benchmark",
        readonly=True,
        design_name=meta.get("design_name"),
        references=meta.get("references"),
        trefftz_heights=meta.get("trefftz_heights"),
        span_m=meta.get("span_m"),
    )
    job.build = dict(
        design=design,
        mesh=dict(vertices=mesh.xyz.tolist(), faces=mesh.faces.tolist()),
        reference=dict(
            area=float(mesh.reference_area),
            chord=float(mesh.reference_chord),
            point=mesh.reference_point.tolist(),
        ),
    )
    mesh_dir = job.run_dir / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / "surface.json").write_text(json.dumps(surface_dict), encoding="utf-8")

    density_rows = result_dict.get("density_rows") or []
    multi_meshes = [
        dict(
            tag=r.get("tag"),
            size_label=r.get("size_label"),
            panels=int(r["panels"]),
            wake_panels=int(r.get("wake_panels") or 0),
        )
        for r in density_rows
    ] if len(density_rows) > 1 else None
    mesh_info = dict(
        panels=int(result_dict.get("panels") or len(mesh.faces)),
        vertices=len(mesh.xyz),
        wake_groups=len(mesh.groups),
        wake_panels=int(result_dict.get("wake_panels") or sum(len(g.wake_faces) for g in mesh.groups)),
        reference_area=float(mesh.reference_area),
        mesh_type="benchmark",
        tag=meta.get("tag"),
        size_label=meta.get("size_label"),
        multi_meshes=multi_meshes,
    )
    default_size = meta.get("default_size", "0.35")
    default_alpha = float(result_dict.get("alpha", 4.0))
    default_disks = meta.get("default_disks") or []
    mesh_options = dict(size=default_size, sizes=[default_size], alpha=default_alpha)
    if default_disks:
        mesh_options["disks"] = default_disks

    res = dict(result_dict)
    res["readonly"] = True
    res_opts = dict(result_dict.get("options") or {})
    res_opts.update(dict(
        alpha=default_alpha,
        wake=res.get("mode", "fixed") if res.get("mode") in ("fixed", "free") else "fixed",
        mach=float(res.get("mach", 0.0)),
        size=default_size,
        benchmark_defaults=dict(
            size=meta.get("default_size", "0.35"),
            alpha=meta.get("default_alpha", str(default_alpha)),
            mach=float(meta.get("default_mach", res.get("mach", 0.0))),
        ),
    ))
    if default_disks:
        res_opts["disks"] = default_disks
    if res.get("wake_method") == "filament":
        res_opts["wake"] = "free_filament"
    res["options"] = res_opts
    res["mesh_info"] = mesh_info

    job.readonly = True
    job.mesh_info = mesh_info
    job.mesh_options = mesh_options
    job.result = res
    job.state = "done"
    job.log = list(logs)
    for key, value in {
        "params": {},
        "bodies": [],
        "build": job.build,
        "mesh_info": mesh_info,
        "mesh_options": mesh_options,
        "summary": res,
    }.items():
        (job.run_dir / (key + ".json")).write_text(json.dumps(value), encoding="utf-8")
    (job.run_dir / "solve.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
    record = load_run(job.run_dir.name)
    record["log"] = list(job.log)
    record["readonly"] = True
    return record


def unlock_job(source_job):
    """Clone a read-only benchmark job's geometry/mesh into a fresh editable job."""
    fresh = new_job()
    build = json.loads(json.dumps(source_job.build or {}))
    if isinstance(build.get("design"), dict):
        build["design"]["readonly"] = False
    fresh.build = build
    fresh.readonly = False

    src_params = source_job.run_dir / "params.json"
    src_bodies = source_job.run_dir / "bodies.json"
    (fresh.run_dir / "params.json").write_text(
        src_params.read_text(encoding="utf-8") if src_params.is_file() else "{}", encoding="utf-8"
    )
    (fresh.run_dir / "bodies.json").write_text(
        src_bodies.read_text(encoding="utf-8") if src_bodies.is_file() else "[]", encoding="utf-8"
    )
    (fresh.run_dir / "build.json").write_text(json.dumps(build), encoding="utf-8")

    src_mesh_dir = source_job.run_dir / "mesh"
    if (src_mesh_dir / "surface.json").is_file():
        shutil.copytree(src_mesh_dir, fresh.run_dir / "mesh", dirs_exist_ok=True)
    if (source_job.run_dir / "meshes").is_dir():
        shutil.copytree(source_job.run_dir / "meshes", fresh.run_dir / "meshes", dirs_exist_ok=True)

    fresh.mesh_info = json.loads(json.dumps(source_job.mesh_info)) if source_job.mesh_info else None
    fresh.mesh_options = json.loads(json.dumps(source_job.mesh_options)) if source_job.mesh_options else None
    (fresh.run_dir / "mesh_info.json").write_text(json.dumps(fresh.mesh_info), encoding="utf-8")
    (fresh.run_dir / "mesh_options.json").write_text(json.dumps(fresh.mesh_options), encoding="utf-8")
    fresh.state = "meshed" if fresh.mesh_info else "built"
    fresh.say("已基于当前对照几何创建可编辑计算会话；可修改网格密度、迎角或求解设置后点击「生成网格」/「求解」。")
    record = load_run(fresh.run_dir.name)
    record["log"] = list(fresh.log)
    record["readonly"] = False
    return fresh, record


def mesh_matches(job, size, alpha, sizes=None):
    opts = job.mesh_options or {}
    if not opts:
        return False
    is_design = bool((job.build or {}).get("design"))
    if not is_design and opts.get("alpha") != alpha:
        return False
    if sizes is not None:
        if len(sizes) > 1:
            return opts.get("sizes") == sizes
        if opts.get("sizes") == sizes:
            return True
        size = sizes[0]
    return opts.get("size") == size


def _build_one_mesh(job, design, spec, alpha, target_dir):
    """Build one mesh surface JSON into `target_dir` and return (surface_path, mesh_info, tag)."""
    from tools.web.benchmarks import build_benchmark_mesh, mesh_to_surface_dict, parse_size_spec

    target_dir.mkdir(parents=True, exist_ok=True)
    kind, val, label = parse_size_spec(spec)
    if design and design.get("kind") == "benchmark":
        model, meta = build_benchmark_mesh(design["name"], spec)
        surface = mesh_to_surface_dict(model, bench_id=design["name"], meta=meta)
        surf_path = target_dir / "surface.json"
        surf_path.write_text(json.dumps(surface), encoding="utf-8")
        info = dict(
            panels=len(model.faces),
            vertices=len(model.xyz),
            wake_groups=len(model.groups),
            wake_panels=sum(len(g.wake_faces) for g in model.groups),
            reference_area=float(model.reference_area),
            mesh_type="benchmark",
            tag=meta.get("tag", label),
            size_label=meta.get("size_label", label),
        )
        return surf_path, info, str(meta.get("tag", label))

    if design:
        from tools.design_library import design_mesh
        from tools.web.benchmarks import _edge_median
        from panel.loft_mesh import MeshConfig, PRESETS

        if kind == "preset":
            cfg = PRESETS[str(val)]
            tag = str(val)
        elif kind == "size":
            size = float(val)
            if not 0.05 <= size <= 10.0:
                raise ValueError("案例网格尺寸需在 0.05 至 10 m 内")
            cfg = MeshConfig(max(4, round(1.0 / size)), max(4, round(2.0 / size)), max(6, round(1.0 / size)))
            tag = f"{size:g} m"
        else:
            raise ValueError("设计库构型请使用数值尺寸 (m) 或 screen/design/check")
        model = design_mesh(design["name"], config=cfg)
        h_med = _edge_median(model)
        size_label = f"{cfg.chord}×{cfg.span} · h̄={h_med:.3f}m"
        surface = dict(
            schema="dpanel.full_wall.v1",
            design=dict(design, config=tag if tag in PRESETS else None),
            coordinates=model.xyz.tolist(),
            faces=model.faces.tolist(),
            mirror=False,
            symmetry=True,
            reference_area=model.reference_area,
            reference_chord=model.reference_chord,
            moment_reference=model.reference_point.tolist(),
        )
        surf_path = target_dir / "surface.json"
        surf_path.write_text(json.dumps(surface), encoding="utf-8")
        info = dict(
            panels=len(model.faces),
            vertices=len(model.xyz),
            wake_groups=len(model.groups),
            wake_panels=sum(len(g.wake_faces) for g in model.groups),
            mesh_type="design_library",
            tag=tag,
            size_label=size_label,
        )
        return surf_path, info, tag

    from tools.web.benchmarks import PRESET_SIZES

    if kind == "preset":
        size = float(PRESET_SIZES[str(val)])
        tag = f"{val} ({size:g}m)"
    elif kind == "size":
        size = float(val)
        tag = f"{size:g} m"
    else:
        raise ValueError("自定义几何请使用数值尺寸 (m) 或 screen/design/check")
    _, info = mesh_surface(job, (job.build or {}).get("params") or params_module.normalise({})[0], size, alpha)
    surf_src = job.run_dir / "mesh" / "surface.json"
    surf_dst = target_dir / "surface.json"
    if surf_src.resolve() != surf_dst.resolve():
        shutil.copy2(surf_src, surf_dst)
    info = dict(info, tag=tag, size_label=f"{size:g} m")
    return surf_dst, info, tag


def run_mesh(job, options):
    """Generate and save one or multiple solver meshes without starting the solve."""
    from tools.web.benchmarks import parse_size_list

    alpha = float(options.get("alpha", 4.0))
    raw_size = options.get("sizes") if "sizes" in options else options.get("size", 0.35)
    try:
        specs = parse_size_list(raw_size)
        job.mesh_info = None
        job.mesh_options = None
        job.result = None
        (job.run_dir / "summary.json").unlink(missing_ok=True)
        meshes_root = job.run_dir / "meshes"
        if meshes_root.exists():
            shutil.rmtree(meshes_root)
        job.state = "meshing"
        design = (job.build or {}).get("design")

        if len(specs) == 1:
            spec = specs[0]
            out = job.run_dir / "mesh"
            if out.exists():
                shutil.rmtree(out)
            _, mesh_info, tag = _build_one_mesh(job, design, spec, alpha, out)
            mesh_options = dict(size=spec, sizes=specs, alpha=alpha, tag=tag)
        else:
            job.say("开始多网格密度批量生成：共 %d 档 (%s)" % (len(specs), ", ".join(str(s) for s in specs)))
            levels_meta = []
            for idx, spec in enumerate(specs):
                job.check()
                sub = meshes_root / f"m{idx}"
                surf_path, info, tag = _build_one_mesh(job, design, spec, alpha, sub)
                levels_meta.append(
                    dict(
                        index=idx,
                        spec=spec,
                        tag=tag,
                        size_label=info.get("size_label", tag),
                        panels=int(info["panels"]),
                        wake_panels=int(info.get("wake_panels", 0)),
                        wake_groups=int(info.get("wake_groups", 0)),
                        mesh_type=info.get("mesh_type"),
                        surface=str(surf_path.relative_to(job.run_dir)),
                    )
                )
                job.say("  [%d/%d] %s -> 壁面 %d 面" % (idx + 1, len(specs), tag, info["panels"]))
            # Sort coarse -> fine so convergence curves progress monotonically by panel count.
            levels_meta.sort(key=lambda item: item["panels"])
            finest = levels_meta[-1]
            out = job.run_dir / "mesh"
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            shutil.copy2(job.run_dir / finest["surface"], out / "surface.json")
            mesh_info = dict(
                panels=finest["panels"],
                vertices=len(json.loads((out / "surface.json").read_text(encoding="utf-8")).get("coordinates") or []),
                wake_groups=finest["wake_groups"],
                wake_panels=finest["wake_panels"],
                mesh_type=finest.get("mesh_type"),
                multi_meshes=levels_meta,
            )
            mesh_options = dict(size=raw_size, sizes=specs, mesh_specs=levels_meta, alpha=alpha)

        job.check()
        job.mesh_info = mesh_info
        job.mesh_options = mesh_options
        (job.run_dir / "mesh_info.json").write_text(json.dumps(mesh_info), encoding="utf-8")
        (job.run_dir / "mesh_options.json").write_text(json.dumps(job.mesh_options), encoding="utf-8")
        job.state = "meshed"
        job.say("网格已生成，可以开始求解")
    except Cancelled as exc:
        job.state = "cancelled"
        job.say(str(exc))
    except Exception as exc:  # noqa: BLE001 - reported to the browser
        job.state = "error"
        job.error = "%s: %s" % (type(exc).__name__, exc)
        if "Non-manifold" in str(exc):
            job.error += "（网格过粗或展向站数过少：请减小网格尺寸或增加展向站数后重试）"
        job.say(job.error)
        (job.run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        job.finished = time.time()
        if job.proc is not None:
            try:
                job.proc.kill()
            except Exception:
                pass
            job.proc = None


def run_grass(job, options):
    """Differentiate the current production fixed-topology mesh in a child."""
    try:
        job.state = "solving"
        source = job.run_dir / "mesh" / "surface.json"
        if not source.is_file() or not job.mesh_info or not job.mesh_options:
            raise ValueError("请先生成当前 GRASS 计算网格")
        if job.mesh_info.get("mesh_type") != "grass_fixed_topology":
            raise ValueError("当前网格不是 GRASS 固定拓扑网格，机身/CAD 网格暂不支持此梯度")
        if float(options.get("alpha", 4.)) != job.mesh_options["alpha"]:
            raise ValueError("迎角已变化，请重新生成网格")
        kutta = str(options.get("kutta", "production"))
        if kutta not in ("production", "pressure", "potential_jump"):
            raise ValueError("未知 Kutta 闭合")
        job.say("使用当前正式求解网格计算 GRASS 固定尾迹梯度（闭合=%s）" % kutta)
        output = job.run_dir / "grass_result.json"
        code, log = _spawn(job, [sys.executable, "-m", "tools.web.grass_runner",
                                 "--input", str(source), "--out", str(output),
                                 "--alpha", str(job.mesh_options["alpha"]),
                                 "--kutta", kutta],
                           job.run_dir / "grass.log")
        if code != 0 or not output.is_file():
            lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            raise RuntimeError("GRASS 截面求解失败: " + " | ".join(lines[-5:]))
        job.result = json.loads(output.read_text(encoding="utf-8"))
        job.state = "done"
        job.say("梯度求解完成；结果仅作离散验证，气动精度尚未验收")
    except Cancelled as exc:
        job.state = "cancelled"
        job.say(str(exc))
    except Exception as exc:
        job.state = "error"
        job.error = "%s: %s" % (type(exc).__name__, exc)
        job.say(job.error)
    finally:
        job.finished = time.time()


def run_job(job, options):
    """Solve using the previously generated mesh (supports single or multi-density mesh convergence)."""
    from tools.web.benchmarks import parse_size_list

    alpha = float(options.get("alpha", 4.0))
    wake = str(options.get("wake", "fixed"))
    device = str(options.get("device", "cpu"))
    raw_size = options.get("sizes") if "sizes" in options else options.get("size", 0.35)
    iterations = int(options.get("iterations", 12))
    ncpu = int(options.get("ncpu", SOLVE_THREADS))
    try:
        specs = parse_size_list(raw_size)
        size = specs[0]
        if wake not in ("fixed", "free", "free_filament"):
            raise ValueError("未知尾迹方法")
        compute_devices.parse_device_id(device)
        surface = job.run_dir / "mesh" / "surface.json"
        if not surface.is_file() or not job.mesh_info or not job.mesh_options:
            raise ValueError("请先生成计算网格")
        if not mesh_matches(job, size, alpha, sizes=specs):
            raise ValueError("网格设置已变化，请重新生成网格")
        mesh_info = job.mesh_info
        job.check()
        job.state = "solving"
        reference = (job.build or {}).get("reference") or params_module.reference(
            (job.build or {}).get("params") or params_module.normalise({})[0])
        kutta = str(options.get("kutta", "production"))
        if kutta not in ("production", "pressure", "potential_jump"):
            raise ValueError("未知 Kutta 闭合")
        alphas = options.get("alphas")
        if alphas is not None:
            if (not isinstance(alphas, list) or not 2 <= len(alphas) <= 101
                    or any(type(a) not in (int, float) or not -90 <= a <= 90 for a in alphas)
                    or len(set(alphas)) != len(alphas) or options.get("sensitivity")):
                raise ValueError("批算需 2–101 个不重复的迎角（±90°），不支持敏感性")
            alphas = sorted(alphas)
        m = options.get("anderson_m", 4)
        radius = float(options.get("core_radius", .035))
        diffusion = float(options.get("diffusion", .04))
        near_wake_mode = options.get("near_wake_mode")
        if wake == "free_filament" and not near_wake_mode:
            near_wake_mode = "w1_strands"
        if type(m) is not int or not 0 <= m <= 12 or not 0 < radius <= 1 or not 0 <= diffusion <= 1:
            raise ValueError("请检查 Anderson 窗口、涡核半径与弥散系数")
        amr = options.get("amr")
        if amr is not None:
            from .solve_runner import validate_amr
            validate_amr(amr, wake, kutta, options.get("sensitivity"))
        mach = float(options.get("mach", 0.0))
        raw_disks = options.get("disks") or []
        disks_cfg = []
        if raw_disks:
            from panel.actuator_disk import coerce_disks
            disks_cfg = [d.to_dict() for d in coerce_disks(raw_disks)]
        if mach != 0.0:
            from panel.compressibility import validate_mach
            validate_mach(mach)
            if wake != "fixed" or amr is not None or options.get("sensitivity") or disks_cfg:
                raise ValueError("马赫数压缩性缩放仅支持无作动盘的固定尾迹主线（不含 AMR/敏感性）")

        design = (job.build or {}).get("design") or {}
        refs = design.get("references") or {}
        mesh_specs = (job.mesh_options or {}).get("mesh_specs") or []
        previous_result = job.result
        density_rows = []
        polar_series = []
        finest_result = None
        active_subdir = "solve"

        def _build_density_bundle(d_rows, p_series, f_res):
            finest_pt = d_rows[-1]
            for pt in d_rows:
                if finest_pt.get("CL") not in (None, 0) and pt.get("CL") is not None:
                    pt["CL_vs_finest_pct"] = 100.0 * (pt["CL"] / finest_pt["CL"] - 1.0)
                if finest_pt.get("CDi") not in (None, 0) and pt.get("CDi") is not None:
                    pt["CDi_vs_finest_pct"] = 100.0 * (pt["CDi"] / finest_pt["CDi"] - 1.0)
                if finest_pt.get("CD_pressure") not in (None, 0) and pt.get("CD_pressure") is not None:
                    pt["CDp_vs_finest_pct"] = 100.0 * (pt["CD_pressure"] / finest_pt["CD_pressure"] - 1.0)
            metrics = ["CL", "CDi", "CD_pressure"]
            if any(p.get("span_efficiency") is not None for p in d_rows) and "span_efficiency" in refs:
                metrics = ["span_efficiency", "CL", "CDi"]
            conv_title = "网格收敛性曲线（%s · α=%g°%s）" % (
                design.get("name") or "自定义几何",
                finest_pt["alpha"],
                f" · M={mach:g}" if mach > 0 else "",
            )
            convergence = dict(
                kind="mesh",
                title=conv_title,
                x_key="panels",
                x_label="壁面面元数",
                metrics=metrics,
                series=[
                    dict(
                        label="当前求解" + (f" (M={mach:g})" if mach > 0 else ""),
                        color="#5cc8f2",
                        points=[{k: v for k, v in p.items() if k not in ("field", "polar", "wall")} for p in d_rows],
                    )
                ],
                references=refs,
            )
            out_res = dict(f_res or {})
            out_res["mode"] = (
                out_res.get("mode") or ("fixed_polar" if wake == "fixed" else "free_polar")
                if alphas else out_res.get("mode", wake)
            )
            out_res["convergence"] = convergence
            out_res["density_rows"] = d_rows
            if refs:
                out_res["references"] = refs
            if p_series:
                out_res["reference_polars"] = dict(title="多密度网格极曲线对比", x_key="alpha", series=p_series)
            return out_res, finest_pt

        def _finalize_result(res_obj):
            raw_used = str(res_obj.get("assembly_device", device))
            gpu_name = res_obj.get("compute_gpu_name")
            if raw_used == "cuda" and gpu_name:
                device_used = f"cuda ({compute_devices._short_gpu_name(gpu_name)})"
            else:
                device_used = raw_used
            dev_label = compute_devices.short_device_label(device_used, gpu_name=gpu_name)
            if dev_label:
                res_obj["device_label"] = dev_label
            res_obj["options"] = dict(
                alpha=alpha, wake=wake, wall_formulation="galerkin",
                alphas=alphas, mach=mach, disks=disks_cfg, kutta=kutta, anderson_m=m, core_radius=radius,
                diffusion=diffusion, size=raw_size, sizes=specs, iterations=iterations, amr=amr,
                ncpu=ncpu, sensitivity=bool(options.get("sensitivity")), device_requested=device,
                device_used=device_used, solve_device=res_obj.get("solve_device", "cpu"),
                compute_host=res_obj.get("compute_host"), compute_gpu_name=gpu_name,
                compute_gpu_index=res_obj.get("compute_gpu_index"),
            )
            res_obj["mesh_info"] = mesh_info
            res_obj["alpha"] = alpha
            res_obj["seconds_total"] = time.time() - job.started
            (job.run_dir / "summary.json").write_text(json.dumps(res_obj), encoding="utf-8")
            return res_obj

        if len(specs) <= 1 or len(mesh_specs) <= 1:
            result = solve(job, surface, wake, alpha, iterations, reference, ncpu=ncpu, amr=amr,
                           alphas=alphas, anderson_m=m, core_radius=radius, diffusion=diffusion,
                           kutta=kutta, assembly_device=device, sensitivity=options.get("sensitivity", False),
                           mach=mach, disks=disks_cfg, near_wake_mode=near_wake_mode)
            result = _plain(result)
            if refs:
                result["references"] = refs
            if alphas:
                job.say("扫角完成：有效 %d/%d" % (sum(r["resolved"] for r in result["polar"]), len(alphas)))
            elif wake in ("free", "free_filament") and (not result.get("converged") or result.get("geometry_stable") is False):
                history = result.get("history") or []
                first = history[0]["CL"] if history else None
                last = result.get("CL")
                if first is not None and last is not None:
                    result["warning"] = ("自由尾迹未收敛（状态：%s）：CL 从 %+.3f 变化至 %+.3f。"
                                         % (result.get("status", "未知"), first, last))
                else:
                    result["warning"] = "自由尾迹未收敛（状态：%s）。" % result.get("status", "未知")
                job.say(result["warning"])
        else:
            job.say("开始网格收敛性批量计算：共 %d 档网格" % len(mesh_specs))
            palette = ["#7ea8d8", "#5cc8f2", "#67d996", "#f0c674", "#d68df0", "#ff9d5c"]
            for idx, mspec in enumerate(mesh_specs):
                job.check()
                active_subdir = f"solve_m{idx}"
                sub_surf = job.run_dir / mspec["surface"]
                job.say("  [%d/%d] 求解网格 %s（%d 面）..." % (idx + 1, len(mesh_specs), mspec["tag"], mspec["panels"]))
                res = solve(job, sub_surf, wake, alpha, iterations, reference, ncpu=ncpu, amr=amr,
                            alphas=alphas, anderson_m=m, core_radius=radius, diffusion=diffusion,
                            kutta=kutta, assembly_device=device, sensitivity=False, mach=mach,
                            disks=disks_cfg, near_wake_mode=near_wake_mode, solve_subdir=active_subdir)
                res = _plain(res)
                finest_result = res
                if alphas:
                    # Pick reference angle (4 deg if present, else middle angle) for mesh convergence summary.
                    p_rows = res.get("polar") or []
                    pick = next((r for r in p_rows if abs(r["alpha"] - 4.0) < 1e-6), None) or p_rows[len(p_rows) // 2]
                    row_entry = dict(
                        tag=mspec["tag"],
                        size_label=mspec.get("size_label", mspec["tag"]),
                        spec=mspec["spec"],
                        panels=mspec["panels"],
                        wake_panels=mspec.get("wake_panels", 0),
                        alpha=pick["alpha"],
                        CL=pick.get("CL"),
                        CDi=pick.get("CDi"),
                        CD_pressure=pick.get("CD_pressure"),
                        CM_y=pick.get("CM_y"),
                        resolved=bool(pick.get("resolved")),
                        seconds=res.get("runner_seconds", res.get("seconds")),
                        polar=p_rows,
                        wall=res.get("wall"),
                    )
                    polar_series.append(
                        dict(
                            label=f"{mspec['tag']} [{mspec.get('size_label', '')}] ({mspec['panels']}面)",
                            color=palette[idx % len(palette)],
                            dashed=(idx < len(mesh_specs) - 1),
                            points=[dict(alpha=r["alpha"], CL=r.get("CL"), CDi=r.get("CDi"),
                                         CD_pressure=r.get("CD_pressure"), CM_y=r.get("CM_y")) for r in p_rows],
                        )
                    )
                else:
                    row_entry = dict(
                        tag=mspec["tag"],
                        size_label=mspec.get("size_label", mspec["tag"]),
                        spec=mspec["spec"],
                        panels=mspec["panels"],
                        wake_panels=mspec.get("wake_panels", 0),
                        alpha=alpha,
                        CL=res.get("CL"),
                        CL_gamma=res.get("CL_gamma"),
                        CDi=res.get("CDi"),
                        CD_pressure=res.get("CD"),
                        CM_y=res.get("CM"),
                        span_efficiency=res.get("span_efficiency"),
                        residual=res.get("residual"),
                        unknowns=res.get("unknowns"),
                        resolved=(res.get("nonlinear", {}).get("success", True) if wake == "fixed" else bool(res.get("converged"))),
                        seconds=res.get("runner_seconds", res.get("seconds")),
                        field=res.get("field"),
                    )
                density_rows.append(row_entry)

            result, finest_pt = _build_density_bundle(density_rows, polar_series, finest_result)
            job.say("网格收敛批算完成：%d 档，最细 %d 面" % (len(density_rows), finest_pt["panels"]))

        result = _finalize_result(result)
        job.result = result
        job.state = "done"
        if not alphas and len(specs) <= 1:
            job.say("完成: CL=%s" % ("-" if result.get("CL") is None else "%+.6f" % result["CL"]))
    except Cancelled as exc:
        partial = None
        if len(specs) > 1 and len(mesh_specs) > 1 and density_rows:
            partial, _ = _build_density_bundle(density_rows, polar_series, finest_result)
            partial["cancelled"] = True
            partial["partial"] = True
            partial["completed_densities"] = len(density_rows)
            partial["requested_densities"] = len(mesh_specs)
            partial["warning"] = "求解已取消，当前展示已完成的 %d/%d 档网格结果。" % (len(density_rows), len(mesh_specs))
        else:
            p_file = job.run_dir / active_subdir / "partial_result.json"
            if p_file.is_file():
                try:
                    partial = _plain(json.loads(p_file.read_text(encoding="utf-8")))
                    if refs:
                        partial["references"] = refs
                    partial["cancelled"] = True
                    partial["partial"] = True
                    if partial.get("polar"):
                        done_a = partial.get("completed_angles", len(partial["polar"]))
                        req_a = partial.get("requested_angles", len(alphas) if alphas else done_a)
                        partial["warning"] = "求解已取消，当前展示已完成的 %d/%d 个迎角结果。" % (done_a, req_a)
                    elif partial.get("mode") == "free":
                        done_it = partial.get("completed_iterations", partial.get("iterations", 0))
                        partial["warning"] = "求解已取消，当前展示已完成至第 %d 轮自由尾迹迭代的结果。" % done_it
                    else:
                        partial["warning"] = "求解已取消，当前展示已完成的部分结果。"
                except (OSError, json.JSONDecodeError):
                    partial = None
        if partial is not None:
            job.result = _finalize_result(partial)
            job.state = "cancelled"
            job.say(partial["warning"])
        else:
            if previous_result is not None:
                job.result = previous_result
            job.state = "cancelled"
            job.say(str(exc) + ("（已保留上一次完成的结果）" if previous_result is not None else ""))
    except Exception as exc:  # noqa: BLE001 - reported to the browser
        job.state = "error"
        job.error = "%s: %s" % (type(exc).__name__, exc)
        if "Non-manifold" in str(exc):
            job.error += "（网格过粗或展向站数过少：请减小网格尺寸或增加展向站数后重试）"
        job.say(job.error)
        (job.run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        job.finished = time.time()
        if job.proc is not None:
            try:
                job.proc.kill()
            except Exception:
                pass
            job.proc = None
