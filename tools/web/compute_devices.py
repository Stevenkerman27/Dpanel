"""Local and remote SSH GPU compute device discovery, sync, and remote execution.

Supports:
  - Local CPU (`cpu`)
  - Local CUDA GPU (`cuda`, assembly/velocity on GPU, linear solve on CPU)
  - Remote SSH GPU servers (`remote:<host_id>:auto`, `remote:<host_id>:gpu<idx>`)
    configured in `tools/web/compute_targets.json` (or `DPANEL_COMPUTE_TARGETS`).
    Remote high-VRAM workstation GPUs (e.g. RTX PRO 6000) offload both assembly
    and dense linear algebra (`--solve-device cuda`) to minimize CPU usage on
    heavily loaded shared servers.
"""
from __future__ import annotations

import gzip
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "compute_targets.json"
CACHE_TTL_SECONDS = 20.0

_CACHE_LOCK = threading.Lock()
_REMOTE_CACHE: dict[str, tuple[float, dict]] = {}
_LOCAL_GPU_CACHE: dict | None = None


def _load_remote_hosts() -> list[dict]:
    path = Path(os.environ.get("DPANEL_COMPUTE_TARGETS", str(DEFAULT_CONFIG)))
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    hosts = data.get("remote_hosts") or []
    return [h for h in hosts if isinstance(h, dict) and h.get("id") and h.get("ssh")]


def get_remote_host(host_id: str) -> dict | None:
    for host in _load_remote_hosts():
        if host["id"] == host_id:
            return host
    return None


def _short_gpu_name(name: str) -> str:
    text = str(name or "GPU").strip()
    for prefix in ("NVIDIA ", "GeForce "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    text = text.replace("Blackwell Workstation Edition", "").replace("Workstation Edition", "")
    return " ".join(text.split())


def local_gpu_name() -> str | None:
    info = _probe_local_cuda()
    return info["name"] if info.get("available") else None


def device_metadata(device: str) -> dict[str, str]:
    """Return consistent `device` + `device_name` metadata for verification JSON files."""
    dev = str(device or "cpu").strip().lower()
    if dev == "cuda":
        gpu = local_gpu_name()
        return dict(device="cuda", device_name=gpu or "CUDA")
    return dict(device=dev, device_name="CPU" if dev == "cpu" else str(device))


def short_device_label(device_id: str | None = None, *, gpu_name: str | None = None) -> str:
    """Return a compact display tag such as `RTX 5060`, `RTX PRO 6000`, or `CPU`."""
    if gpu_name:
        return _short_gpu_name(gpu_name)
    raw = str(device_id or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    if low == "cpu":
        return "CPU"
    if low == "cuda":
        name = local_gpu_name()
        return _short_gpu_name(name) if name else "CUDA"
    if "(" in raw and ")" in raw:
        inner = raw.split("(", 1)[1].rsplit(")", 1)[0].strip()
        if "·" in inner:
            return inner.split("·")[-1].strip()
        return inner
    return raw


_CUDA_PROBE_SCRIPT = (
    "import json, torch\n"
    "info = {'available': False, 'name': None, 'total_mib': 0, 'free_mib': 0}\n"
    "if torch.cuda.is_available():\n"
    "    props = torch.cuda.get_device_properties(0)\n"
    "    free_b, total_b = torch.cuda.mem_get_info(0)\n"
    "    info = {'available': True, 'name': props.name, "
    "'total_mib': int(total_b // (1024 * 1024)), 'free_mib': int(free_b // (1024 * 1024))}\n"
    "print(json.dumps(info))\n"
)


def _probe_local_cuda() -> dict:
    """Probe local CUDA in a short-lived subprocess so the HTTP server never imports torch."""
    global _LOCAL_GPU_CACHE
    with _CACHE_LOCK:
        if _LOCAL_GPU_CACHE is not None:
            return _LOCAL_GPU_CACHE
    info = dict(available=False, name=None, total_mib=0, free_mib=0)
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _CUDA_PROBE_SCRIPT],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if lines:
                parsed = json.loads(lines[-1])
                if isinstance(parsed, dict):
                    info = dict(
                        available=bool(parsed.get("available")),
                        name=parsed.get("name"),
                        total_mib=int(parsed.get("total_mib") or 0),
                        free_mib=int(parsed.get("free_mib") or 0),
                    )
    except Exception:  # noqa: BLE001
        pass
    with _CACHE_LOCK:
        _LOCAL_GPU_CACHE = info
    return info


def _ssh_base_cmd(ssh_target: str, timeout: int = 5) -> list[str]:
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(timeout)}",
        "-o", "StrictHostKeyChecking=accept-new",
        ssh_target,
    ]


def probe_remote_host(host_cfg: dict, *, refresh: bool = False, timeout: int = 3) -> dict:
    """Query live GPU inventory on a configured remote host via SSH."""
    host_id = host_cfg["id"]
    now = time.time()
    with _CACHE_LOCK:
        cached = _REMOTE_CACHE.get(host_id)
        if not refresh and cached and (now - cached[0]) < CACHE_TTL_SECONDS:
            return cached[1]

    remote_cmd = (
        "nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    result = dict(reachable=False, gpus=[], error=None)
    try:
        proc = subprocess.run(
            _ssh_base_cmd(host_cfg["ssh"], timeout=timeout) + [remote_cmd],
            capture_output=True,
            text=True,
            timeout=timeout + 4,
            check=False,
        )
        if proc.returncode == 0:
            gpus = []
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    try:
                        gpus.append(dict(
                            index=int(parts[0]),
                            name=parts[1],
                            total_mib=int(float(parts[2])),
                            free_mib=int(float(parts[3])),
                            utilization_gpu=int(float(parts[4])),
                        ))
                    except ValueError:
                        continue
            result = dict(reachable=True, gpus=gpus, error=None)
        else:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            result["error"] = err[-1] if err else f"ssh exit {proc.returncode}"
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)

    with _CACHE_LOCK:
        _REMOTE_CACHE[host_id] = (time.time(), result)
    return result


def discover_devices(*, refresh: bool = False, default_local_threads: int = 4) -> list[dict]:
    """Build the ordered list of local + remote compute devices for the Web UI and API."""
    cpu_count = os.cpu_count() or 1
    local_cuda = _probe_local_cuda()
    devices = [
        dict(
            id="cpu",
            label=f"本机 CPU（{cpu_count} 线程可用）",
            kind="local",
            available=True,
            assembly_device="cpu",
            solve_device="cpu",
            default_ncpu=default_local_threads,
            max_ncpu=cpu_count,
        ),
        dict(
            id="cuda",
            label=(
                f"本机 GPU · {_short_gpu_name(local_cuda['name'])} "
                f"({local_cuda['total_mib'] / 1024:.1f} GB · GPU装配+CPU求解)"
                if local_cuda["available"] else "本机 CUDA GPU"
            ),
            kind="local",
            available=bool(local_cuda["available"]),
            assembly_device="cuda",
            solve_device="cpu",
            default_ncpu=default_local_threads,
            max_ncpu=cpu_count,
            gpu_name=local_cuda["name"],
            total_mib=local_cuda["total_mib"],
            free_mib=local_cuda["free_mib"],
        ),
    ]

    for host in _load_remote_hosts():
        host_id = host["id"]
        ssh_addr = host["ssh"].split("@")[-1]
        solve_dev = str(host.get("solve_device", "cuda"))
        default_ncpu = int(host.get("default_ncpu", 2))
        max_ncpu = int(host.get("max_ncpu", 16))
        probe = probe_remote_host(host, refresh=refresh)
        if not probe["reachable"] or not probe["gpus"]:
            reason = probe.get("error") or "离线/无可用 GPU"
            devices.append(dict(
                id=f"remote:{host_id}:auto",
                label=f"{host.get('label', ssh_addr)}（离线：{reason[:40]}）",
                kind="remote",
                host_id=host_id,
                gpu_index=None,
                available=False,
                assembly_device="cuda",
                solve_device=solve_dev,
                default_ncpu=default_ncpu,
                max_ncpu=max_ncpu,
            ))
            continue

        gpus = sorted(probe["gpus"], key=lambda g: (-g["free_mib"], g["utilization_gpu"], g["index"]))
        best = gpus[0]
        short_best = _short_gpu_name(best["name"])
        mode_tag = "全GPU" if solve_dev == "cuda" else "GPU装配"
        devices.append(dict(
            id=f"remote:{host_id}:auto",
            label=f"远程 {short_best} · 自动选最闲卡 ({ssh_addr} · 当前最闲 #{best['index']} {best['free_mib']/1024:.0f}GB · {mode_tag})",
            kind="remote",
            host_id=host_id,
            gpu_index=None,
            available=True,
            assembly_device="cuda",
            solve_device=solve_dev,
            default_ncpu=default_ncpu,
            max_ncpu=max_ncpu,
            gpu_name=best["name"],
            free_mib=best["free_mib"],
            total_mib=best["total_mib"],
        ))
        for gpu in gpus:
            short = _short_gpu_name(gpu["name"])
            devices.append(dict(
                id=f"remote:{host_id}:gpu{gpu['index']}",
                label=(
                    f"远程 {short} #{gpu['index']} ({ssh_addr} · "
                    f"空闲 {gpu['free_mib']/1024:.1f}/{gpu['total_mib']/1024:.0f} GB · "
                    f"负载 {gpu['utilization_gpu']}% · {mode_tag})"
                ),
                kind="remote",
                host_id=host_id,
                gpu_index=gpu["index"],
                available=True,
                assembly_device="cuda",
                solve_device=solve_dev,
                default_ncpu=default_ncpu,
                max_ncpu=max_ncpu,
                gpu_name=gpu["name"],
                free_mib=gpu["free_mib"],
                total_mib=gpu["total_mib"],
                utilization_gpu=gpu["utilization_gpu"],
            ))
    return devices


def parse_device_id(device_id: str) -> dict:
    """Validate and resolve a device identifier (`cpu`, `cuda`, `remote:<host>:<slot>`)."""
    text = str(device_id or "cpu").strip()
    if text in ("cpu", "cuda"):
        return dict(id=text, kind="local", assembly_device=text, solve_device="cpu")
    if text.startswith("remote:"):
        parts = text.split(":")
        if len(parts) == 3:
            _, host_id, slot = parts
            host = get_remote_host(host_id)
            if host is None:
                raise ValueError(f"未知远程计算节点: {host_id}")
            if slot == "auto":
                gpu_index = None
            elif slot.startswith("gpu") and slot[3:].isdigit():
                gpu_index = int(slot[3:])
            else:
                raise ValueError(f"未知远程 GPU 槽位: {slot}")
            return dict(
                id=text,
                kind="remote",
                host_id=host_id,
                host=host,
                gpu_index=gpu_index,
                assembly_device="cuda",
                solve_device=str(host.get("solve_device", "cuda")),
            )
    raise ValueError(f"未知计算设备: {device_id}")


def _remote_repo_path(host_cfg: dict) -> str:
    return str(host_cfg.get("repo") or host_cfg.get("dataset_repo") or "/mnt/sda/zyx/Dpanel")


def sync_remote_code(host_cfg: dict, *, say=None, allow_dirty: bool = False) -> str:
    """Sync committed HEAD to the remote bare repository + single worktree via ``sync_code_to_server.ps1``."""
    script = ROOT / "sync_code_to_server.ps1"
    if not script.is_file():
        raise FileNotFoundError(f"Missing sync script: {script}")
    host_id = str(host_cfg.get("id") or "")
    cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    if host_id:
        cmd.extend(["-Server", host_id])
    if allow_dirty:
        cmd.append("-AllowDirty")
    if say:
        say(f"通过 Git bare 仓库同步代码到 {host_cfg['ssh']} ({_remote_repo_path(host_cfg)})...")
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        raise RuntimeError(f"Git 同步代码到远程服务器失败: {detail}")
    head_proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=10, check=False,
    )
    return head_proc.stdout.strip() if head_proc.returncode == 0 else "synced"


def _ensure_remote_worktree(host_cfg: dict, *, say=None) -> str:
    """Ensure the single Git-managed remote worktree exists without creating duplicate src trees."""
    repo = _remote_repo_path(host_cfg)
    probe = subprocess.run(
        _ssh_base_cmd(host_cfg["ssh"], timeout=8) + [f"test -d {shlex.quote(repo + '/panel')} && echo OK"],
        capture_output=True, text=True, timeout=15, check=False,
    )
    if probe.returncode == 0 and probe.stdout.strip() == "OK":
        return repo
    sync_remote_code(host_cfg, say=say, allow_dirty=True)
    return repo


def run_remote_solve(
    job,
    target: dict,
    surface: Path,
    out_dir: Path,
    log_path: Path,
    *,
    wake: str,
    alpha: float,
    iterations: int,
    reference: dict,
    ncpu: int,
    kutta: str,
    sensitivity: bool = False,
    alphas=None,
    anderson_m: int = 4,
    core_radius: float = 0.035,
    diffusion: float = 0.04,
    amr=None,
    mach: float = 0.0,
    disks=None,
    forward_fn=None,
    cancelled_exc=RuntimeError,
) -> dict:
    """Execute `tools.web.solve_runner` on a remote SSH GPU server and return result dict."""
    host_cfg = target["host"]
    ssh_target = host_cfg["ssh"]
    python_bin = host_cfg.get("python", "python3")
    solve_device = target["solve_device"]
    assembly_device = target["assembly_device"]
    max_ncpu = int(host_cfg.get("max_ncpu", 16))
    effective_ncpu = max(1, min(int(ncpu), max_ncpu))

    # 1. Pick target GPU (auto selects the card with most free VRAM)
    probe = probe_remote_host(host_cfg, refresh=True, timeout=5)
    if not probe["reachable"] or not probe["gpus"]:
        raise RuntimeError(f"无法连接远程 GPU 服务器 {ssh_target}: {probe.get('error') or '无可用 GPU'}")
    gpu_index = target["gpu_index"]
    if gpu_index is None:
        chosen = max(probe["gpus"], key=lambda g: (g["free_mib"], -g["utilization_gpu"], -g["index"]))
        gpu_index = chosen["index"]
    else:
        chosen = next((g for g in probe["gpus"] if g["index"] == gpu_index), None)
        if chosen is None:
            raise RuntimeError(f"远程服务器 {ssh_target} 不存在 GPU #{gpu_index}")

    job.say(
        f"远程计算节点: {ssh_target} · GPU #{gpu_index} "
        f"({_short_gpu_name(chosen['name'])}, 空闲 {chosen['free_mib']/1024:.1f} GB, "
        f"装配={assembly_device.upper()}, 求解={solve_device.upper()}, CPU线程={effective_ncpu})"
    )

    # 2. Verify single Git-managed remote worktree (no duplicate tar-sync src tree)
    remote_repo = _ensure_remote_worktree(host_cfg, say=job.say)
    job.check()

    # 3. Upload gzipped surface.json to a transient job dir under <remote_repo>/runs/web_jobs
    remote_job_id = f"{job.run_dir.name}_{uuid.uuid4().hex[:6]}"
    rel_job = f"runs/web_jobs/{remote_job_id}"
    remote_job = f"{remote_repo}/{rel_job}"
    surface_gz = gzip.compress(Path(surface).read_bytes(), compresslevel=5)
    prep_cmd = f"mkdir -p {shlex.quote(remote_job + '/out')} && gzip -dc > {shlex.quote(remote_job + '/surface.json')}"
    prep = subprocess.run(
        _ssh_base_cmd(ssh_target, timeout=10) + [prep_cmd],
        input=surface_gz,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if prep.returncode != 0:
        err = (prep.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"上传网格文件到远程服务器失败: {err}")
    job.check()

    # 4. Build remote solve_runner CLI command in <remote_repo>
    runner_args = [
        python_bin, "-u", "-m", "tools.web.solve_runner",
        "--surface", f"{rel_job}/surface.json",
        "--out", f"{rel_job}/out",
        "--wake", wake,
        "--alpha", "%g" % float(alpha),
        "--iterations", str(int(iterations)),
        "--reference", json.dumps(reference or {}),
        "--wall-formulation", "galerkin",
        "--ncpu", str(effective_ncpu),
        "--assembly-device", assembly_device,
        "--solve-device", solve_device,
        "--kutta", kutta,
    ]
    if alphas is not None:
        runner_args.extend(["--fields", "--alphas", *map(str, alphas)])
    if float(mach) != 0.0:
        runner_args.extend(["--mach", "%g" % float(mach)])
    if disks:
        runner_args.extend(["--disks", json.dumps(disks)])
    if wake != "fixed":
        runner_args.extend([
            "--anderson-m", str(anderson_m),
            "--core-radius", str(core_radius),
            "--diffusion", str(diffusion),
        ])
    if amr:
        runner_args.extend(["--amr", json.dumps(amr)])
    if sensitivity:
        runner_args.append("--sensitivity")

    quoted_runner = " ".join(shlex.quote(arg) for arg in runner_args)
    env_prefix = (
        f"CUDA_VISIBLE_DEVICES={int(gpu_index)} "
        f"OMP_NUM_THREADS={effective_ncpu} "
        f"OPENBLAS_NUM_THREADS={effective_ncpu} "
        f"MKL_NUM_THREADS={effective_ncpu} "
        f"PYTHONIOENCODING=utf-8 "
        f"PYTHONPATH=."
    )
    # Record PID so cancellation cleanly terminates the remote GPU worker too.
    remote_exec = f"cd {shlex.quote(remote_repo)} && echo $$ > {shlex.quote(rel_job + '/runner.pid')} && exec env {env_prefix} {quoted_runner}"

    def _cleanup_remote(*, kill_pid: bool = False):
        kill_part = (
            f"if [ -f {remote_job}/runner.pid ]; then "
            f"kill -TERM $(cat {remote_job}/runner.pid) 2>/dev/null || true; "
            f"sleep 0.2; kill -KILL $(cat {remote_job}/runner.pid) 2>/dev/null || true; fi; "
            if kill_pid else ""
        )
        try:
            subprocess.run(
                _ssh_base_cmd(ssh_target, timeout=5) + [f"{kill_part}rm -rf {remote_job}"],
                capture_output=True,
                timeout=15,
                check=False,
            )
        except Exception:  # noqa: BLE001
            pass

    emitted = [0]
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
            job.proc = subprocess.Popen(
                _ssh_base_cmd(ssh_target, timeout=10) + [remote_exec],
                cwd=str(ROOT),
                stdout=fh,
                stderr=subprocess.STDOUT,
            )
            while job.proc.poll() is None:
                if job.cancel.is_set():
                    job.proc.kill()
                    job.proc.wait()
                    job.proc = None
                    _cleanup_remote(kill_pid=True)
                    raise cancelled_exc("用户取消")
                if forward_fn is not None:
                    forward_fn(job, log_path, emitted)
                time.sleep(0.3)
            code = job.proc.returncode
        job.proc = None
        if forward_fn is not None:
            forward_fn(job, log_path, emitted)

        if code != 0:
            lines = [
                line.strip()
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
            raise RuntimeError(f"远程求解进程异常退出 (exit {code})：{' | '.join(lines[-5:])}")

        # 5. Pull gzipped result.json back to local out_dir
        pull = subprocess.run(
            _ssh_base_cmd(ssh_target, timeout=10) + [f"gzip -c {remote_job}/out/result.json"],
            capture_output=True,
            timeout=120,
            check=False,
        )
        if pull.returncode != 0 or not pull.stdout:
            err = (pull.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"回传远程计算结果失败: {err}")
        raw_result = gzip.decompress(pull.stdout)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_bytes(raw_result)
        result = json.loads(raw_result.decode("utf-8"))
        result["compute_device"] = target["id"]
        result["compute_host"] = ssh_target
        result["compute_gpu_index"] = gpu_index
        result["compute_gpu_name"] = chosen["name"]
        result["assembly_device"] = f"{target['id']} (GPU#{gpu_index} · {_short_gpu_name(chosen['name'])})"
        return result
    finally:
        _cleanup_remote(kill_pid=False)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and sync DPanel compute devices")
    parser.add_argument("--list", action="store_true", help="List available local and remote compute devices")
    parser.add_argument("--refresh", action="store_true", help="Force refresh remote GPU probe")
    parser.add_argument("--sync", metavar="HOST_ID", help="Sync code to a configured remote host")
    args = parser.parse_args()
    if args.sync:
        host = get_remote_host(args.sync)
        if host is None:
            raise SystemExit(f"Unknown remote host: {args.sync}")
        h = sync_remote_code(host, say=print)
        print(f"Synced {args.sync} ({host['ssh']}): {h}")
    if args.list or not args.sync:
        for dev in discover_devices(refresh=args.refresh):
            print(f"{dev['id']:22s} avail={str(dev['available']):5s}  {dev['label']}")


if __name__ == "__main__":
    main()
