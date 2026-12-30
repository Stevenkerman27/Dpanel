"""Dataset random-sampling loaders for the Web workbench (DPanel + latest RANS head).

Supports classified random sampling across the Unified 5-Fold RANS Database
(blendednet, double_delta, optiwing3d, mf_vortexnet) plus the zero-shot PROWIM
wind-tunnel benchmark. When datasets reside on the configured remote SSH server
the isolated preview worker selects an idle GPU at startup or runs on CPU.
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading

from tools.web import compute_devices

ROOT = Path(__file__).resolve().parents[2]
LOCAL_MANIFEST = ROOT / "data" / "unified_rans_v1" / "unified_cv5_manifest.json"
REMOTE_REPO_DEFAULT = "/mnt/sda/zyx/Dpanel"

DATASET_GROUP = "数据集随机对照（固定尾迹 · 四视图）"
DATASET_CATALOG: tuple[dict[str, str], ...] = (
    dict(id="dataset:blendednet", key="blendednet", label="BlendedNet · BWB 翼身融合（8,543 · 随机）"),
    dict(id="dataset:double_delta", key="double_delta", label="Double-Delta · 双三角翼（2,335 · 随机）"),
    dict(id="dataset:optiwing3d", key="optiwing3d", label="OptiWing3D · 三维优化翼（804 · 随机）"),
    dict(id="dataset:mf_vortexnet", key="mf_vortexnet", label="MF-VortexNet · 多保真涡流（608 · 随机）"),
    dict(id="dataset:cocoanet", key="cocoanet", label="COCOANet · 整机（压力场与载荷）"),
    dict(id="dataset:uav_aid", key="uav_aid", label="UAV-AID · 无人机翼（重建外形与载荷）"),
    dict(id="dataset:prowim", key="prowim", label="PROWIM 风洞 · 零样本外推（随机）"),
    dict(id="dataset:all", key="all", label="全部数据集（随机抽样）"),
)
DATASET_LABELS = {d["key"]: d["label"].split("（", 1)[0] for d in DATASET_CATALOG}

FREEASS_GROUP = "freeAss 多变构型半模随机实验（固定 / 自由尾迹）"
FREEASS_CACHE_DIR = ROOT / "runs" / "web" / "freeass_showcase_cache"
FREEASS_FIXTURE_DIR = ROOT / "cases" / "freeass_showcase"
FREEASS_CATALOG: tuple[dict[str, str], ...] = (
    dict(id="freeass:free_random", key="free_random", label="freeAss · 自由生长任意拓扑（free_random · 随机半模）"),
    dict(id="freeass:box_joined_wing", key="box_joined_wing", label="freeAss · 盒式/联结翼（box_joined_wing · 随机半模）"),
    dict(id="freeass:canard_layout", key="canard_layout", label="freeAss · 鸭式布局（canard_layout · 随机半模）"),
    dict(id="freeass:conventional_center_prop", key="conventional_center_prop", label="freeAss · 常规单发（conventional_center_prop · 随机半模）"),
    dict(id="freeass:conventional_wing_prop", key="conventional_wing_prop", label="freeAss · 常规双发/多发（conventional_wing_prop · 随机半模）"),
    dict(id="freeass:flying_wing_pod", key="flying_wing_pod", label="freeAss · 飞翼吊舱（flying_wing_pod · 随机半模）"),
    dict(id="freeass:pure_flying_wing", key="pure_flying_wing", label="freeAss · 纯飞翼（pure_flying_wing · 随机半模）"),
    dict(id="freeass:strut_braced_multi_prop", key="strut_braced_multi_prop", label="freeAss · 撑杆多发（strut_braced_multi_prop · 随机半模）"),
    dict(id="freeass:t_tail_layout", key="t_tail_layout", label="freeAss · T 尾布局（t_tail_layout · 随机半模）"),
    dict(id="freeass:three_surface_layout", key="three_surface_layout", label="freeAss · 三翼面（three_surface_layout · 随机半模）"),
    dict(id="freeass:twin_boom_bridge", key="twin_boom_bridge", label="freeAss · 双尾撑桥翼（twin_boom_bridge · 随机半模）"),
    dict(id="freeass:twin_fuselage", key="twin_fuselage", label="freeAss · 双机身（twin_fuselage · 随机半模）"),
    dict(id="freeass:v_tail_layout", key="v_tail_layout", label="freeAss · V 尾布局（v_tail_layout · 随机半模）"),
    dict(id="freeass:random", key="random", label="freeAss · 全部构型随机抽样（半模）"),
)
FREEASS_FAMILIES = tuple(d["key"] for d in FREEASS_CATALOG if d["key"] != "random")
FREEASS_LABELS = {d["key"]: d["label"].split("（", 1)[0] for d in FREEASS_CATALOG}


def is_dataset_bench_id(bench_id: str) -> bool:
    s = str(bench_id or "")
    return s.startswith("dataset:") or s.startswith("freeass:")


def list_dataset_benchmarks() -> list[dict[str, str]]:
    _, mesher = _current_mesh_versions()
    freeass_group = f"freeAss 多变构型半模随机实验（{mesher} · Track 1 / Track 2）"
    return (
        [dict(id=d["id"], group=DATASET_GROUP,
              label=d["label"]) for d in DATASET_CATALOG]
        + [dict(id=d["id"], group=freeass_group, label=d["label"]) for d in FREEASS_CATALOG]
    )


def _current_mesh_versions() -> tuple[str, str]:
    """Read active mesh config version without importing panel.neural (torch)."""
    cfg_path = ROOT / "panel" / "neural" / "configs" / "rans_mesh_smoothing_latest.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return str(cfg_data["config_version"]), "gmsh_contour_metric"


_SAMPLER_FP_CACHE: tuple[tuple, dict[str, str]] | None = None
_SAMPLER_FP_FILES = (
    "panel/neural/configs/rans_mesh_smoothing_latest.json",
    "panel/configs/dpanel_solver_latest.json",
    "panel/contour_skin.py",
    "panel/metric_skin.py",
    "panel/skin_mesh.py",
    "panel/universal_mesher.py",
    "panel/half_surface_mesh.py",
    "panel/loft_mesh.py",
    "panel/automatic_wake.py",
    "panel/p1_wake_collision_w1.py",
    "panel/p1_compact_wake.py",
    "panel/neural/exact_bridge.py",
    "panel/neural/features.py",
    "tools/neural/external_adapters.py",
    "tools/neural/raw_dataset_preview.py",
    "tools/neural/audit_cocoanet.py",
    "tools/neural/sample_dataset_case.py",
    "tools/neural/live_fixed_preview.py",
    "tools/neural/contour_preview_mesh.py",
    "tools/web/wake_display.py",
)


def _probe_sampler_fingerprints(*, include_ckpt_tag: bool = False) -> dict[str, str]:
    """Compute sampler/contour fingerprints via a cached short-lived subprocess (no torch in HTTP server)."""
    global _SAMPLER_FP_CACHE
    sig_items: list[tuple[str, int, int]] = []
    for rel in _SAMPLER_FP_FILES:
        p = ROOT / rel
        if p.is_file():
            st = p.stat()
            sig_items.append((rel, st.st_mtime_ns, st.st_size))
        else:
            sig_items.append((rel, -1, -1))
    models_root = ROOT / "models" / "rans_head"
    surr_root = ROOT / "models" / "panel_surrogate"
    if include_ckpt_tag:
        for mr in (models_root, surr_root):
            if mr.is_dir():
                for p in sorted(mr.rglob("best.pt")):
                    st = p.stat()
                    sig_items.append((str(p.relative_to(ROOT)), st.st_mtime_ns, st.st_size))
    sig = (bool(include_ckpt_tag), tuple(sig_items))
    if _SAMPLER_FP_CACHE is not None and _SAMPLER_FP_CACHE[0] == sig:
        return _SAMPLER_FP_CACHE[1]
    script = (
        "import json\n"
        "from tools.neural.mesh_cache import current_web_sampler_fingerprint\n"
        "from tools.neural.contour_preview_mesh import fingerprint\n"
        "out = {'web_fp': current_web_sampler_fingerprint(), 'contour_fp': fingerprint()}\n"
    )
    if include_ckpt_tag:
        script += (
            "from tools.neural.sample_dataset_case import latest_neural_checkpoint_tags\n"
            "out['ckpt_tag'] = latest_neural_checkpoint_tags()\n"
        )
    else:
        script += "out['ckpt_tag'] = 'na'\n"
    script += "print(json.dumps(out))\n"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"采样指纹探测失败：{proc.stderr.strip()[-400:]}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    data = json.loads(lines[-1])
    _SAMPLER_FP_CACHE = (sig, data)
    return data


def _ensure_latest_cache_dir_pure(cache_dir: Path, expected_fp: str) -> None:
    """Keep cache directory aligned with expected_fp without importing panel.neural."""
    import shutil
    import uuid

    meta_path = cache_dir / "cache_meta.json"
    if cache_dir.is_dir() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("schema") == "dpanel_unified_mesh_cache_v1" and str(meta.get("meshing_fp")) == str(expected_fp):
                return
        except Exception:
            pass
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_name(f"{meta_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(
        json.dumps({"schema": "dpanel_unified_mesh_cache_v1", "meshing_fp": str(expected_fp)}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, meta_path)


def _load_freeass_cache_payload(
    family: str,
    *,
    seed: int | None = None,
    track: str = "track2",
    mesh_only: bool = False,
) -> tuple[dict, str]:
    import random

    if track not in ("track1", "track2"):
        raise ValueError(f"未知的求解路径 track={track!r}（仅支持 'track1' / 'track2'）")
    deterministic = seed is not None
    used_seed = int(seed) if deterministic else random.SystemRandom().randint(1, 2_147_483_646)
    need_ckpt = bool(track == "track1" and not mesh_only)
    fps = _probe_sampler_fingerprints(include_ckpt_tag=need_ckpt)
    ckpt_tag = fps["ckpt_tag"] if need_ckpt else "na"
    sampler_fp = fps["web_fp"] + "_" + fps["contour_fp"] + "_w1v2"
    _ensure_latest_cache_dir_pure(FREEASS_CACHE_DIR, sampler_fp)
    mode_tag = "mesh" if mesh_only else track
    cache_path = FREEASS_CACHE_DIR / f"{family}_s{used_seed}_{sampler_fp}_{mode_tag}_{ckpt_tag}.json"
    if deterministic and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8")), "local-seed-cache"

    # Build via subprocess (-B / PYTHONDONTWRITEBYTECODE=1) so gmsh never runs inside HTTP
    # server threads and D:/3D/Projects/freeAss remains 100% read-only without .pyc writes.
    wake_mode_str = "fixed" if track == "track1" else "free_filament"
    script = (
        "import sys; sys.dont_write_bytecode = True\n"
        "import json, time, numpy as np, torch\n"
        "from panel.universal_mesher import freeass_spec_to_geometry3d\n"
        "from tools.neural.contour_preview_mesh import MESHER, from_geometry\n"
        "from panel.neural import build_panel_mesh, load_dpanel_solver_config, load_rans_mesh_smoothing_config, panel_state_acceptance, preferred_solve_device, solve_exact_panel_outlet\n"
        "from panel.mesh_quality import compute_mesh_quality_metrics\n"
        "from panel.wake_far_field import EXTENSION\n"
        "from tools.neural.freeass_sampler import sample_freeass_aircraft_spec\n"
        "from tools.web.params import plain as _plain\n"
        "from tools.web.solve_runner import _format_group_rows, _format_history_row\n"
        "from tools.web.wake_display import extract_wake_display_overlay\n"
        "t0 = time.perf_counter()\n"
        f"fam = {family!r}\n"
        f"used_seed = {int(used_seed)}\n"
        f"track = {track!r}\n"
        f"wake_mode_used = {wake_mode_str!r}\n"
        "rcfg = load_rans_mesh_smoothing_config()\n"
        "scfg = load_dpanel_solver_config()\n"
        "spec = sample_freeass_aircraft_spec(fam, seed=used_seed)\n"
        "xyz, faces, meta = from_geometry(freeass_spec_to_geometry3d(spec), return_meta=True)\n"
        f"if {bool(mesh_only)!r}:\n"
        "    from tools.neural.sample_dataset_case import _build_preview_payload\n"
        "    geom_id = str(spec.get('geom_id', f'{fam}_s{used_seed}'))\n"
        "    out = _build_preview_payload(dataset='freeass_showcase', geom_name=geom_id, case_name=geom_id,\n"
        "        split_label='freeAss', alpha_deg=4.0, mach=0.0, reynolds=3e6, xyz=xyz, faces=faces,\n"
        "        ref_area=spec['reference_area'], ref_chord=spec['reference_chord'],\n"
        "        ref_point=spec.get('reference_point', (0., 0., 0.)), cp_proj=None, loads_true=(None, None, None),\n"
        "        geom_cases=[], export_mode=MESHER, t0=t0)\n"
        "    out.pop('_native')\n"
        "    out.update(source_seed=used_seed, family=spec.get('family', fam))\n"
        "    print('__JSON_START__', json.dumps(out), '__JSON_END__', sep='\\n')\n"
        "    sys.exit(0)\n"
        "q = compute_mesh_quality_metrics(xyz, faces)\n"
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "solve_dev = preferred_solve_device(dev)\n"
        "active_cm = build_panel_mesh(xyz, faces, ref_area=float(spec['reference_area']), "
        "ref_chord=float(spec['reference_chord']), "
        "ref_point=tuple(float(v) for v in spec.get('reference_point', [0.0, 0.0, 0.0])), "
        "symmetry=True, solver_config=scfg, component_id=meta.get('face_component_id'))\n"
        "final_cm, st_fw, _, out_fw = solve_exact_panel_outlet(\n"
        "    active_cm, 4.0, wake_mode=wake_mode_used, compute_l2_diagnostics=False,\n"
        "    near_wake_mode=('w1_strands' if wake_mode_used == 'free_filament' else None),\n"
        "    compact_fixed_tail=(track == 'track1'),\n"
        "    assembly_device=dev, solve_device=solve_dev, solver_config=scfg,\n"
        ")\n"
        "fw_conv, fw_status, _ = panel_state_acceptance(st_fw, wake_mode_used)\n"
        "fw_iters = int(st_fw.get('free_wake_iterations', 0))\n"
        "if wake_mode_used == 'free_filament' and not fw_conv and fw_status == 'completed':\n"
        "    failed = [k for k, ok in (st_fw.get('history') or [{}])[-1].get('engineering_checks', {'not_converged': False}).items() if not ok]\n"
        "    fw_status = 'L1 failed: ' + ', '.join(failed)\n"
        "cp_fw = out_fw.cp[0].detach().cpu().numpy()\n"
        "if not np.all(np.isfinite(cp_fw)):\n"
        "    raise ValueError('Nonfinite panel Cp')\n"
        "res = dict(st_fw, cp=cp_fw)\n"
        "cdi_val = float(res.get('CDi', 0.0))\n"
        "if wake_mode_used == 'fixed' and cdi_val == 0.0 and final_cm.groups:\n"
        "    try:\n"
        "        from panel.p1_lifting_g2 import wake_trefftz_drag\n"
        "        cdi_val = sum(float(wake_trefftz_drag(final_cm, res['gamma'], 4.0, g.name)['CDi']) for g in final_cm.groups)\n"
        "    except Exception:\n"
        "        pass\n"
        "rans_pred = None\n"
        "if track == 'track1' and fw_conv:\n"
        "    from tools.neural.sample_dataset_case import predict_rans_head_on_surface\n"
        "    rans_pred = predict_rans_head_on_surface(final_cm, res, 4.0, mach=0.0, reynolds=3.0e6, component_id=meta.get('face_component_id'))\n"
        "n_hv = int(final_cm.n_half_vertices) if getattr(final_cm, 'half_model', False) and final_cm.n_half_vertices else len(xyz)\n"
        "n_hf = int(final_cm.n_half_faces) if getattr(final_cm, 'half_model', False) and final_cm.n_half_faces else len(faces)\n"
        "xyz_h = np.asarray(final_cm.xyz[:n_hv], dtype=float)\n"
        "faces_h = np.asarray(final_cm.faces[:n_hf], dtype=int)\n"
        "cp_wall = [round(float(v), 5) for v in np.asarray(res['cp'], dtype=float)[:n_hf]]\n"
        "overlay = extract_wake_display_overlay(final_cm, is_fixed=(wake_mode_used == 'fixed'))\n"
        "wake_verts = overlay['wake_vertices']\n"
        "wake_faces = [[int(v) + int(len(xyz_h)) for v in tri] for tri in overlay['wake_faces']]\n"
        "wake_strands = overlay.get('wake_strands') or []\n"
        "soft_wake = overlay.get('soft_wake') or []\n"
        "trailing_edges = overlay['trailing_edges']\n"
        "hist_rows = [_format_history_row(r) for r in (res.get('history') or [])] if wake_mode_used == 'free_filament' else None\n"
        "group_rows = _format_group_rows(res)\n"
        "n_unknowns = int((len(res['mu']) if res.get('mu') is not None else 0) + (len(res['gamma']) if res.get('gamma') is not None else 0))\n"
        "out = _plain(dict(\n"
        "    active_track=track,\n"
        "    family=str(spec.get('family', fam)),\n"
        "    geom_id=str(spec.get('geom_id', f'{fam}_s{used_seed}')),\n"
        "    source_seed=int(used_seed),\n"
        "    sampler_source=str(spec.get('sampler_source', 'freeass')),\n"
        "    scale_m=round(float(spec.get('scale_m', 1.0)), 3),\n"
        "    counts=spec.get('counts', {}),\n"
        "    half_model=True,\n"
        "    mesh_version=str(rcfg.config_version),\n"
        "    mesher_version=MESHER,\n"
        "    coordinates=xyz_h.tolist(),\n"
        "    faces=faces_h.tolist(),\n"
        "    wake_vertices=wake_verts,\n"
        "    wake_faces=wake_faces,\n"
        "    wake_strands=wake_strands,\n"
        "    soft_wake=soft_wake,\n"
        "    trailing_edges=trailing_edges,\n"
        "    wake_panels=int(len(wake_faces)),\n"
        "    reference_area=float(spec['reference_area']),\n"
        "    reference_chord=float(spec['reference_chord']),\n"
        "    reference_point=[float(v) for v in spec.get('reference_point', [0.0, 0.0, 0.0])],\n"
        "    alpha_deg=4.0,\n"
        "    cp=cp_wall,\n"
        "    rans_pred=rans_pred,\n"
        "    wake_mode=wake_mode_used,\n"
        "    fw_converged=fw_conv,\n"
        "    fw_iterations=fw_iters,\n"
        "    fw_status=fw_status,\n"
        "    transport='arclength' if wake_mode_used == 'free_filament' else None,\n"
        "    extension_chords=float(EXTENSION) if wake_mode_used == 'free_filament' else None,\n"
        "    geometry_tol=float(scfg.free_wake.geometry_tol) if wake_mode_used == 'free_filament' else None,\n"
        "    wall_formulation=str(res.get('wall_formulation', 'galerkin')),\n"
        "    kutta=str(res.get('kutta', scfg.free_wake.kutta)),\n"
        "    residual=float(res['wall_dual_rms']) if res.get('wall_dual_rms') is not None else None,\n"
        "    unknowns=n_unknowns,\n"
        "    group_rows=group_rows,\n"
        "    history=hist_rows,\n"
        "    balance_diagnostics=res.get('balance_diagnostics'),\n"
        "    physical_equilibrium=res.get('physical_equilibrium'),\n"
        "    device_used=dev,\n"
        "    solve_device=solve_dev,\n"
        "    wake_groups=int(len(final_cm.groups)),\n"
        "    watertight=bool(meta['half_stats']['watertight']),\n"
        "    mesh_quality=q,\n"
        "    seconds=round(time.perf_counter() - t0, 3),\n"
        "    loads=dict(\n"
        "        CL=float(res['CL']),\n"
        "        CL_gamma=float(res['CL_gamma']) if res.get('CL_gamma') is not None else None,\n"
        "        CD_pressure=float(res.get('CD_pressure', 0.0)),\n"
        "        CDi=cdi_val,\n"
        "        CM_y=float(res.get('CM_y', 0.0)),\n"
        "    ),\n"
        "))\n"
        "print('__JSON_START__')\n"
        "print(json.dumps(out))\n"
        "print('__JSON_END__')\n"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"freeAss {family} (seed={used_seed}, {track}) 半模建网或求解超过 {exc.timeout}s，未得到可用解"
        ) from None
    if proc.returncode != 0:
        raise RuntimeError(
            f"freeAss 构型 {family} (seed={used_seed}, {track}) 半模网格/求解失败："
            f"{proc.stderr.strip()[-600:] or proc.stdout.strip()[-600:]}"
        )
    payload = _extract_json_payload(proc.stdout)
    if deterministic:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    src_label = f"local-{payload.get('device_used', 'mesh')} ({payload.get('sampler_source', 'freeass')})"
    return payload, src_label


def _load_freeass_case_record(
    bench_id: str,
    *,
    seed: int | None = None,
    track: str | None = None,
    mesh_only: bool = False,
) -> tuple[dict, dict, dict, dict, list[str]]:
    import random

    eff_track = "track1" if track in (None, "") else str(track).lower()
    if eff_track not in ("track1", "track2"):
        raise ValueError(f"未知的求解路径 track={track!r}")
    key = str(bench_id).split(":", 1)[1].strip().lower()
    if key == "random":
        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        fam = rng.choice(FREEASS_FAMILIES)
    elif key in FREEASS_FAMILIES:
        fam = key
    else:
        raise ValueError(f"未知的 freeAss 构型标识：{bench_id}")

    payload, source_host = _load_freeass_cache_payload(fam, seed=seed, track=eff_track, mesh_only=mesh_only)
    if mesh_only:
        mesh, meta, surface, result, logs = _format_dataset_case(bench_id, payload, source_host)
        for record in (meta, result):
            record.update(source_seed=payload["source_seed"], actual_family=payload["family"])
        return mesh, meta, surface, result, logs
    actual_fam = str(payload.get("family") or fam)
    used_seed = int(payload.get("source_seed", seed or 0))
    geom_id = str(payload.get("geom_id") or f"{actual_fam}_s{used_seed}")
    coords = payload["coordinates"]
    faces = payload["faces"]
    wake_verts = list(payload.get("wake_vertices") or [])
    wake_faces = list(payload.get("wake_faces") or [])
    wake_strands = list(payload.get("wake_strands") or [])
    soft_wake = list(payload.get("soft_wake") or [])
    te_lines = list(payload.get("trailing_edges") or [])
    combined_coords = coords + wake_verts
    cp_vals = payload["cp"][: len(faces)]
    ref_area = float(payload.get("reference_area", 1.0))
    ref_chord = float(payload.get("reference_chord", 1.0))
    ref_point = list(payload.get("reference_point", [0.0, 0.0, 0.0]))
    alpha_deg = float(payload.get("alpha_deg", 4.0))
    mq = payload.get("mesh_quality") or {}
    lds_raw = payload.get("loads") or {}
    wake_mode = str(payload.get("wake_mode") or "unknown")
    if wake_mode not in ("fixed", "free_filament") or payload.get("half_model") is not True:
        raise ValueError(f"Expected a half-domain fixed/free_filament result, got {wake_mode!r}")
    is_free = wake_mode.startswith("free")
    rans_pred = payload.get("rans_pred")
    fw_conv = payload.get("fw_converged") is True
    fw_iters = int(payload.get("fw_iterations", 0))
    fw_status = str(payload.get("fw_status") or ("converged" if fw_conv else "max_iterations"))
    counts = payload.get("counts") or {}
    load_trip = dict(
        CL=float(lds_raw.get("CL", 0.0)),
        CD=float(lds_raw.get("CD_pressure", 0.0)),
        CD_pressure=float(lds_raw.get("CD_pressure", 0.0)),
        CD_friction=0.0,
        CDi=float(lds_raw.get("CDi", 0.0)),
        CM_y=float(lds_raw.get("CM_y", 0.0)),
    )
    head_trip = rans_pred["loads_head"] if (rans_pred and rans_pred.get("loads_head")) else load_trip
    cfg_ver_default, mesher_ver_default = _current_mesh_versions()
    cfg_ver = str(payload.get("mesh_version") or cfg_ver_default)
    mesher_ver = str(payload.get("mesher_version") or mesher_ver_default)
    mesh_ver = f"{mesher_ver} ({cfg_ver} · y>=0 统一纯几何半模)"
    surface_dict = dict(
        schema="dpanel.freeass_showcase.v2_half",
        coordinates=combined_coords,
        faces=faces,
        wake_faces=wake_faces,
        wake_strands=wake_strands,
        soft_wake=soft_wake,
        trailing_edges=te_lines,
        mirror=False,
        half_model=True,
        reference_area=ref_area,
        reference_chord=ref_chord,
        moment_reference=ref_point,
    )
    field_dict: dict[str, object] = dict(
        vertices=combined_coords,
        faces=faces,
        wake_faces=wake_faces,
        wake_strands=wake_strands,
        soft_wake=soft_wake,
        trailing_edges=te_lines,
        chord=ref_chord,
        mirror=False,
        half_model=True,
        cp=cp_vals,
    )
    exact_bundle = None
    fast_bundle = None
    surr_info = None
    avail_head_inputs = ["exact"] if rans_pred else []
    if rans_pred:
        exact_bundle = rans_pred.get("exact_bundle")
        fast_bundle = rans_pred.get("fast_bundle")
        surr_info = rans_pred.get("surrogate_info")
        avail_head_inputs = list(rans_pred.get("available_head_inputs") or ["exact"])
        if exact_bundle and isinstance(exact_bundle.get("fields"), dict):
            for k, v in exact_bundle["fields"].items():
                if k not in ("cp", "taps_3d") and isinstance(v, list) and len(v) == len(faces):
                    field_dict[k] = v
        else:
            field_dict["cp_rans_head"] = rans_pred["cp_rans_head"][: len(faces)]
            field_dict["cp_delta"] = rans_pred["cp_delta"][: len(faces)]
            field_dict["cf_head"] = rans_pred["cf_head"][: len(faces)]
    track_tag = "Track 1 固定尾迹" if eff_track == "track1" else f"Track 2 高级白盒自由尾迹({fw_iters}步,L1={fw_conv})"
    if rans_pred:
        track_tag += f" + RANS头({rans_pred['ckpt_name']})"
    ci = dict(
        dataset="freeass_showcase",
        geom_name=geom_id,
        case_name=f"{geom_id}_a{alpha_deg:.1f}_{eff_track}",
        split_label=f"统一纯几何半模 ({mesher_ver}) + {track_tag}",
        alpha_deg=alpha_deg,
        mach=0.0,
        reynolds=3.0e6 if rans_pred else 1.0e6,
        n_faces=len(faces),
        half_model=True,
        preview_only=False,
        has_surface_cp=False,
        mesh_version=cfg_ver,
        export_mode=f"{mesher_ver} · half_y>=0 · watertight={payload.get('watertight', True)} · groups={payload.get('wake_groups', 0)} · wake={len(wake_faces)}",
        mesh_quality=mq,
        counts=counts,
        scale_m=payload.get("scale_m"),
    )
    mi = (
        dict(rans_pred["model_info"])
        if (rans_pred and isinstance(rans_pred.get("model_info"), dict))
        else dict(
            ckpt_rel=(f"RANS头 {rans_pred['ckpt_name']}" if rans_pred else f"DPanel {track_tag}"),
            feature_version=(rans_pred.get("feature_version", mesher_ver) if rans_pred else mesher_ver),
            cv_fold=-1,
            best_epoch=0,
            is_oof=bool(rans_pred.get("is_oof", False)) if rans_pred else False,
        )
    )
    comp_summary = (
        f"机身={counts.get('fuselages', '-')} / 翼面={counts.get('wings', '-')} / 推进={counts.get('propulsors', '-')}"
        if counts
        else actual_fam
    )
    note_text = (
        f"{geom_id} ({comp_summary}, scale={payload.get('scale_m', '-')}m) · {mesh_ver} · "
        f"半模 {len(faces)} 壁面 / {len(wake_faces)} 尾迹面元（{payload.get('wake_groups', 0)} 尾迹组）· "
        f"水密={payload.get('watertight', True)} · "
        f"AR 中位={mq.get('median_ar', 0.0):.2f} / P95={mq.get('p95_ar', 0.0):.2f} / "
        f"最大={mq.get('max_ar', 0.0):.2f} / >15占={mq.get('pct_ar_gt_15', 0.0):.2f}% · "
        f"{track_tag} α={alpha_deg:.1f}° CL={load_trip['CL']:.4f}, CDi={load_trip['CDi']*1e4:.1f}cts。"
    )
    result_dict = dict(
        mode="free" if is_free else "fixed",
        wake_method="filament" if is_free else None,
        active_track=eff_track,
        available_tracks=["track1", "track2"],
        source_seed=used_seed,
        actual_family=actual_fam,
        status=fw_status,
        iterations=fw_iters if is_free else None,
        transport=payload.get("transport"),
        extension_chords=payload.get("extension_chords"),
        geometry_tol=payload.get("geometry_tol"),
        history=payload.get("history"),
        balance_diagnostics=payload.get("balance_diagnostics"),
        physical_equilibrium=payload.get("physical_equilibrium"),
        group_rows=payload.get("group_rows") or [],
        wall_formulation=payload.get("wall_formulation", "galerkin"),
        kutta=payload.get("kutta", "pressure"),
        residual=payload.get("residual"),
        unknowns=payload.get("unknowns"),
        benchmark_id=bench_id,
        benchmark_title=f"{FREEASS_LABELS.get(actual_fam, actual_fam)} · {geom_id} · α={alpha_deg:.1f}° ({eff_track})",
        readonly=True,
        alpha=round(alpha_deg, 3),
        mach=0.0,
        CL=load_trip["CL"],
        CL_gamma=lds_raw.get("CL_gamma"),
        CD=load_trip["CD"],
        CDi=load_trip["CDi"],
        CM=load_trip["CM_y"],
        converged=fw_conv,
        engineering_converged=fw_conv,
        panels=len(faces),
        wake_panels=len(wake_faces),
        wake_groups=int(payload.get("wake_groups", 0)),
        reference_area=ref_area,
        seconds=max(float(payload.get("seconds") or 0.05), 1e-3),
        device_label=source_host,
        size_label=f"半模 {len(faces)} 壁面 / {len(wake_faces)} 尾迹 · {mesh_ver}",
        field=field_dict,
        dataset_case=dict(
            case_info=ci,
            model_info=mi,
            surrogate_info=surr_info,
            available_head_inputs=avail_head_inputs,
            mode_outputs=dict(exact=exact_bundle, fast=fast_bundle) if rans_pred else {},
            geom_cases=[],
            loads=(
                exact_bundle["loads"]
                if (exact_bundle and isinstance(exact_bundle.get("loads"), dict))
                else dict(
                    panel_inviscid=load_trip,
                    panel_baseline=load_trip,
                    rans_head=head_trip,
                    rans_true=dict(CL=None, CD=None, CM_y=None),
                )
            ),
            metrics=(exact_bundle.get("metrics") or {}) if exact_bundle else {},
            guards=(exact_bundle.get("guards") or {}) if exact_bundle else {},
            source_host=source_host,
            elapsed_seconds=float(payload.get("seconds") or 0.0),
            inference_ms=(float((rans_pred or {}).get("model_info", {}).get("inference_ms") or 0.0)),
        ),
        options=dict(
            alpha=round(alpha_deg, 3),
            mach=0.0,
            wake="free_filament" if is_free else "fixed",
            track=eff_track,
            device_used=source_host,
            solve_device=payload.get("solve_device"),
        ),
        note=note_text,
    )
    meta = dict(
        design_name=bench_id,
        kind="dataset",
        dataset="freeass_showcase",
        geom_name=geom_id,
        case_name=ci["case_name"],
        tag=ci["split_label"],
        size_label=result_dict["size_label"],
        alpha=round(alpha_deg, 3),
        mach=0.0,
        source_seed=used_seed,
        actual_family=actual_fam,
    )
    logs = [
        f"[freeAss 随机半模生成] {geom_id} ({comp_summary}, seed={used_seed}, scale={payload.get('scale_m', '-')}m, 来源 {source_host})",
        f"[{cfg_ver} / {mesher_ver} 统一纯几何半模] y>=0 壁面={len(faces)}, 尾迹={len(wake_faces)}, 水密={payload.get('watertight', True)}, median_AR={mq.get('median_ar', 0.0):.2f}, p95_AR={mq.get('p95_ar', 0.0):.2f}, max_AR={mq.get('max_ar', 0.0):.2f}, AR>15={mq.get('pct_ar_gt_15', 0.0):.2f}%",
        f"[DPanel {track_tag} α={alpha_deg:.1f}°] 尾迹组={payload.get('wake_groups', 0)}, CL={load_trip['CL']:.4f}, CDi={load_trip.get('CDi', 0.0)*1e4:.1f} cts, CDp={load_trip['CD_pressure']*1e4:.1f} cts, CMy={load_trip['CM_y']:.4f}, 耗时={payload.get('seconds', 0.0):.2f}s",
    ]
    mesh_stub = dict(
        coordinates=combined_coords,
        faces=faces,
        wake_faces=wake_faces,
        wake_strands=wake_strands,
        trailing_edges=te_lines,
        mirror=False,
        half_model=True,
        reference_area=ref_area,
        reference_chord=ref_chord,
        reference_point=ref_point,
    )
    return mesh_stub, meta, surface_dict, result_dict, logs


def _extract_json_payload(stdout: str) -> dict:
    start_tag = "__JSON_START__"
    end_tag = "__JSON_END__"
    s = stdout.find(start_tag)
    e = stdout.find(end_tag)
    if s < 0 or e < 0 or e <= s:
        tail = stdout.strip()[-600:]
        raise RuntimeError(f"数据集采样脚本未返回有效 JSON：{tail}")
    return json.loads(stdout[s + len(start_tag) : e].strip())


_RPC_PREFIX = "__RPC__:"


class _PersistentSamplerWorker:
    """Thread-safe persistent JSON-lines RPC worker (local or SSH)."""

    def __init__(self, cmd: list[str], *, cwd: str | None, label: str) -> None:
        self.cmd = cmd
        self.cwd = cwd
        self.label = label
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] | None = None
        self._stderr_tail: list[str] = []

    def _start_locked(self) -> None:
        self._close_locked()
        self._stderr_tail = []
        proc = subprocess.Popen(
            self.cmd,
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        lines: queue.Queue[str | None] = queue.Queue()

        def _pump_stdout() -> None:
            assert proc.stdout is not None
            try:
                for ln in proc.stdout:
                    lines.put(ln)
            finally:
                lines.put(None)

        def _pump_stderr() -> None:
            assert proc.stderr is not None
            for ln in proc.stderr:
                s = ln.rstrip()
                if s:
                    self._stderr_tail.append(s)
                    if len(self._stderr_tail) > 20:
                        del self._stderr_tail[: len(self._stderr_tail) - 20]

        threading.Thread(target=_pump_stdout, daemon=True).start()
        threading.Thread(target=_pump_stderr, daemon=True).start()
        self._proc = proc
        self._lines = lines
        ready = self._recv_rpc_locked(timeout=60.0)
        if not ready.get("ready"):
            raise RuntimeError(f"常驻采样进程未正常就绪 ({self.label})：{ready}")

    def _recv_rpc_locked(self, timeout: float) -> dict:
        if self._lines is None:
            raise RuntimeError(f"常驻采样进程未启动 ({self.label})")
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                raise TimeoutError(f"常驻采样进程响应超时 ({self.label}, >{timeout:.0f}s)") from None
            if line is None:
                tail = "\n".join(self._stderr_tail[-10:])
                raise RuntimeError(f"常驻采样进程已退出 ({self.label}){(': ' + tail) if tail else ''}")
            idx = line.find(_RPC_PREFIX)
            if idx >= 0:
                return json.loads(line[idx + len(_RPC_PREFIX) :].strip())

    def _close_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._lines = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def request(self, req: dict, *, timeout: float = 90.0) -> dict:
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    if self._proc is None or self._proc.poll() is not None:
                        self._start_locked()
                    assert self._proc is not None and self._proc.stdin is not None
                    self._proc.stdin.write(json.dumps(req) + "\n")
                    self._proc.stdin.flush()
                    resp = self._recv_rpc_locked(timeout=timeout)
                except Exception as exc:
                    last_exc = exc
                    self._close_locked()
                    if attempt == 0 and not isinstance(exc, TimeoutError):
                        continue
                    raise RuntimeError(f"数据集采样失败 ({self.label})：{exc}") from None
                if not resp.get("ok"):
                    raise RuntimeError(f"数据集采样失败 ({self.label})：{resp.get('error', 'unknown error')}")
                return resp["payload"]
            raise RuntimeError(f"数据集采样失败 ({self.label})：{last_exc}")


_SAMPLER_WORKERS: dict[tuple, _PersistentSamplerWorker] = {}
_SAMPLER_WORKERS_LOCK = threading.Lock()


def _get_sampler_worker(key: tuple, cmd: list[str], *, cwd: str | None, label: str) -> _PersistentSamplerWorker:
    fp = _probe_sampler_fingerprints(include_ckpt_tag=False)["web_fp"]
    full_key = (*key, fp)
    stale: list[_PersistentSamplerWorker] = []
    with _SAMPLER_WORKERS_LOCK:
        for existing_key in list(_SAMPLER_WORKERS.keys()):
            if existing_key[:-1] == key and existing_key != full_key:
                stale.append(_SAMPLER_WORKERS.pop(existing_key))
        worker = _SAMPLER_WORKERS.get(full_key)
        if worker is None:
            worker = _PersistentSamplerWorker(cmd, cwd=cwd, label=label)
            _SAMPLER_WORKERS[full_key] = worker
    for w in stale:
        w.close()
    return worker


def _shutdown_sampler_workers() -> None:
    with _SAMPLER_WORKERS_LOCK:
        workers = list(_SAMPLER_WORKERS.values())
        _SAMPLER_WORKERS.clear()
    for w in workers:
        w.close()


def shutdown_sampler_workers() -> None:
    """Public hook called by the HTTP server on shutdown."""
    _shutdown_sampler_workers()


atexit.register(_shutdown_sampler_workers)


def _invoke_sampler(
    dataset_key: str,
    *,
    mode: str = "full",
    seed: int | None = None,
    case_name: str | None = None,
    geom_name: str | None = None,
    fold: int | None = None,
    track: str | None = None,
) -> tuple[dict, str]:
    req: dict[str, object] = {"cmd": "sample", "dataset": dataset_key, "mode": str(mode)}
    if track:
        req["track"] = str(track)
    if seed is not None:
        req["seed"] = int(seed)
    if geom_name:
        req["geom_name"] = str(geom_name)
    if case_name:
        req["case_name"] = str(case_name)
    if fold is not None:
        req["fold"] = int(fold)

    local = ROOT / "data"
    if dataset_key == "all":
        local_data = any((local / d["key"]).is_dir() for d in DATASET_CATALOG) or (
            local / "wind_tunnel" / "tud_prowim_camb" / "clean_wing_manifest.json").is_file()
    else:
        local_data = (local / ("wind_tunnel" if dataset_key == "prowim" else dataset_key)).is_dir()
    if local_data:
        cmd = [sys.executable, "-B", "-u", "-m", "tools.neural.sample_dataset_case", "--serve"]
        worker = _get_sampler_worker(("local", str(ROOT)), cmd, cwd=str(ROOT), label="local")
        return worker.request(req, timeout=240.0), "local"

    hosts = compute_devices._load_remote_hosts()
    if not hosts:
        raise RuntimeError("本机缺少 data/unified_rans_v1，且未在 compute_targets.json 中配置远程服务器")
    host = hosts[0]
    ssh_target = str(host["ssh"])
    remote_py = str(host.get("python") or "python3")
    remote_repo = str(host.get("repo") or host.get("dataset_repo") or REMOTE_REPO_DEFAULT)
    if mode in ("live_fixed", "preview_v4", "preview_v5"):
        req["data_root"] = remote_repo + "/data"
        req["models_root"] = remote_repo + "/models/rans_head"
        req["surrogate_models_root"] = remote_repo + "/models/panel_surrogate"
    # Prefer GPU with >4 GB free VRAM and lowest GPU utilization (tie-broken by most free VRAM).
    cmd_str = (
        f"cd {shlex.quote(remote_repo)} || exit 1; "
        "gpu=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free "
        "--format=csv,noheader,nounits 2>/dev/null | awk -F, "
        "'$4+0>4096 {u=$2+0; f=$4+0; "
        "if (!found || u<best_u || (u==best_u && f>best_free)) "
        "{found=1; best_u=u; best_free=f; best=$1+0}} "
        "END {if (found) print best}'); "
        f"if [ -n \"$gpu\" ]; then "
        f"PYTHONPATH={shlex.quote(remote_repo)} "
        'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" DPANEL_WEB_GPU=1 '
        'OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        f"{shlex.quote(remote_py)} -B -u -m tools.neural.sample_dataset_case --serve; "
        "else "
        f"PYTHONPATH={shlex.quote(remote_repo)} "
        'CUDA_VISIBLE_DEVICES="" DPANEL_FORCE_CPU=1 '
        'OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        f"{shlex.quote(remote_py)} -B -u -m tools.neural.sample_dataset_case --serve; fi"
    )
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8",
        "-o", "ServerAliveInterval=30",
        ssh_target,
        cmd_str,
    ]
    worker = _get_sampler_worker(("ssh", ssh_target, remote_py, remote_repo), cmd, cwd=None, label=ssh_target)
    payload = worker.request(req, timeout=240.0)
    return payload, ssh_target


def load_dataset_case_record(
    bench_id: str,
    *,
    seed: int | None = None,
    case_name: str | None = None,
    geom_name: str | None = None,
    fold: int | None = None,
    track: str | None = None,
    mode: str | None = None,
) -> tuple[dict, dict, dict, dict, list[str]]:
    """Return ``(mesh_dict, meta, surface_dict, result_dict, logs)`` compatible with ``pipeline.load_benchmark``."""
    if str(bench_id).startswith("freeass:"):
        return _load_freeass_case_record(bench_id, seed=seed, track=track, mesh_only=mode in ("preview_v4", "preview_v5"))
    ds_key = str(bench_id).split(":", 1)[1].strip().lower()
    valid_keys = {d["key"] for d in DATASET_CATALOG}
    if ds_key not in valid_keys:
        raise ValueError(f"未知的数据集标识：{bench_id}")

    sampler_mode = str(mode or "live_fixed").strip().lower()
    if sampler_mode == "full":
        sampler_mode = "live_fixed"
    if sampler_mode not in ("live_fixed", "preview_v4", "preview_v5"):
        raise ValueError(f"未知的数据集视图模式：{sampler_mode!r}")

    eff_track = "track1" if track in (None, "") else str(track).strip().lower()
    if eff_track not in ("track1", "track2"):
        raise ValueError(f"未知的求解路径 track={track!r}")
    payload, source_host = _invoke_sampler(
        ds_key, mode=sampler_mode, seed=seed, case_name=case_name, geom_name=geom_name, fold=fold, track=eff_track
    )
    return _format_dataset_case(bench_id, payload, source_host)


def _format_dataset_case(bench_id: str, payload: dict, source_host: str):
    ci = payload["case_info"]
    mi = payload["model_info"]
    surr_info = payload.get("surrogate_info")
    mode_outputs = payload.get("mode_outputs") or {}
    avail_head_inputs = list(payload.get("available_head_inputs") or (["exact", "fast"] if mode_outputs.get("fast") else ["exact"]))
    geom_cases = list(payload.get("geom_cases") or [])
    mesh_raw = payload["mesh"]
    flds = payload["fields"]
    lds = payload["loads"]
    mts = payload["metrics"]
    gds = payload["guards"]

    coords = mesh_raw["coordinates"]
    faces = mesh_raw["faces"]
    wake_verts = list(mesh_raw.get("wake_vertices") or [])
    raw_wf = list(mesh_raw.get("wake_faces") or [])
    wake_strands = list(mesh_raw.get("wake_strands") or [])
    soft_wf = list(mesh_raw.get("soft_wake") or [])
    offset_wf = [[int(v) + len(coords) for v in tri] for tri in raw_wf]
    combined_coords = coords + wake_verts
    te_lines = list(mesh_raw.get("trailing_edges") or [])
    ref_area = float(mesh_raw.get("reference_area", 1.0))
    ref_chord = float(mesh_raw.get("reference_chord", 1.0))
    ref_point = list(mesh_raw.get("reference_point", [0.0, 0.0, 0.0]))

    surface_dict = dict(
        schema="dpanel.dataset_case.v2_half",
        coordinates=combined_coords,
        faces=faces,
        wake_faces=offset_wf,
        wake_strands=wake_strands,
        soft_wake=soft_wf,
        trailing_edges=te_lines,
        mirror=False,
        half_model=True,
        reference_area=ref_area,
        reference_chord=ref_chord,
        moment_reference=ref_point,
    )
    field_dict: dict[str, object] = dict(
        vertices=combined_coords,
        faces=faces,
        wake_faces=offset_wf,
        wake_strands=wake_strands,
        soft_wake=soft_wf,
        trailing_edges=te_lines,
        mirror=False,
        half_model=True,
        cp=flds["cp"],
        cp_rans_head=flds.get("cp_rans_head"),
        cp_delta=flds.get("cp_delta"),
        cf_head=flds.get("cf_head"),
    )
    for opt_key in (
        "cp_delta_panel",
        "cp_delta_true",
        "cp_delta_err",
        "cp_rans_true",
        "cp_err_head",
        "cf_panel",
        "cf_true",
        "cf_err_head",
        "cf_stream_panel",
        "cf_stream_head",
        "cf_stream_true",
        "cf_stream_err",
        "mach_panel",
        "mach_head",
        "mach_true",
        "mach_err",
        "cd_dens_panel",
        "cd_dens_head",
        "cd_dens_true",
        "cd_dens_err",
        "taps_3d",
    ):
        if flds.get(opt_key) is not None:
            field_dict[opt_key] = flds[opt_key]

    ds_label = DATASET_LABELS.get(ci["dataset"], ci["dataset"])
    preview_only = bool(ci.get("preview_only"))
    live = bool(ci.get("live_fixed"))
    active_track = str(payload.get("active_track") or ("track2" if str(ci.get("wake_mode", "")).startswith("free") else "track1"))
    is_track2_live = (active_track == "track2" and not preview_only)
    if live or preview_only or is_track2_live:
        avail_head_inputs = payload.get("available_head_inputs", [])
    cfg_ver_default, _ = _current_mesh_versions()
    mesh_ver = str(ci.get("mesh_version") or cfg_ver_default)
    oof_tag = f"{mesh_ver} 统一纯几何半模+Dual-P1 预览" if preview_only else ("严格未见 OOF 半模" if mi.get("is_oof") else "外推半模")
    head_loads = lds["rans_head"]
    base_loads = lds["panel_baseline"]
    true_loads = lds["rans_true"]
    inv_loads = lds["panel_inviscid"]
    mq = ci.get("mesh_quality") or {}

    if is_track2_live:
        fw_conv = bool(payload.get("converged"))
        fw_iters = int(payload.get("iterations") or 0)
        oof_tag = f"Track 2 自由尾迹 (w1_strands, {fw_iters}步, L1={fw_conv})"
        note_text = f"{mesh_ver} · {ci.get('solve_error') or oof_tag} · {ci['n_faces']} 三角面元 · {len(wake_strands)} 条流线涡丝"
    elif live:
        oof_tag = "固定尾迹 · " + ("缓存" if ci["cache_hit"] else "实时")
        note_text = f"{mesh_ver} · {ci.get('solve_error') or oof_tag} · {ci['n_faces']} 三角面元"
    elif preview_only:
        note_text = (
            f"{mesh_ver} 网格预览 · {ci['n_faces']} 三角面元 · "
            f"AR 中位={mq.get('median_ar', 0.0):.2f} / P95={mq.get('p95_ar', 0.0):.2f} / "
            f"最大={mq.get('max_ar', 0.0):.2f} / >15占={mq.get('pct_ar_gt_15', 0.0):.2f}%。"
        )
    else:
        note_text = (
            f"模型 {mi['ckpt_rel']} (feature={mi['feature_version']}, epoch={mi['best_epoch']}, {oof_tag})；"
            f"DPanel 基线 CL={base_loads['CL']:.4f}/CD={base_loads['CD']*1e4:.1f}cts → "
            f"RANS头 CL={head_loads['CL']:.4f}/CD={head_loads['CD']*1e4:.1f}cts"
            + (
                f" vs 真值 CL={true_loads['CL']:.4f}/CD={true_loads['CD']*1e4:.1f}cts"
                if true_loads.get("CL") is not None and true_loads.get("CD") is not None
                else ""
            )
            + "。"
        )

    primary = (inv_loads or {}) if (live or is_track2_live) else (true_loads if preview_only else head_loads)
    result_dict = dict(
        mode="preview" if preview_only else ("free" if is_track2_live else str(ci.get("wake_mode") or "unknown")),
        wake_method=("filament" if is_track2_live else None),
        near_wake_mode=(ci.get("near_wake_mode") if is_track2_live else None),
        active_track=active_track,
        available_tracks=([] if preview_only else list(payload.get("available_tracks") or ["track1", "track2"])),
        converged=(bool(payload.get("converged")) if is_track2_live else True),
        engineering_converged=(bool(payload.get("converged")) if is_track2_live else True),
        status=(str(payload.get("status") or ci.get("free_wake_status") or "") if is_track2_live else None),
        iterations=(int(payload.get("iterations") or 0) if is_track2_live else None),
        history=(payload.get("history") if is_track2_live else None),
        group_rows=(payload.get("group_rows") if is_track2_live else None),
        balance_diagnostics=(payload.get("balance_diagnostics") if is_track2_live else None),
        physical_equilibrium=(payload.get("physical_equilibrium") if is_track2_live else None),
        benchmark_id=bench_id,
        benchmark_title=f"{ds_label} · {ci['geom_name']} ({ci['split_label']})",
        readonly=True,
        alpha=round(float(ci["alpha_deg"]), 3),
        mach=round(float(ci["mach"]), 3),
        CL=primary.get("CL"), CD=primary.get("CD"), CM=primary.get("CM_y"), CDi=ci.get("CDi"),
        panels=int(ci["n_faces"]),
        wake_panels=int(len(offset_wf)),
        wake_groups=int(ci.get("wake_groups", 0)),
        reference_area=ref_area,
        seconds=payload["elapsed_seconds"] if (live or is_track2_live) else float(payload.get("inference_ms", 0.0)) / 1000.0,
        device_label=source_host,
        size_label=f"{ci['n_faces']} 三角面元 · {oof_tag}",
        field=field_dict,
        dataset_case=dict(
            case_info=ci,
            model_info=mi,
            surrogate_info=surr_info,
            available_head_inputs=avail_head_inputs,
            mode_outputs=mode_outputs,
            geom_cases=geom_cases,
            loads=lds,
            metrics=mts,
            guards=gds,
            source_host=source_host,
            elapsed_seconds=payload.get("elapsed_seconds"),
            inference_ms=payload.get("inference_ms"),
        ),
        options=dict(
            alpha=round(float(ci["alpha_deg"]), 3),
            mach=round(float(ci["mach"]), 3),
            wake="none" if preview_only else str(ci.get("wake_mode") or "unknown"),
            device_used=source_host,
        ),
        note=note_text,
    )
    meta = dict(
        design_name=bench_id,
        kind="dataset",
        dataset=ci["dataset"],
        geom_name=ci["geom_name"],
        case_name=ci["case_name"],
        tag=ci["split_label"],
        size_label=result_dict["size_label"],
        alpha=round(float(ci["alpha_deg"]), 3),
        mach=round(float(ci["mach"]), 3),
    )
    logs = [
        f"[数据集抽样] {ci['dataset']} / {ci['geom_name']} / {ci['case_name']} ({ci['split_label']}, 来源 {source_host})",
        f"[工况] α={ci['alpha_deg']:.2f}°, M={ci['mach']:.3f}, Re={ci['reynolds']:.2e}, 面元={ci['n_faces']}",
    ]
    if is_track2_live:
        logs.append(f"[Track 2 自由尾迹] {note_text}")
        if inv_loads and inv_loads.get("CL") is not None:
            cd_cts = None if inv_loads.get("CD") is None else round(float(inv_loads["CD"]) * 1e4, 1)
            logs.append(
                f"[无粘 DPanel (w1_strands)] CL={inv_loads['CL']:.4f}, CDp={cd_cts} cts, "
                f"CMy={inv_loads.get('CM_y')}, CDi={ci.get('CDi')}"
            )
        if true_loads and (true_loads.get("CL") is not None or true_loads.get("CD") is not None):
            t_cd = None if true_loads.get("CD") is None else round(float(true_loads["CD"]) * 1e4, 1)
            logs.append(f"[RANS/风洞真值] CL={true_loads.get('CL')}, CD={t_cd} cts, CMy={true_loads.get('CM_y')}")
    elif live:
        logs.append("[固定尾迹] " + note_text)
        for label, info in (("代理", surr_info), ("修正头", mi)):
            if info and info.get("error"):
                logs.append(f"[{label}] {info['error']}")
    elif preview_only:
        logs.append(
            f"[{mesh_ver} 网格质量] median_AR={mq.get('median_ar', 0.0):.2f}, p95_AR={mq.get('p95_ar', 0.0):.2f}, "
            f"max_AR={mq.get('max_ar', 0.0):.2f}, AR>15={mq.get('pct_ar_gt_15', 0.0):.2f}%, "
            f"p99_area_jump={mq.get('p99_area_jump', 0.0):.2f}x"
        )
        if true_loads.get("CL") is not None or true_loads.get("CD") is not None:
            logs.append(
                f"[RANS/风洞真值] CL={true_loads['CL']}, CD={None if true_loads['CD'] is None else round(true_loads['CD']*1e4, 1)} cts, CMy={true_loads['CM_y']}"
            )
        if not ci.get("has_surface_cp"):
            logs.append(f"[表面场] 数据源未提供壁面 Cp，仅展示 {mesh_ver} 网格。")
    else:
        if geom_cases:
            a_min = min(float(c["alpha_deg"]) for c in geom_cases)
            a_max = max(float(c["alpha_deg"]) for c in geom_cases)
            logs.append(f"[同几何工况] 共 {len(geom_cases)} 个迎角/工况（α ∈ [{a_min:.2f}°, {a_max:.2f}°]）")
        logs.extend([
            f"[最新 RANS 头] {mi['ckpt_rel']} (feature={mi['feature_version']}, fold={mi['cv_fold']}, best_ep={mi['best_epoch']}, {oof_tag}, 推理 {payload.get('inference_ms'):.1f} ms)",
            f"[无粘 DPanel] CL={inv_loads['CL']:.4f}, CDp={inv_loads['CD']*1e4:.1f} cts, CMy={inv_loads['CM_y']:.4f}",
            f"[DPanel+平板Cf基线] CL={base_loads['CL']:.4f}, CD={base_loads['CD']*1e4:.1f} cts, CMy={base_loads['CM_y']:.4f}",
            f"[DPanel + RANS头] CL={head_loads['CL']:.4f}, CD={head_loads['CD']*1e4:.1f} cts (p={head_loads['CD_pressure']*1e4:.1f}/f={head_loads['CD_friction']*1e4:.1f}), CMy={head_loads['CM_y']:.4f}",
        ])
        if surr_info and mode_outputs.get("fast"):
            fb = mode_outputs["fast"]
            vp = surr_info.get("vs_panel") or {}
            fl_s = fb["loads"]["panel_inviscid"]
            fl_h = fb["loads"]["rans_head"]
            surr_oof = "严格未见 OOF" if surr_info.get("is_oof") else (surr_info.get("cv_mode") or "非 OOF")
            logs.extend([
                f"[DPanel 代理] {surr_info.get('ckpt_rel')} ({surr_oof}, ep={surr_info.get('best_epoch')}, 推理 {surr_info.get('inference_ms', 0):.1f} ms, vs DPanel Cp RMSE={vp.get('cp_rmse_vs_panel')})",
                f"[代理输出] CL={fl_s['CL']:.4f}, CDp={fl_s['CD']*1e4:.1f} cts, CMy={fl_s['CM_y']:.4f}",
                f"[DPanel代理 + RANS头] CL={fl_h['CL']:.4f}, CD={fl_h['CD']*1e4:.1f} cts (swap ΔCD={vp.get('swap_CD_counts_delta')} cts)",
            ])
        elif surr_info and surr_info.get("error"):
            logs.append(f"[DPanel 代理不可用] {surr_info['error']}")
        if true_loads.get("CL") is not None or true_loads.get("CD") is not None:
            logs.append(
                f"[RANS/风洞真值] CL={true_loads['CL']}, CD={None if true_loads['CD'] is None else round(true_loads['CD']*1e4, 1)} cts, CMy={true_loads['CM_y']}"
            )
        if mts.get("cp_rmse_head") is not None:
            logs.append(
                f"[壁面场误差] Cp RMSE: DPanel {mts['cp_rmse_panel']:.4f} → RANS头 {mts['cp_rmse_head']:.4f}"
                + (
                    f" | Cf RMSE: 基线 {mts['cf_rmse_base']:.5f} → RANS头 {mts['cf_rmse_head']:.5f}"
                    if mts.get("cf_rmse_head") is not None
                    else ""
                )
            )
        elif mts.get("tap_rmse_head") is not None:
            logs.append(
                f"[测压点误差] Tap Cp RMSE: DPanel {mts['tap_rmse_panel']:.4f} → RANS头 {mts['tap_rmse_head']:.4f}"
            )
        if mts.get("sep_area_frac_head") is not None:
            sep_str = f"RANS头 {mts['sep_area_frac_head'] * 100:.2f}%"
            if mts.get("sep_area_frac_true") is not None:
                sep_str += f" vs 真值 {mts['sep_area_frac_true'] * 100:.2f}%"
            logs.append(f"[分离回流面积占比 (Cf_s<0)] {sep_str}")
        if gds.get("ood_warning") is not None or gds.get("pred_cd_err_counts") is not None:
            logs.append(
                f"[护栏] 吸力饱和={gds.get('suction_saturation')}, OOD={gds.get('ood_warning')} (置信度 {gds.get('confidence')}), "
                f"激波={gds.get('shock_onset_warning')} (max M_loc={gds.get('max_local_mach')}), "
                f"风险={gds.get('risk_warning')} (预测CD误差={gds.get('pred_cd_err_counts')} cts)"
            )
    mesh_stub = dict(
        coordinates=combined_coords,
        faces=faces,
        wake_faces=offset_wf,
        wake_strands=wake_strands,
        trailing_edges=te_lines,
        mirror=False,
        half_model=True,
        reference_area=ref_area,
        reference_chord=ref_chord,
        reference_point=ref_point,
    )
    return mesh_stub, meta, surface_dict, result_dict, logs
