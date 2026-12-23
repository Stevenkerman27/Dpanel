"""Dataset random-sampling loaders for the Web workbench (DPanel + latest RANS head).

Supports classified random sampling across the Unified 5-Fold RANS Database
(blendednet, double_delta, optiwing3d, mf_vortexnet) plus the zero-shot PROWIM
wind-tunnel benchmark. When datasets reside on the configured remote SSH server
(e.g. 192.168.3.58), invokes ``tools.neural.sample_dataset_case`` strictly on CPU
so active GPU training jobs are never disturbed.
"""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys

from tools.web import compute_devices

ROOT = Path(__file__).resolve().parents[2]
LOCAL_MANIFEST = ROOT / "data" / "unified_rans_v1" / "unified_cv5_manifest.json"
REMOTE_REPO_DEFAULT = "/mnt/sda/zyx/Dpanel"

DATASET_GROUP = "数据集随机对照（DPanel + 最新 RANS 头）"
DATASET_CATALOG: tuple[dict[str, str], ...] = (
    dict(id="dataset:blendednet", key="blendednet", label="BlendedNet · BWB 翼身融合（8,543 · 随机）"),
    dict(id="dataset:double_delta", key="double_delta", label="Double-Delta · 双三角翼（2,335 · 随机）"),
    dict(id="dataset:optiwing3d", key="optiwing3d", label="OptiWing3D · 三维优化翼（804 · 随机）"),
    dict(id="dataset:mf_vortexnet", key="mf_vortexnet", label="MF-VortexNet · 多保真涡流（608 · 随机）"),
    dict(id="dataset:prowim", key="prowim", label="PROWIM 风洞 · 零样本外推（随机）"),
    dict(id="dataset:all", key="all", label="全部 RANS 数据集（随机抽样）"),
)
DATASET_LABELS = {d["key"]: d["label"].split("（", 1)[0] for d in DATASET_CATALOG}

FREEASS_GROUP = "freeAss 多变构型半模随机实验（统一纯几何 + 自由尾迹）"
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
    cfg_ver, _ = _current_mesh_versions()
    freeass_group = f"freeAss 多变构型半模随机实验（{cfg_ver} 统一纯几何 + 自由尾迹）"
    return (
        [dict(id=d["id"], group=DATASET_GROUP, label=d["label"]) for d in DATASET_CATALOG]
        + [dict(id=d["id"], group=freeass_group, label=d["label"]) for d in FREEASS_CATALOG]
    )


def _current_mesh_versions() -> tuple[str, str]:
    from panel.neural import load_rans_mesh_smoothing_config

    rcfg = load_rans_mesh_smoothing_config()
    return str(rcfg.config_version), str(rcfg.surface_meshing.mesher_version)


def _load_freeass_cache_payload(
    family: str,
    *,
    seed: int | None = None,
) -> tuple[dict, str]:
    import os
    import random

    cfg_ver, mesher_ver = _current_mesh_versions()
    deterministic = seed is not None
    used_seed = int(seed) if deterministic else random.SystemRandom().randint(1, 2_147_483_646)
    from panel.neural import load_dpanel_solver_config, load_rans_mesh_smoothing_config
    key = load_rans_mesh_smoothing_config().meshing_fingerprint() + "_" + load_dpanel_solver_config().fingerprint()
    cache_path = FREEASS_CACHE_DIR / f"{family}_s{used_seed}_{key}_free.json"
    if deterministic and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8")), "local-seed-cache"

    # Build via subprocess (-B / PYTHONDONTWRITEBYTECODE=1) so gmsh never runs inside HTTP
    # server threads and D:/3D/Projects/freeAss remains 100% read-only without .pyc writes.
    script = (
        "import sys; sys.dont_write_bytecode = True\n"
        "import json, time, numpy as np, torch\n"
        "from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal\n"
        "from panel.neural import build_panel_mesh, load_dpanel_solver_config, load_rans_mesh_smoothing_config, panel_state_acceptance, preferred_solve_device, solve_exact_panel_outlet\n"
        "from panel.mesh_quality import compute_mesh_quality_metrics\n"
        "from panel.wake_far_field import EXTENSION\n"
        "from tools.neural.freeass_sampler import sample_freeass_aircraft_spec\n"
        "from tools.web.params import plain as _plain\n"
        "from tools.web.solve_runner import _format_group_rows, _format_history_row\n"
        "t0 = time.perf_counter()\n"
        f"fam = {family!r}\n"
        f"used_seed = {int(used_seed)}\n"
        "rcfg = load_rans_mesh_smoothing_config()\n"
        "scfg = load_dpanel_solver_config()\n"
        "spec = sample_freeass_aircraft_spec(fam, seed=used_seed)\n"
        "xyz, faces, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(spec), half_model=True, return_meta=True)\n"
        "q = compute_mesh_quality_metrics(xyz, faces)\n"
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "solve_dev = preferred_solve_device(dev)\n"
        "active_cm = build_panel_mesh(xyz, faces, ref_area=float(spec['reference_area']), "
        "ref_chord=float(spec['reference_chord']), "
        "ref_point=tuple(float(v) for v in spec.get('reference_point', [0.0, 0.0, 0.0])), "
        "symmetry=True, solver_config=scfg, component_id=meta.get('face_component_id'))\n"
        "wake_mode_used = 'free_filament'\n"
        "final_cm, st_fw, _, out_fw = solve_exact_panel_outlet(\n"
        "    active_cm, 4.0, wake_mode=wake_mode_used, compute_l2_diagnostics=False,\n"
        "    assembly_device=dev, solve_device=solve_dev, solver_config=scfg,\n"
        ")\n"
        "fw_conv, fw_status, _ = panel_state_acceptance(st_fw, wake_mode_used)\n"
        "fw_iters = int(st_fw['free_wake_iterations'])\n"
        "if not fw_conv and fw_status == 'completed':\n"
        "    failed = [k for k, ok in (st_fw.get('history') or [{}])[-1].get('engineering_checks', {'not_converged': False}).items() if not ok]\n"
        "    fw_status = 'L1 failed: ' + ', '.join(failed)\n"
        "cp_fw = out_fw.cp[0].detach().cpu().numpy()\n"
        "if not np.all(np.isfinite(cp_fw)):\n"
        "    raise ValueError('Nonfinite free wake Cp')\n"
        "res = dict(st_fw, cp=cp_fw)\n"
        "n_hv = int(final_cm.n_half_vertices) if getattr(final_cm, 'half_model', False) and final_cm.n_half_vertices else len(xyz)\n"
        "n_hf = int(final_cm.n_half_faces) if getattr(final_cm, 'half_model', False) and final_cm.n_half_faces else len(faces)\n"
        "xyz_h = np.asarray(final_cm.xyz[:n_hv], dtype=float)\n"
        "faces_h = np.asarray(final_cm.faces[:n_hf], dtype=int)\n"
        "cp_wall = [round(float(v), 5) for v in np.asarray(res['cp'], dtype=float)[:n_hf]]\n"
        "wake_verts = []\n"
        "wake_faces = []\n"
        "v_base = int(len(xyz_h))\n"
        "for g in final_cm.groups:\n"
        "    wxyz = np.asarray(g.wake_xyz, dtype=float)\n"
        "    wf = np.asarray(g.wake_faces, dtype=int)\n"
        "    if len(wf) == 0:\n"
        "        continue\n"
        "    y_avg = wxyz[wf, 1].mean(axis=1)\n"
        "    keep = y_avg >= -1e-6\n"
        "    if not np.any(keep):\n"
        "        continue\n"
        "    wf_k = wf[keep]\n"
        "    u_v, inv_v = np.unique(wf_k, return_inverse=True)\n"
        "    wake_verts.extend(np.round(wxyz[u_v], 5).tolist())\n"
        "    wake_faces.extend((inv_v.reshape(wf_k.shape) + v_base).tolist())\n"
        "    v_base += int(len(u_v))\n"
        "hist_rows = [_format_history_row(r) for r in (res.get('history') or [])] if wake_mode_used == 'free_filament' else None\n"
        "group_rows = _format_group_rows(res)\n"
        "n_unknowns = int((len(res['mu']) if res.get('mu') is not None else 0) + (len(res['gamma']) if res.get('gamma') is not None else 0))\n"
        "out = _plain(dict(\n"
        "    family=str(spec.get('family', fam)),\n"
        "    geom_id=str(spec.get('geom_id', f'{fam}_s{used_seed}')),\n"
        "    source_seed=int(used_seed),\n"
        "    sampler_source=str(spec.get('sampler_source', 'freeass')),\n"
        "    scale_m=round(float(spec.get('scale_m', 1.0)), 3),\n"
        "    counts=spec.get('counts', {}),\n"
        "    half_model=True,\n"
        "    mesh_version=str(rcfg.config_version),\n"
        "    mesher_version=str(rcfg.surface_meshing.mesher_version),\n"
        "    coordinates=np.round(xyz_h, 5).tolist(),\n"
        "    faces=faces_h.tolist(),\n"
        "    wake_vertices=wake_verts,\n"
        "    wake_faces=wake_faces,\n"
        "    wake_panels=int(len(wake_faces)),\n"
        "    reference_area=float(spec['reference_area']),\n"
        "    reference_chord=float(spec['reference_chord']),\n"
        "    reference_point=[float(v) for v in spec.get('reference_point', [0.0, 0.0, 0.0])],\n"
        "    alpha_deg=4.0,\n"
        "    cp=cp_wall,\n"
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
        "        CDi=float(res.get('CDi', 0.0)),\n"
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
            f"freeAss {family} (seed={used_seed}) 半模建网或自由尾迹计算超过 {exc.timeout}s，未得到可用解"
        ) from None
    if proc.returncode != 0:
        raise RuntimeError(
            f"freeAss 构型 {family} (seed={used_seed}) 半模网格/自由尾迹构建失败："
            f"{proc.stderr.strip()[-600:] or proc.stdout.strip()[-600:]}"
        )
    payload = _extract_json_payload(proc.stdout)
    if deterministic:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    src_label = f"local-{payload.get('device_used', 'gpu')} ({payload.get('sampler_source', 'freeass')})"
    return payload, src_label


def _load_freeass_case_record(
    bench_id: str,
    *,
    seed: int | None = None,
) -> tuple[dict, dict, dict, dict, list[str]]:
    import random

    key = str(bench_id).split(":", 1)[1].strip().lower()
    if key == "random":
        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        fam = rng.choice(FREEASS_FAMILIES)
    elif key in FREEASS_FAMILIES:
        fam = key
    else:
        raise ValueError(f"未知的 freeAss 构型标识：{bench_id}")

    payload, source_host = _load_freeass_cache_payload(fam, seed=seed)
    actual_fam = str(payload.get("family") or fam)
    geom_id = str(payload.get("geom_id") or f"{actual_fam}_s{payload.get('source_seed', 0)}")
    coords = payload["coordinates"]
    faces = payload["faces"]
    wake_verts = list(payload.get("wake_vertices") or [])
    wake_faces = list(payload.get("wake_faces") or [])
    combined_coords = coords + wake_verts
    cp_vals = payload["cp"][: len(faces)]
    ref_area = float(payload.get("reference_area", 1.0))
    ref_chord = float(payload.get("reference_chord", 1.0))
    ref_point = list(payload.get("reference_point", [0.0, 0.0, 0.0]))
    alpha_deg = float(payload.get("alpha_deg", 4.0))
    mq = payload.get("mesh_quality") or {}
    lds_raw = payload.get("loads") or {}
    wake_mode = str(payload.get("wake_mode") or "unknown")
    if wake_mode != "free_filament" or payload.get("half_model") is not True:
        raise ValueError("Expected a half-domain free_filament result")
    is_free = wake_mode.startswith("free")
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
    cfg_ver_default, mesher_ver_default = _current_mesh_versions()
    cfg_ver = str(payload.get("mesh_version") or cfg_ver_default)
    mesher_ver = str(payload.get("mesher_version") or mesher_ver_default)
    mesh_ver = f"{mesher_ver} ({cfg_ver} · y>=0 统一纯几何半模)"
    surface_dict = dict(
        schema="dpanel.freeass_showcase.v2_half",
        coordinates=combined_coords,
        faces=faces,
        wake_faces=wake_faces,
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
        chord=ref_chord,
        mirror=False,
        half_model=True,
        cp=cp_vals,
    )
    wake_tag = f"自由尾迹({fw_iters}步,L1={fw_conv})" if is_free else "固定尾迹"
    ci = dict(
        dataset="freeass_showcase",
        geom_name=geom_id,
        case_name=f"{geom_id}_a{alpha_deg:.1f}",
        split_label=f"统一纯几何半模 ({mesher_ver}) + {wake_tag}",
        alpha_deg=alpha_deg,
        mach=0.0,
        reynolds=1.0e6,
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
    mi = dict(
        ckpt_rel=f"DPanel {wake_tag}",
        feature_version=mesher_ver,
        cv_fold=-1,
        best_epoch=0,
        is_oof=False,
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
        f"{wake_tag} α={alpha_deg:.1f}° CL={load_trip['CL']:.4f}, CDi={load_trip['CDi']*1e4:.1f}cts。"
    )
    result_dict = dict(
        mode="free" if is_free else "fixed",
        wake_method="filament" if is_free else None,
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
        benchmark_title=f"{FREEASS_LABELS.get(actual_fam, actual_fam)} · {geom_id} · α={alpha_deg:.1f}°",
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
            geom_cases=[],
            loads=dict(
                panel_inviscid=load_trip,
                panel_baseline=load_trip,
                rans_head=load_trip,
                rans_true=dict(CL=None, CD=None, CM_y=None),
            ),
            metrics={},
            guards={},
            source_host=source_host,
            elapsed_seconds=float(payload.get("seconds") or 0.0),
            inference_ms=0.0,
        ),
        options=dict(
            alpha=round(alpha_deg, 3),
            mach=0.0,
            wake="free_filament" if is_free else "fixed",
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
    )
    logs = [
        f"[freeAss 随机半模生成] {geom_id} ({comp_summary}, scale={payload.get('scale_m', '-')}m, 来源 {source_host})",
        f"[{cfg_ver} / {mesher_ver} 统一纯几何半模] y>=0 壁面={len(faces)}, 尾迹={len(wake_faces)}, 水密={payload.get('watertight', True)}, median_AR={mq.get('median_ar', 0.0):.2f}, p95_AR={mq.get('p95_ar', 0.0):.2f}, max_AR={mq.get('max_ar', 0.0):.2f}, AR>15={mq.get('pct_ar_gt_15', 0.0):.2f}%",
        f"[DPanel {wake_tag} α={alpha_deg:.1f}°] 尾迹组={payload.get('wake_groups', 0)}, CL={load_trip['CL']:.4f}, CDi={load_trip.get('CDi', 0.0)*1e4:.1f} cts, CDp={load_trip['CD_pressure']*1e4:.1f} cts, CMy={load_trip['CM_y']:.4f}, 耗时={payload.get('seconds', 0.0):.2f}s",
    ]
    mesh_stub = dict(
        coordinates=coords,
        faces=faces,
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


def _invoke_sampler(
    dataset_key: str,
    *,
    seed: int | None = None,
    case_name: str | None = None,
    geom_name: str | None = None,
    fold: int | None = None,
) -> tuple[dict, str]:
    cli_args = ["-m", "tools.neural.sample_dataset_case", "--dataset", dataset_key]
    if seed is not None:
        cli_args.extend(["--seed", str(int(seed))])
    if geom_name:
        cli_args.extend(["--geom-name", str(geom_name)])
    if case_name:
        cli_args.extend(["--case-name", str(case_name)])
    if fold is not None:
        cli_args.extend(["--fold", str(int(fold))])

    if LOCAL_MANIFEST.is_file():
        proc = subprocess.run(
            [sys.executable, *cli_args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"本地采样失败：{proc.stderr.strip()[-600:] or proc.stdout.strip()[-600:]}")
        return _extract_json_payload(proc.stdout), "local"

    hosts = compute_devices._load_remote_hosts()
    if not hosts:
        raise RuntimeError("本机缺少 data/unified_rans_v1，且未在 compute_targets.json 中配置远程服务器")
    host = hosts[0]
    ssh_target = str(host["ssh"])
    remote_py = str(host.get("python") or "python3")
    remote_repo = str(host.get("dataset_repo") or REMOTE_REPO_DEFAULT)
    cmd_str = (
        f"cd {shlex.quote(remote_repo)} && "
        f"PYTHONPATH={shlex.quote(remote_repo)} "
        f"CUDA_VISIBLE_DEVICES='' "
        f"{shlex.quote(remote_py)} "
        + " ".join(shlex.quote(a) for a in cli_args)
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ssh_target, cmd_str],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"远程数据集采样失败 ({ssh_target})：{proc.stderr.strip()[-600:] or proc.stdout.strip()[-600:]}"
        )
    return _extract_json_payload(proc.stdout), f"{ssh_target} (CPU)"


def load_dataset_case_record(
    bench_id: str,
    *,
    seed: int | None = None,
    case_name: str | None = None,
    geom_name: str | None = None,
    fold: int | None = None,
) -> tuple[dict, dict, dict, dict, list[str]]:
    """Return ``(mesh_dict, meta, surface_dict, result_dict, logs)`` compatible with ``pipeline.load_benchmark``."""
    if str(bench_id).startswith("freeass:"):
        return _load_freeass_case_record(bench_id, seed=seed)
    ds_key = str(bench_id).split(":", 1)[1].strip().lower()
    valid_keys = {d["key"] for d in DATASET_CATALOG}
    if ds_key not in valid_keys:
        raise ValueError(f"未知的数据集标识：{bench_id}")

    payload, source_host = _invoke_sampler(
        ds_key, seed=seed, case_name=case_name, geom_name=geom_name, fold=fold
    )
    ci = payload["case_info"]
    mi = payload["model_info"]
    geom_cases = list(payload.get("geom_cases") or [])
    mesh_raw = payload["mesh"]
    flds = payload["fields"]
    lds = payload["loads"]
    mts = payload["metrics"]
    gds = payload["guards"]

    coords = mesh_raw["coordinates"]
    faces = mesh_raw["faces"]
    ref_area = float(mesh_raw.get("reference_area", 1.0))
    ref_chord = float(mesh_raw.get("reference_chord", 1.0))
    ref_point = list(mesh_raw.get("reference_point", [0.0, 0.0, 0.0]))

    surface_dict = dict(
        schema="dpanel.dataset_case.v2_half",
        coordinates=coords,
        faces=faces,
        wake_faces=[],
        mirror=False,
        half_model=True,
        reference_area=ref_area,
        reference_chord=ref_chord,
        moment_reference=ref_point,
    )
    field_dict: dict[str, object] = dict(
        vertices=coords,
        faces=faces,
        wake_faces=[],
        mirror=False,
        half_model=True,
        cp=flds["cp"],
        cp_rans_head=flds["cp_rans_head"],
        cp_delta=flds["cp_delta"],
        cf_head=flds["cf_head"],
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
    cfg_ver_default, _ = _current_mesh_versions()
    mesh_ver = str(ci.get("mesh_version") or cfg_ver_default)
    oof_tag = f"{mesh_ver} 统一纯几何半模+Dual-P1 预览" if preview_only else ("严格未见 OOF 半模" if mi.get("is_oof") else "外推半模")
    head_loads = lds["rans_head"]
    base_loads = lds["panel_baseline"]
    true_loads = lds["rans_true"]
    inv_loads = lds["panel_inviscid"]
    mq = ci.get("mesh_quality") or {}

    if preview_only:
        note_text = (
            f"{mesh_ver} (universal_mesher + Dual-P1) 网格预览 · {ci['n_faces']} 三角面元 · "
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

    result_dict = dict(
        mode="preview" if preview_only else str(ci.get("wake_mode") or "unknown"),
        benchmark_id=bench_id,
        benchmark_title=f"{ds_label} · {ci['geom_name']} ({ci['split_label']})",
        readonly=True,
        alpha=round(float(ci["alpha_deg"]), 3),
        mach=round(float(ci["mach"]), 3),
        CL=head_loads["CL"],
        CD=head_loads["CD"],
        CM=head_loads["CM_y"],
        panels=int(ci["n_faces"]),
        wake_panels=0,
        reference_area=ref_area,
        seconds=float(payload.get("inference_ms", 0.0)) / 1000.0,
        device_label=source_host,
        size_label=f"{ci['n_faces']} 三角面元 · {oof_tag}",
        field=field_dict,
        dataset_case=dict(
            case_info=ci,
            model_info=mi,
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
    if preview_only:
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
            logs.append(f"[表面场] 风洞纯测力数据无壁面 Cp，仅展示 {mesh_ver} 网格。")
    else:
        if geom_cases:
            a_min = min(float(c["alpha_deg"]) for c in geom_cases)
            a_max = max(float(c["alpha_deg"]) for c in geom_cases)
            logs.append(f"[同几何工况] 共 {len(geom_cases)} 个迎角/工况（α ∈ [{a_min:.2f}°, {a_max:.2f}°]）")
        logs.extend([
            f"[最新 RANS 头] {mi['ckpt_rel']} (feature={mi['feature_version']}, fold={mi['cv_fold']}, best_ep={mi['best_epoch']}, {oof_tag}, 推理 {payload.get('inference_ms'):.1f} ms)",
            f"[无粘 DPanel] CL={inv_loads['CL']:.4f}, CDp={inv_loads['CD']*1e4:.1f} cts, CMy={inv_loads['CM_y']:.4f}",
            f"[DPanel+平板Cf基线] CL={base_loads['CL']:.4f}, CD={base_loads['CD']*1e4:.1f} cts, CMy={base_loads['CM_y']:.4f}",
            f"[RANS 头预测] CL={head_loads['CL']:.4f}, CD={head_loads['CD']*1e4:.1f} cts (p={head_loads['CD_pressure']*1e4:.1f}/f={head_loads['CD_friction']*1e4:.1f}), CMy={head_loads['CM_y']:.4f}",
        ])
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
        coordinates=coords,
        faces=faces,
        mirror=False,
        half_model=True,
        reference_area=ref_area,
        reference_chord=ref_chord,
        reference_point=ref_point,
    )
    return mesh_stub, meta, surface_dict, result_dict, logs
