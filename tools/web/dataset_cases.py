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


def is_dataset_bench_id(bench_id: str) -> bool:
    return str(bench_id or "").startswith("dataset:")


def list_dataset_benchmarks() -> list[dict[str, str]]:
    return [dict(id=d["id"], group=DATASET_GROUP, label=d["label"]) for d in DATASET_CATALOG]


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
    fold: int | None = None,
) -> tuple[dict, str]:
    cli_args = ["-m", "tools.neural.sample_dataset_case", "--dataset", dataset_key]
    if seed is not None:
        cli_args.extend(["--seed", str(int(seed))])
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
    fold: int | None = None,
) -> tuple[dict, dict, dict, dict, list[str]]:
    """Return ``(mesh_dict, meta, surface_dict, result_dict, logs)`` compatible with ``pipeline.load_benchmark``."""
    ds_key = str(bench_id).split(":", 1)[1].strip().lower()
    valid_keys = {d["key"] for d in DATASET_CATALOG}
    if ds_key not in valid_keys:
        raise ValueError(f"未知的数据集标识：{bench_id}")

    payload, source_host = _invoke_sampler(ds_key, seed=seed, case_name=case_name, fold=fold)
    ci = payload["case_info"]
    mi = payload["model_info"]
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
        schema="dpanel.dataset_case.v1",
        coordinates=coords,
        faces=faces,
        wake_faces=[],
        mirror=False,
        reference_area=ref_area,
        reference_chord=ref_chord,
        moment_reference=ref_point,
    )
    field_dict: dict[str, object] = dict(
        vertices=coords,
        faces=faces,
        wake_faces=[],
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
    oof_tag = "严格未见 OOF" if mi.get("is_oof") else "外推"
    head_loads = lds["rans_head"]
    base_loads = lds["panel_baseline"]
    true_loads = lds["rans_true"]
    inv_loads = lds["panel_inviscid"]

    result_dict = dict(
        mode="fixed",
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
            wake="fixed",
            device_used=source_host,
        ),
        note=(
            f"模型 {mi['ckpt_rel']} (feature={mi['feature_version']}, epoch={mi['best_epoch']}, {oof_tag})；"
            f"DPanel 基线 CL={base_loads['CL']:.4f}/CD={base_loads['CD']*1e4:.1f}cts → "
            f"RANS头 CL={head_loads['CL']:.4f}/CD={head_loads['CD']*1e4:.1f}cts"
            + (
                f" vs 真值 CL={true_loads['CL']:.4f}/CD={true_loads['CD']*1e4:.1f}cts"
                if true_loads.get("CL") is not None and true_loads.get("CD") is not None
                else ""
            )
            + "。"
        ),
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
        f"[工况] α={ci['alpha_deg']:.2f}°, M={ci['mach']:.3f}, Re={ci['reynolds']:.2e}, 面元={ci['n_faces']}, 测点={ci['n_taps']}",
        f"[最新 RANS 头] {mi['ckpt_rel']} (feature={mi['feature_version']}, fold={mi['cv_fold']}, best_ep={mi['best_epoch']}, {oof_tag}, 推理 {payload.get('inference_ms'):.1f} ms)",
        f"[无粘 DPanel] CL={inv_loads['CL']:.4f}, CDp={inv_loads['CD']*1e4:.1f} cts, CMy={inv_loads['CM_y']:.4f}",
        f"[DPanel+平板Cf基线] CL={base_loads['CL']:.4f}, CD={base_loads['CD']*1e4:.1f} cts, CMy={base_loads['CM_y']:.4f}",
        f"[RANS 头预测] CL={head_loads['CL']:.4f}, CD={head_loads['CD']*1e4:.1f} cts (p={head_loads['CD_pressure']*1e4:.1f}/f={head_loads['CD_friction']*1e4:.1f}), CMy={head_loads['CM_y']:.4f}",
    ]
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
        reference_area=ref_area,
        reference_chord=ref_chord,
        reference_point=ref_point,
    )
    return mesh_stub, meta, surface_dict, result_dict, logs
