"""Public benchmark geometries and verification result loaders for the Web workbench."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from panel.loft_mesh import PRESETS, MeshConfig
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import LiftingGroup, MultiLiftingMesh, combine_wings
from tools.web import compute_devices

ROOT = Path(__file__).resolve().parents[2]
EULER_TAPER_REF = ROOT / "benchmarks" / "euler_tapered_wing" / "reference.json"
EULER_EFF_REF = ROOT / "benchmarks" / "euler_span_efficiency" / "reference.json"
ENVELOPE_FILE = ROOT / "verification" / "concept_sweep" / "fixed_wake_envelope.json"
EULER_TAPER_ROUND_RES = ROOT / "verification" / "euler_tapered_wing" / "round_cap_comparison.json"
EULER_EFF_RES = ROOT / "verification" / "euler_span_efficiency" / "results.json"
EULER_EFF_FREE = ROOT / "verification" / "euler_span_efficiency" / "free.json"
ENGINEERING_RES = ROOT / "verification" / "concept_sweep" / "engineering.json"
FREE_VSP_RES = ROOT / "verification" / "concept_sweep" / "free_vsp.json"
AMR_RES = ROOT / "verification" / "concept_sweep" / "amr.json"
DESIGN_CONV_RES = ROOT / "verification" / "concept_sweep" / "design_convergence.json"
BENCH_FIELDS_NPZ = ROOT / "verification" / "concept_sweep" / "benchmark_fields.npz"
PROP_WING_RES = ROOT / "verification" / "concept_sweep" / "prop_wing.json"
PROWIM_RES = ROOT / "verification" / "concept_sweep" / "prowim_validation.json"
B3_CASES = ROOT / "verification" / "vspaero_bench" / "b3_cases.json"

PRESET_SIZES = {"screen": 0.55, "design": 0.35, "check": 0.22}
DESIGN_LABELS = {
    "crm": "类 CRM 客机",
    "bwb": "翼身融合",
    "joined_wing": "联翼",
    "box_wing": "箱翼",
    "twin_tail": "双垂尾",
    "downstream_body": "下游钝体",
}


def _arr_to_list(val: Any):
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def serialize_multi_mesh(model: MultiLiftingMesh, *, extra: dict | None = None) -> dict:
    """Serialize a full-span MultiLiftingMesh into a self-contained JSON payload."""
    groups = []
    for g in model.groups:
        te_fp = None
        if g.te_face_pairs is not None:
            te_fp = [[np.asarray(a, int).tolist(), np.asarray(b, int).tolist()] for a, b in g.te_face_pairs]
        groups.append(
            dict(
                name=str(g.name),
                face_ids=np.asarray(g.face_ids, int).tolist(),
                te_pairs=np.asarray(g.te_pairs, int).tolist(),
                te_xyz=np.asarray(g.te_xyz, float).tolist(),
                te_pair_y=np.asarray(g.te_pair_y, float).tolist(),
                wake_xyz=np.asarray(g.wake_xyz, float).tolist(),
                wake_faces=np.asarray(g.wake_faces, int).tolist(),
                gamma_y=np.asarray(g.gamma_y, float).tolist(),
                gamma_hat=np.asarray(g.gamma_hat, float).tolist(),
                chord=float(g.chord),
                reference_area=float(g.reference_area),
                contact_pairs=_arr_to_list(None if g.contact_pairs is None else np.asarray(g.contact_pairs, int)),
                contact_gamma_hat=_arr_to_list(
                    None if g.contact_gamma_hat is None else np.asarray(g.contact_gamma_hat, float)
                ),
                te_face_pairs=te_fp,
                wake_attachment_nodes=_arr_to_list(
                    None if g.wake_attachment_nodes is None else np.asarray(g.wake_attachment_nodes, int)
                ),
                wake_wall_indices=_arr_to_list(
                    None if g.wake_wall_indices is None else np.asarray(g.wake_wall_indices, int)
                ),
                shared_wall=bool(g.shared_wall),
                material_station=_arr_to_list(
                    None if g.material_station is None else np.asarray(g.material_station, float)
                ),
            )
        )
    payload = dict(
        schema="dpanel.multi_lifting.v1",
        coordinates=np.asarray(model.xyz, float).tolist(),
        faces=np.asarray(model.faces, int).tolist(),
        mirror=False,
        symmetry=bool(model.symmetry),
        face_bank=np.asarray(model.face_bank, int).tolist(),
        face_group=np.asarray(model.face_group, int).tolist(),
        dof_face=np.asarray(model.dof_face, int).tolist(),
        ndof_mu=int(model.ndof_mu),
        reference_area=float(model.reference_area),
        reference_chord=float(model.reference_chord),
        moment_reference=np.asarray(model.reference_point, float).tolist(),
        groups=groups,
    )
    if extra:
        payload.update(extra)
    return payload


def deserialize_multi_mesh(data: dict) -> MultiLiftingMesh:
    """Reconstruct a MultiLiftingMesh from a `dpanel.multi_lifting.v1` dict."""
    groups = []
    for raw in data["groups"]:
        te_fp = None
        if raw.get("te_face_pairs") is not None:
            te_fp = tuple((np.asarray(a, int), np.asarray(b, int)) for a, b in raw["te_face_pairs"])
        groups.append(
            LiftingGroup(
                name=str(raw["name"]),
                face_ids=np.asarray(raw["face_ids"], int),
                te_pairs=np.asarray(raw["te_pairs"], int),
                te_xyz=np.asarray(raw["te_xyz"], float),
                te_pair_y=np.asarray(raw["te_pair_y"], float),
                wake_xyz=np.asarray(raw["wake_xyz"], float),
                wake_faces=np.asarray(raw["wake_faces"], int),
                gamma_y=np.asarray(raw["gamma_y"], float),
                gamma_hat=np.asarray(raw["gamma_hat"], float),
                chord=float(raw["chord"]),
                reference_area=float(raw["reference_area"]),
                contact_pairs=None if raw.get("contact_pairs") is None else np.asarray(raw["contact_pairs"], int),
                contact_gamma_hat=(
                    None if raw.get("contact_gamma_hat") is None else np.asarray(raw["contact_gamma_hat"], float)
                ),
                trace_audit=None,
                te_face_pairs=te_fp,
                wake_attachment_nodes=(
                    None if raw.get("wake_attachment_nodes") is None else np.asarray(raw["wake_attachment_nodes"], int)
                ),
                wake_wall_indices=(
                    None if raw.get("wake_wall_indices") is None else np.asarray(raw["wake_wall_indices"], int)
                ),
                shared_wall=bool(raw.get("shared_wall", False)),
                material_station=(
                    None if raw.get("material_station") is None else np.asarray(raw["material_station"], float)
                ),
            )
        )
    return MultiLiftingMesh(
        xyz=np.asarray(data["coordinates"], float),
        faces=np.asarray(data["faces"], int),
        face_bank=np.asarray(data["face_bank"], int),
        face_group=np.asarray(data["face_group"], int),
        dof_face=np.asarray(data["dof_face"], int),
        ndof_mu=int(data["ndof_mu"]),
        groups=tuple(groups),
        reference_area=float(data["reference_area"]),
        reference_chord=float(data["reference_chord"]),
        reference_point=np.asarray(data.get("moment_reference", [0.0, 0.0, 0.0]), float),
        symmetry=bool(data.get("symmetry", False)),
    )


def parse_size_spec(spec: Any) -> tuple[str, Any, str]:
    """Parse one mesh density specification into (kind, value, label)."""
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        nc, ns = int(spec[0]), int(spec[1])
        if 2 <= nc <= 32 and 4 <= ns <= 96:
            tag = f"{nc}x{ns}"
            return "grid", tag, tag
        raise ValueError(f"网格行列数超出范围：{spec!r}")
    if isinstance(spec, (int, float)):
        val = float(spec)
        if not np.isfinite(val) or not 0.02 <= val <= 10.0:
            raise ValueError("网格尺寸需在 0.02 至 10 m 之间")
        return "size", val, f"{val:g} m"
    text = str(spec).strip().lower()
    if text in PRESET_SIZES:
        return "preset", text, text
    if "x" in text:
        parts = text.split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            nc, ns = int(parts[0]), int(parts[1])
            if 2 <= nc <= 32 and 4 <= ns <= 96:
                tag = f"{nc}x{ns}"
                return "grid", tag, tag
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"无法解析网格密度设置：{spec!r}（支持数值、screen/design/check 或 4x12）") from exc
    if not np.isfinite(val) or not 0.02 <= val <= 10.0:
        raise ValueError("网格尺寸需在 0.02 至 10 m 之间")
    return "size", val, f"{val:g} m"


def _grid_for_physical_size(
    chord: float,
    full_span: float,
    size: float,
    *,
    min_nc: int = 4,
    max_nc: int = 24,
    min_ns: int = 8,
    max_ns: int = 64,
    even_span: bool = True,
) -> tuple[int, int]:
    """Map target edge size (m) to (chord_panels, span_panels) using physical dimensions."""
    s = float(size)
    nc = int(max(min_nc, min(max_nc, round(float(chord) / s))))
    ns_raw = float(full_span) / s
    ns = int(2 * round(ns_raw / 2.0)) if even_span else int(round(ns_raw))
    ns = int(max(min_ns, min(max_ns, ns)))
    if even_span and ns % 2:
        ns = min(max_ns, ns + 1) if ns + 1 <= max_ns else max(min_ns, ns - 1)
    return nc, ns


def parse_size_list(raw: Any) -> list[Any]:
    """Parse single or comma-separated mesh density specifications."""
    if isinstance(raw, list):
        items = raw
    else:
        items = [part.strip() for part in str(raw).replace("，", ",").split(",") if part.strip()]
    if not 1 <= len(items) <= 8:
        raise ValueError("网格密度数量需在 1–8 之间")
    seen = set()
    parsed = []
    for item in items:
        kind, val, label = parse_size_spec(item)
        key = (kind, tuple(val) if isinstance(val, list) else val)
        if key in seen:
            raise ValueError(f"网格密度列表包含重复项：{label}")
        seen.add(key)
        parsed.append(val)
    return parsed


BENCHMARKS: list[dict[str, str]] = [
    # 设计库构型（网格收敛 + 极曲线 + 壁面 Cp）
    dict(id="design_crm", group="设计库构型 · 网格收敛与 Cp", label="类 CRM 客机 · screen/design/check 收敛与 Cp"),
    dict(id="design_bwb", group="设计库构型 · 网格收敛与 Cp", label="翼身融合 (BWB) · screen/design/check 收敛与 Cp"),
    dict(id="design_joined_wing", group="设计库构型 · 网格收敛与 Cp", label="联翼 · screen/design/check 收敛与 Cp"),
    dict(id="design_box_wing", group="设计库构型 · 网格收敛与 Cp", label="箱翼 · screen/design/check 收敛与 Cp"),
    dict(id="design_twin_tail", group="设计库构型 · 网格收敛与 Cp", label="双垂尾 · screen/design/check 收敛与 Cp"),
    dict(id="design_downstream_body", group="设计库构型 · 网格收敛与 Cp", label="下游钝体 · screen/design/check 收敛与 Cp"),
    # Euler 公开文献
    dict(id="euler_tapered_round_fixed_m25", group="Euler 公开文献", label="Chao & van Dam 圆端盖 · 固定尾迹 M=0.25 (Gothert, 3档收敛 + Cp)"),
    dict(id="euler_tapered_round_fixed_m0", group="Euler 公开文献", label="Chao & van Dam 圆端盖 · 固定尾迹 M=0 (无修正, 3档收敛 + Cp)"),
    dict(id="euler_tapered_round_free_m25", group="Euler 公开文献", label="Chao & van Dam 圆端盖 · 自由尾迹 M=0.25 (Gothert, 3档收敛 + Cp/尾迹)"),
    dict(id="euler_tapered_round_free_m0", group="Euler 公开文献", label="Chao & van Dam 圆端盖 · 自由尾迹 M=0 (无修正, 3档收敛 + Cp/尾迹)"),
    dict(id="euler_ellipse", group="Euler 公开文献", label="Schirra & Watmuff (2013) 椭圆单翼 · M=0.20 α=4° (3档收敛 + Cp)"),
    dict(id="euler_crescent", group="Euler 公开文献", label="Schirra & Watmuff (2013) 新月单翼 · M=0.20 α=4° (3档收敛 + Cp)"),
    dict(id="euler_ellipse_double", group="Euler 公开文献", label="Schirra & Watmuff (2013) 椭圆双翼 · M=0.20 α=4° (3档收敛 + Cp)"),
    dict(id="euler_crescent_double", group="Euler 公开文献", label="Schirra & Watmuff (2013) 新月双翼 · M=0.20 α=4° (3档收敛 + Cp)"),
    # VSPAERO 亚声速对照
    dict(id="vspaero_rect", group="VSPAERO 亚声速对照", label="矩翼 NACA 0012 · M=0/0.3/0.5 (极曲线 + Cp)"),
    dict(id="vspaero_elliptic", group="VSPAERO 亚声速对照", label="椭圆翼 NACA 0012 · M=0/0.3/0.5 (极曲线 + Cp)"),
    dict(id="vspaero_swept30", group="VSPAERO 亚声速对照", label="30°后掠翼 NACA 0012 · M=0/0.3/0.5 (极曲线 + Cp)"),
    # P1-4 自由尾迹大迎角对照
    dict(id="eng_tandem", group="P1-4 大迎角对照 (-5°~20°)", label="串列翼：自由尾迹 vs 固定尾迹 vs VSPAERO (8角 + Cp/尾迹)"),
    dict(id="eng_swept30", group="P1-4 大迎角对照 (-5°~20°)", label="30°后掠翼：自由尾迹 vs 固定尾迹 vs VSPAERO (8角 + Cp/尾迹)"),
    dict(id="eng_canard", group="P1-4 大迎角对照 (-5°~20°)", label="鸭式布局：自由尾迹 vs 固定尾迹 (8角 + Cp/尾迹)"),
    dict(id="eng_crm_design", group="P1-4 大迎角对照 (-5°~20°)", label="类 CRM 客机 (design 档)：自由尾迹 vs 固定尾迹 (8角 + Cp/尾迹)"),
    dict(id="eng_taper10", group="P1-4 大迎角对照 (-5°~20°)", label="10:1 梯形翼：自由尾迹 vs 固定尾迹 (8角 + Cp/尾迹)"),
    # 网格档位与 AMR 收敛
    dict(id="tier_taper10", group="网格收敛与 AMR", label="10:1 梯形翼 screen/design/check 阻力收敛与 Cp"),
    dict(id="amr_taper10", group="网格收敛与 AMR", label="10:1 梯形翼 AMR 收敛与 Cp（均匀 vs 恢复 vs 伴随）"),
    dict(id="amr_tandem", group="网格收敛与 AMR", label="串列翼自由尾迹 AMR 收敛与 Cp（均匀 vs 恢复 vs 伴随）"),
    # 推进器 / 桨翼文献对照 (P2-Prop)
    dict(id="prop_vspaero_tractor", group="推进器 / 桨翼文献对照 (P2-Prop)", label="VSPAERO 3.57.1 桨翼对照 · NACA 0012 牵引桨 (单/双向 + Cp)"),
    dict(id="prop_prowim_conv", group="推进器 / 桨翼文献对照 (P2-Prop)", label="TU Delft TUD-PROWIM-CAMB (2019) · 常规内翼风洞对照 (极曲线 + Cp)"),
    dict(id="prop_prowim_tip", group="推进器 / 桨翼文献对照 (P2-Prop)", label="TU Delft TUD-PROWIM-CAMB (2019) · 翼尖布局风洞对照 (极曲线 + Cp)"),
]
BENCHMARK_IDS = {item["id"] for item in BENCHMARKS} | {"tier_crm"}


def list_benchmarks() -> list[dict[str, str]]:
    from tools.web.dataset_cases import list_dataset_benchmarks

    return [dict(item) for item in BENCHMARKS] + list_dataset_benchmarks()


def _euler_grid_for_spec(bench_id: str, spec: Any) -> tuple[int, int]:
    kind, val, _ = parse_size_spec(spec)
    if kind == "grid":
        nc_s, ns_s = str(val).split("x")
        return int(nc_s), int(ns_s)
    if bench_id.startswith("euler_tapered_round_"):
        mapping = {"screen": (4, 12), "design": (8, 24), "check": (12, 40)}
        if kind == "preset":
            return mapping[val]
        size = float(val)
        nc = int(max(3, min(20, round(3.0 / size))))
        ns = int(max(8, min(60, round(10.0 / size))))
        return nc, ns
    mapping = {"screen": (4, 12), "design": (6, 20), "check": (8, 32)}
    if kind == "preset":
        return mapping[val]
    size = float(val)
    nc = int(max(3, min(16, round(2.0 / size))))
    ns = int(max(8, min(48, round(7.2 / size))))
    return nc, ns


def _swept30_sym_mesh(nc: int = 12, ns: int = 24) -> MultiLiftingMesh:
    wing = make_wing(
        chord_panels=nc, span_panels=ns, thickness=0.12, camber=0.0,
        span=4.0, chord=1.0, wake_panels=4, wake_length=20.0,
    )
    tan30 = float(np.tan(np.radians(30.0)))
    xyz = wing.xyz.copy()
    xyz[:, 0] += tan30 * np.abs(xyz[:, 1])
    wxyz = wing.wake_xyz.copy()
    wxyz[:, 0] += tan30 * np.abs(wxyz[:, 1])
    wing = replace(wing, xyz=xyz, wake_xyz=wxyz, reference_point=np.array([0.25, 0.0, 0.0]))
    return combine_wings([wing], reference_area=4.0, reference_chord=1.0, reference_point=(0.25, 0.0, 0.0))


def _vspaero_rect_mesh(nc: int = 12, ns: int = 24) -> MultiLiftingMesh:
    wing = make_wing(
        chord_panels=nc, span_panels=ns, thickness=0.12, camber=0.0,
        span=4.0, chord=1.0, wake_panels=4, wake_length=20.0,
    )
    wing = replace(wing, reference_point=np.array([0.25, 0.0, 0.0]))
    return combine_wings([wing], reference_area=4.0, reference_chord=1.0, reference_point=(0.25, 0.0, 0.0))


def _edge_median(mesh: MultiLiftingMesh) -> float:
    tri = np.asarray(mesh.xyz, float)[np.asarray(mesh.faces, int)]
    e = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).ravel()
    return float(np.median(e))


def _load_field_store() -> Any | None:
    if not BENCH_FIELDS_NPZ.is_file():
        return None
    return np.load(BENCH_FIELDS_NPZ, allow_pickle=False)


def _extract_full_field(
    store: Any | None,
    prefix: str,
    wall_mesh: MultiLiftingMesh | None,
    *,
    chord: float,
    refined: bool = False,
) -> dict | None:
    if store is None or f"{prefix}__cp" not in store.files:
        return None
    cp = np.asarray(store[f"{prefix}__cp"], float).tolist()
    if f"{prefix}__wall_xyz" in store.files:
        w_xyz = np.asarray(store[f"{prefix}__wall_xyz"], float).tolist()
        w_faces = np.asarray(store[f"{prefix}__wall_faces"], int).tolist()
    elif wall_mesh is not None:
        w_xyz = np.asarray(wall_mesh.xyz, float).tolist()
        w_faces = np.asarray(wall_mesh.faces, int).tolist()
    else:
        return None
    wake_xyz = np.asarray(store[f"{prefix}__wake_xyz"], float).tolist() if f"{prefix}__wake_xyz" in store.files else []
    wake_faces = np.asarray(store[f"{prefix}__wake_faces"], int).tolist() if f"{prefix}__wake_faces" in store.files else []
    field = dict(
        vertices=w_xyz + wake_xyz,
        faces=w_faces,
        cp=cp,
        wake_faces=wake_faces,
        mirror=False,
        chord=float(chord),
    )
    if refined and f"{prefix}__refined" in store.files:
        field["refined"] = np.asarray(store[f"{prefix}__refined"], bool).tolist()
    if refined and f"{prefix}__refined_wake" in store.files:
        field["refined_wake"] = np.asarray(store[f"{prefix}__refined_wake"], bool).tolist()
    return field


def _extract_polar_field(store: Any | None, prefix: str, *, chord: float) -> dict | None:
    if store is None or f"{prefix}__cp" not in store.files:
        return None
    return dict(
        cp=np.asarray(store[f"{prefix}__cp"], float).tolist(),
        wake_vertices=np.asarray(store[f"{prefix}__wake_xyz"], float).tolist() if f"{prefix}__wake_xyz" in store.files else [],
        wake_faces=np.asarray(store[f"{prefix}__wake_faces"], int).tolist() if f"{prefix}__wake_faces" in store.files else [],
        mirror=False,
        chord=float(chord),
    )


def _mesh_config_for_spec(spec: Any) -> MeshConfig | str:
    kind, val, _ = parse_size_spec(spec)
    if kind == "preset":
        return str(val)
    if kind == "grid":
        raise ValueError("当前构型请使用数值尺寸 (m) 或 screen/design/check")
    size = float(val)
    return MeshConfig(max(4, round(1.0 / size)), max(4, round(2.0 / size)), max(6, round(1.0 / size)))


def _canonical_bench_id(bench_id: str) -> str:
    return "design_crm" if bench_id == "tier_crm" else bench_id


def build_benchmark_mesh(bench_id: str, spec: Any = None) -> tuple[MultiLiftingMesh, dict]:
    """Construct the exact 3D mesh and reference metadata for a benchmark geometry."""
    if bench_id not in BENCHMARK_IDS:
        raise ValueError(f"未知基准算例：{bench_id}")
    canon_id = _canonical_bench_id(bench_id)

    if canon_id.startswith("design_"):
        from tools.design_library import design_mesh

        design_name = canon_id[len("design_"):]
        cfg = _mesh_config_for_spec("check" if spec is None else spec)
        mesh = design_mesh(design_name, config=cfg, wake_panels=1)
        mcfg = PRESETS[cfg] if isinstance(cfg, str) else cfg
        tag = cfg if isinstance(cfg, str) else f"{cfg.chord}x{cfg.span}"
        h_med = _edge_median(mesh)
        return mesh, dict(
            tag=tag,
            size_label=f"{mcfg.chord}×{mcfg.span} · h̄={h_med:.3f}m",
            edge_median=h_med,
            automatic=True,
            design_name=design_name,
            default_size="screen, design, check",
            default_alpha="4",
            default_mach=0.0,
        )

    if canon_id.startswith("euler_tapered_round_"):
        from tools.euler_tapered_wing import baseline_mesh

        ref = json.loads(EULER_TAPER_REF.read_text(encoding="utf-8"))
        nc, ns = _euler_grid_for_spec(canon_id, "check" if spec is None else spec)
        is_free = "_free_" in canon_id
        mach_def = float(ref["mach"]) if canon_id.endswith("_m25") else 0.0
        mesh = baseline_mesh(
            ref, nc, ns,
            tip_cap="round",
            cap_panels=6,
            wake_panels=(8 if is_free else 4),
            wake_length=(12.0 if is_free else 20.0),
        )
        h_med = _edge_median(mesh)
        meta = dict(
            trefftz_heights=[0.0],
            tag=f"{nc}x{ns}",
            size_label=f"{nc}×{ns} · h̄={h_med:.3f}m",
            edge_median=h_med,
            nc=nc,
            ns=ns,
            default_size="4x12, 8x24, 12x40",
            default_alpha=str(ref["alpha_deg"]),
            default_mach=mach_def,
            references=dict(
                CL=[dict(label="Euler (Chao & van Dam 2006)", value=ref["surface_CL"], color="#ff9d5c")],
                CDi=[
                    dict(label="Euler circ_CDi", value=ref["circulation_CDi"], color="#ff9d5c"),
                    dict(label="Euler wake_CDi", value=ref["wake_CDi"], color="#f0c674"),
                ],
                CD_pressure=[dict(label="Euler surface_CD", value=ref["surface_CD"], color="#ff9d5c")],
            ),
        )
        return mesh, meta

    if canon_id.startswith("euler_"):
        from tools.euler_span_efficiency import planform

        case_map = {
            "euler_ellipse": "ellipse",
            "euler_crescent": "crescent",
            "euler_ellipse_double": "ellipse-double",
            "euler_crescent_double": "crescent-double",
        }
        case = case_map[canon_id]
        ref = json.loads(EULER_EFF_REF.read_text(encoding="utf-8"))
        nc, ns = _euler_grid_for_spec(canon_id, "check" if spec is None else spec)
        mesh, heights, _ = planform(ref, case, nc, ns)
        ref_e = float(ref["e_farfield"][case])
        h_med = _edge_median(mesh)
        meta = dict(
            trefftz_heights=[float(h) for h in heights],
            span_m=float(ref["span_m"]),
            tag=f"{nc}x{ns}",
            size_label=f"{nc}×{ns} · h̄={h_med:.3f}m",
            edge_median=h_med,
            nc=nc,
            ns=ns,
            default_size="4x12, 6x20, 8x32",
            default_alpha=str(ref["alpha_deg"]),
            default_mach=float(ref["mach"]),
            references=dict(
                span_efficiency=[dict(label=f"Euler e_farfield={ref_e:.3f}", value=ref_e, color="#ff9d5c")],
            ),
        )
        return mesh, meta

    if canon_id == "vspaero_rect":
        kind, val, label = parse_size_spec("check" if spec is None else spec)
        if kind == "grid":
            nc_s, ns_s = str(val).split("x")
            nc, ns = int(nc_s), int(ns_s)
        elif kind == "preset":
            nc, ns = {"screen": (6, 12), "design": (8, 16), "check": (12, 24)}[val]
        else:
            nc, ns = _grid_for_physical_size(1.0, 4.0, val, min_nc=4, max_nc=24, min_ns=8, max_ns=64)
        mesh = _vspaero_rect_mesh(nc, ns)
        h_med = _edge_median(mesh)
        return mesh, dict(tag=f"{nc}x{ns}", size_label=f"{nc}×{ns} · h̄={h_med:.3f}m", edge_median=h_med,
                          default_size="check", default_alpha="0, 2, 4, 6", default_mach=0.5)

    if canon_id == "vspaero_swept30":
        kind, val, label = parse_size_spec("check" if spec is None else spec)
        if kind == "grid":
            nc_s, ns_s = str(val).split("x")
            nc, ns = int(nc_s), int(ns_s)
        elif kind == "preset":
            nc, ns = {"screen": (6, 12), "design": (8, 16), "check": (12, 24)}[val]
        else:
            nc, ns = _grid_for_physical_size(1.0, 4.0, val, min_nc=4, max_nc=24, min_ns=8, max_ns=64)
        mesh = _swept30_sym_mesh(nc, ns)
        h_med = _edge_median(mesh)
        return mesh, dict(tag=f"{nc}x{ns}", size_label=f"{nc}×{ns} · h̄={h_med:.3f}m", edge_median=h_med,
                          default_size="check", default_alpha="0, 2, 4, 6", default_mach=0.5)

    if canon_id == "vspaero_elliptic":
        from tools.vspaero_bench import b3_dpanel

        manifest = json.loads(B3_CASES.read_text(encoding="utf-8"))
        b3_spec = dict(manifest["cases"]["elliptic"])
        b3_spec["surface"] = str(ROOT / b3_spec["surface"])
        wing = b3_dpanel._wing(b3_spec)
        mesh = combine_wings([wing], reference_area=float(b3_spec["sref"]), reference_chord=float(b3_spec["cref"]),
                             reference_point=tuple(float(v) for v in b3_spec["moment_reference"]))
        h_med = _edge_median(mesh)
        return mesh, dict(tag="CAD", size_label=f"CAD · h̄={h_med:.3f}m", edge_median=h_med,
                          default_size="0.35", default_alpha="0, 2, 4, 6", default_mach=0.5)

    if canon_id in ("eng_tandem", "eng_canard", "eng_swept30", "amr_tandem"):
        from tools.concept_sweep import configuration_meshes

        key = {"eng_tandem": "tandem", "eng_canard": "canard", "eng_swept30": "swept30", "amr_tandem": "tandem"}[canon_id]
        mesh = dict(configuration_meshes(engineering=True))[key]
        h_med = _edge_median(mesh)
        return mesh, dict(tag="design", size_label=f"5×8 · h̄={h_med:.3f}m", edge_median=h_med, automatic=True,
                          default_size="0.35", default_alpha="-5, 0, 2, 4, 8, 12, 16, 20", default_mach=0.0)

    if canon_id == "eng_crm_design":
        from tools.design_library import design_mesh

        cfg = _mesh_config_for_spec("design" if spec is None else spec)
        mesh = design_mesh("crm", config=cfg, wake_panels=4, wake_chords=4.0)
        mcfg = PRESETS[cfg] if isinstance(cfg, str) else cfg
        tag = cfg if isinstance(cfg, str) else f"{cfg.chord}x{cfg.span}"
        h_med = _edge_median(mesh)
        return mesh, dict(tag=tag, size_label=f"{mcfg.chord}×{mcfg.span} · h̄={h_med:.3f}m", edge_median=h_med,
                          automatic=True, design_name="crm", default_size="design",
                          default_alpha="-5, 0, 2, 4, 8, 12, 16, 20", default_mach=0.0)

    if canon_id == "prop_vspaero_tractor":
        from panel.actuator_disk import ActuatorDisk
        from tools.prop_wing_benchmark import _build_dpanel_wing

        kind, val, _ = parse_size_spec("8x24" if spec is None else spec)
        if kind == "grid":
            nc_s, ns_s = str(val).split("x")
            nc, ns = int(nc_s), int(ns_s)
        elif kind == "preset":
            nc, ns = {"screen": (6, 16), "design": (8, 24), "check": (10, 32)}[val]
        else:
            nc, ns = _grid_for_physical_size(1.0, 4.0, val, min_nc=4, max_nc=24, min_ns=12, max_ns=64)
        mesh = _build_dpanel_wing(chord_panels=nc, span_panels=ns, wake_panels=1, wake_length=12.0)
        h_med = _edge_median(mesh)
        disk = ActuatorDisk(
            name="tractor_ib_2w", center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
            CT=0.20, CP=0.22, J=0.85, rpm=round(60.0 * 30.0 / (0.85 * 0.70), 1), vinf=30.0,
            spin=-1, mirror_spin="counter", loading="conway_elliptic",
            coupling="two_way", dCT_dJ=-0.22, dCP_dJ=-0.16,
        )
        return mesh, dict(
            tag=f"{nc}x{ns}", size_label=f"{nc}×{ns} · h̄={h_med:.3f}m", edge_median=h_med,
            automatic=True, default_size=f"{nc}x{ns}", default_alpha="0, 4, 8",
            default_mach=0.0, default_disks=[disk.to_dict()],
        )

    if canon_id in ("prop_prowim_conv", "prop_prowim_tip"):
        from tools.prowim_validation import (
            CHORD, PROP_DIAMETER, PROP_Y_CONV, PROP_Y_TIP, SEMI_SPAN_CONV, SEMI_SPAN_TIP,
            _build_model_ii_wing, _make_prowim_disk,
        )

        is_tip = (canon_id == "prop_prowim_tip")
        semi_span = SEMI_SPAN_TIP if is_tip else SEMI_SPAN_CONV
        prop_y = PROP_Y_TIP if is_tip else PROP_Y_CONV
        kind, val, _ = parse_size_spec("6x18" if spec is None else spec)
        if kind == "grid":
            nc_s, ns_s = str(val).split("x")
            nc, ns = int(nc_s), int(ns_s)
        elif kind == "preset":
            nc, ns = {"screen": (6, 18), "design": (8, 28), "check": (10, 36)}[val]
        else:
            nc, ns = _grid_for_physical_size(
                CHORD, 2.0 * semi_span, val, min_nc=4, max_nc=24, min_ns=12, max_ns=64,
            )
        mesh = _build_model_ii_wing(semi_span, chord_panels=nc, span_panels=ns, wake_panels=6, wake_length=4.5)
        h_med = _edge_median(mesh)
        j07 = 0.69667 if is_tip else 0.69664
        disk = _make_prowim_disk(prop_y, j07, coupling="two_way", spin=-1)
        disk_dict = disk.to_dict()
        disk_dict["vinf"] = 30.0
        disk_dict["rpm"] = round(60.0 * 30.0 / (j07 * PROP_DIAMETER), 1)
        return mesh, dict(
            tag=f"{nc}x{ns}", size_label=f"{nc}×{ns} · h̄={h_med:.3f}m", edge_median=h_med,
            automatic=True, default_size=f"{nc}x{ns}", default_alpha="-4, 0, 2, 4, 6, 8",
            default_mach=0.0, default_disks=[disk_dict],
        )

    from tools.concept_sweep import tapered_wing

    spec_use = ("screen" if canon_id == "amr_taper10" else "design") if spec is None else spec
    cfg = _mesh_config_for_spec(spec_use)
    mcfg = PRESETS[cfg] if isinstance(cfg, str) else cfg
    mesh = tapered_wing(mcfg)
    tag = cfg if isinstance(cfg, str) else f"{cfg.chord}x{cfg.span}"
    h_med = _edge_median(mesh)
    return mesh, dict(
        tag=tag,
        size_label=f"{mcfg.chord}×{mcfg.span} · h̄={h_med:.3f}m",
        edge_median=h_med,
        automatic=True,
        default_size="-5, 0, 2, 4, 8, 12, 16, 20" if canon_id == "eng_taper10" else "screen, design, check",
        default_alpha="-5, 0, 2, 4, 8, 12, 16, 20" if canon_id == "eng_taper10" else "4",
        default_mach=0.0,
    )


def mesh_to_surface_dict(mesh: MultiLiftingMesh, bench_id: str | None = None, meta: dict | None = None) -> dict:
    """Convert a MultiLiftingMesh into a `surface.json` dict usable by `solve_runner`."""
    meta = meta or {}
    if meta.get("automatic"):
        return dict(
            schema="dpanel.full_wall.v1",
            design=dict(name=meta.get("design_name") or bench_id, config=meta.get("tag", "design")),
            benchmark=bench_id,
            coordinates=np.asarray(mesh.xyz, float).tolist(),
            faces=np.asarray(mesh.faces, int).tolist(),
            mirror=False,
            symmetry=True,
            reference_area=float(mesh.reference_area),
            reference_chord=float(mesh.reference_chord),
            moment_reference=np.asarray(mesh.reference_point, float).tolist(),
            trefftz_heights=meta.get("trefftz_heights"),
        )
    return serialize_multi_mesh(
        mesh,
        extra=dict(
            benchmark=bench_id,
            trefftz_heights=meta.get("trefftz_heights"),
            span_m=meta.get("span_m"),
        ),
    )


def _attach_device(result: dict, doc: dict | None = None, *, default_device: str = "cuda") -> dict:
    """Attach hardware device identity fields from verification JSON onto a loaded benchmark result."""
    doc = doc or {}
    dev = str(doc.get("device") or doc.get("assembly_device") or default_device).strip()
    gpu_name = doc.get("device_name")
    label = compute_devices.short_device_label(dev, gpu_name=gpu_name)
    used = f"{dev} ({label})" if dev.lower() == "cuda" and label and label != "CUDA" else dev
    result["device"] = dev
    if gpu_name:
        result["device_name"] = gpu_name
    if label:
        result["device_label"] = label
    opts = result.setdefault("options", {})
    opts.setdefault("device_requested", dev)
    opts.setdefault("device_used", used)
    if gpu_name:
        opts.setdefault("compute_gpu_name", gpu_name)
    return result


def _load_design_result(bench_id: str, mesh: MultiLiftingMesh, meta: dict, store: Any | None, design_doc: dict | None) -> tuple[dict, list[str]]:
    design_name = _canonical_bench_id(bench_id)[len("design_"):]
    label_cn = DESIGN_LABELS.get(design_name, design_name)
    cases = (design_doc or {}).get("cases") or {}
    c_doc = cases.get(design_name)
    if c_doc is None:
        raise ValueError(f"设计收敛结果缺失：{design_name}（请运行 python -m tools.build_web_benchmarks 生成）")

    fixed_rows = []
    for r in c_doc["tiers"]:
        tier = r["tier"]
        tier_mesh, _ = build_benchmark_mesh(bench_id, tier)
        field = _extract_full_field(store, f"design_{design_name}__{tier}", tier_mesh, chord=tier_mesh.reference_chord)
        fixed_rows.append(
            dict(
                tag=tier,
                size_label=r.get("size_label") or r.get("grid_label") or tier,
                grid_label=r.get("grid_label") or tier,
                panels=int(r["panels"]),
                wake_panels=int(r.get("wake_panels", 0)),
                CL=r["CL"],
                CL_gamma=r["CL_gamma"],
                CDi=r.get("CDi"),
                CD_pressure=r["CD_pressure"],
                CM_y=r["CM_y"],
                span_efficiency=r.get("span_efficiency"),
                residual=r.get("residual"),
                unknowns=r.get("unknowns"),
                drag_guidance=r.get("drag_guidance"),
                group_rows=r.get("group_rows"),
                seconds=r.get("seconds"),
                CDi_vs_check_pct=None if r.get("CDi_rel_vs_check") is None else 100.0 * r["CDi_rel_vs_check"],
                CDp_vs_check_pct=None if r.get("CDp_rel_vs_check") is None else 100.0 * r["CDp_rel_vs_check"],
                resolved=bool(r.get("success", True)),
                field=field,
            )
        )
    tier_colors = {"screen": "#8498b0", "design": "#5cc8f2", "check": "#67d996"}
    polar_series = []
    for tier in ("screen", "design", "check"):
        p_rows = (c_doc.get("polars") or {}).get(tier)
        if not p_rows:
            continue
        tr = next((x for x in fixed_rows if x["tag"] == tier), None)
        lbl = f"{tier} ({tr['size_label']}, {tr['panels']}面)" if tr else tier
        polar_series.append(
            dict(
                label=lbl,
                color=tier_colors.get(tier, "#5cc8f2"),
                dashed=(tier == "screen"),
                points=[dict(alpha=p["alpha"], CL=p["CL"], CDi=p.get("CDi"), CD_pressure=p["CD_pressure"], CM_y=p["CM_y"]) for p in p_rows],
            )
        )

    free_tiers = c_doc.get("tiers_free") or []
    if free_tiers and design_name != "downstream_body":
        density_rows = []
        for r in free_tiers:
            tier = r["tier"]
            tier_mesh, _ = build_benchmark_mesh(bench_id, tier)
            field = _extract_full_field(store, f"design_{design_name}__free__{tier}", tier_mesh, chord=tier_mesh.reference_chord)
            density_rows.append(
                dict(
                    tag=tier,
                    size_label=r.get("size_label") or r.get("grid_label") or tier,
                    grid_label=r.get("grid_label") or tier,
                    panels=int(r["panels"]),
                    wake_panels=int(r.get("wake_panels", 0)),
                    CL=r["CL"],
                    CL_gamma=r["CL_gamma"],
                    CD_pressure=r["CD_pressure"],
                    CM_y=r["CM_y"],
                    residual=r.get("residual"),
                    unknowns=r.get("unknowns"),
                    seconds=r.get("seconds"),
                    iterations=r.get("iterations"),
                    CDp_vs_check_pct=None if r.get("CDp_rel_vs_check") is None else 100.0 * r["CDp_rel_vs_check"],
                    resolved=bool(r.get("converged", True)),
                    field=field,
                )
            )
        finest = density_rows[-1]
        conv_series = [
            dict(
                label=f"{label_cn} 自由尾迹 (screen→design→check)",
                color="#5cc8f2",
                points=[{k: v for k, v in p.items() if k != "field"} for p in density_rows],
            ),
            dict(
                label=f"{label_cn} 固定尾迹参考",
                color="#8498b0",
                dashed=True,
                points=[{k: v for k, v in p.items() if k not in ("field", "group_rows", "drag_guidance")} for p in fixed_rows],
            ),
        ]
        result = dict(
            mode="free",
            wake_method="filament",
            benchmark_id=bench_id,
            benchmark_title=f"设计构型 · {label_cn} ({design_name})",
            alpha=4.0,
            mach=0.0,
            CL=finest["CL"],
            CL_gamma=finest["CL_gamma"],
            CD=finest["CD_pressure"],
            CM=finest["CM_y"],
            panels=finest["panels"],
            wake_panels=finest["wake_panels"],
            residual=finest.get("residual"),
            unknowns=finest.get("unknowns"),
            seconds=finest.get("seconds"),
            iterations=finest.get("iterations"),
            converged=finest["resolved"],
            engineering_converged=finest["resolved"],
            wall_formulation="galerkin",
            kutta="pressure",
            density_rows=density_rows,
            field=finest.get("field"),
            convergence=dict(
                kind="mesh",
                title=f"{label_cn} ({design_name}) 自由尾迹三档网格收敛 (α=4°)",
                x_key="panels",
                x_label="壁面面元数",
                metrics=["CL", "CD_pressure", "CM_y"],
                series=conv_series,
                references={},
            ),
            reference_polars=dict(
                title=f"{label_cn} 多密度固定尾迹极曲线参考 (-5°~20°)",
                x_key="alpha",
                series=polar_series,
            ),
            note=f"{label_cn} 已切换自由尾迹为主加载结果（{finest.get('iterations', '-') } 步，conv={finest['resolved']}），虚线保留固定尾迹收敛对比。",
        )
        _attach_device(result, design_doc)
        logs = [
            f"[设计库自由尾迹网格收敛] {label_cn} ({design_name}) · α=4° · pressure Kutta",
            *[
                (
                    f"  [{r['tag']} | {r['size_label']} | {r['panels']}面/{r['wake_panels']}尾迹] "
                    f"CL={r['CL']:.4f}, CDp={r['CD_pressure']:.5f}, {r.get('iterations','-')}步, conv={r['resolved']}, t={r['seconds']:.2f}s"
                )
                for r in density_rows
            ],
        ]
        return result, logs

    density_rows = fixed_rows
    finest = density_rows[-1]
    has_cdi = any(p.get("CDi") is not None for p in density_rows)
    metrics = ["CL", "CDi", "CD_pressure"] if has_cdi else ["CL", "CD_pressure", "CM_y"]
    cdi_note = (
        f"Trefftz CDi 仅偏差 {density_rows[0]['CDi_vs_check_pct']:+.2f}%"
        if density_rows[0].get("CDi_vs_check_pct") is not None
        else "非平面折转尾缘不适用平面 Trefftz 假定"
    )
    cdp_note = (
        f"screen 档 CD_pressure 相对 check 档偏差 {density_rows[0]['CDp_vs_check_pct']:+.1f}%，"
        if density_rows[0].get("CDp_vs_check_pct") is not None
        else ""
    )
    result = dict(
        mode="fixed",
        benchmark_id=bench_id,
        benchmark_title=f"设计构型 · {label_cn} ({design_name})",
        alpha=4.0,
        mach=0.0,
        CL=finest["CL"],
        CL_gamma=finest["CL_gamma"],
        CD=finest["CD_pressure"],
        CDi=finest.get("CDi"),
        CM=finest["CM_y"],
        span_efficiency=finest.get("span_efficiency"),
        panels=finest["panels"],
        wake_panels=finest["wake_panels"],
        residual=finest.get("residual"),
        unknowns=finest.get("unknowns"),
        seconds=finest.get("seconds"),
        drag_guidance=finest.get("drag_guidance"),
        group_rows=finest.get("group_rows"),
        wall_formulation="galerkin",
        kutta="pressure",
        density_rows=density_rows,
        field=finest.get("field"),
        convergence=dict(
            kind="mesh",
            title=f"{label_cn} ({design_name}) 三档网格收敛性 (α=4°)",
            x_key="panels",
            x_label="壁面面元数",
            metrics=metrics,
            series=[
                dict(
                    label=f"{label_cn} (screen→design→check)",
                    color="#5cc8f2",
                    points=[{k: v for k, v in p.items() if k not in ("field", "group_rows", "drag_guidance")} for p in density_rows],
                )
            ],
            references={},
        ),
        reference_polars=dict(
            title=f"{label_cn} 多密度固定尾迹极曲线 (-5°~20°)",
            x_key="alpha",
            series=polar_series,
        ),
        note=f"{label_cn} 含非升力钝体，保持固定尾迹主线：{cdp_note}{cdi_note}。切换上方「网格」下拉可查看各档位壁面 Cp 与尾迹。",
    )
    _attach_device(result, design_doc)
    logs = [
        f"[设计库网格收敛] {label_cn} ({design_name}) · α=4° · pressure Kutta",
        *[
            (
                f"  [{r['tag']} | {r['size_label']} | {r['panels']}面/{r['wake_panels']}尾迹] "
                f"CL={r['CL']:.4f}, CDi={('-' if r['CDi'] is None else format(r['CDi'], '.5f'))}, "
                f"CDp={r['CD_pressure']:.5f}, t={r['seconds']:.2f}s"
            )
            for r in density_rows
        ],
    ]
    return result, logs


def _load_euler_tapered_round_result(bench_id: str, meta: dict, store: Any | None) -> tuple[dict, list[str]]:
    if not EULER_TAPER_ROUND_RES.is_file():
        raise ValueError("圆形翼尖端盖对照结果缺失（请运行 python -m tools.build_web_benchmarks --only-euler-round 生成）")
    doc = json.loads(EULER_TAPER_ROUND_RES.read_text(encoding="utf-8"))
    ref = doc["reference"]
    variants = (
        ("euler_tapered_round_fixed_m25", "固定尾迹 M=0.25 (圆端盖 · Gothert)", "fixed_rows", 0.25, False, "#67d996", False),
        ("euler_tapered_round_fixed_m0", "固定尾迹 M=0 (圆端盖 · 不可压)", "fixed_rows", 0.0, False, "#8498b0", True),
        ("euler_tapered_round_free_m25", "自由尾迹 M=0.25 (圆端盖 · Gothert)", "free_rows", 0.25, True, "#5cc8f2", False),
        ("euler_tapered_round_free_m0", "自由尾迹 M=0 (圆端盖 · 不可压)", "free_rows", 0.0, True, "#c792ea", True),
    )
    active = next(v for v in variants if v[0] == bench_id)
    _, active_label, _, active_mach, is_free, _, _ = active

    def _collect_pts(row_key: str, mach_target: float, with_field: bool) -> list[dict]:
        pts = []
        for r in doc[row_key]:
            if r.get("tip_cap") != "round" or abs(float(r["mach"]) - mach_target) > 1e-6:
                continue
            tag = f"{r['nc']}x{r['ns']}"
            field = None
            if with_field:
                tier_mesh, _ = build_benchmark_mesh(bench_id, tag)
                field = _extract_full_field(store, f"{bench_id}__{tag}", tier_mesh, chord=tier_mesh.reference_chord)
            pts.append(
                dict(
                    tag=tag,
                    size_label=r.get("size_label") or f"{r['nc']}×{r['ns']}",
                    panels=int(r["faces"]),
                    wake_panels=r.get("wake_panels"),
                    CL=float(r["surface_CL"]),
                    CL_gamma=float(r["CL_gamma"]),
                    CDi=float(r["circulation_CDi"]),
                    CD_pressure=float(r["surface_CD"]),
                    CM_y=float(r["CM_y"]),
                    residual=r.get("residual"),
                    unknowns=r.get("unknowns"),
                    seconds=r.get("seconds"),
                    iterations=r.get("iterations"),
                    CL_err_pct=100.0 * float(r["relative_error"]["surface_CL"]),
                    CDi_err_pct=100.0 * float(r["relative_error"]["circulation_CDi"]),
                    CDp_err_pct=100.0 * float(r["relative_error"]["surface_CD"]),
                    resolved=bool(r.get("converged", r.get("success", True))),
                    field=field,
                )
            )
        return pts

    density_rows = _collect_pts(active[2], active_mach, with_field=True)
    series = [dict(label=active_label, color="#5cc8f2", dashed=False, points=[{k: v for k, v in p.items() if k != "field"} for p in density_rows])]
    for vid, vlabel, vkey, vmach, _, vcolor, vdashed in variants:
        if vid == bench_id:
            continue
        series.append(
            dict(
                label=vlabel,
                color=vcolor,
                dashed=vdashed,
                points=_collect_pts(vkey, vmach, with_field=False),
            )
        )
    finest = density_rows[-1]
    beta_val = float(np.sqrt(1.0 - active_mach ** 2))
    result = dict(
        mode="free" if is_free else "fixed",
        wake_method=("filament" if is_free else None),
        benchmark_id=bench_id,
        benchmark_title=f"Chao & van Dam 圆端盖 · {active_label}",
        alpha=float(ref["alpha_deg"]),
        mach=active_mach,
        beta=beta_val,
        compressibility=("incompressible" if active_mach == 0.0 else "gothert_prandtl_glauert"),
        CL=finest["CL"],
        CL_gamma=finest["CL_gamma"],
        CD=finest["CD_pressure"],
        CDi=finest["CDi"],
        CM=finest["CM_y"],
        panels=finest["panels"],
        wake_panels=finest.get("wake_panels"),
        residual=finest.get("residual"),
        unknowns=finest.get("unknowns"),
        seconds=finest.get("seconds"),
        iterations=finest.get("iterations"),
        converged=(finest["resolved"] if is_free else None),
        engineering_converged=(finest["resolved"] if is_free else None),
        wall_formulation="galerkin",
        kutta="pressure",
        density_rows=density_rows,
        field=finest.get("field"),
        convergence=dict(
            kind="mesh",
            title=f"Chao & van Dam 圆端盖 2×2 对照收敛 (α={ref['alpha_deg']}°)",
            x_key="panels",
            x_label="壁面面元数",
            metrics=["CL", "CDi", "CD_pressure"],
            series=series,
            references=meta["references"],
        ),
        note=(
            f"圆形翼尖端盖 (cap_panels={doc['cap_panels']}, y_max=2.655m)；当前加载 {active_label}，"
            f"12x40 网格 CL={finest['CL']:.4f} ({finest['CL_err_pct']:+.2f}%)、Trefftz CDi={finest['CDi']:.5f} ({finest['CDi_err_pct']:+.2f}%)。"
        ),
    )
    _attach_device(result, doc)
    logs = [
        f"[文献] {ref['source']} (DOI: {ref['doi']})",
        f"[Euler 参考] M=0.25, α=4°: CL={ref['surface_CL']}, circ_CDi={ref['circulation_CDi']}, wake_CDi={ref['wake_CDi']}, surface_CD={ref['surface_CD']}",
        f"[{active_label} 12x40] CL={finest['CL']:.4f} ({finest['CL_err_pct']:+.2f}%), CDi={finest['CDi']:.5f} ({finest['CDi_err_pct']:+.2f}%), CDp={finest['CD_pressure']:.5f} ({finest['CDp_err_pct']:+.2f}%), t={finest['seconds']:.2f}s",
    ]
    return result, logs


def _load_euler_eff_result(bench_id: str, meta: dict, store: Any | None, design_doc: dict | None) -> tuple[dict, list[str]]:
    case = {
        "euler_ellipse": "ellipse",
        "euler_crescent": "crescent",
        "euler_ellipse_double": "ellipse-double",
        "euler_crescent_double": "crescent-double",
    }[bench_id]
    ref = json.loads(EULER_EFF_REF.read_text(encoding="utf-8"))
    res_all = json.loads(EULER_EFF_RES.read_text(encoding="utf-8"))
    env = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))["euler_span_efficiency"]
    comp_meta = ((design_doc or {}).get("euler_meta") or {}).get(bench_id) or []
    pts_incomp = []
    for r in res_all["rows"]:
        if r["case"] == case and r["kutta"] == "pressure":
            tag = f"{r['chord_panels']}x{r['span_panels']}"
            pts_incomp.append(
                dict(
                    tag=tag,
                    size_label=f"{r['chord_panels']}×{r['span_panels']}",
                    panels=r["faces"],
                    CL=r["CL_pressure"],
                    CL_gamma=r["CL_gamma"],
                    CDi=r["CDi_ideal"],
                    span_efficiency=r["e"],
                    e_err_pct=100.0 * r["e_relative_error"],
                    resolved=r["solve_accepted"],
                )
            )
    env_row = next(r for r in env["rows"] if r["case"] == case)
    c_row = env_row["compressible"]
    density_rows = []
    if comp_meta:
        for r in comp_meta:
            tier_mesh, _ = build_benchmark_mesh(bench_id, r["tag"])
            field = _extract_full_field(store, f"{bench_id}__{r['tag']}", tier_mesh, chord=tier_mesh.reference_chord)
            density_rows.append(
                dict(
                    tag=r["tag"],
                    size_label=r["size_label"],
                    panels=r["panels"],
                    wake_panels=r.get("wake_panels"),
                    CL=r["CL"],
                    CL_gamma=r["CL_gamma"],
                    CDi=r["CDi"],
                    CD_pressure=r["CD_pressure"],
                    CM_y=r.get("CM_y"),
                    span_efficiency=r["span_efficiency"],
                    e_err_pct=r["e_err_pct"],
                    residual=r.get("residual"),
                    unknowns=r.get("unknowns"),
                    seconds=r.get("seconds"),
                    resolved=True,
                    field=field,
                )
            )
    else:
        fin_mesh, _ = build_benchmark_mesh(bench_id, "8x32")
        density_rows.append(
            dict(
                tag="8x32",
                size_label="8×32",
                panels=env_row["faces"],
                CL=c_row["CL"],
                CL_gamma=c_row["CL_gamma"],
                CDi=c_row["CDi"],
                CD_pressure=c_row["CD_pressure"],
                span_efficiency=c_row["e"],
                e_err_pct=100.0 * c_row["e_relative_error"],
                resolved=c_row["success"],
                field=_extract_full_field(store, f"{bench_id}__8x32", fin_mesh, chord=fin_mesh.reference_chord),
            )
        )
    ref_e = float(ref["e_farfield"][case])
    series = [
        dict(label="DPanel M=0.20 Gothert (4x12→8x32)", color="#67d996", points=[{k: v for k, v in p.items() if k != "field"} for p in density_rows]),
        dict(label="DPanel M=0 (不可压 4x12→8x32)", color="#5cc8f2", dashed=True, points=pts_incomp),
    ]
    logs = [
        f"[文献] {ref['source']}",
        f"[Euler 参考] {case}: M=0.20, α=4°, e_farfield={ref_e:.3f}",
        f"[DPanel 8x32 M=0.20] e={c_row['e']:.4f} ({c_row['e_relative_error']:+.2%}), CL={c_row['CL']:.4f}, CDi={c_row['CDi']:.5f}",
    ]
    spanload_compare = None
    if case in ref.get("spanload_figure_readings", {}):
        readings = ref["spanload_figure_readings"]
        finest = [r for r in res_all["rows"] if r["case"] == case and r["kutta"] == "pressure"][-1]
        eta = readings["eta"]
        spanload_compare = dict(eta=eta, groups={})
        for name in ("bottom", "top"):
            if name in finest.get("section_circulation_comparison", {}):
                spanload_compare["groups"][name] = dict(
                    dpanel=finest["section_circulation_comparison"][name]["normalized"],
                    euler=readings[case][name],
                )
    if case == "ellipse-double" and EULER_EFF_FREE.is_file():
        free_doc = json.loads(EULER_EFF_FREE.read_text(encoding="utf-8"))
        for row in free_doc.get("rows", []):
            logs.append(f"[自由尾迹对照 {row['method']}] CL={row['CL_pressure']:.4f}, 滑移={row['group_probes']['bottom']['area_normal_slip_rms']:.4f}")
    finest_d = density_rows[-1]
    result = dict(
        mode="fixed",
        benchmark_id=bench_id,
        benchmark_title=f"Schirra & Watmuff (2013) {case}",
        alpha=4.0,
        mach=0.20,
        beta=float(np.sqrt(1.0 - 0.20 ** 2)),
        compressibility="gothert_prandtl_glauert",
        CL=finest_d["CL"],
        CL_gamma=finest_d["CL_gamma"],
        CD=finest_d["CD_pressure"],
        CDi=finest_d["CDi"],
        CM=finest_d.get("CM_y"),
        span_efficiency=finest_d["span_efficiency"],
        panels=finest_d["panels"],
        wake_panels=finest_d.get("wake_panels"),
        residual=finest_d.get("residual"),
        unknowns=finest_d.get("unknowns"),
        seconds=finest_d.get("seconds"),
        wall_formulation="galerkin",
        kutta="pressure",
        density_rows=density_rows,
        field=finest_d.get("field"),
        convergence=dict(
            kind="mesh",
            title=f"Euler Schirra & Watmuff {case} 网格收敛 (α=4°)",
            x_key="panels",
            x_label="壁面面元数",
            metrics=["span_efficiency", "CL", "CDi"],
            series=series,
            references=meta["references"],
        ),
        spanload_compare=spanload_compare,
        note=f"8x32 网格展向效率 e={c_row['e']:.4f}（Euler 文献 {ref_e:.3f}，偏差 {c_row['e_relative_error']:+.2%}），M=0→0.20 不变性误差 {env_row['e_mach_invariance']:.2e}。",
    )
    _attach_device(result, design_doc if (comp_meta and (design_doc or {}).get("device_name")) else res_all)
    return result, logs


def _load_vspaero_subsonic_result(bench_id: str, mesh: MultiLiftingMesh, meta: dict, store: Any | None) -> tuple[dict, list[str]]:
    case = {"vspaero_rect": "rect", "vspaero_elliptic": "elliptic", "vspaero_swept30": "swept30_sym"}[bench_id]
    env_root = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))
    vsp_doc = env_root["vspaero_subsonic"]
    c_doc = vsp_doc["cases"][case]
    colors = {0.0: "#7ea8d8", 0.3: "#5cc8f2", 0.5: "#67d996"}
    free_colors = {0.0: "#b388ff", 0.3: "#ea80fc", 0.5: "#40c4ff"}
    vsp_colors = {0.0: "#e09f5a", 0.3: "#ff9d5c", 0.5: "#ff6b6b"}
    m5 = c_doc["mach_rows"][-1]
    use_free = bool(m5.get("dpanel_free_polar"))
    series = []
    for m_row in c_doc["mach_rows"]:
        mach = float(m_row["mach"])
        if m_row.get("dpanel_free_polar"):
            series.append(
                dict(
                    label=f"DPanel 自由尾迹 M={mach:g}",
                    color=free_colors.get(mach, "#40c4ff"),
                    points=[dict(alpha=p["alpha_deg"], CL=p["CL"], CD_pressure=p["CD_pressure"], CM_y=p["CM_y"]) for p in m_row["dpanel_free_polar"]],
                )
            )
        series.append(
            dict(
                label=f"DPanel 固定尾迹 M={mach:g}",
                color=colors.get(mach, "#5cc8f2"),
                dashed=use_free,
                points=[dict(alpha=p["alpha_deg"], CL=p["CL"], CDi=p["CDi"], CD_pressure=p["CD_pressure"], CM_y=p["CM_y"]) for p in m_row["dpanel_polar"]],
            )
        )
        series.append(
            dict(
                label=f"VSPAERO M={mach:g}",
                color=vsp_colors.get(mach, "#ff9d5c"),
                dashed=True,
                points=[dict(alpha=p["alpha_deg"], CL=p["CLwtot"], CDi=p["CDiw"], CM_y=p["CMiy"]) for p in m_row["vspaero_polar"]],
            )
        )
    dp4 = m5["alpha4_dpanel"]
    vsp4 = m5["alpha4_vspaero"]
    polar_src = m5["dpanel_free_polar"] if use_free else m5["dpanel_polar"]
    polar_rows = []
    for p in polar_src:
        fld = _extract_polar_field(store, f"{bench_id}__a{int(round(p['alpha_deg']))}", chord=mesh.reference_chord)
        polar_rows.append(
            dict(
                alpha=p["alpha_deg"],
                CL=p["CL"],
                CDi=p.get("CDi"),
                CD_pressure=p["CD_pressure"],
                CM_y=p["CM_y"],
                seconds=p.get("seconds"),
                iterations=p.get("iterations"),
                resolved=bool(p.get("converged", True)),
                field=fld,
            )
        )
    p4_row = next((p for p in polar_src if abs(float(p["alpha_deg"]) - 4.0) < 1e-6), polar_src[-1])
    wall = dict(vertices=np.asarray(mesh.xyz, float).tolist(), faces=np.asarray(mesh.faces, int).tolist())
    a4_full = _extract_full_field(store, f"{bench_id}__a4", mesh, chord=mesh.reference_chord)
    result = dict(
        mode="free_polar" if use_free else "fixed_polar",
        wake_method=("filament" if use_free else None),
        benchmark_id=bench_id,
        benchmark_title=f"VSPAERO 3.57.1 亚声速对照 · {case}" + ("（自由尾迹）" if use_free else ""),
        alpha=4.0,
        mach=0.5,
        beta=float(m5["beta"]),
        compressibility="gothert_prandtl_glauert",
        CL=p4_row["CL"],
        CL_gamma=p4_row["CL_gamma"],
        CD=p4_row["CD_pressure"],
        CDi=(None if use_free else dp4["CDi"]),
        CM=p4_row["CM_y"],
        panels=len(mesh.faces),
        wake_panels=(len(a4_full["wake_faces"]) if a4_full else sum(len(g.wake_faces) for g in mesh.groups)),
        size_label=meta.get("size_label"),
        seconds=p4_row.get("seconds"),
        iterations=p4_row.get("iterations"),
        converged=(bool(p4_row.get("converged", True)) if use_free else None),
        engineering_converged=(bool(p4_row.get("converged", True)) if use_free else None),
        wall_formulation="galerkin",
        kutta="pressure",
        wall=wall,
        field=a4_full,
        polar=polar_rows,
        reference_polars=dict(
            title=f"DPanel ({'自由+固定' if use_free else '固定'}) vs VSPAERO 3.57.1 ({case}, M=0 / 0.3 / 0.5)",
            x_key="alpha",
            series=series,
        ),
        note=(
            f"M=0.5 4° 时 DPanel {'自由尾迹' if use_free else '固定尾迹'} CL={p4_row['CL']:.4f} vs VSPAERO {vsp4['CLwtot']:.4f}；"
            f"固定尾迹斜率差 {m5['slope_rel_diff']:+.2%}，马赫增益差 {m5['mach_gain_rel_diff']:+.2%}。"
            + ("" if use_free else "（当前椭圆算例为非结构化 CAD 壁面，保留固定尾迹。）")
        ),
    )
    _attach_device(result, env_root)
    logs = [
        f"[对照] {vsp_doc['openvsp_version']} thick-panel (wake_iters={vsp_doc['wake_iters']}) vs DPanel 3D Gothert",
        *[
            f"[M={r['mach']:g}] 斜率差={r['slope_rel_diff']:+.2%}, CL(4°)={r['alpha4_dpanel']['CL']:.4f}/{r['alpha4_vspaero']['CLwtot']:.4f}, CDi(4°)={r['alpha4_dpanel']['CDi']:.5f}/{r['alpha4_vspaero']['CDiw']:.5f}"
            for r in c_doc["mach_rows"]
        ],
    ]
    return result, logs


def _load_engineering_result(bench_id: str, mesh: MultiLiftingMesh, meta: dict, store: Any | None) -> tuple[dict, list[str]]:
    key = {"eng_tandem": "tandem", "eng_swept30": "swept30", "eng_canard": "canard", "eng_crm_design": "crm_design", "eng_taper10": "taper10"}[bench_id]
    eng_root = json.loads(ENGINEERING_RES.read_text(encoding="utf-8"))
    eng = eng_root["results"][key]
    vsp = json.loads(FREE_VSP_RES.read_text(encoding="utf-8"))["cases"].get(key) if FREE_VSP_RES.is_file() else None
    free_pts = [dict(alpha=r["alpha"], CL=r["CL"], CD_pressure=r["CD_pressure"], CM_y=r["CM_y"], aft_CL=r.get("aft_CL")) for r in eng]
    fix_pts = [dict(alpha=r["alpha"], CL=r["fixed"]["CL"], CD_pressure=r["fixed"]["CD_pressure"], CM_y=r["fixed"]["CM_y"], aft_CL=r["fixed"].get("aft_CL")) for r in eng]
    series = [
        dict(label="自由尾迹（涡线）", color="#5cc8f2", points=free_pts),
        dict(label="固定尾迹", color="#8ea2b8", dashed=True, points=fix_pts),
    ]
    if vsp:
        series.append(
            dict(
                label="VSPAERO 3.57.1 自由尾迹",
                color="#ff9d5c",
                dashed=True,
                points=[dict(alpha=p["AoA"], CL=p["CLwtot"], CDi=p["CDiw"], CM_y=p["CMiy"], aft_CL=p.get("aft_CL")) for p in vsp],
            )
        )
    polar_rows = []
    for r in eng:
        fld = _extract_polar_field(store, f"{bench_id}__a{int(round(r['alpha']))}", chord=mesh.reference_chord)
        polar_rows.append(
            dict(
                alpha=r["alpha"],
                CL=r["CL"],
                CD_pressure=r["CD_pressure"],
                CM_y=r["CM_y"],
                resolved=bool(r["L1"]),
                status=r["status"],
                iterations=r.get("steps"),
                seconds=r.get("seconds"),
                field=fld,
            )
        )
    last = eng[-1]
    conv_ok = sum(1 for r in eng if r["L1"])
    wall = dict(vertices=np.asarray(mesh.xyz, float).tolist(), faces=np.asarray(mesh.faces, int).tolist())
    last_full = _extract_full_field(store, f"{bench_id}__a{int(round(last['alpha']))}", mesh, chord=mesh.reference_chord)
    result = dict(
        mode="free",
        wake_method="filament",
        benchmark_id=bench_id,
        benchmark_title=f"P1-4 工程基准 · {key} (-5°~20°)",
        alpha=last["alpha"],
        CL=last["CL"],
        CD=last["CD_pressure"],
        CM=last["CM_y"],
        panels=len(mesh.faces),
        wake_panels=len(last_full["wake_faces"]) if last_full else sum(len(g.wake_faces) for g in mesh.groups),
        size_label=meta.get("size_label"),
        seconds=last.get("seconds"),
        converged=all(r["L1"] for r in eng),
        engineering_converged=all(r["L1"] for r in eng),
        iterations=last["steps"],
        wall=wall,
        field=last_full,
        polar=polar_rows,
        reference_polars=dict(
            title=f"{key} 大迎角极曲线：自由尾迹 vs 固定尾迹" + (" vs VSPAERO" if vsp else ""),
            x_key="alpha",
            series=series,
        ),
        note=f"-5°~20° 全 {len(eng)} 个迎角 L1 工程收敛率 {conv_ok}/{len(eng)}。点上方迎角切换自由尾迹形态与壁面 Cp。",
    )
    _attach_device(result, eng_root)
    logs = [
        f"[P1-4 工程基准] 模型={key}，L1 收敛 {conv_ok}/{len(eng)}",
        *[f"α={r['alpha']:+3g}°: 自由 CL={r['CL']:+.4f}, 固定 CL={r['fixed']['CL']:+.4f}, CDp={r['CD_pressure']:.5f}, CM={r['CM_y']:+.4f} (L1={r['L1']}, {r['steps']}步)" for r in eng],
    ]
    return result, logs


def _load_tier_or_amr_result(bench_id: str, store: Any | None, design_doc: dict | None) -> tuple[dict, list[str]]:
    if bench_id.startswith("tier_"):
        key = "taper10" if bench_id == "tier_taper10" else "crm"
        env_root = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))
        doc = env_root["mesh_tier_drag"]["configs"][key]
        t_meta = {r["tier"]: r for r in ((design_doc or {}).get("tier_taper10_meta") or [])}
        pts = []
        for r in doc:
            tm = t_meta.get(r["tier"], {})
            tier_mesh, _ = build_benchmark_mesh(bench_id, r["tier"])
            fld = _extract_full_field(store, f"{bench_id}__{r['tier']}", tier_mesh, chord=tier_mesh.reference_chord)
            pts.append(
                dict(
                    tag=r["tier"],
                    size_label=tm.get("size_label") or r["tier"],
                    panels=r["panels"],
                    wake_panels=tm.get("wake_panels"),
                    CL=r["CL"],
                    CL_gamma=r["CL_gamma"],
                    CDi=r["CDi"],
                    CD_pressure=r["CD_pressure"],
                    CM_y=r["CM_y"],
                    residual=tm.get("residual"),
                    unknowns=tm.get("unknowns"),
                    seconds=r.get("seconds"),
                    CDi_vs_check_pct=100.0 * r["CDi_rel_vs_check"],
                    CDp_vs_check_pct=100.0 * r["CD_pressure_rel_vs_check"],
                    resolved=r["success"],
                    field=fld,
                )
            )
        finest = pts[-1]
        result = dict(
            mode="fixed",
            benchmark_id=bench_id,
            benchmark_title=f"{key} screen / design / check 网格收敛",
            alpha=4.0,
            CL=finest["CL"],
            CL_gamma=finest["CL_gamma"],
            CD=finest["CD_pressure"],
            CDi=finest["CDi"],
            CM=finest["CM_y"],
            panels=finest["panels"],
            wake_panels=finest.get("wake_panels"),
            residual=finest.get("residual"),
            unknowns=finest.get("unknowns"),
            seconds=finest.get("seconds"),
            wall_formulation="galerkin",
            kutta="pressure",
            density_rows=pts,
            field=finest.get("field"),
            convergence=dict(
                kind="mesh",
                title=f"{key} 三档网格阻力收敛（α=4°）",
                x_key="panels",
                x_label="壁面面元数",
                metrics=["CL", "CDi", "CD_pressure"],
                series=[dict(label=f"{key} (screen→design→check)", color="#5cc8f2", points=[{k: v for k, v in p.items() if k != "field"} for p in pts])],
                references={},
            ),
            note=f"screen 档 CD_pressure 相对 check 档偏差 {pts[0]['CDp_vs_check_pct']:+.1f}%，而 Trefftz CDi 仅 {pts[0]['CDi_vs_check_pct']:+.1f}%；诱导阻力请看 Trefftz CDi。",
        )
        _attach_device(result, env_root)
        logs = [f"[{r['tag']} | {r['size_label']} | {r['panels']}面] CL={r['CL']:.4f}, CDi={r['CDi']:.5f} ({r['CDi_vs_check_pct']:+.2f}%), CDp={r['CD_pressure']:.5f} ({r['CDp_vs_check_pct']:+.2f}%)" for r in pts]
        return result, logs

    key = "taper10_free_filament" if bench_id == "amr_taper10" else "tandem_free_filament"
    amr_root = json.loads(AMR_RES.read_text(encoding="utf-8"))
    amr_doc = amr_root["results"][key]
    colors = {"uniform": "#8498b0", "recovery": "#f0c674", "adjoint": "#5cc8f2"}
    labels = {"uniform": "均匀加密", "recovery": "梯度恢复 AMR", "adjoint": "伴随目标导向 AMR"}
    series = []
    for strat in ("uniform", "recovery", "adjoint"):
        pts = []
        for idx_lvl, r in enumerate(amr_doc[strat]):
            pts.append(
                dict(
                    tag=f"第 {idx_lvl} 级 ({r['faces']}面)",
                    size_label=f"壁面 {r['faces']} / 尾迹 {r['wake_faces']}",
                    panels=r["faces"],
                    wake_panels=r["wake_faces"],
                    CL=r["CL"],
                    CD_pressure=r["CD_pressure"],
                    error_CL=r["error_CL"],
                    error_CD_pressure=r["error_CD_pressure"],
                    seconds=r.get("seconds"),
                    resolved=r["converged"],
                )
            )
        series.append(dict(label=labels[strat], color=colors[strat], dashed=(strat == "uniform"), points=pts))
    finest = amr_doc["adjoint"][-1]
    fld = _extract_full_field(store, bench_id, None, chord=1.0, refined=True)
    result = dict(
        mode="free",
        wake_method="filament",
        benchmark_id=bench_id,
        benchmark_title=f"{key} AMR 收敛对比 (α=8°)",
        alpha=8.0,
        CL=finest["CL"],
        CD=finest["CD_pressure"],
        panels=finest["faces"],
        wake_panels=finest["wake_faces"],
        seconds=finest.get("seconds"),
        converged=bool(finest.get("converged", True)),
        engineering_converged=bool(finest.get("converged", True)),
        wall_formulation="galerkin",
        kutta="pressure",
        field=fld,
        convergence=dict(
            kind="amr",
            title=f"{key} 自由尾迹网格收敛：误差相对高密参考 (α=8°)",
            x_key="panels",
            x_label="壁面面元数",
            metrics=["error_CL", "error_CD_pressure", "CL"],
            series=series,
            references={},
        ),
        note="对比同起点下均匀加密、梯度恢复与伴随目标导向自由尾迹 AMR 随面数增加逼近高密参考解的收敛过程；壁面 Cp 视图中洋红边标出伴随加密区。",
    )
    _attach_device(result, amr_root)
    logs = [f"[{s['label']}] " + " -> ".join(f"{p['panels']}面(ΔCL={p['error_CL']:.4f})" for p in s["points"]) for s in series]
    return result, logs


def _load_prop_result(bench_id: str, mesh: MultiLiftingMesh, meta: dict, store: Any | None) -> tuple[dict, list[str]]:
    from panel.actuator_disk import ActuatorDisk, expand_disks

    wall = dict(vertices=np.asarray(mesh.xyz, float).tolist(), faces=np.asarray(mesh.faces, int).tolist())
    default_disks = meta.get("default_disks") or []

    def _expanded_disk_dicts(raw_list: list[dict], prop_row: dict | None = None) -> list[dict]:
        summary_by_name = {
            (str(row.get("name", "")), bool(row.get("is_mirror", False))): row
            for row in ((prop_row or {}).get("disks") or [])
        }
        primary_summary = {
            str(row.get("name", "")): row
            for row in ((prop_row or {}).get("disks") or [])
            if not row.get("is_mirror", False)
        }
        out = []
        for d, is_m, _ in expand_disks([ActuatorDisk.from_dict(x) for x in raw_list], symmetry=False):
            row = d.to_dict()
            row["is_mirror"] = bool(is_m)
            # Match archived propulsion telemetry (CT/J_eff/u_axial_in) while preserving full disk geometry.
            src = summary_by_name.get((d.name, bool(is_m)))
            if src is None:
                base_name = d.name[:-7] if (is_m and d.name.endswith("_mirror")) else d.name
                src = primary_summary.get(base_name) or next(
                    (v for k, v in primary_summary.items() if base_name.startswith(k) or k.startswith(base_name)),
                    None,
                )
            if src:
                for k in ("CT", "CP", "J", "J_eff", "u_axial_in", "w_axial_mean"):
                    if src.get(k) is not None:
                        row[k] = src[k]
            out.append(row)
        return out

    def _enrich_propulsion(prop_row: dict | None, raw_list: list[dict]) -> dict | None:
        if not prop_row:
            return None
        disks_full = _expanded_disk_dicts(raw_list, prop_row)
        out = dict(prop_row)
        out.setdefault("n_disks", len(raw_list))
        out.setdefault("n_physical_disks", len(disks_full))
        out["disks"] = disks_full
        return out

    if bench_id == "prop_vspaero_tractor":
        doc = json.loads(PROP_WING_RES.read_text(encoding="utf-8"))
        dp_2w = doc["dpanel_fixed"]["tractor_inboard_up_2way"]
        dp_1w = doc["dpanel_fixed"]["tractor_inboard_up_1way"]
        dp_cl = doc["dpanel_fixed"]["clean"]
        vsp_p = doc["vspaero"]["tractor_rpm_pos_fixed"]["rows"]
        vsp_c = doc["vspaero"]["clean_fixed"]["rows"]
        polar_rows = []
        for row in dp_2w:
            a_i = int(round(row["alpha_deg"]))
            prop_info = _enrich_propulsion(row.get("propulsion"), default_disks)
            fld = _extract_polar_field(store, f"{bench_id}__a{a_i}", chord=mesh.reference_chord)
            if fld is not None:
                fld["disks"] = _expanded_disk_dicts(default_disks, row.get("propulsion"))
            polar_rows.append(dict(
                alpha=row["alpha_deg"],
                CL=row["CL"],
                CD_pressure=row["CD_pressure"],
                CM_y=row["CM_y"],
                propulsion=prop_info,
                seconds=row.get("solve_seconds"),
                resolved=True,
                field=fld,
            ))
        a4 = next(r for r in dp_2w if abs(r["alpha_deg"] - 4.0) < 1e-6)
        a4_prop = _enrich_propulsion(a4.get("propulsion"), default_disks)
        a4_full = _extract_full_field(store, f"{bench_id}__a4", mesh, chord=mesh.reference_chord)
        if a4_full is not None:
            a4_full["disks"] = _expanded_disk_dicts(default_disks, a4.get("propulsion"))
        series = [
            dict(label="DPanel 牵引桨（双向耦合）", color="#5cc8f2",
                 points=[dict(alpha=r["alpha_deg"], CL=r["CL"], CD_pressure=r["CD_pressure"], CM_y=r["CM_y"]) for r in dp_2w]),
            dict(label="DPanel 牵引桨（单向耦合）", color="#67d996",
                 points=[dict(alpha=r["alpha_deg"], CL=r["CL"], CD_pressure=r["CD_pressure"], CM_y=r["CM_y"]) for r in dp_1w]),
            dict(label="VSPAERO 3.57.1 牵引桨 (rpm+)", color="#ff9d5c", dashed=True,
                 points=[dict(alpha=r["alpha_deg"], CL=r["CLi"], CD_pressure=r["CDi"], CM_y=r["CMiy"]) for r in vsp_p]),
            dict(label="DPanel 干净翼", color="#8ea2b8",
                 points=[dict(alpha=r["alpha_deg"], CL=r["CL"], CD_pressure=r["CD_pressure"], CM_y=r["CM_y"]) for r in dp_cl]),
            dict(label="VSPAERO 3.57.1 干净翼", color="#f0c674", dashed=True,
                 points=[dict(alpha=r["alpha_deg"], CL=r["CLi"], CD_pressure=r["CDi"], CM_y=r["CMiy"]) for r in vsp_c]),
        ]
        result = dict(
            mode="fixed_polar",
            benchmark_id=bench_id,
            benchmark_title="VSPAERO 3.57.1 桨翼对照 · NACA 0012 AR=4 牵引桨",
            alpha=4.0,
            CL=a4["CL"],
            CL_gamma=a4["CL_gamma"],
            CD=a4["CD_pressure"],
            CM=a4["CM_y"],
            propulsion=a4_prop,
            panels=len(mesh.faces),
            wake_panels=sum(len(g.wake_faces) for g in mesh.groups),
            size_label=meta.get("size_label"),
            seconds=a4.get("solve_seconds"),
            wall_formulation="galerkin",
            kutta="pressure",
            wall=wall,
            field=a4_full,
            polar=polar_rows,
            reference_polars=dict(
                title="NACA 0012 牵引桨：DPanel（单/双向）vs VSPAERO 3.57.1",
                x_key="alpha",
                series=series,
            ),
            note="α=4° 时干净翼差 0.7%，内旋向上单向牵引桨 DPanel 0.3121 vs VSPAERO 0.3143（0.7%）；双向耦合感知翼面阻塞与上洗使 CT 升至 0.2066、CL 升至 0.3144。",
        )
        _attach_device(result, doc)
        logs = [
            "[对照] NACA 0012 AR=4 牵引桨 (D=0.70c, CT=0.20, CP=0.22, J=0.85, 内旋向上)",
            f"[α=4° 干净翼] DPanel CL={dp_cl[1]['CL']:.4f} vs VSPAERO {vsp_c[1]['CLi']:.4f}",
            f"[α=4° 牵引桨] DPanel 单向={dp_1w[1]['CL']:.4f} / 双向={dp_2w[1]['CL']:.4f} vs VSPAERO={vsp_p[1]['CLi']:.4f}",
            f"[自由尾迹 α=4°] 干净={doc['dpanel_free']['clean']['CL']:.4f}, 双向牵引桨={doc['dpanel_free']['tractor_inboard_up_2way']['CL']:.4f}",
        ]
        return result, logs

    # TU Delft TUD-PROWIM-CAMB wind-tunnel validation (conventional or tip-mounted).
    doc = json.loads(PROWIM_RES.read_text(encoding="utf-8"))
    cfg_key = "tip_mounted" if bench_id == "prop_prowim_tip" else "conventional"
    cfg_cn = "翼尖布局（内旋向上）" if cfg_key == "tip_mounted" else "常规内翼布局（yp/s=0.444）"
    cfg = doc["configurations"][cfg_key]
    summ = doc["summary"][cfg_key]
    j07_fixed = cfg["powered"]["J07"]
    poff_fixed = cfg["prop_off"]
    j07_free = (cfg.get("powered_free") or {}).get("J07")
    poff_free = cfg.get("prop_off_free")
    use_free = bool(j07_free)
    j07_primary = j07_free if use_free else j07_fixed
    polar_rows = []
    for row in j07_primary:
        a_i = int(round(row["alpha_deg"]))
        fld = _extract_polar_field(store, f"{bench_id}__a{a_i}", chord=mesh.reference_chord)
        if fld is not None:
            fld["disks"] = _expanded_disk_dicts(default_disks)
        polar_rows.append(dict(
            alpha=row["alpha_deg"],
            CL=row["dp_2w_CL_airframe"],
            CD_pressure=row["dp_2w_CD_sys"],
            seconds=row.get("dp_2w_seconds"),
            iterations=row.get("dp_2w_iters"),
            resolved=bool(row.get("dp_2w_converged", True)),
            field=fld,
        ))
    a4 = next(r for r in j07_primary if abs(r["alpha_deg"] - 4.0) < 1e-6)
    a4_full = _extract_full_field(store, f"{bench_id}__a4", mesh, chord=mesh.reference_chord)
    if a4_full is not None:
        a4_full["disks"] = _expanded_disk_dicts(default_disks)
    series = [
        dict(label="风洞实验 J=0.7 (Sinnige et al. 2019)", color="#ff9d5c", dashed=True,
             points=[dict(alpha=r["alpha_deg"], CL=r["exp_CL_sys"], CD_pressure=r["exp_CD_sys"]) for r in j07_fixed]),
    ]
    if use_free:
        series.extend([
            dict(label="DPanel J=0.7 自由尾迹·双向耦合 (系统总计)", color="#5cc8f2",
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_2w_CL_sys"], CD_pressure=r["dp_2w_CD_sys"]) for r in j07_free]),
            dict(label="DPanel J=0.7 自由尾迹·单向耦合 (系统总计)", color="#67d996",
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_1w_CL_sys"], CD_pressure=r["dp_1w_CD_sys"]) for r in j07_free]),
            dict(label="DPanel J=0.7 固定尾迹·双向对比 (系统总计)", color="#7ea8d8", dashed=True,
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_2w_CL_sys"], CD_pressure=r["dp_2w_CD_sys"]) for r in j07_fixed]),
        ])
    else:
        series.extend([
            dict(label="DPanel J=0.7 双向耦合 (系统总计)", color="#5cc8f2",
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_2w_CL_sys"], CD_pressure=r["dp_2w_CD_sys"]) for r in j07_fixed]),
            dict(label="DPanel J=0.7 单向耦合 (系统总计)", color="#67d996",
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_1w_CL_sys"], CD_pressure=r["dp_1w_CD_sys"]) for r in j07_fixed]),
        ])
    series.append(
        dict(label="风洞实验 Prop-Off", color="#f0c674", dashed=True,
             points=[dict(alpha=r["alpha_deg"], CL=r["exp_CL"], CD_pressure=r["exp_CD"]) for r in poff_fixed]),
    )
    if poff_free:
        series.append(
            dict(label="DPanel Prop-Off 自由尾迹", color="#8ea2b8",
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_CL"], CD_pressure=r["dp_CDp"]) for r in poff_free]),
        )
    else:
        series.append(
            dict(label="DPanel Prop-Off", color="#8ea2b8",
                 points=[dict(alpha=r["alpha_deg"], CL=r["dp_CL"], CD_pressure=r["dp_CDp"]) for r in poff_fixed]),
        )
    fw = cfg.get("free_wake_J08_a4") or {}
    tip_cmp = doc["summary"]["tip_vs_conventional_J07_a8"]
    note_extra = (
        f" J=0.7, 8° 翼尖相对常规减阻：实验 {tip_cmp['exp_dCD_benefit_tip_minus_conv']:+.4f} vs DPanel {tip_cmp['dpanel_dCD_sys_tip_minus_conv']:+.4f}。"
        if cfg_key == "tip_mounted" else ""
    )
    conv_stat = (
        f"自由尾迹全扫收敛 {summ['free_converged_count']}/{summ['free_total_count']}；"
        if summ.get("free_total_count") else ""
    )
    result = dict(
        mode="free_polar" if use_free else "fixed_polar",
        wake_method=("filament" if use_free else None),
        benchmark_id=bench_id,
        benchmark_title=f"TU Delft TUD-PROWIM-CAMB (2019) · {cfg_cn}" + ("（自由尾迹全扫）" if use_free else ""),
        alpha=4.0,
        CL=a4["dp_2w_CL_airframe"],
        CD=a4["dp_2w_CD_sys"],
        panels=len(mesh.faces),
        wake_panels=(len(a4_full["wake_faces"]) if a4_full else sum(len(g.wake_faces) for g in mesh.groups)),
        size_label=meta.get("size_label"),
        seconds=a4.get("dp_2w_seconds"),
        iterations=a4.get("dp_2w_iters"),
        converged=(bool(a4.get("dp_2w_converged", True)) if use_free else None),
        engineering_converged=(bool(a4.get("dp_2w_converged", True)) if use_free else None),
        wall_formulation="galerkin",
        kutta="pressure",
        wall=wall,
        field=a4_full,
        polar=polar_rows,
        reference_polars=dict(
            title=f"TUD-PROWIM-CAMB {cfg_cn}：风洞天平 vs DPanel ({'自由尾迹全扫' if use_free else '固定尾迹'} J=0.7 & Prop-Off)",
            x_key="alpha",
            series=series,
        ),
        note=(
            f"Sinnige et al. (J. Aircraft 2019, DOI:10.4121/0b897fed-e6b2-4922-b2c1-58828be84da5)。{conv_stat}"
            f"J∈[0.7,0.9] 自由尾迹推进增量 MAE：ΔCL={summ.get('mae_fw_dCL_sys_2way', summ['mae_dCL_sys_1way']):.4f}，"
            f"J=0.7, 4° 双向 ΔCD={a4['dp_2w_dCD_sys']:+.4f}（实验 {a4['exp_dCD_sys']:+.4f}）。{note_extra}"
        ),
    )
    _attach_device(result, doc)
    rake = doc["wake_rake_J07"]
    logs = [
        f"[文献风洞] {doc['dataset']['name']} · {doc['dataset']['paper']} (DOI: {doc['dataset']['doi']})",
        f"[尾流耙 J=0.7, CT=0.123] 峰值 ΔCp,t：DPanel {rake['dpanel_max_dCp0']:.3f} vs 实验 {rake['exp_max_dCpT']:.3f} ({rake['rel_error_pct']:+.1f}%)",
        f"[{cfg_cn}] 固定增量 MAE: ΔCL={summ['mae_dCL_sys_1way']:.4f} (1w) / {summ['mae_dCL_sys_2way']:.4f} (2w); "
        + (f"自由增量 MAE: ΔCL={summ['mae_fw_dCL_sys_1way']:.4f} (1w) / {summ['mae_fw_dCL_sys_2way']:.4f} (2w)" if summ.get("mae_fw_dCL_sys_1way") is not None else ""),
        f"[J=0.7 α=4°] Exp CL_sys={a4['exp_CL_sys']:.4f} / ΔCL={a4['exp_dCL_sys']:+.4f} / ΔCD={a4['exp_dCD_sys']:+.4f}; "
        f"DPanel 2w CL_sys={a4['dp_2w_CL_sys']:.4f} / ΔCL={a4['dp_2w_dCL_sys']:+.4f} / ΔCD={a4['dp_2w_dCD_sys']:+.4f}",
        f"[自由尾迹 J=0.8 α=4°] 单向 converged={fw.get('one_way_converged')} (ΔCL={fw.get('one_way_dCL_sys', 0):+.4f}), "
        f"双向 converged={fw.get('two_way_converged')} (ΔCL={fw.get('two_way_dCL_sys', 0):+.4f})",
    ]
    return result, logs


TRACK_CACHE_DIR = ROOT / "runs" / "web" / "benchmark_track_cache"


def _solve_benchmark_track_live(
    bench_id: str,
    mesh: MultiLiftingMesh,
    meta: dict,
    track: str,
    *,
    alpha_deg: float,
    mach: float,
) -> dict:
    """Solve (with persistent cache) Track 1 fixed wake (+RANS head) or Track 2 free wake on a benchmark."""
    import torch
    from panel.neural import (
        load_dpanel_solver_config,
        panel_state_acceptance,
        preferred_solve_device,
        solve_exact_panel_outlet,
    )
    from tools.neural.sample_dataset_case import latest_rans_checkpoint_tag, predict_rans_head_on_surface
    from tools.web.solve_runner import _format_group_rows, _format_history_row

    scfg = load_dpanel_solver_config()
    solver_fp = scfg.fingerprint()
    has_disks = bool(meta.get("default_disks"))
    ckpt_tag = latest_rans_checkpoint_tag() if (track == "track1" and not has_disks) else "none"
    cache_path = TRACK_CACHE_DIR / f"{bench_id}_{track}_{solver_fp}_{ckpt_tag}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    wake_mode = "fixed" if track == "track1" else "free_filament"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)
    if has_disks:
        from panel.actuator_disk import coerce_disks
        disks = coerce_disks(meta["default_disks"])
        if track == "track1":
            from panel.p1_lifting_g2 import solve_multi
            final_mesh = mesh
            state = solve_multi(
                mesh, float(alpha_deg), kutta="pressure", mach=float(mach),
                disks=disks, assembly_device=dev, device=solve_dev,
            )
        else:
            from panel.p1_filament_free_wake import solve_filament_free_wake
            fw_res = solve_filament_free_wake(
                mesh, float(alpha_deg), iterations=scfg.free_wake.iterations, relaxation=0.4,
                stop_at_engineering=True, intersection_guard=True,
                assembly_device=dev, solve_device=solve_dev, disks=disks, mach=float(mach),
            )
            final_mesh = fw_res["mesh"]
            state = dict(fw_res["state"])
            state["converged"] = bool(fw_res["converged"])
            state["free_wake_iterations"] = int(fw_res["iterations"])
            state["free_wake_status"] = fw_res["status"]
            state["history"] = fw_res.get("history")
            state["balance_diagnostics"] = fw_res.get("balance_diagnostics")
            state["physical_equilibrium"] = fw_res.get("physical_equilibrium")
        cp_arr = np.asarray(state["cp"], dtype=np.float64)
        conv, status, _ = panel_state_acceptance(state, wake_mode)
    else:
        final_mesh, state, _, outlet = solve_exact_panel_outlet(
            mesh,
            float(alpha_deg),
            mach=float(mach),
            wake_mode=wake_mode,
            compute_l2_diagnostics=False,
            assembly_device=dev,
            solve_device=solve_dev,
            solver_config=scfg,
        )
        conv, status, _ = panel_state_acceptance(state, wake_mode)
        cp_arr = outlet.cp[0].detach().cpu().numpy()
    state_cp = dict(state, cp=cp_arr)

    cdi_val = float(state.get("CDi", 0.0) or 0.0)
    if track == "track1" and cdi_val == 0.0 and final_mesh.groups:
        try:
            from panel.p1_lifting_g2 import wake_trefftz_drag
            cdi_val = sum(float(wake_trefftz_drag(final_mesh, state["gamma"], float(alpha_deg), g.name)["CDi"]) for g in final_mesh.groups)
        except Exception:
            pass

    from tools.web.wake_display import extract_wake_display_overlay

    w_xyz = np.asarray(final_mesh.xyz, float).tolist()
    w_faces = np.asarray(final_mesh.faces, int).tolist()
    overlay = extract_wake_display_overlay(final_mesh, is_fixed=(track == "track1"))
    wake_verts = overlay["wake_vertices"]
    v_base = len(w_xyz)
    wake_faces = [[int(v) + v_base for v in tri] for tri in overlay["wake_faces"]]

    field_dict: dict[str, Any] = dict(
        vertices=w_xyz + wake_verts,
        faces=w_faces,
        wake_faces=wake_faces,
        soft_wake=overlay.get("soft_wake") or [],
        trailing_edges=overlay["trailing_edges"],
        cp=[round(float(v), 5) for v in cp_arr],
        mirror=False,
        chord=float(final_mesh.reference_chord),
    )
    if has_disks:
        field_dict["disks"] = _expanded_disk_dicts(meta["default_disks"])
    rans_pred = None
    if track == "track1" and not has_disks and conv:
        rans_pred = predict_rans_head_on_surface(
            final_mesh, state_cp, float(alpha_deg), mach=float(mach), reynolds=3.0e6
        )
        if rans_pred:
            field_dict["cp_rans_head"] = rans_pred["cp_rans_head"][: len(w_faces)]
            field_dict["cp_delta"] = rans_pred["cp_delta"][: len(w_faces)]
            field_dict["cf_head"] = rans_pred["cf_head"][: len(w_faces)]

    payload = dict(
        active_track=track,
        wake_mode=wake_mode,
        solver_fingerprint=solver_fp,
        solver_version=scfg.solver_code_version,
        CL=float(state["CL"]),
        CL_gamma=(None if state.get("CL_gamma") is None else float(state["CL_gamma"])),
        CD_pressure=float(state.get("CD_pressure", 0.0)),
        CD_trefftz=cdi_val,
        CM_y=float(state.get("CM_y", 0.0)),
        converged=bool(conv),
        status=str(status),
        iterations=(int(state.get("free_wake_iterations", 0)) if wake_mode == "free_filament" else None),
        panels=int(len(w_faces)),
        wake_panels=int(len(wake_faces)),
        history=([_format_history_row(r) for r in (state.get("history") or [])] if wake_mode == "free_filament" else None),
        group_rows=_format_group_rows(state),
        balance_diagnostics=state.get("balance_diagnostics"),
        physical_equilibrium=state.get("physical_equilibrium"),
        propulsion=state.get("propulsion"),
        field=field_dict,
        rans_pred=rans_pred,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_benchmark_record(bench_id: str, *, track: str | None = None) -> tuple[MultiLiftingMesh, dict, dict, dict, list[str]]:
    """Return (mesh, meta, surface_dict, result_dict, logs) for a preset benchmark."""
    from panel.neural import load_dpanel_solver_config

    if track is not None and track not in ("track1", "track2"):
        raise ValueError(f"未知的求解路径 track={track!r}")
    canon_id = _canonical_bench_id(bench_id)
    mesh, meta = build_benchmark_mesh(canon_id, None)
    surface = mesh_to_surface_dict(mesh, bench_id=bench_id, meta=meta)
    store = _load_field_store()
    design_doc = json.loads(DESIGN_CONV_RES.read_text(encoding="utf-8")) if DESIGN_CONV_RES.is_file() else None
    try:
        if canon_id.startswith("design_"):
            result, logs = _load_design_result(bench_id, mesh, meta, store, design_doc)
        elif canon_id.startswith("euler_tapered_round_"):
            result, logs = _load_euler_tapered_round_result(canon_id, meta, store)
        elif canon_id.startswith("euler_"):
            result, logs = _load_euler_eff_result(canon_id, meta, store, design_doc)
        elif canon_id.startswith("vspaero_"):
            result, logs = _load_vspaero_subsonic_result(canon_id, mesh, meta, store)
        elif canon_id.startswith("eng_"):
            result, logs = _load_engineering_result(canon_id, mesh, meta, store)
        elif canon_id.startswith("prop_"):
            result, logs = _load_prop_result(canon_id, mesh, meta, store)
        else:
            result, logs = _load_tier_or_amr_result(canon_id, store, design_doc)
    finally:
        if store is not None and hasattr(store, "close"):
            store.close()

    scfg = load_dpanel_solver_config()
    mode_s = str(result.get("mode") or "")
    default_track = "track2" if (mode_s.startswith("free") or result.get("wake_method") == "filament") else "track1"
    eff_track = default_track if track is None else str(track)
    result["available_tracks"] = ["track1", "track2"]
    result["active_track"] = eff_track
    result["solver_fingerprint"] = scfg.fingerprint()

    if track is not None:
        from tools.neural.sample_dataset_case import latest_rans_checkpoint_tag
        need_live = (eff_track != default_track) or (
            eff_track == "track1" and not meta.get("default_disks") and latest_rans_checkpoint_tag() != "none"
        )
        if need_live:
            alpha_val = float(result.get("alpha", meta.get("default_alpha", 4.0) if not isinstance(meta.get("default_alpha"), str) else 4.0))
            mach_val = float(result.get("mach", meta.get("default_mach", 0.0)))
            live = _solve_benchmark_track_live(bench_id, mesh, meta, eff_track, alpha_deg=alpha_val, mach=mach_val)
            result["mode"] = "fixed" if eff_track == "track1" else "free"
            result["wake_method"] = None if eff_track == "track1" else "filament"
            result["field"] = live["field"]
            result["CL"] = live["CL"]
            result["CL_gamma"] = live.get("CL_gamma")
            result["CD"] = live["CD_pressure"]
            result["CDi"] = live.get("CD_trefftz")
            result["CM"] = live["CM_y"]
            result["converged"] = live["converged"]
            result["engineering_converged"] = live["converged"]
            result["status"] = live["status"]
            result["iterations"] = live.get("iterations")
            result["panels"] = live["panels"]
            result["wake_panels"] = live["wake_panels"]
            result["history"] = live.get("history")
            result["group_rows"] = live.get("group_rows") or result.get("group_rows")
            result["balance_diagnostics"] = live.get("balance_diagnostics")
            result["physical_equilibrium"] = live.get("physical_equilibrium")
            if live.get("propulsion") is not None:
                result["propulsion"] = live["propulsion"]
            if live.get("rans_pred"):
                result["rans_head"] = live["rans_pred"]
                logs.append(
                    f"[Track 1 RANS 头] ckpt={live['rans_pred']['ckpt_name']} "
                    f"({live['rans_pred'].get('feature_version')}), "
                    f"CL={live['rans_pred']['loads_head']['CL']:.4f}, "
                    f"CD={live['rans_pred']['loads_head']['CD']*1e4:.1f} cts"
                )
            else:
                logs.append(
                    f"[{eff_track.upper()} 实时求解] wake={live['wake_mode']}, CL={live['CL']:.4f}, "
                    f"CDi={live.get('CD_trefftz', 0.0)*1e4:.1f} cts, CDp={live['CD_pressure']*1e4:.1f} cts, "
                    f"converged={live['converged']}"
                )

    result["benchmark_id"] = bench_id
    result["readonly"] = True
    result.setdefault("reference_area", float(mesh.reference_area))
    return mesh, meta, surface, result, logs
