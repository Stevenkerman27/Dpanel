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

ROOT = Path(__file__).resolve().parents[2]
EULER_TAPER_REF = ROOT / "benchmarks" / "euler_tapered_wing" / "reference.json"
EULER_EFF_REF = ROOT / "benchmarks" / "euler_span_efficiency" / "reference.json"
ENVELOPE_FILE = ROOT / "verification" / "concept_sweep" / "fixed_wake_envelope.json"
EULER_TAPER_RES = ROOT / "verification" / "euler_tapered_wing" / "results.json"
EULER_EFF_RES = ROOT / "verification" / "euler_span_efficiency" / "results.json"
EULER_EFF_FREE = ROOT / "verification" / "euler_span_efficiency" / "free.json"
ENGINEERING_RES = ROOT / "verification" / "concept_sweep" / "engineering.json"
FREE_VSP_RES = ROOT / "verification" / "concept_sweep" / "free_vsp.json"
AMR_RES = ROOT / "verification" / "concept_sweep" / "amr.json"
B3_CASES = ROOT / "verification" / "issue92" / "b3_cases.json"

PRESET_SIZES = {"screen": 0.55, "design": 0.35, "check": 0.22}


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
        if not np.isfinite(val) or not 0.05 <= val <= 10.0:
            raise ValueError("网格尺寸需在 0.05 至 10 m 之间")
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
    if not np.isfinite(val) or not 0.05 <= val <= 10.0:
        raise ValueError("网格尺寸需在 0.05 至 10 m 之间")
    return "size", val, f"{val:g} m"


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
    # Euler 公开文献
    dict(id="euler_tapered", group="Euler 公开文献", label="Chao & van Dam (2006) 梯形翼 · M=0.25 α=4°"),
    dict(id="euler_ellipse", group="Euler 公开文献", label="Schirra & Watmuff (2013) 椭圆单翼 · M=0.20 α=4°"),
    dict(id="euler_crescent", group="Euler 公开文献", label="Schirra & Watmuff (2013) 新月单翼 · M=0.20 α=4°"),
    dict(id="euler_ellipse_double", group="Euler 公开文献", label="Schirra & Watmuff (2013) 椭圆双翼 · M=0.20 α=4°"),
    dict(id="euler_crescent_double", group="Euler 公开文献", label="Schirra & Watmuff (2013) 新月双翼 · M=0.20 α=4°"),
    # VSPAERO 亚声速对照
    dict(id="vspaero_rect", group="VSPAERO 亚声速对照", label="矩翼 NACA 0012 · M=0/0.3/0.5 (P2-1)"),
    dict(id="vspaero_elliptic", group="VSPAERO 亚声速对照", label="椭圆翼 NACA 0012 · M=0/0.3/0.5 (P2-1)"),
    dict(id="vspaero_swept30", group="VSPAERO 亚声速对照", label="30°后掠翼 NACA 0012 · M=0/0.3/0.5 (P2-1)"),
    # P1-4 自由尾迹大迎角对照
    dict(id="eng_tandem", group="P1-4 大迎角对照 (-5°~20°)", label="串列翼：自由尾迹 vs 固定尾迹 vs VSPAERO"),
    dict(id="eng_swept30", group="P1-4 大迎角对照 (-5°~20°)", label="30°后掠翼：自由尾迹 vs 固定尾迹 vs VSPAERO"),
    dict(id="eng_canard", group="P1-4 大迎角对照 (-5°~20°)", label="鸭式布局：自由尾迹 vs 固定尾迹"),
    dict(id="eng_crm_design", group="P1-4 大迎角对照 (-5°~20°)", label="类 CRM 客机 (design 档)：自由尾迹 vs 固定尾迹"),
    dict(id="eng_taper10", group="P1-4 大迎角对照 (-5°~20°)", label="10:1 梯形翼：自由尾迹 vs 固定尾迹"),
    # 网格档位与 AMR 收敛
    dict(id="tier_taper10", group="网格收敛与 AMR", label="10:1 梯形翼 screen/design/check 阻力收敛 (P2-1)"),
    dict(id="tier_crm", group="网格收敛与 AMR", label="类 CRM 客机 screen/design/check 阻力收敛 (P2-1)"),
    dict(id="amr_taper10", group="网格收敛与 AMR", label="10:1 梯形翼 AMR 收敛（均匀 vs 恢复 vs 伴随）"),
    dict(id="amr_tandem", group="网格收敛与 AMR", label="串列翼自由尾迹 AMR 收敛（均匀 vs 恢复 vs 伴随）"),
]
BENCHMARK_IDS = {item["id"] for item in BENCHMARKS}


def list_benchmarks() -> list[dict[str, str]]:
    return [dict(item) for item in BENCHMARKS]


def _euler_grid_for_spec(bench_id: str, spec: Any) -> tuple[int, int]:
    kind, val, _ = parse_size_spec(spec)
    if kind == "grid":
        nc_s, ns_s = str(val).split("x")
        return int(nc_s), int(ns_s)
    if bench_id == "euler_tapered":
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


def _mesh_config_for_spec(spec: Any) -> MeshConfig | str:
    kind, val, _ = parse_size_spec(spec)
    if kind == "preset":
        return str(val)
    if kind == "grid":
        raise ValueError("当前构型请使用数值尺寸 (m) 或 screen/design/check")
    size = float(val)
    return MeshConfig(max(4, round(1.0 / size)), max(4, round(2.0 / size)), max(6, round(1.0 / size)))


def build_benchmark_mesh(bench_id: str, spec: Any = None) -> tuple[MultiLiftingMesh, dict]:
    """Construct the exact 3D mesh and reference metadata for a benchmark geometry."""
    if bench_id not in BENCHMARK_IDS:
        raise ValueError(f"未知基准算例：{bench_id}")

    if bench_id == "euler_tapered":
        from tools.euler_tapered_wing import baseline_mesh

        ref = json.loads(EULER_TAPER_REF.read_text(encoding="utf-8"))
        nc, ns = _euler_grid_for_spec(bench_id, "check" if spec is None else spec)
        mesh = baseline_mesh(ref, nc, ns)
        meta = dict(
            trefftz_heights=[0.0],
            tag=f"{nc}x{ns}",
            nc=nc,
            ns=ns,
            default_size="12x40",
            default_alpha=str(ref["alpha_deg"]),
            default_mach=float(ref["mach"]),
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

    if bench_id.startswith("euler_"):
        from tools.euler_span_efficiency import planform

        case_map = {
            "euler_ellipse": "ellipse",
            "euler_crescent": "crescent",
            "euler_ellipse_double": "ellipse-double",
            "euler_crescent_double": "crescent-double",
        }
        case = case_map[bench_id]
        ref = json.loads(EULER_EFF_REF.read_text(encoding="utf-8"))
        nc, ns = _euler_grid_for_spec(bench_id, "check" if spec is None else spec)
        mesh, heights, _ = planform(ref, case, nc, ns)
        ref_e = float(ref["e_farfield"][case])
        meta = dict(
            trefftz_heights=[float(h) for h in heights],
            span_m=float(ref["span_m"]),
            tag=f"{nc}x{ns}",
            nc=nc,
            ns=ns,
            default_size="8x32",
            default_alpha=str(ref["alpha_deg"]),
            default_mach=float(ref["mach"]),
            references=dict(
                span_efficiency=[dict(label=f"Euler e_farfield={ref_e:.3f}", value=ref_e, color="#ff9d5c")],
            ),
        )
        return mesh, meta

    if bench_id == "vspaero_rect":
        kind, val, label = parse_size_spec("design" if spec is None else spec)
        if kind == "grid":
            nc_s, ns_s = str(val).split("x")
            nc, ns = int(nc_s), int(ns_s)
        elif kind == "preset":
            nc, ns = {"screen": (6, 12), "design": (8, 16), "check": (12, 24)}[val]
        else:
            nc, ns = max(4, round(4.0 / val)), max(8, round(8.0 / val))
        return _vspaero_rect_mesh(nc, ns), dict(tag=f"{nc}x{ns}", default_size="design", default_alpha="0, 2, 4, 6", default_mach=0.3)

    if bench_id == "vspaero_swept30":
        kind, val, label = parse_size_spec("design" if spec is None else spec)
        if kind == "grid":
            nc_s, ns_s = str(val).split("x")
            nc, ns = int(nc_s), int(ns_s)
        elif kind == "preset":
            nc, ns = {"screen": (6, 12), "design": (8, 16), "check": (12, 24)}[val]
        else:
            nc, ns = max(4, round(4.0 / val)), max(8, round(8.0 / val))
        return _swept30_sym_mesh(nc, ns), dict(tag=f"{nc}x{ns}", default_size="design", default_alpha="0, 2, 4, 6", default_mach=0.3)

    if bench_id == "vspaero_elliptic":
        from tools.issue92 import b3_dpanel

        manifest = json.loads(B3_CASES.read_text(encoding="utf-8"))
        b3_spec = dict(manifest["cases"]["elliptic"])
        b3_spec["surface"] = str(ROOT / b3_spec["surface"])
        wing = b3_dpanel._wing(b3_spec)
        mesh = combine_wings([wing], reference_area=float(b3_spec["sref"]), reference_chord=float(b3_spec["cref"]),
                             reference_point=tuple(float(v) for v in b3_spec["moment_reference"]))
        return mesh, dict(tag="CAD", default_size="0.35", default_alpha="0, 2, 4, 6", default_mach=0.3)

    if bench_id in ("eng_tandem", "eng_canard", "eng_swept30", "amr_tandem"):
        from tools.concept_sweep import configuration_meshes

        key = {"eng_tandem": "tandem", "eng_canard": "canard", "eng_swept30": "swept30", "amr_tandem": "tandem"}[bench_id]
        mesh = dict(configuration_meshes(engineering=True))[key]
        return mesh, dict(tag="design", automatic=True, default_size="0.35", default_alpha="-5, 0, 2, 4, 8, 12, 16, 20", default_mach=0.0)

    if bench_id in ("eng_crm_design", "tier_crm"):
        from tools.design_library import design_mesh

        cfg = _mesh_config_for_spec("design" if spec is None else spec)
        mesh = design_mesh("crm", config=cfg, wake_panels=1)
        tag = cfg if isinstance(cfg, str) else f"{cfg.chord_panels}c"
        return mesh, dict(tag=tag, automatic=True, design_name="crm", default_size="design", default_alpha="4", default_mach=0.0)

    from tools.concept_sweep import tapered_wing

    cfg = _mesh_config_for_spec("design" if spec is None else spec)
    mesh = tapered_wing(PRESETS[cfg] if isinstance(cfg, str) else cfg)
    tag = cfg if isinstance(cfg, str) else f"{cfg.chord_panels}c"
    return mesh, dict(tag=tag, automatic=True, default_size="design", default_alpha="4", default_mach=0.0)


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


def _load_euler_tapered_result(meta: dict) -> tuple[dict, list[str]]:
    env = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))["euler_tapered_wing"]
    ref = env["reference"]
    rows = env["rows"]
    m0_pts = []
    m25_pts = []
    for r in rows:
        pt = dict(
            tag=f"{r['nc']}x{r['ns']}",
            panels=r["faces"],
            CL=r["surface_CL"],
            CL_gamma=r["CL_gamma"],
            CDi=r["circulation_CDi"],
            CD_pressure=r["surface_CD"],
            CL_err_pct=100.0 * r["relative_error"]["surface_CL"],
            CDi_err_pct=100.0 * r["relative_error"]["circulation_CDi"],
            CDp_err_pct=100.0 * r["relative_error"]["surface_CD"],
            resolved=r["success"],
        )
        (m25_pts if r["mach"] > 0 else m0_pts).append(pt)
    finest = m25_pts[-1]
    convergence = dict(
        kind="mesh",
        title="Euler Chao & van Dam (2006) 梯形翼网格收敛 (α=4°)",
        x_key="panels",
        x_label="壁面面元数",
        metrics=["CL", "CDi", "CD_pressure"],
        series=[
            dict(label="DPanel M=0.25 (3D Gothert)", color="#5cc8f2", points=m25_pts),
            dict(label="DPanel M=0 (不可压)", color="#8498b0", dashed=True, points=m0_pts),
        ],
        references=meta["references"],
    )
    polar_compare = dict(
        title="CL - CD 升阻逼近轨迹 vs Euler 文献值 (α=4°)",
        x_key="alpha",
        series=[
            dict(label="DPanel M=0.25 (4x12→12x40)", color="#5cc8f2", points=[dict(alpha=4.0, CL=p["CL"], CDi=p["CDi"], CD_pressure=p["CD_pressure"], tag=p["tag"]) for p in m25_pts]),
            dict(label="DPanel M=0 (4x12→12x40)", color="#8498b0", dashed=True, points=[dict(alpha=4.0, CL=p["CL"], CDi=p["CDi"], CD_pressure=p["CD_pressure"], tag=p["tag"]) for p in m0_pts]),
            dict(label="Euler 文献参考 (M=0.25)", color="#ff9d5c", marker_only=True, points=[dict(alpha=4.0, CL=ref["surface_CL"], CDi=ref["circulation_CDi"], CD_pressure=ref["surface_CD"], tag="Euler 文献")]),
        ],
    )
    result = dict(
        mode="fixed",
        benchmark_id="euler_tapered",
        benchmark_title="Chao & van Dam (2006) Euler 梯形翼",
        alpha=4.0,
        mach=0.25,
        beta=float(np.sqrt(1.0 - 0.25 ** 2)),
        compressibility="gothert_prandtl_glauert",
        CL=finest["CL"],
        CL_gamma=finest["CL_gamma"],
        CD=finest["CD_pressure"],
        CDi=finest["CDi"],
        panels=finest["panels"],
        wall_formulation="galerkin",
        kutta="pressure",
        convergence=convergence,
        reference_polars=polar_compare,
        note="Euler 翼含圆形端盖伸出名义展长，DPanel 为平端盖；接入 3D Gothert 后 12x40 网格 CL 误差由 -3.30% 降至 -1.26%，CDi 由 -5.57% 降至 -1.71%。",
    )
    logs = [
        f"[文献] {ref['source']} (DOI: {ref['doi']})",
        f"[Euler 参考] M=0.25, α=4°: CL={ref['surface_CL']}, circ_CDi={ref['circulation_CDi']}, wake_CDi={ref['wake_CDi']}, surface_CD={ref['surface_CD']}",
        f"[DPanel M=0.25 12x40] CL={finest['CL']:.4f} ({finest['CL_err_pct']:+.2f}%), CDi={finest['CDi']:.5f} ({finest['CDi_err_pct']:+.2f}%), CDp={finest['CD_pressure']:.5f} ({finest['CDp_err_pct']:+.2f}%)",
    ]
    return result, logs


def _load_euler_eff_result(bench_id: str, meta: dict) -> tuple[dict, list[str]]:
    case = {
        "euler_ellipse": "ellipse",
        "euler_crescent": "crescent",
        "euler_ellipse_double": "ellipse-double",
        "euler_crescent_double": "crescent-double",
    }[bench_id]
    ref = json.loads(EULER_EFF_REF.read_text(encoding="utf-8"))
    res_all = json.loads(EULER_EFF_RES.read_text(encoding="utf-8"))
    env = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))["euler_span_efficiency"]
    pts_incomp = []
    for r in res_all["rows"]:
        if r["case"] == case and r["kutta"] == "pressure":
            pts_incomp.append(
                dict(
                    tag=f"{r['chord_panels']}x{r['span_panels']}",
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
    pts_comp = [
        dict(
            tag="8x32 M=0.20",
            panels=env_row["faces"],
            CL=c_row["CL"],
            CL_gamma=c_row["CL_gamma"],
            CDi=c_row["CDi"],
            CD_pressure=c_row["CD_pressure"],
            span_efficiency=c_row["e"],
            e_err_pct=100.0 * c_row["e_relative_error"],
            resolved=c_row["success"],
        )
    ]
    ref_e = float(ref["e_farfield"][case])
    series = [
        dict(label="DPanel M=0 (4x12→8x32)", color="#5cc8f2", points=pts_incomp),
        dict(label="DPanel M=0.20 Gothert (8x32)", color="#67d996", marker_only=True, points=pts_comp),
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
        spanload_compare = dict(
            eta=eta,
            groups={},
        )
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
    result = dict(
        mode="fixed",
        benchmark_id=bench_id,
        benchmark_title=f"Schirra & Watmuff (2013) {case}",
        alpha=4.0,
        mach=0.20,
        beta=float(np.sqrt(1.0 - 0.20 ** 2)),
        compressibility="gothert_prandtl_glauert",
        CL=c_row["CL"],
        CL_gamma=c_row["CL_gamma"],
        CD=c_row["CD_pressure"],
        CDi=c_row["CDi"],
        span_efficiency=c_row["e"],
        panels=env_row["faces"],
        wall_formulation="galerkin",
        kutta="pressure",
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
    return result, logs


def _load_vspaero_subsonic_result(bench_id: str) -> tuple[dict, list[str]]:
    case = {"vspaero_rect": "rect", "vspaero_elliptic": "elliptic", "vspaero_swept30": "swept30_sym"}[bench_id]
    vsp_doc = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))["vspaero_subsonic"]
    c_doc = vsp_doc["cases"][case]
    # Compare M=0.0 and M=0.5 (and include M=0.3 as optional)
    colors = {0.0: "#7ea8d8", 0.3: "#5cc8f2", 0.5: "#67d996"}
    vsp_colors = {0.0: "#e09f5a", 0.3: "#ff9d5c", 0.5: "#ff6b6b"}
    series = []
    for m_row in c_doc["mach_rows"]:
        mach = float(m_row["mach"])
        series.append(
            dict(
                label=f"DPanel M={mach:g}",
                color=colors.get(mach, "#5cc8f2"),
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
    m5 = c_doc["mach_rows"][-1]
    dp4 = m5["alpha4_dpanel"]
    vsp4 = m5["alpha4_vspaero"]
    polar_rows = [dict(alpha=p["alpha_deg"], CL=p["CL"], CDi=p["CDi"], CD_pressure=p["CD_pressure"], CM_y=p["CM_y"], resolved=True) for p in m5["dpanel_polar"]]
    result = dict(
        mode="fixed_polar",
        benchmark_id=bench_id,
        benchmark_title=f"VSPAERO 3.57.1 亚声速对照 · {case}",
        alpha=4.0,
        mach=0.5,
        beta=float(m5["beta"]),
        compressibility="gothert_prandtl_glauert",
        CL=dp4["CL"],
        CL_gamma=dp4["CL_gamma"],
        CD=dp4["CD_pressure"],
        CDi=dp4["CDi"],
        CM=dp4["CM_y"],
        panels=c_doc["dpanel_faces"],
        polar=polar_rows,
        reference_polars=dict(
            title=f"DPanel vs VSPAERO 3.57.1 ({case}, M=0 / 0.3 / 0.5)",
            x_key="alpha",
            series=series,
        ),
        note=f"M=0.5 4° 时 DPanel CL={dp4['CL']:.4f} vs VSPAERO {vsp4['CLwtot']:.4f} ({m5['alpha4_CL_rel_diff']:+.2%})，斜率差 {m5['slope_rel_diff']:+.2%}，马赫增益差 {m5['mach_gain_rel_diff']:+.2%}。",
    )
    logs = [
        f"[对照] {vsp_doc['openvsp_version']} thick-panel (wake_iters={vsp_doc['wake_iters']}) vs DPanel 3D Gothert",
        *[
            f"[M={r['mach']:g}] 斜率差={r['slope_rel_diff']:+.2%}, CL(4°)={r['alpha4_dpanel']['CL']:.4f}/{r['alpha4_vspaero']['CLwtot']:.4f}, CDi(4°)={r['alpha4_dpanel']['CDi']:.5f}/{r['alpha4_vspaero']['CDiw']:.5f}"
            for r in c_doc["mach_rows"]
        ],
    ]
    return result, logs


def _load_engineering_result(bench_id: str) -> tuple[dict, list[str]]:
    key = {"eng_tandem": "tandem", "eng_swept30": "swept30", "eng_canard": "canard", "eng_crm_design": "crm_design", "eng_taper10": "taper10"}[bench_id]
    eng = json.loads(ENGINEERING_RES.read_text(encoding="utf-8"))["results"][key]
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
    polar_rows = [
        dict(alpha=r["alpha"], CL=r["CL"], CD_pressure=r["CD_pressure"], CM_y=r["CM_y"], resolved=bool(r["L1"]), status=r["status"])
        for r in eng
    ]
    last = eng[-1]
    conv_ok = sum(1 for r in eng if r["L1"])
    result = dict(
        mode="free",
        wake_method="filament",
        benchmark_id=bench_id,
        benchmark_title=f"P1-4 工程基准 · {key} (-5°~20°)",
        alpha=last["alpha"],
        CL=last["CL"],
        CD=last["CD_pressure"],
        CM=last["CM_y"],
        converged=all(r["L1"] for r in eng),
        engineering_converged=all(r["L1"] for r in eng),
        iterations=last["steps"],
        polar=polar_rows,
        reference_polars=dict(
            title=f"{key} 大迎角极曲线：自由尾迹 vs 固定尾迹" + (" vs VSPAERO" if vsp else ""),
            x_key="alpha",
            series=series,
        ),
        note=f"-5°~20° 全 {len(eng)} 个迎角 L1 工程收敛率 {conv_ok}/{len(eng)}。",
    )
    logs = [
        f"[P1-4 工程基准] 模型={key}，L1 收敛 {conv_ok}/{len(eng)}",
        *[f"α={r['alpha']:+3g}°: 自由 CL={r['CL']:+.4f}, 固定 CL={r['fixed']['CL']:+.4f}, CDp={r['CD_pressure']:.5f}, CM={r['CM_y']:+.4f} (L1={r['L1']}, {r['steps']}步)" for r in eng],
    ]
    return result, logs


def _load_tier_or_amr_result(bench_id: str) -> tuple[dict, list[str]]:
    if bench_id.startswith("tier_"):
        key = "taper10" if bench_id == "tier_taper10" else "crm"
        doc = json.loads(ENVELOPE_FILE.read_text(encoding="utf-8"))["mesh_tier_drag"]["configs"][key]
        pts = [
            dict(
                tag=r["tier"],
                panels=r["panels"],
                CL=r["CL"],
                CL_gamma=r["CL_gamma"],
                CDi=r["CDi"],
                CD_pressure=r["CD_pressure"],
                CM_y=r["CM_y"],
                CDi_vs_check_pct=100.0 * r["CDi_rel_vs_check"],
                CDp_vs_check_pct=100.0 * r["CD_pressure_rel_vs_check"],
                resolved=r["success"],
            )
            for r in doc
        ]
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
            convergence=dict(
                kind="mesh",
                title=f"{key} 三档网格阻力收敛（α=4°）",
                x_key="panels",
                x_label="壁面面元数",
                metrics=["CL", "CDi", "CD_pressure"],
                series=[dict(label=f"{key} (screen→design→check)", color="#5cc8f2", points=pts)],
                references={},
            ),
            note=f"screen 档 CD_pressure 相对 check 档偏差 {pts[0]['CDp_vs_check_pct']:+.1f}%，而 Trefftz CDi 仅 {pts[0]['CDi_vs_check_pct']:+.1f}%；诱导阻力请看 Trefftz CDi。",
        )
        logs = [f"[{r['tag']} ({r['panels']}面)] CL={r['CL']:.4f}, CDi={r['CDi']:.5f} ({r['CDi_vs_check_pct']:+.2f}%), CDp={r['CD_pressure']:.5f} ({r['CDp_vs_check_pct']:+.2f}%)" for r in pts]
        return result, logs

    key = "taper10_fixed" if bench_id == "amr_taper10" else "tandem_free"
    amr_doc = json.loads(AMR_RES.read_text(encoding="utf-8"))["results"][key]
    colors = {"uniform": "#8498b0", "recovery": "#f0c674", "adjoint": "#5cc8f2"}
    labels = {"uniform": "均匀加密", "recovery": "梯度恢复 AMR", "adjoint": "伴随目标导向 AMR"}
    series = []
    for strat in ("uniform", "recovery", "adjoint"):
        pts = []
        for r in amr_doc[strat]:
            pts.append(
                dict(
                    tag=f"{r['faces']}面",
                    panels=r["faces"],
                    CL=r["CL"],
                    CD_pressure=r["CD_pressure"],
                    error_CL=r["error_CL"],
                    error_CD_pressure=r["error_CD_pressure"],
                    resolved=r["converged"],
                )
            )
        series.append(dict(label=labels[strat], color=colors[strat], dashed=(strat == "uniform"), points=pts))
    finest = amr_doc["adjoint"][-1]
    result = dict(
        mode="free" if "free" in key else "fixed",
        benchmark_id=bench_id,
        benchmark_title=f"{key} AMR 收敛对比 (α=8°)",
        alpha=8.0,
        CL=finest["CL"],
        CD=finest["CD_pressure"],
        panels=finest["faces"],
        convergence=dict(
            kind="amr",
            title=f"{key} 网格收敛：误差相对高密参考 (α=8°)",
            x_key="panels",
            x_label="壁面面元数",
            metrics=["error_CL", "error_CD_pressure", "CL"],
            series=series,
            references={},
        ),
        note="对比同起点下均匀加密、梯度恢复与伴随目标导向 AMR 随面数增加逼近高密参考解的收敛过程。",
    )
    logs = [f"[{s['label']}] " + " -> ".join(f"{p['panels']}面(ΔCL={p['error_CL']:.4f})" for p in s["points"]) for s in series]
    return result, logs


def load_benchmark_record(bench_id: str) -> tuple[MultiLiftingMesh, dict, dict, dict, list[str]]:
    """Return (mesh, meta, surface_dict, result_dict, logs) for a preset benchmark."""
    mesh, meta = build_benchmark_mesh(bench_id, None)
    surface = mesh_to_surface_dict(mesh, bench_id=bench_id, meta=meta)
    if bench_id == "euler_tapered":
        result, logs = _load_euler_tapered_result(meta)
    elif bench_id.startswith("euler_"):
        result, logs = _load_euler_eff_result(bench_id, meta)
    elif bench_id.startswith("vspaero_"):
        result, logs = _load_vspaero_subsonic_result(bench_id)
    elif bench_id.startswith("eng_"):
        result, logs = _load_engineering_result(bench_id)
    else:
        result, logs = _load_tier_or_amr_result(bench_id)
    return mesh, meta, surface, result, logs
