"""Authoritative JSON Schema & default loader for RANS mesh smoothing and projection.

Consolidates all 6D load-conservative RANS-to-DPanel projection parameters, sparse
pressure-tap IDW mapping parameters, and raw surface mesh extraction/smoothing
parameters into a single validated configuration loaded by default everywhere so
precomputation, unified DB construction, re-projection, and audits never drift.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

RANS_MESH_SMOOTHING_SCHEMA_ID = "dpanel.rans_mesh_smoothing.v1"
DEFAULT_RANS_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "rans_mesh_smoothing_latest.json"

RANS_MESH_SMOOTHING_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": RANS_MESH_SMOOTHING_SCHEMA_ID,
    "title": "DPanel RANS Mesh Smoothing and Projection Configuration",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "config_version", "projection", "taps", "mesh_extraction"],
    "properties": {
        "schema": {"type": "string", "const": RANS_MESH_SMOOTHING_SCHEMA_ID},
        "config_version": {"type": "string", "minLength": 1},
        "projection": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "projection_version",
                "k_nearest",
                "normal_weight",
                "idw_power",
                "preserve_loads",
                "kkt_reg",
                "area_flux_match_tol",
                "te_crease_cos_thresh",
                "smooth_patch_cos_thresh",
            ],
            "properties": {
                "projection_version": {"type": "string", "minLength": 1},
                "k_nearest": {"type": "integer", "minimum": 1, "maximum": 64},
                "normal_weight": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "idw_power": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 8.0},
                "preserve_loads": {"type": "boolean"},
                "kkt_reg": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-3},
                "area_flux_match_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 0.1},
                "te_crease_cos_thresh": {"type": "number", "minimum": -1.0, "maximum": 0.0},
                "smooth_patch_cos_thresh": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        },
        "taps": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "k_nearest",
                "normal_z_thresh",
                "idw_eps",
                "mfv_y_clip_frac",
                "mfv_max_dist_chord_frac",
                "optiwing3d_stride",
            ],
            "properties": {
                "k_nearest": {"type": "integer", "minimum": 1, "maximum": 32},
                "normal_z_thresh": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "idw_eps": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-2},
                "mfv_y_clip_frac": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "mfv_max_dist_chord_frac": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "optiwing3d_stride": {"type": "integer", "minimum": 1, "maximum": 16},
            },
        },
        "mesh_extraction": {
            "type": "object",
            "additionalProperties": False,
            "required": ["blendednet_vsp", "double_delta_vtu", "mf_vortexnet_delta", "optiwing3d_loft"],
            "properties": {
                "blendednet_vsp": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "mesh_export_version",
                        "tess_w",
                        "sect_tess_u",
                        "out_cluster",
                        "te_cluster",
                        "cap_mode",
                        "weld_tol",
                    ],
                    "properties": {
                        "mesh_export_version": {"type": "string", "minLength": 1},
                        "tess_w": {"type": "integer", "minimum": 4, "maximum": 256},
                        "sect_tess_u": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 4,
                            "items": {"type": "integer", "minimum": 1, "maximum": 64},
                        },
                        "out_cluster": {"type": "number", "minimum": 0.0, "maximum": 4.0},
                        "te_cluster": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 4.0},
                        "cap_mode": {"type": "string", "minLength": 1},
                        "weld_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-2},
                    },
                },
                "double_delta_vtu": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "nc",
                        "ns_in",
                        "ns_out",
                        "cap_panels",
                        "tip_clip",
                        "te_beta",
                        "min_half_thickness",
                    ],
                    "properties": {
                        "nc": {"type": "integer", "minimum": 4, "maximum": 128},
                        "ns_in": {"type": "integer", "minimum": 2, "maximum": 64},
                        "ns_out": {"type": "integer", "minimum": 2, "maximum": 64},
                        "cap_panels": {"type": "integer", "minimum": 2, "maximum": 32},
                        "tip_clip": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                        "te_beta": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                        "min_half_thickness": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-1},
                    },
                },
                "mf_vortexnet_delta": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["nc", "ns_half", "cap_panels", "tip_clip", "te_beta"],
                    "properties": {
                        "nc": {"type": "integer", "minimum": 4, "maximum": 128},
                        "ns_half": {"type": "integer", "minimum": 2, "maximum": 128},
                        "cap_panels": {"type": "integer", "minimum": 2, "maximum": 32},
                        "tip_clip": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                        "te_beta": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                    },
                },
                "optiwing3d_loft": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["half_span", "nc", "ns_half", "cap_panels", "min_half_thickness"],
                    "properties": {
                        "half_span": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 100.0},
                        "nc": {"type": "integer", "minimum": 4, "maximum": 128},
                        "ns_half": {"type": "integer", "minimum": 2, "maximum": 128},
                        "cap_panels": {"type": "integer", "minimum": 2, "maximum": 32},
                        "min_half_thickness": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-1},
                    },
                },
            },
        },
    },
}


def _check_keys(obj: Any, expected: set[str], path: str) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected object/dict, got {type(obj).__name__}")
    missing = sorted(expected - set(obj.keys()))
    extra = sorted(set(obj.keys()) - expected)
    if missing:
        raise ValueError(f"{path}: missing required keys {missing}")
    if extra:
        raise ValueError(f"{path}: unexpected extra keys {extra}")


def _check_str(val: Any, path: str, *, const: str | None = None) -> None:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{path}: expected non-empty string, got {val!r}")
    if const is not None and val != const:
        raise ValueError(f"{path}: expected {const!r}, got {val!r}")


def _check_bool(val: Any, path: str) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{path}: expected bool, got {type(val).__name__} ({val!r})")


def _check_int(
    val: Any,
    path: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    even: bool = False,
) -> None:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{path}: expected int (not bool), got {type(val).__name__} ({val!r})")
    if minimum is not None and val < minimum:
        raise ValueError(f"{path}: expected >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{path}: expected <= {maximum}, got {val}")
    if even and (val % 2 != 0):
        raise ValueError(f"{path}: expected even integer, got {val}")


def _check_num(
    val: Any,
    path: str,
    *,
    minimum: float | None = None,
    exclusive_min: float | None = None,
    maximum: float | None = None,
) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{path}: expected number (not bool), got {type(val).__name__} ({val!r})")
    f = float(val)
    if minimum is not None and f < minimum:
        raise ValueError(f"{path}: expected >= {minimum}, got {f}")
    if exclusive_min is not None and f <= exclusive_min:
        raise ValueError(f"{path}: expected > {exclusive_min}, got {f}")
    if maximum is not None and f > maximum:
        raise ValueError(f"{path}: expected <= {maximum}, got {f}")


def validate_rans_mesh_smoothing_dict(raw: dict[str, Any]) -> None:
    """Strictly validate a RANS mesh smoothing config dict against the v1 schema."""
    _check_keys(raw, {"schema", "config_version", "projection", "taps", "mesh_extraction"}, "root")
    _check_str(raw["schema"], "schema", const=RANS_MESH_SMOOTHING_SCHEMA_ID)
    _check_str(raw["config_version"], "config_version")

    proj = raw["projection"]
    _check_keys(
        proj,
        {
            "projection_version",
            "k_nearest",
            "normal_weight",
            "idw_power",
            "preserve_loads",
            "kkt_reg",
            "area_flux_match_tol",
            "te_crease_cos_thresh",
            "smooth_patch_cos_thresh",
        },
        "projection",
    )
    _check_str(proj["projection_version"], "projection.projection_version")
    _check_int(proj["k_nearest"], "projection.k_nearest", minimum=1, maximum=64)
    _check_num(proj["normal_weight"], "projection.normal_weight", minimum=0.0, maximum=2.0)
    _check_num(proj["idw_power"], "projection.idw_power", exclusive_min=0.0, maximum=8.0)
    _check_bool(proj["preserve_loads"], "projection.preserve_loads")
    _check_num(proj["kkt_reg"], "projection.kkt_reg", exclusive_min=0.0, maximum=1e-3)
    _check_num(proj["area_flux_match_tol"], "projection.area_flux_match_tol", exclusive_min=0.0, maximum=0.1)
    _check_num(proj["te_crease_cos_thresh"], "projection.te_crease_cos_thresh", minimum=-1.0, maximum=0.0)
    _check_num(proj["smooth_patch_cos_thresh"], "projection.smooth_patch_cos_thresh", minimum=0.0, maximum=1.0)

    taps = raw["taps"]
    _check_keys(
        taps,
        {
            "k_nearest",
            "normal_z_thresh",
            "idw_eps",
            "mfv_y_clip_frac",
            "mfv_max_dist_chord_frac",
            "optiwing3d_stride",
        },
        "taps",
    )
    _check_int(taps["k_nearest"], "taps.k_nearest", minimum=1, maximum=32)
    _check_num(taps["normal_z_thresh"], "taps.normal_z_thresh", minimum=0.0, maximum=1.0)
    _check_num(taps["idw_eps"], "taps.idw_eps", exclusive_min=0.0, maximum=1e-2)
    _check_num(taps["mfv_y_clip_frac"], "taps.mfv_y_clip_frac", exclusive_min=0.0, maximum=1.0)
    _check_num(taps["mfv_max_dist_chord_frac"], "taps.mfv_max_dist_chord_frac", exclusive_min=0.0, maximum=1.0)
    _check_int(taps["optiwing3d_stride"], "taps.optiwing3d_stride", minimum=1, maximum=16)

    me = raw["mesh_extraction"]
    _check_keys(me, {"blendednet_vsp", "double_delta_vtu", "mf_vortexnet_delta", "optiwing3d_loft"}, "mesh_extraction")

    bn = me["blendednet_vsp"]
    _check_keys(
        bn,
        {"mesh_export_version", "tess_w", "sect_tess_u", "out_cluster", "te_cluster", "cap_mode", "weld_tol"},
        "mesh_extraction.blendednet_vsp",
    )
    _check_str(bn["mesh_export_version"], "mesh_extraction.blendednet_vsp.mesh_export_version")
    _check_int(bn["tess_w"], "mesh_extraction.blendednet_vsp.tess_w", minimum=4, maximum=256)
    stu = bn["sect_tess_u"]
    if not isinstance(stu, list) or len(stu) != 4:
        raise ValueError(f"mesh_extraction.blendednet_vsp.sect_tess_u: expected list of length 4, got {stu!r}")
    for i, v in enumerate(stu):
        _check_int(v, f"mesh_extraction.blendednet_vsp.sect_tess_u[{i}]", minimum=1, maximum=64)
    _check_num(bn["out_cluster"], "mesh_extraction.blendednet_vsp.out_cluster", minimum=0.0, maximum=4.0)
    _check_num(bn["te_cluster"], "mesh_extraction.blendednet_vsp.te_cluster", exclusive_min=0.0, maximum=4.0)
    _check_str(bn["cap_mode"], "mesh_extraction.blendednet_vsp.cap_mode")
    _check_num(bn["weld_tol"], "mesh_extraction.blendednet_vsp.weld_tol", exclusive_min=0.0, maximum=1e-2)

    dd = me["double_delta_vtu"]
    _check_keys(
        dd,
        {"nc", "ns_in", "ns_out", "cap_panels", "tip_clip", "te_beta", "min_half_thickness"},
        "mesh_extraction.double_delta_vtu",
    )
    _check_int(dd["nc"], "mesh_extraction.double_delta_vtu.nc", minimum=4, maximum=128)
    _check_int(dd["ns_in"], "mesh_extraction.double_delta_vtu.ns_in", minimum=2, maximum=64)
    _check_int(dd["ns_out"], "mesh_extraction.double_delta_vtu.ns_out", minimum=2, maximum=64)
    _check_int(dd["cap_panels"], "mesh_extraction.double_delta_vtu.cap_panels", minimum=2, maximum=32, even=True)
    _check_num(dd["tip_clip"], "mesh_extraction.double_delta_vtu.tip_clip", exclusive_min=0.0, maximum=1.0)
    _check_num(dd["te_beta"], "mesh_extraction.double_delta_vtu.te_beta", exclusive_min=0.0, maximum=1.0)
    _check_num(dd["min_half_thickness"], "mesh_extraction.double_delta_vtu.min_half_thickness", exclusive_min=0.0, maximum=1e-1)

    mfv = me["mf_vortexnet_delta"]
    _check_keys(mfv, {"nc", "ns_half", "cap_panels", "tip_clip", "te_beta"}, "mesh_extraction.mf_vortexnet_delta")
    _check_int(mfv["nc"], "mesh_extraction.mf_vortexnet_delta.nc", minimum=4, maximum=128)
    _check_int(mfv["ns_half"], "mesh_extraction.mf_vortexnet_delta.ns_half", minimum=2, maximum=128)
    _check_int(mfv["cap_panels"], "mesh_extraction.mf_vortexnet_delta.cap_panels", minimum=2, maximum=32, even=True)
    _check_num(mfv["tip_clip"], "mesh_extraction.mf_vortexnet_delta.tip_clip", exclusive_min=0.0, maximum=1.0)
    _check_num(mfv["te_beta"], "mesh_extraction.mf_vortexnet_delta.te_beta", exclusive_min=0.0, maximum=1.0)

    ow = me["optiwing3d_loft"]
    _check_keys(ow, {"half_span", "nc", "ns_half", "cap_panels", "min_half_thickness"}, "mesh_extraction.optiwing3d_loft")
    _check_num(ow["half_span"], "mesh_extraction.optiwing3d_loft.half_span", exclusive_min=0.0, maximum=100.0)
    _check_int(ow["nc"], "mesh_extraction.optiwing3d_loft.nc", minimum=4, maximum=128)
    _check_int(ow["ns_half"], "mesh_extraction.optiwing3d_loft.ns_half", minimum=2, maximum=128)
    _check_int(ow["cap_panels"], "mesh_extraction.optiwing3d_loft.cap_panels", minimum=2, maximum=32, even=True)
    _check_num(ow["min_half_thickness"], "mesh_extraction.optiwing3d_loft.min_half_thickness", exclusive_min=0.0, maximum=1e-1)


@dataclass(frozen=True)
class RansProjectionConfig:
    projection_version: str
    k_nearest: int
    normal_weight: float
    idw_power: float
    preserve_loads: bool
    kkt_reg: float
    area_flux_match_tol: float
    te_crease_cos_thresh: float
    smooth_patch_cos_thresh: float


@dataclass(frozen=True)
class RansTapMappingConfig:
    k_nearest: int
    normal_z_thresh: float
    idw_eps: float
    mfv_y_clip_frac: float
    mfv_max_dist_chord_frac: float
    optiwing3d_stride: int


@dataclass(frozen=True)
class BlendedNetVspMeshConfig:
    mesh_export_version: str
    tess_w: int
    sect_tess_u: tuple[int, int, int, int]
    out_cluster: float
    te_cluster: float
    cap_mode: str
    weld_tol: float


@dataclass(frozen=True)
class DoubleDeltaVtuMeshConfig:
    nc: int
    ns_in: int
    ns_out: int
    cap_panels: int
    tip_clip: float
    te_beta: float
    min_half_thickness: float


@dataclass(frozen=True)
class MfVortexNetMeshConfig:
    nc: int
    ns_half: int
    cap_panels: int
    tip_clip: float
    te_beta: float


@dataclass(frozen=True)
class OptiWing3DMeshConfig:
    half_span: float
    nc: int
    ns_half: int
    cap_panels: int
    min_half_thickness: float


@dataclass(frozen=True)
class RansMeshExtractionConfig:
    blendednet_vsp: BlendedNetVspMeshConfig
    double_delta_vtu: DoubleDeltaVtuMeshConfig
    mf_vortexnet_delta: MfVortexNetMeshConfig
    optiwing3d_loft: OptiWing3DMeshConfig


@dataclass(frozen=True)
class RansMeshSmoothingConfig:
    schema: str
    config_version: str
    projection: RansProjectionConfig
    taps: RansTapMappingConfig
    mesh_extraction: RansMeshExtractionConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RansMeshSmoothingConfig:
        validate_rans_mesh_smoothing_dict(raw)
        p = raw["projection"]
        t = raw["taps"]
        m = raw["mesh_extraction"]
        bn = m["blendednet_vsp"]
        dd = m["double_delta_vtu"]
        mfv = m["mf_vortexnet_delta"]
        ow = m["optiwing3d_loft"]
        return cls(
            schema=str(raw["schema"]),
            config_version=str(raw["config_version"]),
            projection=RansProjectionConfig(
                projection_version=str(p["projection_version"]),
                k_nearest=int(p["k_nearest"]),
                normal_weight=float(p["normal_weight"]),
                idw_power=float(p["idw_power"]),
                preserve_loads=bool(p["preserve_loads"]),
                kkt_reg=float(p["kkt_reg"]),
                area_flux_match_tol=float(p["area_flux_match_tol"]),
                te_crease_cos_thresh=float(p["te_crease_cos_thresh"]),
                smooth_patch_cos_thresh=float(p["smooth_patch_cos_thresh"]),
            ),
            taps=RansTapMappingConfig(
                k_nearest=int(t["k_nearest"]),
                normal_z_thresh=float(t["normal_z_thresh"]),
                idw_eps=float(t["idw_eps"]),
                mfv_y_clip_frac=float(t["mfv_y_clip_frac"]),
                mfv_max_dist_chord_frac=float(t["mfv_max_dist_chord_frac"]),
                optiwing3d_stride=int(t["optiwing3d_stride"]),
            ),
            mesh_extraction=RansMeshExtractionConfig(
                blendednet_vsp=BlendedNetVspMeshConfig(
                    mesh_export_version=str(bn["mesh_export_version"]),
                    tess_w=int(bn["tess_w"]),
                    sect_tess_u=tuple(int(v) for v in bn["sect_tess_u"]),  # type: ignore[arg-type]
                    out_cluster=float(bn["out_cluster"]),
                    te_cluster=float(bn["te_cluster"]),
                    cap_mode=str(bn["cap_mode"]),
                    weld_tol=float(bn["weld_tol"]),
                ),
                double_delta_vtu=DoubleDeltaVtuMeshConfig(
                    nc=int(dd["nc"]),
                    ns_in=int(dd["ns_in"]),
                    ns_out=int(dd["ns_out"]),
                    cap_panels=int(dd["cap_panels"]),
                    tip_clip=float(dd["tip_clip"]),
                    te_beta=float(dd["te_beta"]),
                    min_half_thickness=float(dd["min_half_thickness"]),
                ),
                mf_vortexnet_delta=MfVortexNetMeshConfig(
                    nc=int(mfv["nc"]),
                    ns_half=int(mfv["ns_half"]),
                    cap_panels=int(mfv["cap_panels"]),
                    tip_clip=float(mfv["tip_clip"]),
                    te_beta=float(mfv["te_beta"]),
                ),
                optiwing3d_loft=OptiWing3DMeshConfig(
                    half_span=float(ow["half_span"]),
                    nc=int(ow["nc"]),
                    ns_half=int(ow["ns_half"]),
                    cap_panels=int(ow["cap_panels"]),
                    min_half_thickness=float(ow["min_half_thickness"]),
                ),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mesh_extraction"]["blendednet_vsp"]["sect_tess_u"] = list(
            self.mesh_extraction.blendednet_vsp.sect_tess_u
        )
        return d

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def projection_fingerprint(self) -> str:
        payload = json.dumps(asdict(self.projection), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def _load_default_rans_config() -> RansMeshSmoothingConfig:
    raw = json.loads(DEFAULT_RANS_CONFIG_PATH.read_text(encoding="utf-8"))
    return RansMeshSmoothingConfig.from_dict(raw)


def load_rans_mesh_smoothing_config(path: str | Path | None = None) -> RansMeshSmoothingConfig:
    """Load and validate the RANS mesh smoothing config (defaults to latest schema config)."""
    if path is None:
        return _load_default_rans_config()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return RansMeshSmoothingConfig.from_dict(raw)
