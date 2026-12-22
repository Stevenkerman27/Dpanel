"""Authoritative JSON Schema & default loader for RANS mesh smoothing and pure-geometry meshing.

Consolidates all 6D load-conservative RANS-to-DPanel projection parameters, sparse
pressure-tap IDW mapping parameters, and dataset-agnostic geometry-driven Gmsh 5
surface meshing parameters into a single validated configuration loaded by default
everywhere so precomputation, unified DB construction, re-projection, and audits
never drift or hardcode per-dataset meshing knobs.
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

_VALID_SURFACE_ENGINES = ("gmsh5_unified_geom", "gmsh5_collar_frontal")

RANS_MESH_SMOOTHING_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": RANS_MESH_SMOOTHING_SCHEMA_ID,
    "title": "DPanel RANS Projection and Geometry-Driven Surface Meshing Configuration",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "config_version", "projection", "taps", "surface_meshing"],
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
                "tip_margin_frac",
                "max_dist_chord_frac",
                "section_tap_stride",
            ],
            "properties": {
                "k_nearest": {"type": "integer", "minimum": 1, "maximum": 32},
                "normal_z_thresh": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "idw_eps": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-2},
                "tip_margin_frac": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "max_dist_chord_frac": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "section_tap_stride": {"type": "integer", "minimum": 1, "maximum": 16},
            },
        },
        "surface_meshing": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "mesher_version",
                "engine",
                "half_model",
                "base_target_faces",
                "min_panels_per_chord",
                "span_anisotropy_max",
                "tip_refine_factor",
                "collar_le_rows",
                "collar_te_rows",
                "collar_depth_h_ratio",
                "collar_max_chord_frac",
                "sharp_tip_min_chord_ratio",
                "min_half_thickness_ratio",
                "n_circ_fuselage",
                "grow_ratio",
                "flat_coarsen_factor",
                "curvature_turn_deg",
            ],
            "properties": {
                "mesher_version": {"type": "string", "minLength": 1},
                "engine": {"type": "string", "enum": list(_VALID_SURFACE_ENGINES)},
                "half_model": {"type": "boolean"},
                "base_target_faces": {"type": "integer", "minimum": 200, "maximum": 40000},
                "min_panels_per_chord": {"type": "integer", "minimum": 4, "maximum": 64},
                "span_anisotropy_max": {"type": "number", "minimum": 1.0, "maximum": 4.0},
                "tip_refine_factor": {"type": "number", "minimum": 0.25, "maximum": 1.0},
                "collar_le_rows": {"type": "integer", "minimum": 1, "maximum": 8},
                "collar_te_rows": {"type": "integer", "minimum": 1, "maximum": 6},
                "collar_depth_h_ratio": {"type": "number", "exclusiveMinimum": 0.2, "maximum": 3.0},
                "collar_max_chord_frac": {"type": "number", "exclusiveMinimum": 0.02, "maximum": 0.35},
                "sharp_tip_min_chord_ratio": {"type": "number", "minimum": 0.0, "maximum": 0.20},
                "min_half_thickness_ratio": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-1},
                "n_circ_fuselage": {"type": "integer", "minimum": 8, "maximum": 64},
                "grow_ratio": {"type": "number", "exclusiveMinimum": 1.0, "maximum": 2.0},
                "flat_coarsen_factor": {"type": "number", "minimum": 1.0, "maximum": 2.5},
                "curvature_turn_deg": {"type": "number", "minimum": 4.0, "maximum": 35.0},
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


def _check_str(
    val: Any,
    path: str,
    *,
    const: str | None = None,
    enum: tuple[str, ...] | None = None,
) -> None:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{path}: expected non-empty string, got {val!r}")
    if const is not None and val != const:
        raise ValueError(f"{path}: expected {const!r}, got {val!r}")
    if enum is not None and val not in enum:
        raise ValueError(f"{path}: expected one of {enum}, got {val!r}")


def _check_bool(val: Any, path: str) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{path}: expected bool, got {type(val).__name__} ({val!r})")


def _check_int(
    val: Any,
    path: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> None:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{path}: expected int (not bool), got {type(val).__name__} ({val!r})")
    if minimum is not None and val < minimum:
        raise ValueError(f"{path}: expected >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{path}: expected <= {maximum}, got {val}")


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
    if not (f == f and abs(f) != float("inf")):
        raise ValueError(f"{path}: expected finite number, got {val!r}")
    if minimum is not None and f < minimum:
        raise ValueError(f"{path}: expected >= {minimum}, got {f}")
    if exclusive_min is not None and f <= exclusive_min:
        raise ValueError(f"{path}: expected > {exclusive_min}, got {f}")
    if maximum is not None and f > maximum:
        raise ValueError(f"{path}: expected <= {maximum}, got {f}")


def validate_rans_mesh_smoothing_dict(raw: dict[str, Any]) -> None:
    """Strictly validate a RANS mesh smoothing & geometry-driven meshing config dict."""
    _check_keys(raw, {"schema", "config_version", "projection", "taps", "surface_meshing"}, "root")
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
            "tip_margin_frac",
            "max_dist_chord_frac",
            "section_tap_stride",
        },
        "taps",
    )
    _check_int(taps["k_nearest"], "taps.k_nearest", minimum=1, maximum=32)
    _check_num(taps["normal_z_thresh"], "taps.normal_z_thresh", minimum=0.0, maximum=1.0)
    _check_num(taps["idw_eps"], "taps.idw_eps", exclusive_min=0.0, maximum=1e-2)
    _check_num(taps["tip_margin_frac"], "taps.tip_margin_frac", exclusive_min=0.0, maximum=1.0)
    _check_num(taps["max_dist_chord_frac"], "taps.max_dist_chord_frac", exclusive_min=0.0, maximum=1.0)
    _check_int(taps["section_tap_stride"], "taps.section_tap_stride", minimum=1, maximum=16)

    sm = raw["surface_meshing"]
    _check_keys(
        sm,
        {
            "mesher_version",
            "engine",
            "half_model",
            "base_target_faces",
            "min_panels_per_chord",
            "span_anisotropy_max",
            "tip_refine_factor",
            "collar_le_rows",
            "collar_te_rows",
            "collar_depth_h_ratio",
            "collar_max_chord_frac",
            "sharp_tip_min_chord_ratio",
            "min_half_thickness_ratio",
            "n_circ_fuselage",
            "grow_ratio",
            "flat_coarsen_factor",
            "curvature_turn_deg",
        },
        "surface_meshing",
    )
    _check_str(sm["mesher_version"], "surface_meshing.mesher_version")
    _check_str(sm["engine"], "surface_meshing.engine", enum=_VALID_SURFACE_ENGINES)
    _check_bool(sm["half_model"], "surface_meshing.half_model")
    _check_int(sm["base_target_faces"], "surface_meshing.base_target_faces", minimum=200, maximum=40000)
    _check_int(sm["min_panels_per_chord"], "surface_meshing.min_panels_per_chord", minimum=4, maximum=64)
    _check_num(sm["span_anisotropy_max"], "surface_meshing.span_anisotropy_max", minimum=1.0, maximum=4.0)
    _check_num(sm["tip_refine_factor"], "surface_meshing.tip_refine_factor", minimum=0.25, maximum=1.0)
    _check_int(sm["collar_le_rows"], "surface_meshing.collar_le_rows", minimum=1, maximum=8)
    _check_int(sm["collar_te_rows"], "surface_meshing.collar_te_rows", minimum=1, maximum=6)
    _check_num(sm["collar_depth_h_ratio"], "surface_meshing.collar_depth_h_ratio", exclusive_min=0.2, maximum=3.0)
    _check_num(sm["collar_max_chord_frac"], "surface_meshing.collar_max_chord_frac", exclusive_min=0.02, maximum=0.35)
    _check_num(sm["sharp_tip_min_chord_ratio"], "surface_meshing.sharp_tip_min_chord_ratio", minimum=0.0, maximum=0.20)
    _check_num(
        sm["min_half_thickness_ratio"],
        "surface_meshing.min_half_thickness_ratio",
        exclusive_min=0.0,
        maximum=1e-1,
    )
    _check_int(sm["n_circ_fuselage"], "surface_meshing.n_circ_fuselage", minimum=8, maximum=64)
    _check_num(sm["grow_ratio"], "surface_meshing.grow_ratio", exclusive_min=1.0, maximum=2.0)
    _check_num(sm["flat_coarsen_factor"], "surface_meshing.flat_coarsen_factor", minimum=1.0, maximum=2.5)
    _check_num(sm["curvature_turn_deg"], "surface_meshing.curvature_turn_deg", minimum=4.0, maximum=35.0)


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
    tip_margin_frac: float
    max_dist_chord_frac: float
    section_tap_stride: int


@dataclass(frozen=True)
class RansSurfaceMeshingConfig:
    mesher_version: str
    engine: str
    half_model: bool
    base_target_faces: int
    min_panels_per_chord: int
    span_anisotropy_max: float
    tip_refine_factor: float
    collar_le_rows: int
    collar_te_rows: int
    collar_depth_h_ratio: float
    collar_max_chord_frac: float
    sharp_tip_min_chord_ratio: float
    min_half_thickness_ratio: float
    n_circ_fuselage: int
    grow_ratio: float
    flat_coarsen_factor: float
    curvature_turn_deg: float

    @property
    def target_faces_single(self) -> int:
        return self.base_target_faces

    @property
    def target_faces_multi(self) -> int:
        return self.base_target_faces


# Alias retained so external type imports of RansMeshExtractionConfig do not break.
RansMeshExtractionConfig = RansSurfaceMeshingConfig


@dataclass(frozen=True)
class RansMeshSmoothingConfig:
    schema: str
    config_version: str
    projection: RansProjectionConfig
    taps: RansTapMappingConfig
    surface_meshing: RansSurfaceMeshingConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RansMeshSmoothingConfig:
        validate_rans_mesh_smoothing_dict(raw)
        p = raw["projection"]
        t = raw["taps"]
        s = raw["surface_meshing"]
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
                tip_margin_frac=float(t["tip_margin_frac"]),
                max_dist_chord_frac=float(t["max_dist_chord_frac"]),
                section_tap_stride=int(t["section_tap_stride"]),
            ),
            surface_meshing=RansSurfaceMeshingConfig(
                mesher_version=str(s["mesher_version"]),
                engine=str(s["engine"]),
                half_model=bool(s["half_model"]),
                base_target_faces=int(s["base_target_faces"]),
                min_panels_per_chord=int(s["min_panels_per_chord"]),
                span_anisotropy_max=float(s["span_anisotropy_max"]),
                tip_refine_factor=float(s["tip_refine_factor"]),
                collar_le_rows=int(s["collar_le_rows"]),
                collar_te_rows=int(s["collar_te_rows"]),
                collar_depth_h_ratio=float(s["collar_depth_h_ratio"]),
                collar_max_chord_frac=float(s["collar_max_chord_frac"]),
                sharp_tip_min_chord_ratio=float(s["sharp_tip_min_chord_ratio"]),
                min_half_thickness_ratio=float(s["min_half_thickness_ratio"]),
                n_circ_fuselage=int(s["n_circ_fuselage"]),
                grow_ratio=float(s["grow_ratio"]),
                flat_coarsen_factor=float(s["flat_coarsen_factor"]),
                curvature_turn_deg=float(s["curvature_turn_deg"]),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def meshing_fingerprint(self) -> str:
        payload = json.dumps(asdict(self.surface_meshing), sort_keys=True, separators=(",", ":"))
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
