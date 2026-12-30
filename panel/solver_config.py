"""Authoritative JSON Schema & default loader for DPanel white-box solver settings.

Consolidates wake-mesh extrusion, filament free-wake iteration/guard tolerances,
adaptive vortex-core parameters, and frozen-wake implicit adjoint settings into a
single validated configuration loaded by default across exact_bridge, precomputation
pipelines, and the Web workbench so solver behavior and cache fingerprints never drift.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

DPANEL_SOLVER_SCHEMA_ID = "dpanel.solver.v1"
DEFAULT_SOLVER_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "dpanel_solver_latest.json"

_VALID_WAKE_MODES = ("free_filament", "fixed", "free_sheet")
_VALID_KUTTA_MODES = ("pressure", "potential_jump", "signed_speed")
_VALID_CORE_MODES = ("reference_chord", "local_chord_te_floor")
_VALID_NEAR_WAKE_MODES = ("full_sheet", "obstacle_adaptive", "fixed_rows", "w1_strands")

DPANEL_SOLVER_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": DPANEL_SOLVER_SCHEMA_ID,
    "title": "DPanel White-Box Solver Configuration",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema",
        "config_version",
        "solver_code_version",
        "wake_mesh",
        "free_wake",
        "vortex_core",
        "adjoint",
    ],
    "properties": {
        "schema": {"type": "string", "const": DPANEL_SOLVER_SCHEMA_ID},
        "config_version": {"type": "string", "minLength": 1},
        "solver_code_version": {"type": "string", "minLength": 1},
        "wake_mesh": {
            "type": "object",
            "additionalProperties": False,
            "required": ["wake_panels", "wake_chords", "max_wedge_deg", "min_downstream"],
            "properties": {
                "wake_panels": {"type": "integer", "minimum": 1, "maximum": 64},
                "wake_chords": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 50.0},
                "max_wedge_deg": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 90.0},
                "min_downstream": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
            },
        },
        "free_wake": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "wake_mode",
                "kutta",
                "galerkin_order",
                "iterations",
                "max_nfev",
                "relaxation",
                "anderson_m",
                "intersection_guard",
                "stop_at_engineering",
                "allow_inter_wake_crossing",
                "wall_clearance",
                "geometry_tol",
                "direction_tol",
                "slip_tol",
                "cp_jump_tol",
                "load_cl_tol",
                "load_cd_tol",
                "load_cm_tol",
                "load_window",
                "min_backtrack_factor",
                "near_wake_mode",
                "near_wake_rows",
            ],
            "properties": {
                "wake_mode": {"type": "string", "enum": list(_VALID_WAKE_MODES)},
                "kutta": {"type": "string", "enum": list(_VALID_KUTTA_MODES)},
                "galerkin_order": {"type": "integer", "minimum": 2, "maximum": 8},
                "iterations": {"type": "integer", "minimum": 0, "maximum": 200},
                "max_nfev": {"type": "integer", "minimum": 1, "maximum": 5000},
                "relaxation": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "anderson_m": {"type": "integer", "minimum": 0, "maximum": 20},
                "intersection_guard": {"type": "boolean"},
                "stop_at_engineering": {"type": "boolean"},
                "allow_inter_wake_crossing": {"type": "boolean"},
                "wall_clearance": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "geometry_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "direction_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "slip_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "cp_jump_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "load_cl_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "load_cd_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "load_cm_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "load_window": {"type": "integer", "minimum": 2, "maximum": 32},
                "min_backtrack_factor": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "near_wake_mode": {"type": "string", "enum": list(_VALID_NEAR_WAKE_MODES)},
                "near_wake_rows": {"type": "integer", "minimum": 1, "maximum": 32},
            },
        },
        "vortex_core": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "core_mode",
                "core_radius",
                "ribbon_spacing_floor_scale",
                "min_core_ref_ratio",
                "max_core_ref_ratio",
                "subdivisions",
                "diffusion",
                "inter_group_core_scale",
                "squire_diffusion",
                "impingement_core_scale",
            ],
            "properties": {
                "core_mode": {"type": "string", "enum": list(_VALID_CORE_MODES)},
                "core_radius": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "ribbon_spacing_floor_scale": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                "min_core_ref_ratio": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "max_core_ref_ratio": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "subdivisions": {"type": "integer", "minimum": 1, "maximum": 32},
                "diffusion": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "inter_group_core_scale": {"type": "number", "minimum": 1.0, "maximum": 10.0},
                "squire_diffusion": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                "impingement_core_scale": {"type": "number", "minimum": 1.0, "maximum": 5.0},
            },
        },
        "adjoint": {
            "type": "object",
            "additionalProperties": False,
            "required": ["max_nfev", "warm_start_from_forward"],
            "properties": {
                "max_nfev": {"type": "integer", "minimum": 1, "maximum": 5000},
                "warm_start_from_forward": {"type": "boolean"},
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
    exclusive_max: float | None = None,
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
    if exclusive_max is not None and f >= exclusive_max:
        raise ValueError(f"{path}: expected < {exclusive_max}, got {f}")


def validate_dpanel_solver_dict(raw: dict[str, Any]) -> None:
    """Strictly validate a DPanel solver config dict against the v1 schema."""
    _check_keys(
        raw,
        {
            "schema",
            "config_version",
            "solver_code_version",
            "wake_mesh",
            "free_wake",
            "vortex_core",
            "adjoint",
        },
        "root",
    )
    _check_str(raw["schema"], "schema", const=DPANEL_SOLVER_SCHEMA_ID)
    _check_str(raw["config_version"], "config_version")
    _check_str(raw["solver_code_version"], "solver_code_version")

    wm = raw["wake_mesh"]
    _check_keys(wm, {"wake_panels", "wake_chords", "max_wedge_deg", "min_downstream"}, "wake_mesh")
    _check_int(wm["wake_panels"], "wake_mesh.wake_panels", minimum=1, maximum=64)
    _check_num(wm["wake_chords"], "wake_mesh.wake_chords", exclusive_min=0.0, maximum=50.0)
    _check_num(wm["max_wedge_deg"], "wake_mesh.max_wedge_deg", exclusive_min=0.0, exclusive_max=90.0)
    _check_num(wm["min_downstream"], "wake_mesh.min_downstream", exclusive_min=0.0, maximum=1.0)

    fw = raw["free_wake"]
    _check_keys(
        fw,
        {
            "wake_mode",
            "kutta",
            "galerkin_order",
            "iterations",
            "max_nfev",
            "relaxation",
            "anderson_m",
            "intersection_guard",
            "stop_at_engineering",
            "allow_inter_wake_crossing",
            "wall_clearance",
            "geometry_tol",
            "direction_tol",
            "slip_tol",
            "cp_jump_tol",
            "load_cl_tol",
            "load_cd_tol",
            "load_cm_tol",
            "load_window",
            "min_backtrack_factor",
            "near_wake_mode",
            "near_wake_rows",
        },
        "free_wake",
    )
    _check_str(fw["wake_mode"], "free_wake.wake_mode", enum=_VALID_WAKE_MODES)
    _check_str(fw["kutta"], "free_wake.kutta", enum=_VALID_KUTTA_MODES)
    _check_int(fw["galerkin_order"], "free_wake.galerkin_order", minimum=2, maximum=8)
    _check_int(fw["iterations"], "free_wake.iterations", minimum=0, maximum=200)
    _check_int(fw["max_nfev"], "free_wake.max_nfev", minimum=1, maximum=5000)
    _check_num(fw["relaxation"], "free_wake.relaxation", exclusive_min=0.0, maximum=1.0)
    _check_int(fw["anderson_m"], "free_wake.anderson_m", minimum=0, maximum=20)
    _check_bool(fw["intersection_guard"], "free_wake.intersection_guard")
    _check_bool(fw["stop_at_engineering"], "free_wake.stop_at_engineering")
    _check_bool(fw["allow_inter_wake_crossing"], "free_wake.allow_inter_wake_crossing")
    _check_num(fw["wall_clearance"], "free_wake.wall_clearance", minimum=0.0, maximum=1.0)
    _check_num(fw["geometry_tol"], "free_wake.geometry_tol", exclusive_min=0.0, maximum=1.0)
    _check_num(fw["direction_tol"], "free_wake.direction_tol", exclusive_min=0.0, maximum=1.0)
    _check_num(fw["slip_tol"], "free_wake.slip_tol", exclusive_min=0.0, maximum=1.0)
    _check_num(fw["cp_jump_tol"], "free_wake.cp_jump_tol", exclusive_min=0.0, maximum=1.0)
    _check_num(fw["load_cl_tol"], "free_wake.load_cl_tol", exclusive_min=0.0, maximum=1.0)
    _check_num(fw["load_cd_tol"], "free_wake.load_cd_tol", exclusive_min=0.0, maximum=1.0)
    _check_num(fw["load_cm_tol"], "free_wake.load_cm_tol", exclusive_min=0.0, maximum=1.0)
    _check_int(fw["load_window"], "free_wake.load_window", minimum=2, maximum=32)
    _check_num(fw["min_backtrack_factor"], "free_wake.min_backtrack_factor", exclusive_min=0.0, maximum=1.0)
    _check_str(fw["near_wake_mode"], "free_wake.near_wake_mode", enum=_VALID_NEAR_WAKE_MODES)
    _check_int(fw["near_wake_rows"], "free_wake.near_wake_rows", minimum=1, maximum=32)

    vc = raw["vortex_core"]
    _check_keys(
        vc,
        {
            "core_mode",
            "core_radius",
            "ribbon_spacing_floor_scale",
            "min_core_ref_ratio",
            "max_core_ref_ratio",
            "subdivisions",
            "diffusion",
            "inter_group_core_scale",
            "squire_diffusion",
            "impingement_core_scale",
        },
        "vortex_core",
    )
    _check_str(vc["core_mode"], "vortex_core.core_mode", enum=_VALID_CORE_MODES)
    _check_num(vc["core_radius"], "vortex_core.core_radius", exclusive_min=0.0, maximum=1.0)
    _check_num(vc["ribbon_spacing_floor_scale"], "vortex_core.ribbon_spacing_floor_scale", minimum=0.0, maximum=5.0)
    _check_num(vc["min_core_ref_ratio"], "vortex_core.min_core_ref_ratio", exclusive_min=0.0, maximum=1.0)
    _check_num(vc["max_core_ref_ratio"], "vortex_core.max_core_ref_ratio", exclusive_min=0.0, maximum=1.0)
    if float(vc["min_core_ref_ratio"]) > float(vc["max_core_ref_ratio"]):
        raise ValueError(
            f"vortex_core.min_core_ref_ratio ({vc['min_core_ref_ratio']}) must be <= "
            f"max_core_ref_ratio ({vc['max_core_ref_ratio']})"
        )
    _check_int(vc["subdivisions"], "vortex_core.subdivisions", minimum=1, maximum=32)
    _check_num(vc["diffusion"], "vortex_core.diffusion", minimum=0.0, maximum=2.0)
    _check_num(vc["inter_group_core_scale"], "vortex_core.inter_group_core_scale", minimum=1.0, maximum=10.0)
    _check_num(vc["squire_diffusion"], "vortex_core.squire_diffusion", minimum=0.0, maximum=5.0)
    _check_num(vc["impingement_core_scale"], "vortex_core.impingement_core_scale", minimum=1.0, maximum=5.0)

    adj = raw["adjoint"]
    _check_keys(adj, {"max_nfev", "warm_start_from_forward"}, "adjoint")
    _check_int(adj["max_nfev"], "adjoint.max_nfev", minimum=1, maximum=5000)
    _check_bool(adj["warm_start_from_forward"], "adjoint.warm_start_from_forward")


@dataclass(frozen=True)
class WakeMeshConfig:
    wake_panels: int
    wake_chords: float
    max_wedge_deg: float
    min_downstream: float


@dataclass(frozen=True)
class FreeWakeSolverConfig:
    wake_mode: str
    kutta: str
    galerkin_order: int
    iterations: int
    max_nfev: int
    relaxation: float
    anderson_m: int
    intersection_guard: bool
    stop_at_engineering: bool
    allow_inter_wake_crossing: bool
    wall_clearance: float
    geometry_tol: float
    direction_tol: float
    slip_tol: float
    cp_jump_tol: float
    load_cl_tol: float
    load_cd_tol: float
    load_cm_tol: float
    load_window: int
    min_backtrack_factor: float
    near_wake_mode: str
    near_wake_rows: int


@dataclass(frozen=True)
class VortexCoreConfig:
    core_mode: str
    core_radius: float
    ribbon_spacing_floor_scale: float
    min_core_ref_ratio: float
    max_core_ref_ratio: float
    subdivisions: int
    diffusion: float
    inter_group_core_scale: float
    squire_diffusion: float
    impingement_core_scale: float


@dataclass(frozen=True)
class AdjointSolverConfig:
    max_nfev: int
    warm_start_from_forward: bool


@dataclass(frozen=True)
class DPanelSolverConfig:
    schema: str
    config_version: str
    solver_code_version: str
    wake_mesh: WakeMeshConfig
    free_wake: FreeWakeSolverConfig
    vortex_core: VortexCoreConfig
    adjoint: AdjointSolverConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DPanelSolverConfig":
        validate_dpanel_solver_dict(raw)
        wm = raw["wake_mesh"]
        fw = raw["free_wake"]
        vc = raw["vortex_core"]
        adj = raw["adjoint"]
        return cls(
            schema=str(raw["schema"]),
            config_version=str(raw["config_version"]),
            solver_code_version=str(raw["solver_code_version"]),
            wake_mesh=WakeMeshConfig(
                wake_panels=int(wm["wake_panels"]),
                wake_chords=float(wm["wake_chords"]),
                max_wedge_deg=float(wm["max_wedge_deg"]),
                min_downstream=float(wm["min_downstream"]),
            ),
            free_wake=FreeWakeSolverConfig(
                wake_mode=str(fw["wake_mode"]),
                kutta=str(fw["kutta"]),
                galerkin_order=int(fw["galerkin_order"]),
                iterations=int(fw["iterations"]),
                max_nfev=int(fw["max_nfev"]),
                relaxation=float(fw["relaxation"]),
                anderson_m=int(fw["anderson_m"]),
                intersection_guard=bool(fw["intersection_guard"]),
                stop_at_engineering=bool(fw["stop_at_engineering"]),
                allow_inter_wake_crossing=bool(fw["allow_inter_wake_crossing"]),
                wall_clearance=float(fw["wall_clearance"]),
                geometry_tol=float(fw["geometry_tol"]),
                direction_tol=float(fw["direction_tol"]),
                slip_tol=float(fw["slip_tol"]),
                cp_jump_tol=float(fw["cp_jump_tol"]),
                load_cl_tol=float(fw["load_cl_tol"]),
                load_cd_tol=float(fw["load_cd_tol"]),
                load_cm_tol=float(fw["load_cm_tol"]),
                load_window=int(fw["load_window"]),
                min_backtrack_factor=float(fw["min_backtrack_factor"]),
                near_wake_mode=str(fw["near_wake_mode"]),
                near_wake_rows=int(fw["near_wake_rows"]),
            ),
            vortex_core=VortexCoreConfig(
                core_mode=str(vc["core_mode"]),
                core_radius=float(vc["core_radius"]),
                ribbon_spacing_floor_scale=float(vc["ribbon_spacing_floor_scale"]),
                min_core_ref_ratio=float(vc["min_core_ref_ratio"]),
                max_core_ref_ratio=float(vc["max_core_ref_ratio"]),
                subdivisions=int(vc["subdivisions"]),
                diffusion=float(vc["diffusion"]),
                inter_group_core_scale=float(vc["inter_group_core_scale"]),
                squire_diffusion=float(vc["squire_diffusion"]),
                impingement_core_scale=float(vc["impingement_core_scale"]),
            ),
            adjoint=AdjointSolverConfig(
                max_nfev=int(adj["max_nfev"]),
                warm_start_from_forward=bool(adj["warm_start_from_forward"]),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def _load_default_solver_config() -> DPanelSolverConfig:
    raw = json.loads(DEFAULT_SOLVER_CONFIG_PATH.read_text(encoding="utf-8"))
    return DPanelSolverConfig.from_dict(raw)


def load_dpanel_solver_config(path: str | Path | None = None) -> DPanelSolverConfig:
    """Load and validate the DPanel solver config (defaults to latest schema config)."""
    if path is None:
        return _load_default_solver_config()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return DPanelSolverConfig.from_dict(raw)
