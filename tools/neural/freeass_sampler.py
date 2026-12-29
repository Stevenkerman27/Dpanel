"""Read-only random parametric aircraft sampler for freeAss multi-topology assemblies.

Samples fresh 100%-attached, collision-free multi-component aircraft specs
(``schema == "dpanel.freeass_aircraft.v1"``) per topology family (all 12 archetype
families plus ``free_random`` arbitrary parent-grown DAGs):
  - Primary live generator: imports ``sample_teacher_record`` from the local
    ``D:/3D/Projects/freeAss`` repository strictly read-only
    (``sys.dont_write_bytecode = True``, zero ``.pyc`` or file writes).
  - Self-contained parametric fallback: when ``freeAss`` is not mounted on disk
    (e.g. remote Linux nodes or CI), applies seed-driven attachment-preserving
    affine scaling + wing taper/twist/Kulfan-CST perturbations to the repository
    ``cases/freeass_showcase/*.json`` templates so every random seed yields a
    distinct, watertight, collision-free aircraft geometry.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

# Enforce zero bytecode emission before any external path can be imported.
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_DIR = ROOT / "cases" / "freeass_showcase"

ARCHETYPE_FAMILIES: tuple[str, ...] = (
    "box_joined_wing",
    "canard_layout",
    "conventional_center_prop",
    "conventional_wing_prop",
    "flying_wing_pod",
    "pure_flying_wing",
    "strut_braced_multi_prop",
    "t_tail_layout",
    "three_surface_layout",
    "twin_boom_bridge",
    "twin_fuselage",
    "v_tail_layout",
)
ALL_FREEASS_FAMILIES: tuple[str, ...] = ("free_random",) + ARCHETYPE_FAMILIES

_FALLBACK_TEMPLATE_MAP: dict[str, str] = {
    "conventional_center_prop": "conventional_wing_prop",
    "pure_flying_wing": "flying_wing_pod",
}

_FREEASS_MOD_CACHE: Any = None
_FREEASS_PROBED: bool = False


def resolve_freeass_root() -> Path | None:
    """Locate the external read-only ``freeAss`` repository if available on disk."""
    candidates: list[Path] = []
    env_p = os.environ.get("FREEASS_ROOT", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(Path("D:/3D/Projects/freeAss"))
    candidates.append(ROOT.parent / "freeAss")
    for cand in candidates:
        if (cand / "data" / "assembly_teacher_dataset.py").is_file():
            return cand.resolve()
    return None


def _get_freeass_teacher_module() -> Any:
    global _FREEASS_MOD_CACHE, _FREEASS_PROBED
    if _FREEASS_PROBED:
        return _FREEASS_MOD_CACHE
    _FREEASS_PROBED = True
    fa_root = resolve_freeass_root()
    if fa_root is None:
        return None
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        fa_str = str(fa_root)
        if fa_str not in sys.path:
            sys.path.insert(0, fa_str)
        import importlib
        import importlib.util

        util_path = fa_root / "util.py"
        fa_util = None
        if util_path.is_file():
            spec_u = importlib.util.spec_from_file_location("_freeass_util", util_path)
            if spec_u is not None and spec_u.loader is not None:
                fa_util = importlib.util.module_from_spec(spec_u)
                spec_u.loader.exec_module(fa_util)

        prev_util = sys.modules.get("util")
        if fa_util is not None:
            sys.modules["util"] = fa_util
        try:
            spec_m = importlib.util.spec_from_file_location(
                "_freeass_assembly_teacher_dataset",
                fa_root / "data" / "assembly_teacher_dataset.py",
            )
            if spec_m is None or spec_m.loader is None:
                raise ImportError("Unable to load assembly_teacher_dataset.py")
            mod = importlib.util.module_from_spec(spec_m)
            spec_m.loader.exec_module(mod)
            if fa_util is not None:
                mod.util = fa_util
        finally:
            if prev_util is not None:
                sys.modules["util"] = prev_util
        _FREEASS_MOD_CACHE = mod
        return mod
    except Exception:
        _FREEASS_MOD_CACHE = None
        return None
    finally:
        sys.dont_write_bytecode = True if prev_dont_write else True


def _tensor_to_py(val: Any) -> Any:
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        t = val.detach().cpu()
        return float(t.item()) if t.ndim == 0 else t.tolist()
    if isinstance(val, dict):
        return {str(k): _tensor_to_py(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_tensor_to_py(v) for v in val]
    if isinstance(val, bool):
        return bool(val)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return float(val)
    return val


def compute_reference_geometry_from_components(
    components: list[dict[str, Any]],
    scale_m: float,
) -> tuple[float, float, list[float]]:
    """Compute full-aircraft ``(reference_area, reference_chord, reference_point)`` from components."""
    horiz_area = 0.0
    horiz_mac_num = 0.0
    horiz_qc_x = 0.0
    horiz_qc_z = 0.0

    any_wing_area = 0.0
    any_wing_mac_num = 0.0
    any_wing_qc_x = 0.0
    any_wing_qc_z = 0.0

    for comp in components:
        if int(comp.get("type", -1)) != 1:
            continue
        geom = comp["geometry"]
        le = geom["le_world"]
        ch = geom["chord"]
        mult = 2.0 if int(comp.get("sym", 1)) == 1 else 1.0
        n_sec = len(ch)
        for i in range(n_sec - 1):
            p0, p1 = le[i], le[i + 1]
            c0, c1 = max(float(ch[i]), 1e-4), max(float(ch[i + 1]), 1e-4)
            dy = abs(float(p1[1]) - float(p0[1]))
            dz = abs(float(p1[2]) - float(p0[2]))
            ds_yz = math.hypot(dy, dz)
            c_sum = max(c0 + c1, 1e-8)
            c_mac = (2.0 / 3.0) * (c0 * c0 + c0 * c1 + c1 * c1) / c_sum
            w1 = (c0 + 2.0 * c1) / (3.0 * c_sum)
            w0 = 1.0 - w1
            qc0_x = float(p0[0]) + 0.25 * c0
            qc1_x = float(p1[0]) + 0.25 * c1
            qc_x = w0 * qc0_x + w1 * qc1_x
            qc_z = w0 * float(p0[2]) + w1 * float(p1[2])

            if dy > 1e-5:
                s_h = mult * 0.5 * c_sum * dy
                horiz_area += s_h
                horiz_mac_num += s_h * c_mac
                horiz_qc_x += s_h * qc_x
                horiz_qc_z += s_h * qc_z

            if ds_yz > 1e-5:
                s_any = mult * 0.5 * c_sum * ds_yz
                any_wing_area += s_any
                any_wing_mac_num += s_any * c_mac
                any_wing_qc_x += s_any * qc_x
                any_wing_qc_z += s_any * qc_z

    if horiz_area > 1e-4:
        ref_area = horiz_area
        ref_chord = horiz_mac_num / horiz_area
        ref_point = [horiz_qc_x / horiz_area, 0.0, horiz_qc_z / horiz_area]
    elif any_wing_area > 1e-4:
        ref_area = any_wing_area
        ref_chord = any_wing_mac_num / any_wing_area
        ref_point = [any_wing_qc_x / any_wing_area, 0.0, any_wing_qc_z / any_wing_area]
    else:
        sc = max(float(scale_m), 1.0)
        ref_area = 0.15 * sc * sc
        ref_chord = 0.15 * sc
        ref_point = [0.0, 0.0, 0.0]

    return float(ref_area), float(ref_chord), [float(ref_point[0]), 0.0, float(ref_point[2])]


def _unwrap_section_frames(le_world: list[list[float]]) -> list[float]:
    n_s = len(le_world)
    if n_s <= 1:
        return [0.0] * n_s
    seg_ang: list[float] = []
    for i in range(n_s - 1):
        dy = float(le_world[i + 1][1]) - float(le_world[i][1])
        dz = float(le_world[i + 1][2]) - float(le_world[i][2])
        if dy * dy + dz * dz < 1e-16:
            seg_ang.append(0.0)
        else:
            seg_ang.append(math.atan2(dz, dy))
    unwrapped = [seg_ang[0]]
    for i in range(1, len(seg_ang)):
        diff = seg_ang[i] - seg_ang[i - 1]
        unwrapped.append(unwrapped[-1] + math.atan2(math.sin(diff), math.cos(diff)))
    frames = [unwrapped[0]]
    for i in range(len(unwrapped) - 1):
        frames.append(0.5 * (unwrapped[i] + unwrapped[i + 1]))
    frames.append(unwrapped[-1])
    return frames


def _sample_via_freeass_repo(fam: str, used_seed: int) -> dict[str, Any] | None:
    mod = _get_freeass_teacher_module()
    if mod is None:
        return None
    rng = random.Random(used_seed)
    rec = mod.sample_teacher_record(
        int(used_seed % 1_000_000),
        fam,
        "train",
        rng,
    )
    asm = rec["assembly"]
    scale_m = float(rec["scale_m"])
    comps_py: list[dict[str, Any]] = []
    n_fus = n_wing = n_prop = 0
    for c in asm["components"]:
        ctype = int(c["type"])
        if ctype == 0:
            n_fus += 1
        elif ctype == 1:
            n_wing += 1
        elif ctype == 2:
            n_prop += 1
        comps_py.append(
            dict(
                slot=int(c["slot"]),
                type=ctype,
                sym=int(c["sym"]),
                parent=int(c["parent"]),
                tip_parent=int(c["tip_parent"]),
                prop_end=int(c["prop_end"]),
                role=str(c.get("role", "component")),
                geometry=_tensor_to_py(c["geometry"]),
            )
        )
    ref_area, ref_chord, ref_point = compute_reference_geometry_from_components(comps_py, scale_m)
    return dict(
        schema="dpanel.freeass_aircraft.v1",
        family=fam,
        geom_id=f"{fam}_s{used_seed}",
        source_seed=int(used_seed),
        sampler_source="freeass_teacher_live",
        scale_m=scale_m,
        reference_area=ref_area,
        reference_chord=ref_chord,
        reference_point=ref_point,
        counts=dict(fuselages=n_fus, wings=n_wing, propulsors=n_prop),
        components=comps_py,
    )


def _sample_via_parametric_showcase(fam: str, used_seed: int) -> dict[str, Any]:
    rng = random.Random(used_seed)
    avail = sorted(p.stem for p in SHOWCASE_DIR.glob("*.json"))
    if not avail:
        raise FileNotFoundError(f"No showcase templates found in {SHOWCASE_DIR}")
    if fam == "free_random":
        tpl_name = rng.choice(avail)
    elif fam in avail:
        tpl_name = fam
    else:
        tpl_name = _FALLBACK_TEMPLATE_MAP.get(fam, avail[used_seed % len(avail)])

    base = json.loads((SHOWCASE_DIR / f"{tpl_name}.json").read_text(encoding="utf-8"))
    spec = copy.deepcopy(base)
    if fam == "pure_flying_wing":
        # Drop secondary center pod and re-index wing/propulsor slots cleanly.
        kept = [c for c in spec["components"] if int(c["type"]) != 0]
        remap = {int(c["slot"]): i for i, c in enumerate(kept)}
        new_comps = []
        for i, c in enumerate(kept):
            p_old = int(c["parent"])
            if p_old not in remap and p_old >= 0:
                continue
            c["slot"] = i
            c["parent"] = remap[p_old] if p_old >= 0 else -1
            tp_old = int(c["tip_parent"])
            c["tip_parent"] = remap[tp_old] if tp_old >= 0 and tp_old in remap else (tp_old if tp_old < 0 else -1)
            new_comps.append(c)
        if new_comps:
            spec["components"] = new_comps

    # Global scale + attachment-preserving 3D affine morph (sx, sy, sz)
    g_scale = math.exp(rng.uniform(math.log(0.72), math.log(1.38)))
    sx = g_scale * rng.uniform(0.84, 1.20)
    sy = g_scale * rng.uniform(0.82, 1.24)
    sz = g_scale * rng.uniform(0.86, 1.18)
    sweep_shear = rng.uniform(-0.14, 0.16)  # x += sweep_shear * |y| preserves all (y, z) cross-sections & attachments!

    n_fus = n_wing = n_prop = 0
    parent_Slots = {int(c["parent"]) for c in spec["components"] if int(c["parent"]) >= 0} | {
        int(c["tip_parent"]) for c in spec["components"] if int(c["tip_parent"]) >= 0
    }

    for comp in spec["components"]:
        ctype = int(comp["type"])
        g = comp["geometry"]
        slot_id = int(comp["slot"])
        if ctype == 0:
            n_fus += 1
            ox, oy, oz = (float(v) for v in g["origin_xyz"])
            oy_s = oy * sy
            g["origin_xyz"] = [ox * sx + sweep_shear * abs(oy_s), oy_s, oz * sz]
            g["length"] = float(g["length"]) * sx
            g["half_width"] = [float(v) * sy for v in g["half_width"]]
            g["half_height_up"] = [float(v) * sz for v in g["half_height_up"]]
            g["half_height_down"] = [float(v) * sz for v in g["half_height_down"]]
            g["center_z"] = [float(v) * sz for v in g["center_z"]]
        elif ctype == 1:
            n_wing += 1
            is_center = int(comp.get("sym", 1)) == 0
            is_dual = bool(g.get("anchored_dual", False)) or int(comp.get("tip_parent", -1)) != -1
            has_child = slot_id in parent_Slots
            le_new: list[list[float]] = []
            for pt in g["le_world"]:
                yl = float(pt[1]) * sy
                xl = float(pt[0]) * sx + sweep_shear * abs(yl)
                zl = float(pt[2]) * sz
                le_new.append([xl, yl, zl])
            g["le_world"] = le_new

            # Outboard taper, twist, and CST variation on leaf cantilever wings
            taper_tip = 1.0 if (is_dual or has_child) else rng.uniform(0.72, 1.28)
            twist_tip = 0.0 if (is_center or is_dual or has_child) else math.radians(rng.uniform(-2.5, 2.5))
            thick_fac = 1.0 if has_child else rng.uniform(0.84, 1.20)
            camber_add = 0.0 if (is_center or has_child) else rng.uniform(-0.022, 0.024)

            etas = [float(e) for e in g["eta"]]
            g["chord"] = [
                float(c_val) * sx * (1.0 + (taper_tip - 1.0) * etas[idx])
                for idx, c_val in enumerate(g["chord"])
            ]
            g["twist_radians"] = [
                float(tw) + twist_tip * etas[idx]
                for idx, tw in enumerate(g["twist_radians"])
            ]
            new_cst: list[list[float]] = []
            for row in g["cst"]:
                up = [float(v) * thick_fac + camber_add for v in row[:8]]
                lo = [float(v) * thick_fac + camber_add for v in row[8:16]]
                if is_center:
                    half_t = [0.5 * (u - l) for u, l in zip(up, lo)]
                    up = half_t
                    lo = [-h for h in half_t]
                new_cst.append(up + lo + [0.0 if is_center else float(row[16]), float(row[17]) * thick_fac])
            g["cst"] = new_cst
            g["frame_world"] = _unwrap_section_frames(le_new)
            dy_tot = float(le_new[-1][1]) - float(le_new[0][1])
            dz_tot = float(le_new[-1][2]) - float(le_new[0][2])
            g["span_length"] = float(math.hypot(dy_tot, dz_tot))
            g["roll_rad"] = float(g["frame_world"][0])
        elif ctype == 2:
            n_prop += 1
            for k_pt in ("attach_xyz", "hub_xyz"):
                px, py, pz = (float(v) for v in g[k_pt])
                py_s = py * sy
                g[k_pt] = [px * sx + sweep_shear * abs(py_s), py_s, pz * sz]
            g["diameter"] = float(g["diameter"]) * 0.5 * (sy + sz)

    scale_m = float(spec.get("scale_m", 4.0)) * sy
    # Enforce freeAss v9 minimum component size floors after affine/taper perturbations.
    min_fus_d = 0.0309 * scale_m
    min_wing_hs = max(0.0618 * scale_m, 0.054)
    min_wing_ch = 0.0206 * scale_m
    min_prop_d = 0.06 * scale_m
    for comp in spec["components"]:
        ctype = int(comp["type"])
        g = comp["geometry"]
        if ctype == 0:
            hw_max = max(max(float(v) for v in g["half_width"]), 1e-6)
            if 2.0 * hw_max < min_fus_d:
                fac_w = min_fus_d / (2.0 * hw_max)
                g["half_width"] = [float(v) * fac_w for v in g["half_width"]]
            h_max = max(max(float(u) + float(d) for u, d in zip(g["half_height_up"], g["half_height_down"])), 1e-6)
            if h_max < min_fus_d:
                fac_h = min_fus_d / h_max
                g["half_height_up"] = [float(v) * fac_h for v in g["half_height_up"]]
                g["half_height_down"] = [float(v) * fac_h for v in g["half_height_down"]]
        elif ctype == 1:
            g["chord"] = [max(float(c_val), min_wing_ch) for c_val in g["chord"]]
            cur_span = float(g.get("span_length", 0.0))
            if cur_span < min_wing_hs and len(g["le_world"]) >= 2:
                if cur_span > 1e-6:
                    fac_s = min_wing_hs / cur_span
                    p0 = g["le_world"][0]
                    g["le_world"] = [
                        [
                            float(p0[0]) + (float(pt[0]) - float(p0[0])) * fac_s,
                            float(p0[1]) + (float(pt[1]) - float(p0[1])) * fac_s,
                            float(p0[2]) + (float(pt[2]) - float(p0[2])) * fac_s,
                        ]
                        for pt in g["le_world"]
                    ]
                g["span_length"] = float(min_wing_hs)
        elif ctype == 2:
            g["diameter"] = max(float(g["diameter"]), min_prop_d)

    ref_area, ref_chord, ref_point = compute_reference_geometry_from_components(spec["components"], scale_m)
    spec.update(
        schema="dpanel.freeass_aircraft.v1",
        family=fam,
        geom_id=f"{fam}_s{used_seed}",
        source_seed=int(used_seed),
        sampler_source="showcase_parametric_fallback",
        scale_m=scale_m,
        reference_area=ref_area,
        reference_chord=ref_chord,
        reference_point=ref_point,
        counts=dict(fuselages=n_fus, wings=n_wing, propulsors=n_prop),
    )
    return spec


def sample_freeass_aircraft_spec(
    family: str = "random",
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Sample a fresh ``dpanel.freeass_aircraft.v1`` multi-component aircraft specification."""
    used_seed = (
        random.SystemRandom().randint(1, 2_147_483_646)
        if seed is None
        else int(seed)
    )
    key = str(family or "random").strip().lower()
    if key == "random":
        fam = random.Random(used_seed ^ 0x5A5A5A5A).choice(ALL_FREEASS_FAMILIES)
    elif key in ALL_FREEASS_FAMILIES:
        fam = key
    else:
        raise ValueError(f"Unknown freeAss family {family!r}; expected one of {('random',) + ALL_FREEASS_FAMILIES}")

    live_spec = _sample_via_freeass_repo(fam, used_seed)
    if live_spec is not None:
        return live_spec
    return _sample_via_parametric_showcase(fam, used_seed)
