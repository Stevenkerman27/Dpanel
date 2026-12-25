#!/usr/bin/env python3
"""Generate paired Prop-On / Prop-Off STAR-CCM+ VDM pilot manifests on a wing-mounted propulsor aircraft.

Default representative geometry: A04_three_surface_layout_s51292 (two sym=1 tractor
propellers ahead of the main wing leading edge -> 4 counter-rotating inboard-up propellers full-aircraft).

Both manifests share the exact same ``prop_disks`` geometry/mesh controls so the STAR-CCM+
VDM disk refinement cylinders and 5-deg slipstream cones are identical between Prop-On and Prop-Off.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.neural.freeass_sampler import sample_freeass_aircraft_spec  # noqa: E402

GAMMA_AIR = 1.4
R_GAS_J_KGK = 287.058
DEFAULT_MANIFEST = SA_DIR / "manifest_100_cases.json"
DEFAULT_OUT_DIR = SA_DIR / "pilot_propon"


def _fmt_aoa_tag(alpha_deg: float) -> str:
    sign = "m" if alpha_deg < 0.0 else "p"
    a = abs(float(alpha_deg))
    whole = int(math.floor(a + 1e-9))
    frac = int(round((a - whole) * 10.0))
    if frac == 10:
        whole += 1
        frac = 0
    return f"a{sign}{whole:02d}d{frac:d}"


def _disk_to_airframe_clearance(
    pts: np.ndarray,
    hub_xyz: np.ndarray,
    axis_unit: np.ndarray,
    radius: float,
) -> float:
    rel = pts - hub_xyz[None, :]
    axial = rel @ axis_unit
    rad_vec = rel - axial[:, None] * axis_unit[None, :]
    radial = np.linalg.norm(rad_vec, axis=1)
    d_cyl = np.maximum(np.abs(axial), np.maximum(0.0, radial - radius))
    return float(d_cyl.min())


def build_propon_pair_manifests(
    *,
    geom_slot: str = "A04",
    manifest_path: Path = DEFAULT_MANIFEST,
    aoas_deg: tuple[float, ...] = (2.0, 8.0),
    ct_aircraft: float = 0.075,
    eta_blade: float = 0.82,
    wake_spread_deg: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sa_dir = manifest_path.resolve().parent
    g_matches = [
        g for g in base_manifest["geometries"]
        if str(g["slot"]) == geom_slot or str(g["geom_id"]) == geom_slot
    ]
    if not g_matches:
        raise ValueError(f"Geometry {geom_slot!r} not found in {manifest_path}")
    g_meta = g_matches[0]
    gid = str(g_meta["geom_id"])

    # Pull matching baseline flow state from the first case of this geometry
    c_template = next(c for c in base_manifest["cases"] if str(c["geom_id"]) == gid)
    rho_inf = float(c_template["rho_inf"])
    u_inf = float(c_template["U_inf_mps"])
    q_inf = float(c_template["q_inf_Pa"])
    t_inf = float(c_template["T_inf_K"])
    mach = float(c_template["mach"])
    s_ref = float(c_template["ref_area"])
    a_inf = math.sqrt(GAMMA_AIR * R_GAS_J_KGK * t_inf)

    # Reconstruct full unstripped freeAss spec to extract type == 2 propulsors
    raw_spec = sample_freeass_aircraft_spec(str(g_meta["actual_family"]), seed=int(g_meta["source_seed"]))
    raw_props = [c for c in raw_spec["components"] if int(c.get("type", -1)) == 2]
    if not raw_props:
        raise ValueError(f"Geometry {gid} has zero type==2 propulsor components")

    with np.load(sa_dir / str(g_meta["dpanel_npz"]), allow_pickle=False) as d:
        pts_half = np.asarray(d["xyz"], dtype=np.float64)

    total_share = sum(max(float(p["geometry"].get("thrust_share", 1.0)), 1e-6) for p in raw_props)
    t_full_total = float(ct_aircraft) * q_inf * s_ref

    prop_disks: list[dict[str, Any]] = []
    dpanel_disks: list[dict[str, Any]] = []

    for idx, p in enumerate(raw_props):
        pg = p["geometry"]
        sym = int(p.get("sym", 1))
        hub = np.asarray(pg["hub_xyz"], dtype=np.float64)
        nt_raw = np.asarray(pg["thrust_axis"], dtype=np.float64)
        nt = nt_raw / max(float(np.linalg.norm(nt_raw)), 1e-12)
        if sym == 0:
            hub[1] = 0.0
            nt[1] = 0.0
            nt = nt / max(float(np.linalg.norm(nt)), 1e-12)
        a_slip = -nt  # downstream slipstream direction (DPanel ActuatorDisk.axis convention)

        diam = float(pg["diameter"])
        hub_ratio = float(pg.get("hub_ratio", 0.18))
        outer_r = 0.5 * diam
        inner_r = outer_r * hub_ratio
        d_clear = _disk_to_airframe_clearance(pts_half, hub, nt, outer_r)
        if d_clear <= 0.01 * diam:
            raise ValueError(f"Disk {idx} on {gid} is too close to airframe wall: clear={d_clear:.5f} m")
        thickness = min(0.14 * diam, 0.72 * d_clear)

        full_fac = 2.0 if sym == 1 else 1.0
        half_fac = 1.0 if sym == 1 else 0.5
        share_norm = max(float(pg.get("thrust_share", 1.0)), 1e-6) / total_share
        t_phys = (share_norm / full_fac) * t_full_total
        t_half = half_fac * t_phys

        a_eff = max(0.25 * math.pi * diam * diam * (1.0 - hub_ratio * hub_ratio), 1e-6)
        v_i = 0.5 * (-u_inf + math.sqrt(max(u_inf * u_inf + 2.0 * t_phys / (rho_inf * a_eff), 1e-12)))
        power_phys = t_phys * (u_inf + v_i) / max(float(eta_blade), 0.2)

        v_tip_cap = a_inf * math.sqrt(max(0.88 * 0.88 - mach * mach, 0.35 * 0.35))
        v_tip = min(max(165.0, 1.90 * u_inf), max(140.0, v_tip_cap))
        v_tip = max(v_tip, 140.0)
        n_rps = v_tip / (math.pi * diam)
        rpm = 60.0 * n_rps
        j_adv = u_inf / max(n_rps * diam, 1e-12)

        q_phys = (power_phys / (2.0 * math.pi * n_rps)) if sym == 1 else 0.0
        q_half = half_fac * q_phys

        # For VDM in half-domain: sym=1 disks are fully inside y>0 (half_fac=1.0 -> full T_phys, Q_phys);
        # sym=0 centerline disks are cut in half by y=0 symmetry plane (half_fac=0.5).
        kt_star = t_half / max(rho_inf * n_rps * n_rps * (diam ** 4), 1e-15)
        kq_star = q_half / max(rho_inf * n_rps * n_rps * (diam ** 5), 1e-15)

        # Physical (un-halved) thrust & power coefficients matching DPanel ActuatorDisk (Tc, Qc)
        ct_phys = t_phys / max(rho_inf * n_rps * n_rps * (diam ** 4), 1e-15)
        cp_phys = power_phys / max(rho_inf * (n_rps ** 3) * (diam ** 5), 1e-15)
        tc_dp = (8.0 / math.pi) * ct_phys / (j_adv * j_adv)
        qc_dp = (8.0 / (math.pi * math.pi)) * cp_phys / (j_adv * j_adv) if sym == 1 else 0.0

        # With n_thrust upstream (-x) on y > 0 starboard wing, RIGHT_HANDED rotates CCW viewed
        # from ahead looking aft -> Inboard-Up (favorable counter-rotation across y = 0).
        handedness = "RIGHT_HANDED"
        disk_name = f"prop_{idx}_{p.get('role', 'wing')}"

        prop_disks.append({
            "name": disk_name,
            "slot": int(p["slot"]),
            "role": str(p.get("role", "prop")),
            "prop_end": int(p.get("prop_end", 0)),
            "sym": sym,
            "half_factor": half_fac,
            "hub_xyz": [float(v) for v in hub],
            "n_thrust": [float(v) for v in nt],
            "slipstream_axis": [float(v) for v in a_slip],
            "diameter": diam,
            "outer_r": outer_r,
            "inner_r": inner_r,
            "hub_ratio": hub_ratio,
            "thickness": thickness,
            "disk_clearance_m": d_clear,
            "handedness": handedness,
            "thrust_share": share_norm,
            "n_rps": n_rps,
            "rpm": rpm,
            "J": j_adv,
            "kt": kt_star,
            "kq": kq_star,
            "eta": float(eta_blade),
            "target_thrust_phys_n": t_phys,
            "target_thrust_half_n": t_half,
            "target_torque_phys_nm": q_phys,
            "target_torque_half_nm": q_half,
            "v_induced_mps": v_i,
            "v_tip_mps": v_tip,
        })

        dpanel_disks.append({
            "name": disk_name,
            "center": [float(v) for v in hub],
            "axis": [float(v) for v in a_slip],
            "diameter": diam,
            "hub_diameter": diam * hub_ratio,
            "Tc": tc_dp,
            "Qc": qc_dp,
            "J": j_adv,
            "CT": ct_phys,
            "CP": cp_phys if sym == 1 else 0.0,
            "spin": -1,
            "mirror_spin": "counter" if sym == 1 else "none",
            "swirl": bool(sym == 1),
            "loading": "conway_elliptic",
            "coupling": "one_way",
        })

    def _make_manifest(tag: str, active: bool) -> dict[str, Any]:
        g_copy = copy.deepcopy(g_meta)
        g_copy["step_file"] = str((sa_dir / str(g_meta["step_file"])).resolve())
        g_copy["dpanel_npz"] = str((sa_dir / str(g_meta["dpanel_npz"])).resolve())
        g_copy["aoas_deg"] = [float(a) for a in aoas_deg]
        g_copy["prop_active"] = bool(active)
        g_copy["prop_disks"] = copy.deepcopy(prop_disks)
        g_copy["dpanel_disks"] = copy.deepcopy(dpanel_disks)
        cases = []
        for a in aoas_deg:
            c = copy.deepcopy(c_template)
            c["case_id"] = f"{gid}_{tag}_{_fmt_aoa_tag(a)}"
            c["alpha_deg"] = float(a)
            c["step_file"] = g_copy["step_file"]
            c["dpanel_npz"] = g_copy["dpanel_npz"]
            c["prop_active"] = bool(active)
            c["prop_disks"] = copy.deepcopy(prop_disks)
            c["dpanel_disks"] = copy.deepcopy(dpanel_disks)
            cases.append(c)
        return {
            "schema": "dpanel.sa_rans_propon_pilot.v1",
            "geom_id": gid,
            "slot": str(g_meta["slot"]),
            "mode": tag,
            "prop_active": bool(active),
            "ct_aircraft_target": float(ct_aircraft),
            "eta_blade": float(eta_blade),
            "target_yplus": float(c_template.get("target_yplus", 1.0)),
            "prism_stretch": float(c_template.get("prism_stretch", 1.30)),
            "wake_spread_angle_deg": float(wake_spread_deg),
            "half_model": True,
            "symmetry": True,
            "symmetry_factor": 2.0,
            "geometries": [g_copy],
            "cases": cases,
        }

    return _make_manifest("propon", True), _make_manifest("propoff", False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate paired Prop-On / Prop-Off pilot manifests.")
    parser.add_argument("--geom", type=str, default="A04", help="Slot or geom_id (default: A04).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ct-aircraft", type=float, default=0.075)
    parser.add_argument("--eta-blade", type=float, default=0.82)
    parser.add_argument("--aoas", type=str, default="2.0,8.0")
    args = parser.parse_args()

    aoas = tuple(float(s.strip()) for s in args.aoas.split(",") if s.strip())
    m_on, m_off = build_propon_pair_manifests(
        geom_slot=args.geom,
        manifest_path=args.manifest,
        aoas_deg=aoas,
        ct_aircraft=args.ct_aircraft,
        eta_blade=args.eta_blade,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_on = args.out_dir / f"manifest_{args.geom}_propon.json"
    p_off = args.out_dir / f"manifest_{args.geom}_propoff.json"
    p_on.write_text(json.dumps(m_on, indent=2), encoding="utf-8")
    p_off.write_text(json.dumps(m_off, indent=2), encoding="utf-8")

    print(f"Wrote {p_on} and {p_off}")
    print(f"Aircraft: {m_on['geom_id']} (aoas={list(aoas)}, CT_ac={args.ct_aircraft}, wake=5.0 deg)")
    for d, dp in zip(m_on["geometries"][0]["prop_disks"], m_on["geometries"][0]["dpanel_disks"]):
        print(
            f"  {d['name']}: sym={d['sym']}, D={d['diameter']:.4f} m, clear={d['disk_clearance_m']:.4f} m, "
            f"t={d['thickness']:.4f} m, RPM={d['rpm']:.1f}, J={d['J']:.4f}, "
            f"KT={d['kt']:.5f}, KQ={d['kq']:.6f}, T_half={d['target_thrust_half_n']:.2f} N, "
            f"Tc_dp={dp['Tc']:.4f}, Qc_dp={dp['Qc']:.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
