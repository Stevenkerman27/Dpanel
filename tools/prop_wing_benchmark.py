"""Reproducible prop-wing benchmark: DPanel (fixed & free wake, 1-way & 2-way) vs OpenVSP/VSPAERO.

Usage:
    C:/Users/zyx20/anaconda3/envs/myml/python.exe -m tools.prop_wing_benchmark \
        --out verification/concept_sweep/prop_wing.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from panel.actuator_disk import ActuatorDisk, expand_disks
from panel.automatic_wake import candidate_mesh
from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import FixedWakePolarSolver
from panel.p1_symmetry import mirror_faces
from tools.web.compute_devices import device_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VSP_ROOT = (
    REPO_ROOT / "OpenVSP-3.57.1-win64"
    if (REPO_ROOT / "OpenVSP-3.57.1-win64").is_dir()
    else Path("D:/3D/Projects/OpenVSP-3.57.1-win64")
)


def _import_openvsp(vsp_root: Path):
    for sub in ("python/openvsp", "python/degen_geom", "python/utilities"):
        p = str((vsp_root / sub).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    import openvsp as vsp
    return vsp


def _build_dpanel_wing(*, chord_panels=8, span_panels=24, wake_panels=1, wake_length=12.0):
    wing = make_wing(
        chord_panels=chord_panels, span_panels=span_panels,
        span=4.0, chord=1.0, thickness=0.12, camber=0.0,
        wake_panels=wake_panels, wake_length=wake_length,
    )
    return candidate_mesh(
        wing.xyz, mirror_faces(wing.xyz, wing.faces),
        reference_area=wing.reference_area, reference_chord=wing.chord,
        reference_point=(0.25, 0.0, 0.0),
        wake_chords=wake_length, wake_panels=wake_panels, symmetry=True,
    )


def _write_vspaero_with_rotors(path: Path, *, sref: float, cref: float, bref: float,
                               x_cg: float, alphas: list[float], wake_iters: int,
                               rotors: list[dict], vinf: float = 100.0):
    from vspapi.config import SweepConfig

    cfg = SweepConfig(
        sref=sref, cref=cref, bref=bref,
        x_cg=x_cg, y_cg=0.0, z_cg=0.0,
        mach=0.0, alpha=alphas, beta=0.0,
        vinf=vinf, rho=0.002377,
        symmetry=0,  # Full wing + explicit rotor pairs for exact symmetry parity
        wake_iters=wake_iters, wake_nodes=16, wake_relax=0.5,
        far_toggle=1, far_dist=6.0, tecplot=0,
    )
    txt = cfg.to_text()
    if rotors:
        rotor_lines = [f"NumberOfRotors = {len(rotors)}"]
        for idx, r in enumerate(rotors, start=1):
            cx, cy, cz = r["center"]
            ax, ay, az = r["axis"]
            rotor_lines.extend([
                f"PropElement_{idx}",
                f"{idx}",
                f"{cx:.10g} {cy:.10g} {cz:.10g}",
                f"{ax:.10g} {ay:.10g} {az:.10g}",
                f"{r['radius']:.10g}",
                f"{r['hub_radius']:.10g}",
                f"{r['rpm']:.10g}",
                f"{r['CT']:.10g}",
                f"{r['CP']:.10g}",
            ])
        block = "\r\n".join(rotor_lines) + "\r\n"
        anchor = "NumberofSurveyPoints = 0"
        if anchor not in txt:
            raise RuntimeError("Could not locate NumberofSurveyPoints in SweepConfig output")
        txt = txt.replace(anchor, block + anchor, 1)
    path.write_text(txt, encoding="utf-8", newline="")


def _disks_to_vspaero_rotors(disks: list[ActuatorDisk], *, vinf: float = 100.0,
                             rpm_sign_flip: float = 1.0) -> list[dict]:
    rotors = []
    for disk, _, _ in expand_disks(disks, symmetry=True):
        rpm_mag = 60.0 * vinf / (disk.J * disk.diameter)
        rotors.append(dict(
            center=disk.center,
            axis=disk.axis,
            radius=disk.radius,
            hub_radius=disk.hub_radius,
            rpm=rpm_sign_flip * float(disk.spin) * rpm_mag,
            CT=float(disk.CT),
            CP=float(disk.CP),
        ))
    return rotors


def _build_vsp_wing_geom(vsp_root: Path, workdir: Path, name: str = "rect_naca0012"):
    vsp = _import_openvsp(vsp_root)
    vsp.ClearVSPModel()
    wid = vsp.AddGeom("WING", "")
    vsp.SetParmVal(wid, "Span", "XSec_1", 2.0)
    vsp.SetParmVal(wid, "Root_Chord", "XSec_1", 1.0)
    vsp.SetParmVal(wid, "Tip_Chord", "XSec_1", 1.0)
    vsp.SetParmVal(wid, "Sweep", "XSec_1", 0.0)
    vsp.SetParmVal(wid, "SectTess_U", "XSec_1", 24)
    vsp.SetParmVal(wid, "Tess_W", "Shape", 33)
    xsec_surf = vsp.GetXSecSurf(wid, 0)
    for idx in (0, 1):
        xsec = vsp.GetXSec(xsec_surf, idx)
        vsp.ChangeXSecShape(xsec_surf, idx, vsp.XS_FOUR_SERIES)
        vsp.SetParmVal(vsp.GetXSecParm(xsec, "ThickChord"), 0.12)
        vsp.SetParmVal(vsp.GetXSecParm(xsec, "Camber"), 0.0)
    vsp.Update()
    vsp3_path = workdir / f"{name}.vsp3"
    vsp.WriteVSPFile(str(vsp3_path), vsp.SET_ALL)
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "GeomSet", [vsp.SET_ALL])
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "ThinGeomSet", [vsp.SET_NONE])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")
    geom_path = workdir / f"{name}.vspgeom"
    vkey_path = workdir / f"{name}.vkey"
    if not geom_path.exists():
        raise RuntimeError(f"OpenVSP did not produce {geom_path}")
    return geom_path.read_bytes(), (vkey_path.read_bytes() if vkey_path.exists() else None)


def _run_vspaero_case(exe: Path, geom_bytes: bytes, vkey_bytes: bytes | None,
                      workdir: Path, tag: str, alphas: list[float],
                      rotors: list[dict], wake_iters: int = 1,
                      name: str = "rect_naca0012") -> dict:
    from vspapi.results import read_polar

    run_dir = workdir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"{name}.vspgeom").write_bytes(geom_bytes)
    if vkey_bytes is not None:
        (run_dir / f"{name}.vkey").write_bytes(vkey_bytes)
    _write_vspaero_with_rotors(
        run_dir / f"{name}.vspaero",
        sref=4.0, cref=1.0, bref=4.0, x_cg=0.25,
        alphas=alphas, wake_iters=wake_iters, rotors=rotors,
    )
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe), "-omp", "4", name], cwd=run_dir, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    polar_path = run_dir / f"{name}.polar"
    if proc.returncode != 0 or not polar_path.exists():
        raise RuntimeError(f"VSPAERO failed ({tag}): rc={proc.returncode}\n{proc.stdout[-800:]}")
    rows = read_polar(polar_path)
    return dict(
        seconds=dt,
        rows=[
            dict(
                alpha_deg=float(r["AoA"]),
                CLi=float(r["CLi"]),
                CLwtot=float(r["CLwtot"]),
                CDi=float(r["CDi"]),
                CDiw=float(r["CDiw"]),
                CMiy=float(r["CMiy"]),
                T_over_QS=float(r.get("T/QS", 0.0)),
            )
            for r in rows
        ],
    )


def _pack_dpanel_state(state: dict, *, extra: dict | None = None) -> dict:
    row = dict(
        alpha_deg=float(state["alpha_deg"]),
        CL=float(state["CL"]),
        CL_gamma=float(state["CL_gamma"]),
        CD_pressure=float(state["CD_pressure"]),
        CM_y=float(state["CM_y"]),
        solve_seconds=float(state["solve_seconds"]),
    )
    if "propulsion" in state:
        p = state["propulsion"]
        row["propulsion"] = dict(
            coupling=p["coupling"],
            coupling_iterations=p["coupling_iterations"],
            coupling_residual=p["coupling_residual"],
            CL_thrust=p["CL_thrust"],
            CD_thrust=p["CD_thrust"],
            CL_prop=p["CL_prop"],
            CD_prop=p["CD_prop"],
            CL_total=p["CL_total"],
            CD_total=p["CD_total"],
            disks=[
                dict(
                    name=d["name"], is_mirror=d["is_mirror"],
                    CT=d["CT"], CP=d["CP"], J=d["J"], J_eff=d["J_eff"],
                    u_axial_in=d["u_axial_in"], w_axial_mean=d["w_axial_mean"],
                )
                for d in p["disks"] if not d["is_mirror"]
            ],
        )
    if extra:
        row.update(extra)
    return row


def run_benchmark(vsp_root: Path, device: str = "cpu") -> dict:
    exe = (vsp_root / "vspaero.exe").resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"vspaero.exe not found at {exe}")

    alphas = [0.0, 4.0, 8.0]
    mesh_fixed = _build_dpanel_wing(chord_panels=8, span_panels=24, wake_panels=1, wake_length=12.0)
    mesh_free = _build_dpanel_wing(chord_panels=6, span_panels=16, wake_panels=6, wake_length=4.5)
    polar_solver = FixedWakePolarSolver(mesh_fixed, symmetry=True, kutta="pressure",
                                        assembly_device=device, device=device)

    tractor_ib_1w = ActuatorDisk(
        name="tractor_ib", center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
        CT=0.20, CP=0.22, J=0.85, spin=-1, coupling="one_way",
    )
    tractor_ob_1w = ActuatorDisk(
        name="tractor_ob", center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
        CT=0.20, CP=0.22, J=0.85, spin=+1, coupling="one_way",
    )
    tractor_ib_2w = ActuatorDisk(
        name="tractor_ib_2w", center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
        CT=0.20, CP=0.22, J=0.85, spin=-1, dCT_dJ=-0.22, dCP_dJ=-0.16, coupling="two_way",
    )
    dep_1w = [
        ActuatorDisk(name="dep_in", center=(-0.25, 0.65, 0.0), diameter=0.55, hub_diameter=0.11,
                     CT=0.18, CP=0.20, J=0.85, spin=-1, coupling="one_way"),
        ActuatorDisk(name="dep_out", center=(-0.25, 1.35, 0.0), diameter=0.55, hub_diameter=0.11,
                     CT=0.18, CP=0.20, J=0.85, spin=-1, coupling="one_way"),
    ]
    dep_2w = [
        ActuatorDisk(name="dep_in_2w", center=(-0.25, 0.65, 0.0), diameter=0.55, hub_diameter=0.11,
                     CT=0.18, CP=0.20, J=0.85, spin=-1, dCT_dJ=-0.22, dCP_dJ=-0.16, coupling="two_way"),
        ActuatorDisk(name="dep_out_2w", center=(-0.25, 1.35, 0.0), diameter=0.55, hub_diameter=0.11,
                     CT=0.18, CP=0.20, J=0.85, spin=-1, dCT_dJ=-0.22, dCP_dJ=-0.16, coupling="two_way"),
    ]

    print("[1/3] Running DPanel fixed-wake tractor & DEP cases...", flush=True)
    dp_fixed = {
        "clean": [_pack_dpanel_state(polar_solver.solve(a, disks=())) for a in alphas],
        "tractor_inboard_up_1way": [_pack_dpanel_state(polar_solver.solve(a, disks=[tractor_ib_1w])) for a in alphas],
        "tractor_outboard_up_1way": [_pack_dpanel_state(polar_solver.solve(a, disks=[tractor_ob_1w])) for a in alphas],
        "tractor_inboard_up_2way": [_pack_dpanel_state(polar_solver.solve(a, disks=[tractor_ib_2w])) for a in alphas],
        "dep_4prop_1way_a4": _pack_dpanel_state(polar_solver.solve(4.0, disks=dep_1w)),
        "dep_4prop_2way_a4": _pack_dpanel_state(polar_solver.solve(4.0, disks=dep_2w)),
    }

    print("[2/3] Running DPanel free-wake filament tractor & DEP cases at alpha=4 deg...", flush=True)
    dp_free = {}
    for label, dlist in (
        ("clean", ()),
        ("tractor_inboard_up_1way", [tractor_ib_1w]),
        ("tractor_inboard_up_2way", [tractor_ib_2w]),
        ("dep_4prop_1way", dep_1w),
    ):
        res = solve_filament_free_wake(
            mesh_free, 4.0, iterations=20, relaxation=0.4,
            stop_at_engineering=True, intersection_guard=True,
            assembly_device=device, solve_device=device, disks=dlist,
        )
        dp_free[label] = _pack_dpanel_state(
            res["state"],
            extra=dict(
                converged=bool(res["converged"]),
                status=res["status"],
                iterations=int(res["iterations"]),
                seconds=float(res["seconds"]),
            ),
        )

    print("[3/3] Running local OpenVSP 3.57.1 / VSPAERO thick-panel ActuatorDisk cases...", flush=True)
    import shutil
    tmp_path = REPO_ROOT / "runs" / "scratch" / "prop_wing_vsp_tmp"
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    try:
        geom_bytes, vkey_bytes = _build_vsp_wing_geom(vsp_root, tmp_path)
        vsp_results = {
            "clean_fixed": _run_vspaero_case(exe, geom_bytes, vkey_bytes, tmp_path, "clean_w1", alphas, [], wake_iters=1),
            "clean_free": _run_vspaero_case(exe, geom_bytes, vkey_bytes, tmp_path, "clean_w6", [4.0], [], wake_iters=6),
            "tractor_rpm_neg_fixed": _run_vspaero_case(
                exe, geom_bytes, vkey_bytes, tmp_path, "tr_neg_w1", alphas,
                _disks_to_vspaero_rotors([tractor_ib_1w], rpm_sign_flip=1.0), wake_iters=1,
            ),
            "tractor_rpm_pos_fixed": _run_vspaero_case(
                exe, geom_bytes, vkey_bytes, tmp_path, "tr_pos_w1", alphas,
                _disks_to_vspaero_rotors([tractor_ob_1w], rpm_sign_flip=1.0), wake_iters=1,
            ),
            "tractor_rpm_neg_free": _run_vspaero_case(
                exe, geom_bytes, vkey_bytes, tmp_path, "tr_neg_w6", [4.0],
                _disks_to_vspaero_rotors([tractor_ib_1w], rpm_sign_flip=1.0), wake_iters=6,
            ),
            "dep_4prop_fixed_a4": _run_vspaero_case(
                exe, geom_bytes, vkey_bytes, tmp_path, "dep_w1", [4.0],
                _disks_to_vspaero_rotors(dep_1w, rpm_sign_flip=1.0), wake_iters=1,
            ),
            "dep_4prop_free_a4": _run_vspaero_case(
                exe, geom_bytes, vkey_bytes, tmp_path, "dep_w6", [4.0],
                _disks_to_vspaero_rotors(dep_1w, rpm_sign_flip=1.0), wake_iters=6,
            ),
        }
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)

    # Build concise summary table comparing lift increments dCL = CL_blown - CL_clean at alpha=4 deg.
    a4_idx = alphas.index(4.0)
    dp_clean_4 = dp_fixed["clean"][a4_idx]["CL"]
    dp_ib_4 = dp_fixed["tractor_inboard_up_1way"][a4_idx]["CL"]
    dp_ob_4 = dp_fixed["tractor_outboard_up_1way"][a4_idx]["CL"]
    dp_ib2_4 = dp_fixed["tractor_inboard_up_2way"][a4_idx]["CL"]
    dp_dep_4 = dp_fixed["dep_4prop_1way_a4"]["CL"]
    dp_dep2_4 = dp_fixed["dep_4prop_2way_a4"]["CL"]

    vsp_clean_4 = vsp_results["clean_fixed"]["rows"][a4_idx]["CLi"]
    vsp_neg_4 = vsp_results["tractor_rpm_neg_fixed"]["rows"][a4_idx]["CLi"]
    vsp_pos_4 = vsp_results["tractor_rpm_pos_fixed"]["rows"][a4_idx]["CLi"]
    vsp_dep_4 = vsp_results["dep_4prop_fixed_a4"]["rows"][0]["CLi"]

    summary = dict(
        alpha4_CL=dict(
            dpanel_fixed_clean=dp_clean_4,
            dpanel_fixed_tractor_ib_1way=dp_ib_4,
            dpanel_fixed_tractor_ob_1way=dp_ob_4,
            dpanel_fixed_tractor_ib_2way=dp_ib2_4,
            dpanel_fixed_dep_1way=dp_dep_4,
            dpanel_fixed_dep_2way=dp_dep2_4,
            dpanel_free_clean=dp_free["clean"]["CL"],
            dpanel_free_tractor_ib_1way=dp_free["tractor_inboard_up_1way"]["CL"],
            dpanel_free_tractor_ib_2way=dp_free["tractor_inboard_up_2way"]["CL"],
            dpanel_free_dep_1way=dp_free["dep_4prop_1way"]["CL"],
            vspaero_fixed_clean=vsp_clean_4,
            vspaero_fixed_tractor_rpm_neg=vsp_neg_4,
            vspaero_fixed_tractor_rpm_pos=vsp_pos_4,
            vspaero_fixed_dep=vsp_dep_4,
            vspaero_free_clean=vsp_results["clean_free"]["rows"][0]["CLi"],
            vspaero_free_tractor_rpm_neg=vsp_results["tractor_rpm_neg_free"]["rows"][0]["CLi"],
            vspaero_free_dep=vsp_results["dep_4prop_free_a4"]["rows"][0]["CLi"],
        ),
        alpha4_dCL=dict(
            dpanel_fixed_tractor_ib=dp_ib_4 - dp_clean_4,
            dpanel_fixed_tractor_ob=dp_ob_4 - dp_clean_4,
            dpanel_fixed_tractor_mean=0.5 * (dp_ib_4 + dp_ob_4) - dp_clean_4,
            dpanel_fixed_dep=dp_dep_4 - dp_clean_4,
            vspaero_fixed_tractor_rpm_neg=vsp_neg_4 - vsp_clean_4,
            vspaero_fixed_tractor_rpm_pos=vsp_pos_4 - vsp_clean_4,
            vspaero_fixed_tractor_mean=0.5 * (vsp_neg_4 + vsp_pos_4) - vsp_clean_4,
            vspaero_fixed_dep=vsp_dep_4 - vsp_clean_4,
        ),
    )

    return dict(
        schema="dpanel.prop_wing_benchmark.v1",
        **device_metadata(device),
        wing=dict(airfoil="NACA0012", span=4.0, chord=1.0, aspect_ratio=4.0, sref=4.0),
        alphas_deg=alphas,
        dpanel_fixed_panels=len(mesh_fixed.faces),
        dpanel_free_panels=len(mesh_free.faces),
        dpanel_fixed=dp_fixed,
        dpanel_free=dp_free,
        vspaero=vsp_results,
        summary=summary,
    )


def main():
    parser = argparse.ArgumentParser(description="Prop-wing benchmark: DPanel vs OpenVSP/VSPAERO")
    parser.add_argument("--vsp-root", type=Path, default=DEFAULT_VSP_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "verification/concept_sweep/prop_wing.json")
    args = parser.parse_args()
    data = run_benchmark(args.vsp_root, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    s = data["summary"]
    print("Saved:", args.out)
    print("alpha=4 CL:", json.dumps(s["alpha4_CL"], indent=2))
    print("alpha=4 dCL:", json.dumps(s["alpha4_dCL"], indent=2))


if __name__ == "__main__":
    main()
