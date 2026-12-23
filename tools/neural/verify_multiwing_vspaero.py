"""Cross-validate DPanel multi-wing aerodynamics (fixed + free_filament) against OpenVSP/VSPAERO.

Compares total (CL, CDi/CDp, CM_y) and per-component load trends (dCL/dalpha, dCM_y/dalpha,
wake-rollup delta) across alpha = [-5, 0, 6, 12] deg with Symmetry=1 and identical
(Sref, Cref, Bref, X_cg, Y_cg, Z_cg) for:
  1. Clean detached 2-wing tandem/canard benchmark (zero boolean intersection):
     compares DPanel fixed, DPanel free_filament, VSPAERO thick-panel (wake_iters=1,5),
     and VSPAERO VLM (wake_iters=1,5).
  2. freeAss multi-wing showcase layouts (canard_layout, box_joined_wing, t_tail_layout):
     compares DPanel fixed, DPanel free_filament, and VSPAERO VLM (wake_iters=1,5)
     built from the exact same component geometry stations (ThinGeomSet avoids
     un-unioned thick-panel overlap inside OpenVSP).

Usage:
  python -B -m tools.neural.verify_multiwing_vspaero \
      --out models/rans_head/20261223_stability_codesign/multiwing_vspaero.json \
      --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from panel.neural import (
    build_panel_mesh,
    integrate_surface_loads,
    panel_state_acceptance,
    solve_exact_panel_outlet,
)
from panel.universal_mesher import (
    Geometry3D,
    LoftedSolid3D,
    eval_kulfan_cst,
    freeass_spec_to_geometry3d,
    mesh_geometry_universal,
)
from vspapi.config import SweepConfig
from vspapi.mesh import measure, read_vspgeom
from vspapi.results import read_polar

ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_DIR = ROOT / "cases" / "freeass_showcase"
DEFAULT_ALPHAS = [-5.0, 0.0, 6.0, 12.0]


def _import_openvsp(vsp_root: Path):
    py_root = vsp_root / "python"
    for sub in ("openvsp", "degen_geom", "utilities", "vsp_airfoils", "CHARM", "AvlPy", "pyPMARC"):
        p = str(py_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    import openvsp as vsp
    return vsp


def _wing_ring_naca0012(x_le: float, y: float, z: float, chord: float, n_xi: int = 21) -> np.ndarray:
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_xi)))
    yt = 0.60 * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 - 0.1036 * xi**4)
    yt[0] = yt[-1] = 0.0
    xs = x_le + chord * xi
    up = np.column_stack((xs, np.full_like(xs, y), z + chord * yt))[::-1]
    lo = np.column_stack((xs, np.full_like(xs, y), z - chord * yt))
    return np.vstack((up, lo[1:-1]))


def _build_detached_tandem_geometry():
    """Detached 2-wing canard/tandem (foreplane + main wing, vertical stagger, zero intersection)."""
    # Foreplane: c=0.5, y in [0, 1.4], x_le=0.0, z=0.45
    fore_rings = tuple(_wing_ring_naca0012(0.0, y, 0.45, 0.5) for y in (0.0, 0.7, 1.4))
    # Main wing: c=1.0, y in [0, 2.4], x_le=1.6, z=0.0
    main_rings = tuple(_wing_ring_naca0012(1.6, y, 0.0, 1.0) for y in (0.0, 1.2, 2.4))
    geom = Geometry3D.from_solids((LoftedSolid3D(fore_rings), LoftedSolid3D(main_rings)))
    ref = dict(
        sref=2.0 * (2.4 * 1.0 + 1.4 * 0.5),
        cref=1.0,
        bref=4.8,
        ref_point=(1.35, 0.0, 0.0),
    )
    wings_vsp = [
        dict(name="foreplane", stations=[
            dict(x_le=0.0, y=0.0, z=0.45, chord=0.5, twist_deg=0.0, thick=0.12),
            dict(x_le=0.0, y=1.4, z=0.45, chord=0.5, twist_deg=0.0, thick=0.12),
        ], sym=2),
        dict(name="main_wing", stations=[
            dict(x_le=1.6, y=0.0, z=0.0, chord=1.0, twist_deg=0.0, thick=0.12),
            dict(x_le=1.6, y=2.4, z=0.0, chord=1.0, twist_deg=0.0, thick=0.12),
        ], sym=2),
    ]
    return geom, ref, wings_vsp


def _freeass_spec_to_vsp_wings(spec: dict) -> tuple[list[dict], list[dict]]:
    """Extract wing station dicts + fuselage dict from a freeAss spec for OpenVSP VLM parity."""
    wings_vsp = []
    fuses_vsp = []
    for comp in spec["components"]:
        ct = int(comp["type"])
        g = comp.get("geometry", {})
        if ct == 0 and "half_width" in g:
            fuses_vsp.append(dict(
                name=comp.get("role", f"fuse_{comp['slot']}"),
                origin=g["origin_xyz"],
                length=float(g["length"]),
                x_frac=g["x_frac"],
                half_width=g["half_width"],
                half_height_up=g["half_height_up"],
                half_height_down=g["half_height_down"],
                center_z=g["center_z"],
            ))
        elif ct == 1 and "le_world" in g:
            le_arr = np.asarray(g["le_world"], dtype=np.float64)
            ch_arr = np.asarray(g["chord"], dtype=np.float64)
            tw_arr = np.asarray(g["twist_radians"], dtype=np.float64)
            fr_arr = np.asarray(g["frame_world"], dtype=np.float64)
            cst_arr = np.asarray(g["cst"], dtype=np.float64)
            stations = []
            xi_t = np.linspace(0.0, 1.0, 33)
            for si in range(len(ch_arr)):
                zu, zl = eval_kulfan_cst(cst_arr[si], xi_t, closed_te=True)
                thick = float(np.clip(np.max(zu - zl), 0.04, 0.24))
                camber = float(np.clip(0.5 * np.mean(zu + zl), -0.06, 0.06))
                stations.append(dict(
                    x_le=float(le_arr[si, 0]),
                    y=float(le_arr[si, 1]),
                    z=float(le_arr[si, 2]),
                    chord=float(ch_arr[si]),
                    twist_deg=math.degrees(float(tw_arr[si])),
                    frame_deg=math.degrees(float(fr_arr[si])),
                    thick=thick,
                    camber=camber,
                ))
            sym_flag = 2 if int(comp["sym"]) == 1 else 0
            wings_vsp.append(dict(name=comp.get("role", f"wing_{comp['slot']}"), stations=stations, sym=sym_flag))
    return wings_vsp, fuses_vsp


def _add_vsp_wing(vsp, wspec: dict, tess_u: int = 8, tess_w: int = 24):
    st = wspec["stations"]
    n = len(st)
    wid = vsp.AddGeom("WING", "")
    vsp.SetGeomName(wid, wspec["name"])
    vsp.SetParmVal(wid, "Sym_Planar_Flag", "Sym", int(wspec["sym"]))
    vsp.SetParmVal(wid, "X_Rel_Location", "XForm", float(st[0]["x_le"]))
    vsp.SetParmVal(wid, "Y_Rel_Location", "XForm", float(st[0]["y"]))
    vsp.SetParmVal(wid, "Z_Rel_Location", "XForm", float(st[0]["z"]))
    # Handle vertical centerline fins cleanly via X_Rel_Rotation = 90 deg
    is_vert = (int(wspec["sym"]) == 0) and (abs(st[-1]["z"] - st[0]["z"]) > 2.0 * max(abs(st[-1]["y"] - st[0]["y"]), 1e-6))
    if is_vert:
        vsp.SetParmVal(wid, "X_Rel_Rotation", "XForm", 90.0)
    while vsp.GetNumXSec(vsp.GetXSecSurf(wid, 0)) < n:
        vsp.InsertXSec(wid, 1, vsp.XS_FOUR_SERIES)
    while vsp.GetNumXSec(vsp.GetXSecSurf(wid, 0)) > n:
        vsp.CutXSec(wid, 1)
    vsp.SetParmVal(wid, "Root_Chord", "XSec_1", float(st[0]["chord"]))
    vsp.SetParmVal(wid, "Twist", "XSec_0", float(st[0]["twist_deg"]))
    vsp.Update()
    for i in range(1, n):
        sec = f"XSec_{i}"
        lo, hi = st[i - 1], st[i]
        dx = float(hi["x_le"] - lo["x_le"])
        dy = float(hi["y"] - lo["y"])
        dz = float(hi["z"] - lo["z"])
        if is_vert:
            span_seg = max(abs(dz), 1e-5)
            dih_deg = 0.0
        else:
            span_seg = max(math.hypot(dy, dz), 1e-5)
            dih_deg = math.degrees(math.atan2(dz, max(abs(dy), 1e-9)))
        sweep_deg = math.degrees(math.atan2(dx, span_seg))
        vsp.SetParmVal(wid, "SectTess_U", sec, int(tess_u))
        vsp.SetDriverGroup(wid, i, vsp.SPAN_WSECT_DRIVER, vsp.ROOTC_WSECT_DRIVER, vsp.TIPC_WSECT_DRIVER)
        vsp.SetParmVal(wid, "Span", sec, span_seg)
        vsp.SetParmVal(wid, "Tip_Chord", sec, float(hi["chord"]))
        vsp.SetParmVal(wid, "Sweep", sec, sweep_deg)
        vsp.SetParmVal(wid, "Sweep_Location", sec, 0.0)
        vsp.SetParmVal(wid, "Dihedral", sec, dih_deg)
        vsp.SetParmVal(wid, "Twist", sec, float(hi["twist_deg"]))
        curve = f"XSecCurve_{i}"
        vsp.SetParmVal(wid, "ThickChord", curve, float(hi["thick"]))
        vsp.SetParmVal(wid, "Camber", curve, float(hi.get("camber", 0.0)))
        vsp.Update()
    vsp.SetParmVal(wid, "Tess_W", "Shape", int(tess_w))
    vsp.SetSetFlag(wid, int(getattr(vsp, "SET_FIRST_USER", 3)), True)
    return wid


def _run_vspaero(
    vsp,
    exe: Path,
    case_name: str,
    wings_vsp: list[dict],
    ref: dict,
    alphas: list[float],
    mode: str,
    wake_iters: int,
    work_root: Path,
    ncpu: int = 8,
) -> dict:
    work = work_root / f"{case_name}_{mode}_wi{wake_iters}"
    work.mkdir(parents=True, exist_ok=True)
    vsp.ClearVSPModel()
    vsp.SetSetName(int(getattr(vsp, "SET_FIRST_USER", 3)), "lifting")
    for wspec in wings_vsp:
        _add_vsp_wing(vsp, wspec, tess_u=6, tess_w=18)
    vsp.Update()
    vsp.WriteVSPFile(str(work / f"{case_name}.vsp3"), int(getattr(vsp, "SET_ALL", 0)))

    thick_set, thin_set = ("SET_FIRST_USER", "SET_NONE") if mode == "panel" else ("SET_NONE", "SET_FIRST_USER")
    analysis = "VSPAEROComputeGeometry"
    vsp.SetAnalysisInputDefaults(analysis)
    vsp.SetIntAnalysisInput(analysis, "Symmetry", [1], 0)
    vsp.SetIntAnalysisInput(analysis, "GeomSet", [int(getattr(vsp, thick_set))], 0)
    vsp.SetIntAnalysisInput(analysis, "ThinGeomSet", [int(getattr(vsp, thin_set))], 0)
    res = vsp.ExecAnalysis(analysis)
    geom_path = Path(vsp.GetStringResults(res, "VSPGeomFileName")[0])
    geom_local = work / f"{case_name}.vspgeom"
    geom_local.write_bytes(geom_path.read_bytes())

    rp = ref["ref_point"]
    cfg = SweepConfig(
        sref=float(ref["sref"]),
        cref=float(ref["cref"]),
        bref=float(ref["bref"]),
        x_cg=float(rp[0]),
        y_cg=float(rp[1]),
        z_cg=float(rp[2]),
        mach=0.0,
        alpha=list(alphas),
        beta=0.0,
        symmetry=1,
        wake_iters=int(wake_iters),
        wake_nodes=16,
        wake_relax=1.0 if wake_iters == 1 else 0.75,
        tecplot=0,
    )
    cfg.write(work / f"{case_name}.vspaero")
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe), "-omp", str(ncpu), case_name], cwd=work, capture_output=True, text=True)
    sec = time.perf_counter() - t0
    out = dict(
        mode=mode,
        wake_iters=int(wake_iters),
        exit=int(proc.returncode),
        elapsed_s=sec,
        mesh=measure(read_vspgeom(geom_local)),
        polar=[],
    )
    polar_p = work / f"{case_name}.polar"
    if polar_p.exists():
        out["polar"] = [
            {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in rec.items()}
            for rec in read_polar(polar_p)
        ]
    else:
        out["stdout_tail"] = proc.stdout[-800:]
    return out


def _run_dpanel_sweep(pm, alphas: list[float], mode: str, assembly_device: str = "cpu") -> dict:
    rows = []
    ops = {}
    for a in alphas:
        t0 = time.perf_counter()
        try:
            _, st, geom, outlet = solve_exact_panel_outlet(
                pm, a, mach=0.0, wake_mode=mode, operator_cache=ops,
                compute_l2_diagnostics=False, assembly_device=assembly_device, solve_device="auto",
            )
            ok, reason, _ = panel_state_acceptance(st, mode)
            # Per-component load breakdown using exact topological face_component_id
            comp_loads = {}
            if geom.component_id is not None:
                import torch
                cid = geom.component_id[0].detach().cpu().numpy()
                zero_cf = torch.zeros_like(outlet.u_e)
                for cval in sorted(set(int(v) for v in cid)):
                    mask = (cid == cval)
                    m_t = torch.as_tensor(mask, dtype=torch.float64, device=outlet.cp.device)
                    cp_m = outlet.cp * m_t[None, :]
                    # Exact additive masked integration using full-aircraft reference quantities
                    ld_c = integrate_surface_loads(cp_m, zero_cf, geom, a)["loads"][0]
                    # Subtract zero-Cp baseline force (since cp=0 gives zero pressure force!)
                    comp_loads[str(cval)] = [float(ld_c[0]), float(ld_c[1]), float(ld_c[2])]
            rows.append(dict(
                alpha=float(a),
                accepted=bool(ok),
                status=reason,
                iterations=int(st.get("free_wake_iterations", 0)),
                elapsed_s=time.perf_counter() - t0,
                CL=float(st["CL"]),
                CD_pressure=float(st["CD_pressure"]),
                CDi=float(st["CDi"]) if st.get("CDi") is not None else None,
                CM_y=float(st["CM_y"]),
                component_loads=comp_loads,
            ))
        except Exception as exc:
            rows.append(dict(alpha=float(a), accepted=False, status=repr(exc), elapsed_s=time.perf_counter() - t0))
    return dict(mode=mode, rows=rows)


def _slope_summary(alphas: list[float], cls: list[float], cms: list[float]) -> dict:
    if len(alphas) < 2:
        return {}
    a_rad = np.deg2rad(np.asarray(alphas, dtype=float))
    dcl = float(np.polyfit(a_rad, np.asarray(cls, dtype=float), 1)[0])
    dcm = float(np.polyfit(a_rad, np.asarray(cms, dtype=float), 1)[0])
    return dict(dCL_dalpha_rad=dcl, dCM_y_dalpha_rad=dcm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vsp-root", type=Path, default=Path("D:/3D/Projects/OpenVSP-3.57.1-win64"))
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--assembly-device", type=str, default="cuda")
    parser.add_argument("--target-faces", type=int, default=800)
    args = parser.parse_args()

    vsp = _import_openvsp(args.vsp_root)
    exe = args.vsp_root / "vspaero.exe"
    if not exe.exists():
        raise FileNotFoundError(exe)
    work_root = ROOT / "runs" / "scratch" / "multiwing_vspaero"
    work_root.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    results = dict(
        vsp_version=str(vsp.GetVSPVersion()),
        alphas_deg=list(args.alphas),
        target_faces=int(args.target_faces),
        cases={},
    )

    # 1. Clean detached 2-wing tandem/canard benchmark
    print("=== Case: detached_tandem ===", flush=True)
    geom_t, ref_t, wings_t = _build_detached_tandem_geometry()
    xh_t, fh_t, meta_t = mesh_geometry_universal(geom_t, target_faces=args.target_faces, half_model=True, return_meta=True)
    pm_t = build_panel_mesh(
        xh_t, fh_t, ref_area=ref_t["sref"], ref_chord=ref_t["cref"],
        ref_point=ref_t["ref_point"], symmetry=True, component_id=meta_t["face_component_id"],
    )
    dp_fix = _run_dpanel_sweep(pm_t, args.alphas, "fixed", args.assembly_device)
    dp_fw = _run_dpanel_sweep(pm_t, args.alphas, "free_filament", args.assembly_device)
    vsp_p1 = _run_vspaero(vsp, exe, "detached_tandem", wings_t, ref_t, args.alphas, "panel", 1, work_root)
    vsp_p5 = _run_vspaero(vsp, exe, "detached_tandem", wings_t, ref_t, args.alphas, "panel", 5, work_root)
    vsp_v1 = _run_vspaero(vsp, exe, "detached_tandem", wings_t, ref_t, args.alphas, "vlm", 1, work_root)
    vsp_v5 = _run_vspaero(vsp, exe, "detached_tandem", wings_t, ref_t, args.alphas, "vlm", 5, work_root)
    results["cases"]["detached_tandem"] = dict(
        ref=ref_t,
        dpanel_faces=int(len(fh_t)),
        dpanel_groups=int(len(pm_t.groups)),
        dpanel_fixed=dp_fix,
        dpanel_free_filament=dp_fw,
        vspaero_panel_wi1=vsp_p1,
        vspaero_panel_wi5=vsp_p5,
        vspaero_vlm_wi1=vsp_v1,
        vspaero_vlm_wi5=vsp_v5,
    )

    # 2. freeAss showcase multi-wing layouts
    for fam in ("canard_layout", "box_joined_wing", "t_tail_layout"):
        print(f"=== Case: {fam} ===", flush=True)
        spec = json.loads((SHOWCASE_DIR / f"{fam}.json").read_text(encoding="utf-8"))
        ref_f = dict(
            sref=float(spec["reference_area"]),
            cref=float(spec["reference_chord"]),
            bref=float(2.0 * max(
                float(p[1])
                for c in spec["components"] if int(c["type"]) == 1
                for p in c["geometry"]["le_world"]
            )),
            ref_point=tuple(float(v) for v in spec["reference_point"]),
        )
        xh_f, fh_f, meta_f = mesh_geometry_universal(
            freeass_spec_to_geometry3d(spec), target_faces=args.target_faces, half_model=True, return_meta=True
        )
        pm_f = build_panel_mesh(
            xh_f, fh_f, ref_area=ref_f["sref"], ref_chord=ref_f["cref"],
            ref_point=ref_f["ref_point"], symmetry=True, component_id=meta_f["face_component_id"],
        )
        wings_f, _ = _freeass_spec_to_vsp_wings(spec)
        dp_fix_f = _run_dpanel_sweep(pm_f, args.alphas, "fixed", args.assembly_device)
        dp_fw_f = _run_dpanel_sweep(pm_f, args.alphas, "free_filament", args.assembly_device)
        vsp_v1_f = _run_vspaero(vsp, exe, fam, wings_f, ref_f, args.alphas, "vlm", 1, work_root)
        vsp_v5_f = _run_vspaero(vsp, exe, fam, wings_f, ref_f, args.alphas, "vlm", 5, work_root)
        results["cases"][fam] = dict(
            ref=ref_f,
            dpanel_faces=int(len(fh_f)),
            dpanel_groups=int(len(pm_f.groups)),
            dpanel_fixed=dp_fix_f,
            dpanel_free_filament=dp_fw_f,
            vspaero_vlm_wi1=vsp_v1_f,
            vspaero_vlm_wi5=vsp_v5_f,
        )

    # Print concise comparison table and attach slopes
    for name, c in results["cases"].items():
        fix_ok = [r for r in c["dpanel_fixed"]["rows"] if r.get("accepted")]
        fw_ok = [r for r in c["dpanel_free_filament"]["rows"] if r.get("accepted")]
        c["slopes"] = dict(
            dpanel_fixed=_slope_summary([r["alpha"] for r in fix_ok], [r["CL"] for r in fix_ok], [r["CM_y"] for r in fix_ok]),
            dpanel_free_filament=_slope_summary([r["alpha"] for r in fw_ok], [r["CL"] for r in fw_ok], [r["CM_y"] for r in fw_ok]),
        )
        for vk in ("vspaero_panel_wi1", "vspaero_panel_wi5", "vspaero_vlm_wi1", "vspaero_vlm_wi5"):
            if vk in c and c[vk].get("polar"):
                pol = c[vk]["polar"]
                c["slopes"][vk] = _slope_summary(
                    [float(p["AoA"]) for p in pol],
                    [float(p.get("CLtot", p.get("CLi", 0.0))) for p in pol],
                    [float(p.get("CMytot", p.get("CMiy", 0.0))) for p in pol],
                )
        print(f"Summary {name}: faces={c['dpanel_faces']} groups={c['dpanel_groups']} slopes={c['slopes']}", flush=True)

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
