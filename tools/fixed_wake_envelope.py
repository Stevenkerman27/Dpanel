"""P2-1 fixed-wake engineering accuracy envelope & compressibility alignment.

Aligns the production P1 Galerkin fixed-wake solver (with 3D Gothert /
Prandtl-Glauert subsonic compressibility) against three public references and
quantifies mesh-tier drag convergence (`screen` / `design` / `check`):

1. Chao & van Dam (2006) Euler tapered wing (M = 0.25, alpha = 4 deg).
2. Schirra & Watmuff (2013) Euler single & stacked wings (M = 0.20, alpha = 4 deg).
3. OpenVSP / VSPAERO thick-panel subsonic sweep (M in {0.0, 0.3, 0.5},
   alpha in {0, 2, 4, 6} deg) on matched NACA 0012 rectangular, elliptic, and
   30-deg swept wings.
4. Mesh-tier drag convergence (`screen` / `design` / `check`) on `taper10` and
   `crm`, quantifying why fixed-wake induced drag should use Trefftz `CDi`
   while surface `CD_pressure` requires `design`/`check` resolution.

Usage:
    python -m tools.fixed_wake_envelope \
        --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64 \
        --device cuda \
        --out verification/concept_sweep/fixed_wake_envelope.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
import torch

from panel.compressibility import fixed_wake_drag_guidance, validate_mach
from panel.loft_mesh import PRESETS
from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import FixedWakePolarSolver, combine_wings, solve_multi
from panel.trefftz_energy_exact import exact_trefftz_piecewise_linear
from tools.concept_sweep import tapered_wing
from tools.design_library import design_mesh
from tools.euler_span_efficiency import ideal_parallel_drag, planform
from tools.euler_tapered_wing import baseline_mesh
from tools.web.compute_devices import device_metadata

ROOT = Path(__file__).resolve().parents[1]
EULER_TAPER_REF = ROOT / "benchmarks" / "euler_tapered_wing" / "reference.json"
EULER_EFF_REF = ROOT / "benchmarks" / "euler_span_efficiency" / "reference.json"
B3_CASE_FILE = ROOT / "verification" / "vspaero_bench" / "b3_cases.json"


def _trefftz_sum(state: dict, reference_area: float) -> float:
    return float(
        sum(
            exact_trefftz_piecewise_linear(
                g["gamma_y"], [0.0, *g["gamma"], 0.0], U=1.0, density=1.0, reference_area=reference_area
            )["CDi_ideal"]
            for g in state["group_results"]
        )
    )


def run_euler_tapered(device: str) -> dict:
    """Chao & van Dam (2006) Euler tapered wing at M = 0.25, alpha = 4 deg."""
    ref = json.loads(EULER_TAPER_REF.read_text(encoding="utf-8"))
    mach_ref = float(ref["mach"])
    alpha = float(ref["alpha_deg"])
    rows = []
    for nc, ns in ref["grids"]:
        mesh = baseline_mesh(ref, nc, ns)
        for mach in (0.0, mach_ref):
            t0 = time.perf_counter()
            state = solve_multi(mesh, alpha, kutta="pressure", assembly_device=device, mach=mach)
            dt = time.perf_counter() - t0
            cdi = ideal_parallel_drag(state["group_results"], [0.0], mesh.reference_area)
            measured = dict(
                surface_CL=float(state["CL"]),
                surface_CD=float(state["CD_pressure"]),
                circulation_CDi=float(cdi),
            )
            rel_err = {k: float(v / ref[k] - 1.0) for k, v in measured.items()}
            rows.append(
                dict(
                    nc=nc,
                    ns=ns,
                    faces=len(mesh.faces),
                    mach=mach,
                    beta=float(state["beta"]),
                    compressibility=state["compressibility"],
                    seconds=dt,
                    CL_gamma=float(state["CL_gamma"]),
                    **measured,
                    relative_error=rel_err,
                    relative_to_wake_CDi=float(cdi / ref["wake_CDi"] - 1.0),
                    success=bool(state["nonlinear"]["success"]),
                )
            )
    finest_m0 = [r for r in rows if r["mach"] == 0.0][-1]
    finest_mc = [r for r in rows if r["mach"] == mach_ref][-1]
    print(
        f"[Euler Chao&vanDam 12x40] M=0: CL={finest_m0['surface_CL']:.4f} ({finest_m0['relative_error']['surface_CL']:+.2%}), "
        f"CDi={finest_m0['circulation_CDi']:.5f} ({finest_m0['relative_error']['circulation_CDi']:+.2%}) | "
        f"M={mach_ref}: CL={finest_mc['surface_CL']:.4f} ({finest_mc['relative_error']['surface_CL']:+.2%}), "
        f"CDi={finest_mc['circulation_CDi']:.5f} ({finest_mc['relative_error']['circulation_CDi']:+.2%}), "
        f"CDp={finest_mc['surface_CD']:.5f} ({finest_mc['relative_error']['surface_CD']:+.2%})",
        flush=True,
    )
    return dict(
        reference=dict(
            source=ref["source"],
            doi=ref["doi"],
            mach=mach_ref,
            alpha_deg=alpha,
            surface_CL=ref["surface_CL"],
            surface_CD=ref["surface_CD"],
            wake_CDi=ref["wake_CDi"],
            circulation_CDi=ref["circulation_CDi"],
        ),
        rows=rows,
        finest_incompressible=finest_m0,
        finest_compressible=finest_mc,
    )


def run_euler_span_efficiency(device: str) -> dict:
    """Schirra & Watmuff (2013) Euler single & stacked wings at M = 0.20, alpha = 4 deg."""
    ref = json.loads(EULER_EFF_REF.read_text(encoding="utf-8"))
    mach_ref = float(ref["mach"])
    alpha = float(ref["alpha_deg"])
    nc, ns = ref["grids_chord_span"][-1]  # finest (8, 32)
    rows = []
    for case, ref_e in ref["e_farfield"].items():
        mesh, heights, mesh_area = planform(ref, case, nc, ns)
        by_mach = {}
        for mach in (0.0, mach_ref):
            t0 = time.perf_counter()
            state = solve_multi(mesh, alpha, kutta="pressure", assembly_device=device, mach=mach)
            dt = time.perf_counter() - t0
            cdi = ideal_parallel_drag(state["group_results"], heights, mesh.reference_area)
            e_val = float(state["CL_gamma"] ** 2 * mesh.reference_area / (math.pi * ref["span_m"] ** 2 * cdi))
            by_mach[mach] = dict(
                CL=float(state["CL"]),
                CL_gamma=float(state["CL_gamma"]),
                CDi=float(cdi),
                CD_pressure=float(state["CD_pressure"]),
                e=e_val,
                e_relative_error=float(e_val / ref_e - 1.0),
                seconds=dt,
                success=bool(state["nonlinear"]["success"]),
            )
        invariance = abs(by_mach[mach_ref]["e"] - by_mach[0.0]["e"])
        row = dict(
            case=case,
            nc=nc,
            ns=ns,
            faces=len(mesh.faces),
            reference_e=float(ref_e),
            e_mach_invariance=float(invariance),
            incompressible=by_mach[0.0],
            compressible=by_mach[mach_ref],
        )
        rows.append(row)
        print(
            f"[Euler Schirra&Watmuff {case:15s}] ref_e={ref_e:.3f} | "
            f"M={mach_ref}: e={by_mach[mach_ref]['e']:.4f} ({by_mach[mach_ref]['e_relative_error']:+.2%}), "
            f"|de(M)|={invariance:.2e}",
            flush=True,
        )
    return dict(
        reference=dict(source=ref["source"], mach=mach_ref, alpha_deg=alpha, e_farfield=ref["e_farfield"]),
        grid=[nc, ns],
        rows=rows,
    )


def _swept30_sym_spec() -> dict:
    """Symmetric NACA 0012 AR=4 30-deg swept untapered wing (matched DPanel & VSPAERO)."""
    le_tip = 2.0 * math.tan(math.radians(30.0))
    return dict(
        name="swept30_sym",
        kind="swept30_sym",
        sref=4.0,
        cref=1.0,
        half_span=2.0,
        symmetry=1,
        moment_reference=[0.25, 0.0, 0.0],
        stations=[
            dict(y=0.0, chord=1.0, le_x=0.0, twist_deg=0.0, thickness=0.12),
            dict(y=2.0, chord=1.0, le_x=le_tip, twist_deg=0.0, thickness=0.12),
        ],
    )


def _dpanel_vsp_mesh(name: str, spec: dict):
    from tools.vspaero_bench import b3_dpanel

    if name == "rect":
        wing = make_wing(
            chord_panels=12,
            span_panels=24,
            thickness=0.12,
            camber=0.0,
            span=4.0,
            chord=1.0,
            wake_panels=4,
            wake_length=20.0,
        )
        wing = replace(wing, reference_point=np.asarray(spec["moment_reference"], float))
    elif name == "swept30_sym":
        wing = make_wing(
            chord_panels=12,
            span_panels=24,
            thickness=0.12,
            camber=0.0,
            span=4.0,
            chord=1.0,
            wake_panels=4,
            wake_length=20.0,
        )
        tan30 = math.tan(math.radians(30.0))
        xyz = wing.xyz.copy()
        xyz[:, 0] += tan30 * np.abs(xyz[:, 1])
        wxyz = wing.wake_xyz.copy()
        wxyz[:, 0] += tan30 * np.abs(wxyz[:, 1])
        wing = replace(
            wing,
            xyz=xyz,
            wake_xyz=wxyz,
            reference_point=np.asarray(spec["moment_reference"], float),
        )
    else:
        spec_local = dict(spec, surface=str(ROOT / spec["surface"])) if "surface" in spec else spec
        wing = b3_dpanel._wing(spec_local)
    mesh = combine_wings(
        [wing],
        reference_area=float(spec["sref"]),
        reference_chord=float(spec["cref"]),
        reference_point=tuple(float(v) for v in spec["moment_reference"]),
    )
    return mesh, wing


def _run_vspaero_mach(vsp, exe: Path, name: str, spec: dict, alphas: list[float], machs: list[float], workdir: Path) -> dict:
    """Build fine thick-panel geometry once in OpenVSP and run VSPAERO across Machs."""
    from tools.vspaero_bench import b3_vspaero
    from vspapi.config import SweepConfig
    from vspapi.mesh import measure, read_vspgeom
    from vspapi.results import read_polar

    geom_dir = workdir / f"{name}_geom"
    geom_dir.mkdir(parents=True, exist_ok=True)
    vsp.ClearVSPModel()
    vsp.SetSetName(int(getattr(vsp, "SET_FIRST_USER", 3)), "wing")
    base = dict(spec, name=name, alphas_deg=list(alphas))
    b3_vspaero._geometry.symmetry = int(base["symmetry"])
    b3_vspaero._build_wing(vsp, base, "fine")
    vsp.Update()
    vsp.WriteVSPFile(str(geom_dir / f"{name}.vsp3"), int(getattr(vsp, "SET_ALL", 0)))
    geom_path = Path(b3_vspaero._geometry(vsp, "panel"))
    geom_bytes = geom_path.read_bytes()
    vkey_path = geom_path.with_suffix(".vkey")
    vkey_bytes = vkey_path.read_bytes() if vkey_path.is_file() else None
    mesh_info = measure(read_vspgeom(geom_path))

    ref = [float(v) for v in spec["moment_reference"]]
    results_by_mach = {}
    for mach in machs:
        tag = f"M{int(round(mach * 100)):02d}"
        run_dir = workdir / f"{name}_{tag}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / f"{name}.vspgeom").write_bytes(geom_bytes)
        if vkey_bytes is not None:
            (run_dir / f"{name}.vkey").write_bytes(vkey_bytes)
        cfg = SweepConfig(
            sref=float(spec["sref"]),
            cref=float(spec["cref"]),
            bref=float(2.0 * spec["half_span"]),
            x_cg=ref[0],
            y_cg=ref[1],
            z_cg=ref[2],
            mach=float(mach),
            alpha=list(alphas),
            beta=0.0,
            symmetry=int(spec["symmetry"]),
            wake_iters=1,
            wake_nodes=16,
            wake_relax=1.0,
            tecplot=0,
        )
        cfg.write(run_dir / f"{name}.vspaero")
        t0 = time.perf_counter()
        proc = subprocess.run([str(exe), "-omp", "4", name], cwd=run_dir, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        polar_path = run_dir / f"{name}.polar"
        if proc.returncode != 0 or not polar_path.exists():
            raise RuntimeError(f"VSPAERO failed for {name} M={mach}: rc={proc.returncode}\n{proc.stdout[-800:]}")
        polar = read_polar(polar_path)
        if [float(r["AoA"]) for r in polar] != [float(a) for a in alphas]:
            raise RuntimeError(f"Incomplete VSPAERO polar for {name} M={mach}")
        results_by_mach[mach] = dict(
            seconds=dt,
            polar=[
                dict(
                    alpha_deg=float(r["AoA"]),
                    CLwtot=float(r["CLwtot"]),
                    CLi=float(r["CLi"]),
                    CDiw=float(r["CDiw"]),
                    CDi_surf=float(r["CDi"]),
                    CMiy=float(r["CMiy"]),
                )
                for r in polar
            ],
        )
    return dict(mesh=mesh_info, by_mach=results_by_mach)


def run_vspaero_alignment(vsp_root: Path, device: str, work_root: Path) -> dict:
    """Align DPanel (3D Gothert) with OpenVSP / VSPAERO thick-panel at M in {0.0, 0.3, 0.5}."""
    exe = vsp_root.resolve() / "vspaero.exe"
    if not exe.is_file():
        raise FileNotFoundError(f"VSPAERO executable not found: {exe}")
    for pkg in ("openvsp", "openvsp_config", "degen_geom", "utilities"):
        p = str(vsp_root.resolve() / "python" / pkg)
        if p not in sys.path:
            sys.path.insert(0, p)
    import openvsp

    manifest = json.loads(B3_CASE_FILE.read_text(encoding="utf-8"))
    alphas = [0.0, 2.0, 4.0, 6.0]
    machs = [0.0, 0.3, 0.5]
    specs = {
        "rect": manifest["cases"]["rect"],
        "elliptic": manifest["cases"]["elliptic"],
        "swept30_sym": _swept30_sym_spec(),
    }
    workdir = work_root / f"vsp_env_{uuid4().hex[:8]}"
    workdir.mkdir(parents=True, exist_ok=True)
    cases_out = {}
    for name, spec in specs.items():
        mesh, _ = _dpanel_vsp_mesh(name, spec)
        area_scale = float(mesh.reference_area / spec["sref"])
        vsp_data = _run_vspaero_mach(openvsp, exe, name, spec, alphas, machs, workdir)
        mach_rows = []
        for mach in machs:
            t0 = time.perf_counter()
            solver = FixedWakePolarSolver(mesh, kutta="pressure", assembly_device=device, mach=mach)
            dp_polar = []
            for a in alphas:
                ta0 = time.perf_counter()
                st = solver.solve(a)
                ta_dt = time.perf_counter() - ta0
                cdi = _trefftz_sum(st, float(spec["sref"]))
                dp_polar.append(
                    dict(
                        alpha_deg=a,
                        CL=float(st["CL"]) * area_scale,
                        CL_gamma=float(st["CL_gamma"]) * area_scale,
                        CDi=float(cdi),
                        CD_pressure=float(st["CD_pressure"]) * area_scale,
                        CM_y=float(st["CM_y"]) * area_scale,
                        seconds=float(ta_dt),
                    )
                )
            dp_dt = time.perf_counter() - t0
            dp_free_polar = []
            dp_free_dt = None
            if name in ("rect", "swept30_sym"):
                tf0 = time.perf_counter()
                for a in alphas:
                    fres = solve_filament_free_wake(
                        mesh, float(a), mach=mach, iterations=20, relaxation=0.5,
                        stop_at_engineering=True, intersection_guard=True,
                        assembly_device=device,
                    )
                    fst = fres["state"]
                    dp_free_polar.append(
                        dict(
                            alpha_deg=a,
                            CL=float(fst["CL"]) * area_scale,
                            CL_gamma=float(fst["CL_gamma"]) * area_scale,
                            CD_pressure=float(fst["CD_pressure"]) * area_scale,
                            CM_y=float(fst["CM_y"]) * area_scale,
                            seconds=float(fres["seconds"]),
                            converged=bool(fres["converged"]),
                            iterations=int(fres["iterations"]),
                        )
                    )
                dp_free_dt = float(time.perf_counter() - tf0)
            vsp_polar = vsp_data["by_mach"][mach]["polar"]
            dp_slope = float(np.polyfit(alphas, [r["CL"] for r in dp_polar], 1)[0])
            vsp_slope = float(np.polyfit(alphas, [r["CLwtot"] for r in vsp_polar], 1)[0])
            idx4 = alphas.index(4.0)
            dp4, vsp4 = dp_polar[idx4], vsp_polar[idx4]
            ar = (2.0 * float(spec["half_span"])) ** 2 / float(spec["sref"])
            e_dp4 = float(dp4["CL_gamma"] ** 2 / (math.pi * ar * dp4["CDi"]))
            e_vsp4 = float(vsp4["CLwtot"] ** 2 / (math.pi * ar * vsp4["CDiw"]))
            row = dict(
                mach=mach,
                beta=validate_mach(mach)[1],
                dpanel_seconds=dp_dt,
                vspaero_seconds=vsp_data["by_mach"][mach]["seconds"],
                dpanel_slope_per_deg=dp_slope,
                vspaero_slope_per_deg=vsp_slope,
                slope_rel_diff=float(dp_slope / vsp_slope - 1.0),
                alpha4_dpanel=dp4,
                alpha4_vspaero=vsp4,
                alpha4_e_dpanel=e_dp4,
                alpha4_e_vspaero=e_vsp4,
                alpha4_CL_rel_diff=float(dp4["CL"] / vsp4["CLwtot"] - 1.0),
                alpha4_CDi_rel_diff=float(dp4["CDi"] / vsp4["CDiw"] - 1.0),
                alpha4_CM_y_diff=float(dp4["CM_y"] - vsp4["CMiy"]),
                dpanel_polar=dp_polar,
                dpanel_free_polar=dp_free_polar or None,
                dpanel_free_seconds=dp_free_dt,
                vspaero_polar=vsp_polar,
            )
            mach_rows.append(row)
            print(
                f"[VSPAERO {name:11s} M={mach:.1f}] slope_diff={row['slope_rel_diff']:+.2%}, "
                f"CL(4)={dp4['CL']:.4f} vs {vsp4['CLwtot']:.4f} ({row['alpha4_CL_rel_diff']:+.2%}), "
                f"CDi(4)={dp4['CDi']:.5f} vs {vsp4['CDiw']:.5f} ({row['alpha4_CDi_rel_diff']:+.2%}, e={e_dp4:.3f}/{e_vsp4:.3f}), "
                f"dCM={row['alpha4_CM_y_diff']:+.4f}",
                flush=True,
            )
        # Compressibility gain relative to M=0
        slope0_dp = mach_rows[0]["dpanel_slope_per_deg"]
        slope0_vsp = mach_rows[0]["vspaero_slope_per_deg"]
        for row in mach_rows:
            row["dpanel_mach_gain"] = float(row["dpanel_slope_per_deg"] / slope0_dp)
            row["vspaero_mach_gain"] = float(row["vspaero_slope_per_deg"] / slope0_vsp)
            row["mach_gain_rel_diff"] = float(row["dpanel_mach_gain"] / row["vspaero_mach_gain"] - 1.0)
        cases_out[name] = dict(
            sref=float(spec["sref"]),
            cref=float(spec["cref"]),
            dpanel_faces=len(mesh.faces),
            vspaero_panels=vsp_data["mesh"]["panels"],
            mach_rows=mach_rows,
        )
    return dict(
        openvsp_version=openvsp.GetVSPVersion(),
        alphas_deg=alphas,
        machs=machs,
        vspaero_mode="panel",
        wake_iters=1,
        cases=cases_out,
    )


def run_mesh_tier_drag_convergence(device: str) -> dict:
    """Compare Trefftz CDi vs surface CD_pressure across screen/design/check tiers."""
    alpha = 4.0
    tiers = ("screen", "design", "check")
    configs = {}
    for name in ("taper10", "crm"):
        rows = []
        for tier in tiers:
            if name == "taper10":
                mesh = tapered_wing(PRESETS[tier])
                mach = 0.0
            else:
                mesh = design_mesh("crm", config=tier, wake_panels=1)
                mach = 0.0
            t0 = time.perf_counter()
            state = solve_multi(mesh, alpha, kutta="pressure", symmetry=True, assembly_device=device, mach=mach)
            dt = time.perf_counter() - t0
            cdi = _trefftz_sum(state, float(mesh.reference_area))
            rows.append(
                dict(
                    tier=tier,
                    panels=len(mesh.faces),
                    sheets=len(mesh.groups),
                    seconds=dt,
                    CL=float(state["CL"]),
                    CL_gamma=float(state["CL_gamma"]),
                    CDi=float(cdi),
                    CD_pressure=float(state["CD_pressure"]),
                    CM_y=float(state["CM_y"]),
                    drag_guidance=fixed_wake_drag_guidance(panels=len(mesh.faces), tier=tier),
                    success=bool(state["nonlinear"]["success"]),
                )
            )
        ref = rows[-1]  # check tier
        for row in rows:
            row["CL_rel_vs_check"] = float(row["CL"] / ref["CL"] - 1.0)
            row["CDi_rel_vs_check"] = float(row["CDi"] / ref["CDi"] - 1.0)
            row["CD_pressure_rel_vs_check"] = float(row["CD_pressure"] / ref["CD_pressure"] - 1.0)
            row["CD_pressure_minus_CDi_counts"] = float((row["CD_pressure"] - row["CDi"]) * 1e4)
            print(
                f"[Tier {name:7s} {row['tier']:6s} ({row['panels']:4d}f)] "
                f"CL={row['CL']:.4f} ({row['CL_rel_vs_check']:+.2%}), "
                f"CDi={row['CDi']:.5f} ({row['CDi_rel_vs_check']:+.2%}), "
                f"CDp={row['CD_pressure']:.5f} ({row['CD_pressure_rel_vs_check']:+.2%})",
                flush=True,
            )
        configs[name] = rows
    return dict(alpha_deg=alpha, tiers=list(tiers), configs=configs)


def build_envelope_summary(euler_taper: dict, euler_eff: dict, vsp: dict | None, tiers: dict) -> dict:
    """Assemble concise quantitative engineering accuracy envelope."""
    et_c = euler_taper["finest_compressible"]
    et_0 = euler_taper["finest_incompressible"]
    eff_errs = [abs(r["compressible"]["e_relative_error"]) for r in euler_eff["rows"]]
    eff_inv = max(r["e_mach_invariance"] for r in euler_eff["rows"])

    summary = dict(
        valid_regime=dict(
            flow_model="Inviscid subsonic attached potential flow (P1 Galerkin + pressure Kutta + 3D Gothert compressibility)",
            mach_range=[0.0, 0.7],
            alpha_linear_attached_deg=[-8.0, 8.0],
            exclusions="Transonic shocks (M > 0.7), viscous boundary-layer/profile drag, flow separation & stall.",
        ),
        euler_tapered_M025=dict(
            incompressible_CL_err=et_0["relative_error"]["surface_CL"],
            compressible_CL_err=et_c["relative_error"]["surface_CL"],
            incompressible_CDi_err=et_0["relative_error"]["circulation_CDi"],
            compressible_CDi_err=et_c["relative_error"]["circulation_CDi"],
            compressible_CD_pressure_err=et_c["relative_error"]["surface_CD"],
        ),
        euler_span_efficiency_M020=dict(
            max_abs_e_rel_error=float(max(eff_errs)),
            max_e_mach_invariance=float(eff_inv),
        ),
        mesh_tier_drag_convergence={
            name: {
                row["tier"]: dict(
                    panels=row["panels"],
                    CL_rel_vs_check=row["CL_rel_vs_check"],
                    CDi_rel_vs_check=row["CDi_rel_vs_check"],
                    CD_pressure_rel_vs_check=row["CD_pressure_rel_vs_check"],
                )
                for row in rows
            }
            for name, rows in tiers["configs"].items()
        },
        drag_guidance=fixed_wake_drag_guidance(panels=None, tier=None)["summary"],
    )
    if vsp is not None:
        all_rows = [r for c in vsp["cases"].values() for r in c["mach_rows"]]
        rs_rows = [r for k, c in vsp["cases"].items() if k != "elliptic" for r in c["mach_rows"]]
        ell_rows = vsp["cases"].get("elliptic", {}).get("mach_rows", [])
        summary["vspaero_subsonic_M00_to_M05"] = dict(
            max_abs_slope_rel_diff=float(max(abs(r["slope_rel_diff"]) for r in all_rows)),
            max_abs_CL4_rel_diff=float(max(abs(r["alpha4_CL_rel_diff"]) for r in all_rows)),
            max_abs_CDi4_rel_diff_rect_swept=float(max(abs(r["alpha4_CDi_rel_diff"]) for r in rs_rows)),
            elliptic_e_dpanel=[float(r["alpha4_e_dpanel"]) for r in ell_rows],
            elliptic_e_vspaero=[float(r["alpha4_e_vspaero"]) for r in ell_rows],
            max_abs_mach_gain_rel_diff=float(max(abs(r["mach_gain_rel_diff"]) for r in all_rows)),
            max_abs_CM4_diff=float(max(abs(r["alpha4_CM_y_diff"]) for r in all_rows)),
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vsp-root", type=Path, default=None, help="OpenVSP root containing vspaero.exe and python/")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "verification/concept_sweep/fixed_wake_envelope.json")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs/scratch/fixed_wake_envelope_vsp")
    args = parser.parse_args(argv)

    torch.set_num_threads(4)
    t_start = time.perf_counter()
    euler_taper = run_euler_tapered(args.device)
    euler_eff = run_euler_span_efficiency(args.device)
    vsp_report = run_vspaero_alignment(args.vsp_root, args.device, args.work_dir) if args.vsp_root else None
    tiers = run_mesh_tier_drag_convergence(args.device)

    report = dict(
        schema="dpanel.p2_1.fixed_wake_envelope.v1",
        **device_metadata(args.device),
        torch=str(torch.__version__),
        total_seconds=float(time.perf_counter() - t_start),
        envelope_summary=build_envelope_summary(euler_taper, euler_eff, vsp_report, tiers),
        euler_tapered_wing=euler_taper,
        euler_span_efficiency=euler_eff,
        vspaero_subsonic=vsp_report,
        mesh_tier_drag=tiers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} in {report['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
