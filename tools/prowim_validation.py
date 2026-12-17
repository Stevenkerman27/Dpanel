"""Reproducible validation against TU Delft TUD-PROWIM-CAMB wind-tunnel data.

Dataset:
    Sinnige, T., van Arnhem, N., Stokkermans, T. C. A., Eitelberg, G., Veldhuis, L. L. M.
    "Experimental dataset from wind tunnel campaigns with TUD-PROWIM-CAMB: a propeller-wing
    interaction model", 4TU.ResearchData, DOI: 10.4121/0b897fed-e6b2-4922-b2c1-58828be84da5.
    (Companion to Journal of Aircraft, Vol. 56, No. 1, 2019, doi: 10.2514/1.C034978.)

Compares DPanel (fixed wake 1-way & 2-way, and free-wake filament) against measured
external-balance system lift/drag polars for both conventional (inboard-mounted) and
wingtip-mounted tractor propeller configurations, plus wake-rake peak total-pressure jump.

Usage:
    C:/Users/zyx20/anaconda3/envs/myml/python.exe -m tools.prowim_validation \
        --device cuda --out verification/concept_sweep/prowim_validation.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import urllib.request
import zipfile

import numpy as np
import torch

from panel.actuator_disk import ActuatorDisk, evaluate_disk_field
from panel.automatic_wake import candidate_mesh
from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import FixedWakePolarSolver
from panel.p1_symmetry import mirror_faces
from tools.web.compute_devices import device_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = (
    "https://data.4tu.nl/file/0b897fed-e6b2-4922-b2c1-58828be84da5/"
    "7f14cc57-f7e5-4d4e-88ab-1bea095a28ae"
)
DATASET_DOI = "10.4121/0b897fed-e6b2-4922-b2c1-58828be84da5"
DEFAULT_DATA_DIR = REPO_ROOT / "runs" / "benchmarks" / "tud_prowim_camb"

# Model II geometry (Sinnige et al., J. Aircraft 2019, Sec. II & III.C)
CHORD = 0.240
PROP_DIAMETER = 0.237
HUB_DIAMETER = 0.070
PROP_X = -0.200  # ~0.83c upstream of wing LE
SEMI_SPAN_CONV = 0.748
PROP_Y_CONV = 0.444 * SEMI_SPAN_CONV  # 0.3321 m
SEMI_SPAN_TIP = 0.730
PROP_Y_TIP = SEMI_SPAN_TIP - 0.5 * HUB_DIAMETER  # 0.695 m (nacelle outer edge at y=s)

# TUD-PROWIM propeller isolated CT(J) & CP(J) (J=0.7 CT=0.123 from dataset header;
# consistent with Sinnige et al. 2019 Fig. 7 and zero-lift balance thrust checks).
PROWIM_CT_CURVE = (
    (0.60, 0.151),
    (0.70, 0.123),
    (0.80, 0.095),
    (0.90, 0.061),
    (1.00, 0.023),
    (1.06, 0.000),
)
PROWIM_CP_CURVE = (
    (0.60, 0.126),
    (0.70, 0.112),
    (0.80, 0.096),
    (0.90, 0.070),
    (1.00, 0.032),
    (1.06, 0.008),
)


def _ensure_dataset(data_dir: Path) -> Path:
    root = data_dir / "TUD-PROWIM-CAMB_DATA"
    if (root / "DATA" / "EXTERNAL_BALANCE").is_dir():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "TUD-PROWIM-CAMB_DATA.zip"
    if not zip_path.is_file():
        print(f"Downloading TUD-PROWIM-CAMB dataset ({DATASET_DOI})...", flush=True)
        req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    return root


def _parse_balance_file(path: Path) -> dict[str, list[dict]]:
    polars: dict[int, list[dict]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(",")
        if len(parts) == 12 and parts[0].strip().isdigit():
            pid = int(parts[0])
            polars.setdefault(pid, []).append(dict(
                aoa=float(parts[3]),
                vinf=float(parts[4]),
                n_hz=float(parts[8]),
                J=None if parts[9].strip() == "Inf" else float(parts[9]),
                CL=float(parts[10]),
                CD=float(parts[11]),
            ))
    named: dict[str, list[dict]] = {}
    for pid, rows in sorted(polars.items()):
        js = [r["J"] for r in rows if r["J"] is not None]
        label = "prop_off" if not js else f"J{round(float(np.mean(js)) * 10):02d}"
        named[label] = rows
    return named


def _interp_exp(rows: list[dict], alpha_deg: float) -> dict:
    aoas = np.array([r["aoa"] for r in rows], float)
    cls = np.array([r["CL"] for r in rows], float)
    cds = np.array([r["CD"] for r in rows], float)
    js = [r["J"] for r in rows if r["J"] is not None]
    return dict(
        alpha_deg=float(alpha_deg),
        J=None if not js else float(np.mean(js)),
        CL=float(np.interp(alpha_deg, aoas, cls)),
        CD=float(np.interp(alpha_deg, aoas, cds)),
    )


def _interp_table(table, j_val: float) -> float:
    js = [p[0] for p in table]
    vs = [p[1] for p in table]
    return float(np.interp(j_val, js, vs))


def _build_model_ii_wing(semi_span: float, *, chord_panels=8, span_panels=28,
                         wake_panels=1, wake_length=12.0):
    """Build Model II cambered rectangular wing (NACA 642A615 equivalent camber/thickness)."""
    # NACA 642A615 has t/c = 0.15 and alpha_L0 = -3.9 deg (CL(0) = 0.285 in experiment).
    # In inviscid P1 panel theory, camber=0.0332 matches CL(prop-off, alpha=0) = 0.285.
    wing = make_wing(
        chord_panels=chord_panels, span_panels=span_panels,
        span=2.0 * semi_span, chord=CHORD, thickness=0.15, camber=0.0332,
        wake_panels=wake_panels, wake_length=wake_length,
    )
    return candidate_mesh(
        wing.xyz, mirror_faces(wing.xyz, wing.faces),
        reference_area=wing.reference_area, reference_chord=wing.chord,
        reference_point=(0.25 * CHORD, 0.0, 0.0),
        wake_chords=wake_length, wake_panels=wake_panels, symmetry=True,
    )


def _make_prowim_disk(y_prop: float, J_val: float, *, coupling: str = "one_way",
                      spin: int = -1) -> ActuatorDisk:
    ct = _interp_table(PROWIM_CT_CURVE, J_val)
    cp = _interp_table(PROWIM_CP_CURVE, J_val)
    return ActuatorDisk(
        name=f"prowim_J{round(J_val * 10):02d}",
        center=(PROP_X, y_prop, 0.0),
        axis=(1.0, 0.0, 0.0),
        diameter=PROP_DIAMETER,
        hub_diameter=HUB_DIAMETER,
        CT=ct,
        CP=cp,
        J=J_val,
        spin=spin,  # -1 = inboard-up rotation (matching Sinnige et al. 2019 Fig. 24)
        mirror_spin="counter",
        loading="conway_elliptic",
        coupling=coupling,
        ct_curve=PROWIM_CT_CURVE,
        cp_curve=PROWIM_CP_CURVE,
    )


def _wake_rake_check(data_root: Path) -> dict:
    """Compare DPanel peak dCp0 at J=0.7 against TU Delft wake-rake total-pressure scan."""
    wr_path = data_root / "DATA" / "WAKE_RAKE" / "SecIIIC_Fig23a_CpTwake_ModelII_conventional_CL05_J07.txt"
    vals = []
    for line in wr_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(",")
        if len(parts) == 9 and parts[0][0].isdigit():
            try:
                cpt = float(parts[8])
                if math.isfinite(cpt):
                    vals.append(cpt)
            except ValueError:
                pass
    exp_max_dcpt = float(max(vals) - 1.0)
    disk = _make_prowim_disk(PROP_Y_CONV, 0.70, coupling="one_way")
    # Sample at wake-rake plane x = c + 1.5c = 2.5c = 0.60 m.
    rs = torch.linspace(0.0, 1.1 * disk.radius, 200, dtype=torch.float64)
    pts = torch.stack((
        torch.full_like(rs, 2.5 * CHORD),
        torch.full_like(rs, PROP_Y_CONV) + rs,
        torch.zeros_like(rs),
    ), dim=-1)
    _, dcp0 = evaluate_disk_field([disk], pts, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    dp_max_dcpt = float(dcp0.max().item())
    return dict(
        J=0.70, CT=0.123,
        exp_max_dCpT=exp_max_dcpt,
        dpanel_max_dCp0=dp_max_dcpt,
        rel_error_pct=100.0 * (dp_max_dcpt - exp_max_dcpt) / exp_max_dcpt,
    )


def run_validation(data_dir: Path, device: str = "cpu") -> dict:
    data_root = _ensure_dataset(data_dir)
    bal_dir = data_root / "DATA" / "EXTERNAL_BALANCE"
    exp_conv = _parse_balance_file(bal_dir / "SecIIIC_Fig24_CLCD_ModelII_conventional_ReD640k.txt")
    exp_tip = _parse_balance_file(bal_dir / "SecIIIC_Fig24_CLCD_ModelII_tipMounted_ReD640k.txt")

    alphas = [-4.0, 0.0, 2.0, 4.0, 6.0, 8.0]
    j_keys = ["J10", "J09", "J08", "J07"]

    results = {}
    for cfg_name, semi_span, y_prop, exp_data in (
        ("conventional", SEMI_SPAN_CONV, PROP_Y_CONV, exp_conv),
        ("tip_mounted", SEMI_SPAN_TIP, PROP_Y_TIP, exp_tip),
    ):
        print(f"[PROWIM] Solving {cfg_name} (s={semi_span} m, y_p={y_prop:.3f} m)...", flush=True)
        mesh = _build_model_ii_wing(semi_span, chord_panels=8, span_panels=28, wake_panels=1, wake_length=12.0)
        polar = FixedWakePolarSolver(mesh, symmetry=True, kutta="pressure",
                                     assembly_device=device, device=device)

        clean_rows = []
        for a in alphas:
            t0 = time.perf_counter()
            st = polar.solve(a, disks=())
            dt = time.perf_counter() - t0
            ex = _interp_exp(exp_data["prop_off"], a)
            clean_rows.append(dict(
                alpha_deg=a,
                exp_CL=ex["CL"], exp_CD=ex["CD"],
                dp_CL=float(st["CL"]), dp_CDp=float(st["CD_pressure"]),
                dp_CL_gamma=float(st["CL_gamma"]),
                seconds=float(dt),
            ))
        clean_by_a = {r["alpha_deg"]: r for r in clean_rows}

        powered = {}
        for j_key in j_keys:
            exp_rows = exp_data[j_key]
            j_mean = float(np.mean([r["J"] for r in exp_rows if r["J"] is not None]))
            disk_1w = _make_prowim_disk(y_prop, j_mean, coupling="one_way", spin=-1)
            disk_2w = _make_prowim_disk(y_prop, j_mean, coupling="two_way", spin=-1)
            rows_out = []
            for a in alphas:
                ex = _interp_exp(exp_rows, a)
                ex_off = clean_by_a[a]
                t1 = time.perf_counter()
                s1 = polar.solve(a, disks=[disk_1w])
                dt1 = time.perf_counter() - t1
                t2 = time.perf_counter()
                s2 = polar.solve(a, disks=[disk_2w])
                dt2 = time.perf_counter() - t2
                p1 = s1["propulsion"]
                p2 = s2["propulsion"]
                rows_out.append(dict(
                    alpha_deg=a,
                    J=j_mean,
                    exp_CL_sys=ex["CL"],
                    exp_CD_sys=ex["CD"],
                    exp_dCL_sys=ex["CL"] - ex_off["exp_CL"],
                    exp_dCD_sys=ex["CD"] - ex_off["exp_CD"],
                    dp_1w_CL_airframe=float(s1["CL"]),
                    dp_1w_CL_sys=float(p1["CL_total"]),
                    dp_1w_CL_sys_thrust_only=float(s1["CL"] + p1["CL_thrust"]),
                    dp_1w_dCL_sys=float(p1["CL_total"]) - ex_off["dp_CL"],
                    dp_1w_dCL_airframe=float(s1["CL"]) - ex_off["dp_CL"],
                    dp_1w_CD_airframe=float(s1["CD_pressure"]),
                    dp_1w_CD_sys=float(p1["CD_total"]),
                    dp_1w_dCD_sys=float(p1["CD_total"]) - ex_off["dp_CDp"],
                    dp_1w_seconds=float(dt1),
                    dp_2w_CL_airframe=float(s2["CL"]),
                    dp_2w_CL_sys=float(p2["CL_total"]),
                    dp_2w_dCL_sys=float(p2["CL_total"]) - ex_off["dp_CL"],
                    dp_2w_CD_sys=float(p2["CD_total"]),
                    dp_2w_dCD_sys=float(p2["CD_total"]) - ex_off["dp_CDp"],
                    dp_2w_CT_eff=float(p2["disks"][0]["CT"]),
                    dp_2w_J_eff=float(p2["disks"][0]["J_eff"]),
                    dp_2w_u_axial_in=float(p2["disks"][0]["u_axial_in"]),
                    dp_2w_iters=int(p2["coupling_iterations"]),
                    dp_2w_seconds=float(dt2),
                ))
            powered[j_key] = rows_out

        # Full free-wake filament sweep across all J in {0.9, 0.8, 0.7} and alpha in {-4, 0, 2, 4, 6, 8}.
        print(f"[PROWIM] Free-wake sweep {cfg_name}...", flush=True)
        mesh_fw = _build_model_ii_wing(semi_span, chord_panels=6, span_panels=18, wake_panels=6, wake_length=4.5)
        solve_dev = "cuda" if device == "cuda" else "cpu"
        clean_fw_rows = []
        for a in alphas:
            fw_c = solve_filament_free_wake(
                mesh_fw, float(a), iterations=20, relaxation=0.45,
                stop_at_engineering=True, intersection_guard=True,
                assembly_device=device, solve_device=solve_dev,
            )
            st_c = fw_c["state"]
            ex = _interp_exp(exp_data["prop_off"], a)
            clean_fw_rows.append(dict(
                alpha_deg=a,
                exp_CL=ex["CL"], exp_CD=ex["CD"],
                dp_CL=float(st_c["CL"]), dp_CDp=float(st_c["CD_pressure"]),
                dp_CL_gamma=float(st_c["CL_gamma"]),
                seconds=float(fw_c["seconds"]),
                converged=bool(fw_c["converged"]),
                status=fw_c["status"],
                iterations=int(fw_c["iterations"]),
            ))
        clean_fw_by_a = {r["alpha_deg"]: r for r in clean_fw_rows}

        powered_free = {}
        for j_key in j_keys:
            exp_rows = exp_data[j_key]
            j_mean = float(np.mean([r["J"] for r in exp_rows if r["J"] is not None]))
            disk_1w = _make_prowim_disk(y_prop, j_mean, coupling="one_way", spin=-1)
            disk_2w = _make_prowim_disk(y_prop, j_mean, coupling="two_way", spin=-1)
            fw_rows_out = []
            for a in alphas:
                ex = _interp_exp(exp_rows, a)
                ex_off = clean_fw_by_a[a]
                fw_1w = solve_filament_free_wake(
                    mesh_fw, float(a), iterations=20, relaxation=0.4,
                    stop_at_engineering=True, intersection_guard=True,
                    assembly_device=device, solve_device=solve_dev, disks=[disk_1w],
                )
                fw_2w = solve_filament_free_wake(
                    mesh_fw, float(a), iterations=20, relaxation=0.4,
                    stop_at_engineering=True, intersection_guard=True,
                    assembly_device=device, solve_device=solve_dev, disks=[disk_2w],
                )
                s1, s2 = fw_1w["state"], fw_2w["state"]
                p1, p2 = s1["propulsion"], s2["propulsion"]
                fw_rows_out.append(dict(
                    alpha_deg=a,
                    J=j_mean,
                    exp_CL_sys=ex["CL"],
                    exp_CD_sys=ex["CD"],
                    exp_dCL_sys=ex["CL"] - ex_off["exp_CL"],
                    exp_dCD_sys=ex["CD"] - ex_off["exp_CD"],
                    dp_1w_CL_airframe=float(s1["CL"]),
                    dp_1w_CL_sys=float(p1["CL_total"]),
                    dp_1w_dCL_sys=float(p1["CL_total"]) - ex_off["dp_CL"],
                    dp_1w_CD_airframe=float(s1["CD_pressure"]),
                    dp_1w_CD_sys=float(p1["CD_total"]),
                    dp_1w_dCD_sys=float(p1["CD_total"]) - ex_off["dp_CDp"],
                    dp_1w_seconds=float(fw_1w["seconds"]),
                    dp_1w_converged=bool(fw_1w["converged"]),
                    dp_1w_status=fw_1w["status"],
                    dp_1w_iters=int(fw_1w["iterations"]),
                    dp_2w_CL_airframe=float(s2["CL"]),
                    dp_2w_CL_sys=float(p2["CL_total"]),
                    dp_2w_dCL_sys=float(p2["CL_total"]) - ex_off["dp_CL"],
                    dp_2w_CD_sys=float(p2["CD_total"]),
                    dp_2w_dCD_sys=float(p2["CD_total"]) - ex_off["dp_CDp"],
                    dp_2w_CT_eff=float(p2["disks"][0]["CT"]),
                    dp_2w_J_eff=float(p2["disks"][0]["J_eff"]),
                    dp_2w_u_axial_in=float(p2["disks"][0]["u_axial_in"]),
                    dp_2w_coupling_iters=int(p2["coupling_iterations"]),
                    dp_2w_seconds=float(fw_2w["seconds"]),
                    dp_2w_converged=bool(fw_2w["converged"]),
                    dp_2w_status=fw_2w["status"],
                    dp_2w_iters=int(fw_2w["iterations"]),
                ))
            powered_free[j_key] = fw_rows_out

        fw_j8_a4 = next(r for r in powered_free["J08"] if r["alpha_deg"] == 4.0)
        fw_c_a4 = clean_fw_by_a[4.0]
        free_check = dict(
            alpha_deg=4.0, J=float(fw_j8_a4["J"]),
            clean_CL=float(fw_c_a4["dp_CL"]),
            clean_converged=bool(fw_c_a4["converged"]),
            one_way_CL_airframe=float(fw_j8_a4["dp_1w_CL_airframe"]),
            one_way_CL_sys=float(fw_j8_a4["dp_1w_CL_sys"]),
            one_way_dCL_sys=float(fw_j8_a4["dp_1w_dCL_sys"]),
            one_way_converged=bool(fw_j8_a4["dp_1w_converged"]),
            one_way_status=fw_j8_a4["dp_1w_status"],
            two_way_CL_airframe=float(fw_j8_a4["dp_2w_CL_airframe"]),
            two_way_CL_sys=float(fw_j8_a4["dp_2w_CL_sys"]),
            two_way_dCL_sys=float(fw_j8_a4["dp_2w_dCL_sys"]),
            two_way_CT_eff=float(fw_j8_a4["dp_2w_CT_eff"]),
            two_way_converged=bool(fw_j8_a4["dp_2w_converged"]),
            two_way_status=fw_j8_a4["dp_2w_status"],
        )

        results[cfg_name] = dict(
            semi_span=semi_span,
            prop_y=y_prop,
            panels_fixed=len(mesh.faces),
            panels_free=len(mesh_fw.faces),
            prop_off=clean_rows,
            powered=powered,
            prop_off_free=clean_fw_rows,
            powered_free=powered_free,
            free_wake_J08_a4=free_check,
        )

    wake_rake = _wake_rake_check(data_root)

    # Concise quantitative error metrics across J in {0.9, 0.8, 0.7} and alpha in {0, 4, 8}.
    summary = {}
    for cfg_name in ("conventional", "tip_mounted"):
        dcl_err_1w, dcl_err_2w, dcd_err_1w, cl_sys_err_1w = [], [], [], []
        for jk in ("J09", "J08", "J07"):
            for r in results[cfg_name]["powered"][jk]:
                if r["alpha_deg"] in (0.0, 4.0, 8.0):
                    dcl_err_1w.append(abs(r["dp_1w_dCL_sys"] - r["exp_dCL_sys"]))
                    dcl_err_2w.append(abs(r["dp_2w_dCL_sys"] - r["exp_dCL_sys"]))
                    dcd_err_1w.append(abs(r["dp_1w_dCD_sys"] - r["exp_dCD_sys"]))
                    cl_sys_err_1w.append(abs(r["dp_1w_CL_sys"] - r["exp_CL_sys"]))
        # Highlight J=0.7 at alpha=4 deg
        r_j07_a4 = next(r for r in results[cfg_name]["powered"]["J07"] if r["alpha_deg"] == 4.0)
        fw_dcl_1w, fw_dcl_2w, fw_dcd_1w, fw_dcd_2w = [], [], [], []
        fw_conv, fw_tot = 0, 0
        for jk in ("J09", "J08", "J07"):
            for r in results[cfg_name]["powered_free"][jk]:
                fw_tot += 2
                fw_conv += int(r["dp_1w_converged"]) + int(r["dp_2w_converged"])
                if r["alpha_deg"] in (0.0, 4.0, 8.0):
                    fw_dcl_1w.append(abs(r["dp_1w_dCL_sys"] - r["exp_dCL_sys"]))
                    fw_dcl_2w.append(abs(r["dp_2w_dCL_sys"] - r["exp_dCL_sys"]))
                    fw_dcd_1w.append(abs(r["dp_1w_dCD_sys"] - r["exp_dCD_sys"]))
                    fw_dcd_2w.append(abs(r["dp_2w_dCD_sys"] - r["exp_dCD_sys"]))
        summary[cfg_name] = dict(
            mae_dCL_sys_1way=float(np.mean(dcl_err_1w)),
            mae_dCL_sys_2way=float(np.mean(dcl_err_2w)),
            mae_dCD_sys_1way=float(np.mean(dcd_err_1w)),
            mae_CL_sys_1way=float(np.mean(cl_sys_err_1w)),
            mae_fw_dCL_sys_1way=float(np.mean(fw_dcl_1w)),
            mae_fw_dCL_sys_2way=float(np.mean(fw_dcl_2w)),
            mae_fw_dCD_sys_1way=float(np.mean(fw_dcd_1w)),
            mae_fw_dCD_sys_2way=float(np.mean(fw_dcd_2w)),
            free_converged_count=int(fw_conv),
            free_total_count=int(fw_tot),
            J07_alpha4=dict(
                exp_CL_sys=r_j07_a4["exp_CL_sys"],
                dp_1w_CL_sys=r_j07_a4["dp_1w_CL_sys"],
                dp_2w_CL_sys=r_j07_a4["dp_2w_CL_sys"],
                exp_dCL_sys=r_j07_a4["exp_dCL_sys"],
                dp_1w_dCL_sys=r_j07_a4["dp_1w_dCL_sys"],
                dp_2w_dCL_sys=r_j07_a4["dp_2w_dCL_sys"],
                exp_dCD_sys=r_j07_a4["exp_dCD_sys"],
                dp_1w_dCD_sys=r_j07_a4["dp_1w_dCD_sys"],
                dp_2w_dCD_sys=r_j07_a4["dp_2w_dCD_sys"],
            ),
        )

    # Tip-mounted vs conventional drag benefit at alpha=8 deg, J=0.7 (high lift, strong tip vortex).
    r_conv_8 = next(r for r in results["conventional"]["powered"]["J07"] if r["alpha_deg"] == 8.0)
    r_tip_8 = next(r for r in results["tip_mounted"]["powered"]["J07"] if r["alpha_deg"] == 8.0)
    summary["tip_vs_conventional_J07_a8"] = dict(
        exp_dCD_benefit_tip_minus_conv=r_tip_8["exp_CD_sys"] - r_conv_8["exp_CD_sys"],
        dpanel_dCD_airframe_tip_minus_conv=r_tip_8["dp_1w_CD_airframe"] - r_conv_8["dp_1w_CD_airframe"],
        dpanel_dCD_sys_tip_minus_conv=r_tip_8["dp_1w_CD_sys"] - r_conv_8["dp_1w_CD_sys"],
    )

    return dict(
        schema="dpanel.prowim_validation.v1",
        **device_metadata(device),
        dataset=dict(
            name="TUD-PROWIM-CAMB (Model II, Re_D=640,000)",
            doi=DATASET_DOI,
            paper="Sinnige et al., Journal of Aircraft, Vol. 56, No. 1, 2019 (doi:10.2514/1.C034978)",
        ),
        wake_rake_J07=wake_rake,
        configurations=results,
        summary=summary,
    )


def main():
    parser = argparse.ArgumentParser(description="Validate DPanel actuator disk against TU Delft TUD-PROWIM-CAMB")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "verification/concept_sweep/prowim_validation.json")
    args = parser.parse_args()
    data = run_validation(args.data_dir, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Saved:", args.out)
    print("Wake-rake J=0.7:", json.dumps(data["wake_rake_J07"], indent=2))
    print("Summary:", json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
