"""Fast unit tests (< 3 s) for the STAR-CCM+ 100-snapshot S-A RANS pipeline."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SA_DIR = REPO_ROOT / "S-A RANS"
MANIFEST_JSON = SA_DIR / "manifest_100_cases.json"
MANIFEST_CSV = SA_DIR / "manifest_100_cases.csv"


def _load_sa_module(name: str, filename: str):
    path = SA_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST_JSON.is_file(), f"Missing manifest: {MANIFEST_JSON}"
    return json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))


def test_manifest_counts_and_zero_leakage_split(manifest: dict) -> None:
    assert manifest["schema"] == "dpanel.sa_rans_campaign.v2"
    assert manifest["doe_method"] == "conditional_maxpro_subcritical_v1"
    assert manifest["target_yplus"] == pytest.approx(1.0)
    assert manifest["prism_stretch"] == pytest.approx(1.30)
    assert manifest["wake_spread_angle_deg"] == pytest.approx(5.0)
    assert manifest["max_volume_cells"] == 3_000_000
    assert manifest["pure_airframe"] is True
    assert manifest["half_model"] is True
    assert manifest["symmetry"] is True
    assert manifest["symmetry_factor"] == 2.0

    geoms = manifest["geometries"]
    cases = manifest["cases"]
    assert len(geoms) == 25
    assert len(cases) == 100

    geom_ids = [g["geom_id"] for g in geoms]
    assert len(set(geom_ids)) == 25
    case_ids = [c["case_id"] for c in cases]
    assert len(set(case_ids)) == 100

    # All 10 multi-component families represented
    fams = {g["actual_family"] for g in geoms}
    assert len(fams) == 10

    # Gap-filling coverage assertions vs D0 voids
    assert sum(1 for c in cases if c["mach"] >= 0.50) >= 28
    assert sum(1 for c in cases if math.log10(c["reynolds"]) <= 6.25) >= 20
    assert sum(1 for g in geoms if g["doe_descriptors"]["ar"] > 5.0) >= 12
    assert all(g["doe_descriptors"]["n_components"] >= 2 for g in geoms)
    assert (SA_DIR / "doe_gap_report.json").is_file()

    # Pure airframe (no actuator disks left)
    for g in geoms:
        assert g["pure_airframe"] is True
        assert int(g["counts"]["propulsors"]) == 0
        assert g["half_model"] is True
        assert g["symmetry_factor"] == 2.0

    # Zero-leakage pure 5-fold CV split strictly grouped by geom_id (5 geoms / 20 cases per fold)
    fold_sets = {k: {g["geom_id"] for g in geoms if g["cv_fold"] == k} for k in range(5)}
    all_assigned = set()
    for k in range(5):
        assert len(fold_sets[k]) == 5
        assert sum(1 for c in cases if c["cv_fold"] == k) == 20
        for j in range(k + 1, 5):
            assert fold_sets[k].isdisjoint(fold_sets[j])
        all_assigned |= fold_sets[k]
    assert all_assigned == set(geom_ids)

    # Every geometry & case uses split == f"fold_{cv_fold}"
    g_map = {g["geom_id"]: g for g in geoms}
    for g in geoms:
        assert g["split"] == f"fold_{g['cv_fold']}"
    for c in cases:
        parent = g_map[c["geom_id"]]
        assert c["split"] == parent["split"] == f"fold_{c['cv_fold']}"
        assert c["cv_fold"] == parent["cv_fold"]
        assert c["symmetry_factor"] == 2.0
        assert c["half_model"] is True

    # CSV mirrors JSON row count
    assert MANIFEST_CSV.is_file()
    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100


def test_freestream_sutherland_physics(manifest: dict) -> None:
    gamma, r_gas = 1.4, 287.058
    mu_ref, t_ref, s_suth = 1.716e-5, 273.15, 110.4
    for c in manifest["cases"]:
        assert 0.14 <= c["mach"] <= 0.64
        assert 4.4e5 <= c["reynolds"] <= 2.3e7
        t_inf = c["T_inf_K"]
        a_inf = math.sqrt(gamma * r_gas * t_inf)
        mu_exp = mu_ref * ((t_inf / t_ref) ** 1.5) * ((t_ref + s_suth) / (t_inf + s_suth))
        assert c["mu_inf_Pas"] == pytest.approx(mu_exp, rel=1e-6)
        assert c["U_inf_mps"] / a_inf == pytest.approx(c["mach"], rel=1e-6)
        re_rec = c["rho_inf"] * c["U_inf_mps"] * c["ref_chord"] / c["mu_inf_Pas"]
        assert re_rec == pytest.approx(c["reynolds"], rel=1e-6)
        assert c["P_inf_Pa"] == pytest.approx(c["rho_inf"] * r_gas * t_inf, rel=1e-6)
        assert c["target_yplus"] == pytest.approx(1.0)
        assert c["prism_stretch"] == pytest.approx(1.30)
        assert c["first_layer_y_m_for_yplus1"] > 0.0
        assert c["first_layer_y_m_target"] == pytest.approx(1.0 * c["first_layer_y_m_for_yplus1"], rel=1e-9)
        assert c["prism_first_layer_thickness_m"] == pytest.approx(2.0 * c["first_layer_y_m_target"], rel=1e-9)
        assert 14 <= int(c["prism_layers"]) <= 28


def test_all_25_step_and_npz_artifacts_exist(manifest: dict) -> None:
    import re

    cp_re = re.compile(r"CARTESIAN_POINT\('',\(([^,)\n]+),([^,)\n]+),([^,)\n]+)\)\)")
    for idx_g, g in enumerate(manifest["geometries"]):
        step_p = SA_DIR / g["step_file"]
        npz_p = SA_DIR / g["dpanel_npz"]
        assert step_p.is_file() and step_p.stat().st_size > 1000, f"Invalid STEP: {step_p}"
        assert npz_p.is_file() and npz_p.stat().st_size > 1000, f"Invalid NPZ: {npz_p}"
        assert g["step_diagnostics"]["volume_m3"] > 0.0
        assert math.isfinite(g["step_diagnostics"]["volume_m3"])
        assert g["step_diagnostics"]["bbox_min"][1] >= -1e-3

        aoas = [float(a) for a in g["aoas_deg"]]
        assert len(aoas) == 4
        assert all((aoas[k + 1] - aoas[k]) >= 1.0 for k in range(3)), f"Invalid AoAs for {g['geom_id']}: {aoas}"

        if idx_g == 0:
            step_txt = step_p.read_text(encoding="utf-8", errors="ignore")
            max_mag = 0.0
            for m in cp_re.finditer(step_txt):
                for val_s in m.groups():
                    max_mag = max(max_mag, abs(float(val_s.strip())))
            # STEP header uses SI_UNIT(.MILLI.,.METRE.); meter-scaled geometry must exceed 100 * c_ref.
            assert max_mag > 100.0 * float(g["ref_chord"]), (
                f"STEP coordinates look unscaled (raw meters labeled as mm?): max_mag={max_mag}, c_ref={g['ref_chord']}"
            )

        with np.load(npz_p, allow_pickle=False) as d:
            xyz = d["xyz"]
            faces = d["faces"]
            assert xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) >= 4
            assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) >= 4
            assert float(xyz[:, 1].min()) >= -1e-6
            assert float(xyz[:, 1].max()) > 1e-4
            assert bool(d["half_model"]) is True
            assert bool(d["symmetry"]) is True
            assert float(d["symmetry_factor"]) == 2.0
            assert "face_component_id" in d and len(d["face_component_id"]) == len(faces)
            assert float(d["ref_area"]) == pytest.approx(g["ref_area"], rel=1e-9)
            assert float(d["ref_chord"]) == pytest.approx(g["ref_chord"], rel=1e-9)


def test_batch_runner_shards_and_command_builder(manifest: dict, tmp_path: Path) -> None:
    batch_mod = _load_sa_module("sa_batch_runner", "run_starccm_batch.py")
    seen: list[str] = []
    for i in range(4):
        sub = batch_mod.select_cases(manifest, shard=(i, 4))
        assert len(sub) == 25
        seen.extend(c["case_id"] for c in sub)
    assert len(set(seen)) == 100

    p_single = tmp_path / "single.properties"
    cmd_single = batch_mod.build_starccm_command(
        manifest["cases"][0],
        sa_dir=SA_DIR,
        results_dir=SA_DIR / "results",
        macro_path=SA_DIR / "macros" / "RunSaRansCase.java",
        starccm_exe="starccm+",
        np_cores=24,
        props_out_path=p_single,
    )
    assert cmd_single[0] == "starccm+"
    assert "-batch" in cmd_single and "-power" in cmd_single
    assert not any(tok.startswith("-Dcase.") for tok in cmd_single)
    txt_single = p_single.read_text(encoding="utf-8")
    assert "case.id=" in txt_single
    assert "case.target_yplus=1.00" in txt_single
    assert "case.prism_stretch=1.3000" in txt_single
    assert "case.wake_spread_deg=5.00" in txt_single
    assert "case.max_cells=3000000" in txt_single

    gid0 = manifest["geometries"][0]["geom_id"]
    g_cases = [c for c in manifest["cases"] if c["geom_id"] == gid0]
    p_geo = tmp_path / "geo.properties"
    cmd_geo = batch_mod.build_starccm_geometry_command(
        g_cases,
        sa_dir=SA_DIR,
        results_dir=SA_DIR / "results",
        macro_path=SA_DIR / "macros" / "RunSaRansCase.java",
        starccm_exe="starccm+",
        np_cores=24,
        mesh_only=True,
        props_out_path=p_geo,
    )
    assert "-new" in cmd_geo
    assert "-graphics" in cmd_geo and "mesa" in cmd_geo
    txt_geo = p_geo.read_text(encoding="utf-8")
    assert "case.id_list=" in txt_geo
    assert "case.alpha_list=" in txt_geo
    assert "case.results_root=" in txt_geo
    assert "case.mesh_only=true" in txt_geo


def test_unified_dpanel_l1_and_window_avg_props(manifest: dict, tmp_path: Path) -> None:
    from panel.solver_config import load_dpanel_solver_config

    batch_mod = _load_sa_module("sa_batch_runner", "run_starccm_batch.py")
    fw = load_dpanel_solver_config().free_wake
    gid0 = manifest["geometries"][0]["geom_id"]
    g_cases = [c for c in manifest["cases"] if c["geom_id"] == gid0]
    p_geo = tmp_path / "l1.properties"
    batch_mod.build_starccm_geometry_command(
        g_cases,
        sa_dir=SA_DIR,
        results_dir=SA_DIR / "results",
        macro_path=SA_DIR / "macros" / "RunSaRansCase.java",
        starccm_exe="starccm+",
        np_cores=14,
        conv_tier="precision",
        props_out_path=p_geo,
    )
    kv = dict(
        line.split("=", 1)
        for line in p_geo.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert float(kv["case.l1_tol_cl"]) == pytest.approx(float(fw.load_cl_tol))
    assert float(kv["case.l1_tol_cd"]) == pytest.approx(float(fw.load_cd_tol))
    assert float(kv["case.l1_tol_cmy"]) == pytest.approx(float(fw.load_cm_tol))
    assert int(kv["case.l1_window_count"]) == int(fw.load_window)
    assert int(kv["case.avg_iters"]) == 50
    assert int(kv["case.chunk_iters"]) == 20


def _write_mock_case(
    results_dir: Path,
    case_meta: dict,
    *,
    flip_normals: bool = False,
    converged: bool = True,
    mean_yplus: float = 0.82,
    yplus_values: np.ndarray | None = None,
    volume_cell_count: int = 850_000,
    q995_mach: float = 0.52,
    cf_normal_noise: float = 0.0,
) -> Path:
    from panel.neural.sensors import compute_surface_loads_np

    case_id = case_meta["case_id"]
    npz_path = SA_DIR / case_meta["dpanel_npz"]
    with np.load(npz_path, allow_pickle=False) as d:
        xyz = np.asarray(d["xyz"], dtype=np.float64)
        faces = np.asarray(d["faces"], dtype=np.int64)

    tris = xyz[faces]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm[:, None], 1e-30)

    # Construct smooth physical Cp and strictly tangential Cf along freestream direction
    alpha_rad = math.radians(float(case_meta["alpha_deg"]))
    u_dir = np.array([math.cos(alpha_rad), 0.0, math.sin(alpha_rad)], dtype=np.float64)
    cp = -0.35 * normals[:, 2] + 0.12 * np.cos(2.0 * centers[:, 0])
    cf_tan = 0.003 * (u_dir[None, :] - np.sum(u_dir[None, :] * normals, axis=1, keepdims=True) * normals)
    cf = cf_tan + cf_normal_noise * normals

    loads = compute_surface_loads_np(
        centers,
        normals,
        areas,
        cp,
        cf,
        alpha_deg=float(case_meta["alpha_deg"]),
        ref_area=float(case_meta["ref_area"]),
        ref_chord=float(case_meta["ref_chord"]),
        ref_point=tuple(float(v) for v in case_meta["ref_point"]),
        symmetry_factor=2.0,
    )

    cdir = results_dir / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    export_n = -normals if flip_normals else normals
    wall_csv = cdir / f"{case_id}_wall_surface.csv"
    with wall_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if yplus_values is not None:
            w.writerow(["x", "y", "z", "area", "nx", "ny", "nz", "Cp", "Cf_x", "Cf_y", "Cf_z", "yplus"])
            for i in range(len(centers)):
                w.writerow([
                    centers[i, 0], centers[i, 1], centers[i, 2],
                    areas[i],
                    export_n[i, 0], export_n[i, 1], export_n[i, 2],
                    cp[i],
                    cf[i, 0], cf[i, 1], cf[i, 2],
                    float(yplus_values[i]),
                ])
        else:
            w.writerow(["x", "y", "z", "area", "nx", "ny", "nz", "Cp", "Cf_x", "Cf_y", "Cf_z"])
            for i in range(len(centers)):
                w.writerow([
                    centers[i, 0], centers[i, 1], centers[i, 2],
                    areas[i],
                    export_n[i, 0], export_n[i, 1], export_n[i, 2],
                    cp[i],
                    cf[i, 0], cf[i, 1], cf[i, 2],
                ])

    loads_json = cdir / f"{case_id}_loads.json"
    loads_json.write_text(
        json.dumps(
            {
                "schema": "dpanel.sa_rans_case_result.v2",
                "case_id": case_id,
                "geom_id": case_meta["geom_id"],
                "mach": case_meta["mach"],
                "alpha_deg": case_meta["alpha_deg"],
                "reynolds": case_meta["reynolds"],
                "convergence": {
                    "iterations": 420,
                    "max_iters": 850,
                    "converged_l1": converged,
                    "converged_cauchy": converged,
                },
                "loads": {
                    "CL": loads["CL"],
                    "CD": loads["CD"],
                    "CD_pressure": loads["CD_pressure"],
                    "CD_friction": loads["CD_friction"],
                    "CM_y": loads["CMy"],
                },
                "diagnostics": {
                    "target_yplus": 1.0,
                    "mean_yplus": mean_yplus,
                    "area_frac_buffer_3_to_30": 0.0,
                    "max_yplus": mean_yplus * 2.1,
                    "q995_local_mach": q995_mach,
                    "max_local_mach": q995_mach + 0.05,
                    "volume_cell_count": volume_cell_count,
                },
                "wall_surface_csv": wall_csv.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cdir


def test_ingest_empty_results_graceful(tmp_path: Path) -> None:
    ingest_mod = _load_sa_module("sa_ingest_mod", "ingest_to_dpanel.py")
    assert ingest_mod.ingest_sa_rans_results(manifest_path=MANIFEST_JSON, results_dir=tmp_path / "missing") == []
    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    assert ingest_mod.ingest_sa_rans_results(manifest_path=MANIFEST_JSON, results_dir=empty_dir) == []


def test_ingest_mock_end_to_end_and_gates(manifest: dict, tmp_path: Path) -> None:
    ingest_mod = _load_sa_module("sa_ingest_mod", "ingest_to_dpanel.py")
    c0, c1, c2, c3 = manifest["cases"][0], manifest["cases"][5], manifest["cases"][10], manifest["cases"][15]

    res_dir = tmp_path / "results"
    # c0: clean valid (solid-outward normals, 12-col CSV with y+ < 3)
    with np.load(SA_DIR / c0["dpanel_npz"], allow_pickle=False) as d0:
        n0 = len(d0["faces"])
    _write_mock_case(res_dir, c0, flip_normals=False, mean_yplus=0.80, yplus_values=np.full(n0, 0.80))
    # c1: valid with STAR-CCM+ fluid-outward normals (legacy 11-col CSV without yplus)
    _write_mock_case(res_dir, c1, flip_normals=True, mean_yplus=0.85)
    # c2: fails y+ gate (mean=1.10 passes mean<=2.0, YET buffer [3, 30] area > 5%!) and volume cell budget gate
    with np.load(SA_DIR / c2["dpanel_npz"], allow_pickle=False) as d2:
        tris2 = d2["xyz"][d2["faces"]]
        a2 = 0.5 * np.linalg.norm(np.cross(tris2[:, 1] - tris2[:, 0], tris2[:, 2] - tris2[:, 0]), axis=1)
    yp2 = np.full(len(a2), 0.70)
    cum2 = np.cumsum(a2) / float(a2.sum())
    yp2[cum2 <= 0.14] = 5.5
    _write_mock_case(res_dir, c2, mean_yplus=1.10, yplus_values=yp2, volume_cell_count=3_500_000)
    # c3: fails tangency + Mach + convergence gates
    _write_mock_case(res_dir, c3, converged=False, q995_mach=0.98, cf_normal_noise=2e-3)

    accepted, rejected = ingest_mod.ingest_sa_rans_results(
        manifest_path=MANIFEST_JSON,
        results_dir=res_dir,
        return_rejected=True,
    )
    assert [s.case_name for s in accepted] == [c0["case_id"], c1["case_id"]]
    assert {r["case_id"] for r in rejected} == {c2["case_id"], c3["case_id"]}

    # Verify AeroCaseSpec contract end-to-end
    spec0 = accepted[0]
    assert spec0.symmetry is True
    assert spec0.loads_rans is not None and len(spec0.loads_rans) == 3
    assert spec0.surface_loader is not None and spec0.surface_content_hash is not None
    xyz_m, faces_m, meta_m = spec0.mesh_loader()
    assert len(xyz_m) > 0 and len(faces_m) > 0 and meta_m["symmetry_factor"] == 2.0
    surf_m = spec0.surface_loader()
    assert set(surf_m.keys()) == {"face_centers", "face_areas", "face_normals", "face_cp", "face_cf"}
    # A pre-export pass flag cannot override drift during surface averaging.
    lp = res_dir / c0["case_id"] / (c0["case_id"] + "_loads.json")
    running = lp.parent / "running.json"
    running.write_text("{}")
    assert ingest_mod.evaluate_case_gates(c0, lp.parent, sa_dir=SA_DIR)["reason"] == "unfinished_or_failed_run"
    running.unlink()
    stamp = lp.parent / "accepted_run.json"
    stamp.write_text(json.dumps({"identity": ingest_mod.result_identity(c0, SA_DIR)}))
    assert ingest_mod.evaluate_case_gates(c0, lp.parent, sa_dir=SA_DIR)["reason"] == "changed_input_or_output"
    stamp.unlink()
    doc = json.loads(lp.read_text())
    doc["convergence"].update(l1_range={"CL": 0., "CD": 0., "CM_y": 0.002},
                              l1_tol={"CL": 0.003, "CD": 0.0005, "CM_y": 0.0015})
    lp.write_text(json.dumps(doc))
    assert not ingest_mod.evaluate_case_gates(c0, lp.parent, sa_dir=SA_DIR)["passed"]
    assert spec0.extra_meta["gates"]["wet_wall_reintegration"]["passed"] is True
    assert spec0.extra_meta["gates"]["projection_load_preserving"]["passed"] is True

    # c1 detected inverted fluid-outward normal sign cleanly
    spec1 = accepted[1]
    assert spec1.extra_meta["gates"]["wet_wall_reintegration"]["normal_flipped"] is True

    # Rejected cases report exact failing gates (including buffer-layer [3, 30] rejection)
    rej_map = {r["case_id"]: r for r in rejected}
    assert rej_map[c2["case_id"]]["gates"]["yplus_mean"]["passed"] is False
    assert rej_map[c2["case_id"]]["gates"]["yplus_mean"]["buffer_3_30_area_frac"] > 0.05
    assert rej_map[c2["case_id"]]["gates"]["cell_budget"]["passed"] is False
    assert rej_map[c3["case_id"]]["gates"]["cauchy_converged"]["passed"] is False
    assert rej_map[c3["case_id"]]["gates"]["subsonic_mach_q995"]["passed"] is False
    assert rej_map[c3["case_id"]]["gates"]["cf_tangency"]["passed"] is False


def test_batch_status_json_serialization_regression(manifest: dict, tmp_path: Path) -> None:
    """Regression test: _auto_gate_check + _atomic_write_json must not fail on Path/ndarray."""
    batch_mod = _load_sa_module("sa_batch_runner", "run_starccm_batch.py")
    c0 = manifest["cases"][0]
    res_dir = tmp_path / "results"
    with np.load(SA_DIR / c0["dpanel_npz"], allow_pickle=False) as d0:
        n0 = len(d0["faces"])
    _write_mock_case(res_dir, c0, mean_yplus=0.78, yplus_values=np.full(n0, 0.78))
    gate = batch_mod._auto_gate_check(c0, res_dir, SA_DIR)
    assert gate is not None and gate["passed"] is True
    assert "mesh_meta" not in gate and "loads_path" not in gate and "npz_path" not in gate
    status_p = res_dir / "batch_status.json"
    batch_mod._atomic_write_json(status_p, {"ok": 1, "skipped": 0, "failed": 0, "cases": [{"gate": gate}]})
    loaded = json.loads(status_p.read_text(encoding="utf-8"))
    assert loaded["cases"][0]["gate"]["passed"] is True


def test_propon_pilot_manifest_and_vdm_properties(tmp_path: Path) -> None:
    pilot_mod = _load_sa_module("sa_propon_pilot", "generate_propon_pilot.py")
    batch_mod = _load_sa_module("sa_batch_runner", "run_starccm_batch.py")
    m_on, m_off = pilot_mod.build_propon_pair_manifests(geom_slot="A04", ct_aircraft=0.075, aoas_deg=(2.0, 8.0))
    assert m_on["prop_active"] is True and m_off["prop_active"] is False
    assert m_on["wake_spread_angle_deg"] == pytest.approx(5.0)
    assert len(m_on["cases"]) == 2 and len(m_off["cases"]) == 2
    disks = m_on["geometries"][0]["prop_disks"]
    dp_disks = m_on["geometries"][0]["dpanel_disks"]
    assert len(disks) == 2 and len(dp_disks) == 2
    c0 = m_on["cases"][0]
    rho = float(c0["rho_inf"])
    u_inf = float(c0["U_inf_mps"])
    q_inf = float(c0["q_inf_Pa"])
    s_ref = float(c0["ref_area"])
    t_full_sum = 0.0
    for d, dp in zip(disks, dp_disks):
        diam = float(d["diameter"])
        n_rps = float(d["n_rps"])
        assert float(d["disk_clearance_m"]) > 0.01 * diam
        assert float(d["thickness"]) <= 0.75 * float(d["disk_clearance_m"])
        assert float(d["thickness"]) <= 0.141 * diam
        t_half = float(d["target_thrust_half_n"])
        q_half = float(d["target_torque_half_nm"])
        assert float(d["kt"]) == pytest.approx(t_half / (rho * n_rps * n_rps * diam ** 4), rel=1e-9)
        assert float(d["kq"]) == pytest.approx(q_half / (rho * n_rps * n_rps * diam ** 5), rel=1e-9)
        # Verify exact algebraic match with DPanel ActuatorDisk (Tc, Qc)
        assert float(dp["Tc"]) == pytest.approx((8.0 / math.pi) * float(dp["CT"]) / (float(dp["J"]) ** 2), rel=1e-9)
        assert float(dp["Qc"]) == pytest.approx((8.0 / (math.pi * math.pi)) * float(dp["CP"]) / (float(dp["J"]) ** 2), rel=1e-9)
        # Unit thrust normal points opposite downstream slipstream axis
        dot_ax = sum(float(d["n_thrust"][k]) * float(dp["axis"][k]) for k in range(3))
        assert dot_ax == pytest.approx(-1.0, abs=1e-9)
        t_full_sum += t_half * 2.0
    assert t_full_sum == pytest.approx(0.075 * q_inf * s_ref, rel=1e-6)

    p_on = tmp_path / "a04_on.properties"
    p_off = tmp_path / "a04_off.properties"
    batch_mod.build_starccm_geometry_command(
        m_on["cases"], sa_dir=SA_DIR, results_dir=tmp_path / "r_on",
        macro_path=SA_DIR / "macros" / "RunSaRansCase.java", starccm_exe="starccm+", np_cores=14,
        props_out_path=p_on,
    )
    batch_mod.build_starccm_geometry_command(
        m_off["cases"], sa_dir=SA_DIR, results_dir=tmp_path / "r_off",
        macro_path=SA_DIR / "macros" / "RunSaRansCase.java", starccm_exe="starccm+", np_cores=14,
        props_out_path=p_off,
    )
    txt_on = p_on.read_text(encoding="utf-8")
    txt_off = p_off.read_text(encoding="utf-8")
    assert "case.prop_mesh_count=2" in txt_on and "case.prop_active=true" in txt_on
    assert "case.prop_mesh_count=2" in txt_off and "case.prop_active=false" in txt_off
    assert "case.prop.0.handedness=RIGHT_HANDED" in txt_on


def test_conv_tier_serialization_and_defaults(manifest: dict, tmp_path: Path) -> None:
    batch_mod = _load_sa_module("sa_batch_runner_tiers", "run_starccm_batch.py")
    assert batch_mod.DEFAULT_CONV_TIER == "dataset"
    c0 = manifest["cases"][0]
    for tier, exp_cl, exp_cd, exp_max in (
        ("dataset", "3.00000000e-03", "5.00000000e-04", "580"),
        ("precision", "1.00000000e-03", "1.00000000e-04", "850"),
        ("screening", "5.00000000e-03", "1.00000000e-03", "420"),
    ):
        pp = tmp_path / f"{tier}.properties"
        batch_mod.build_starccm_geometry_command(
            [c0], sa_dir=SA_DIR, results_dir=tmp_path / "r",
            macro_path=SA_DIR / "macros" / "RunSaRansCase.java", starccm_exe="starccm+",
            np_cores=14, conv_tier=tier, props_out_path=pp,
        )
        txt = pp.read_text(encoding="utf-8")
        assert f"case.conv_tier={tier}" in txt
        assert f"case.l1_tol_cl={exp_cl}" in txt
        assert f"case.l1_tol_cd={exp_cd}" in txt
        assert f"case.max_iters={exp_max}" in txt
        assert "case.decouple_std_propon=" in txt


def test_sa_paired_conditions_and_mesh_reuse(manifest, tmp_path):
    from types import SimpleNamespace
    b = _load_sa_module("sa_batch_pairs", "run_starccm_batch.py")
    c = manifest["cases"][0]
    on = dict(c, prop_active=True, pure_airframe=False, case_id="on")
    opts = dict(sa_dir=SA_DIR, results_dir=tmp_path, macro_path=b.DEFAULT_MACRO,
                starccm_exe="starccm+", np_cores=2)
    with pytest.raises(ValueError, match="non-incidence"):
        b.build_starccm_geometry_command([c, on], **opts)
    with pytest.raises(ValueError, match="non-incidence"):
        b.build_starccm_geometry_command([c, dict(c, mach=0.71)], mesh_only=True, **opts)
    b.build_starccm_geometry_command([c, on], mesh_only=True, **opts)
    args = SimpleNamespace(meshes_dir=tmp_path, macro=b.DEFAULT_MACRO, farfield_mult=30,
                           wake_spread_deg=5, target_cells=1000000, max_cells=3000000)
    gid = c["geom_id"]
    d = tmp_path / gid
    d.mkdir()
    (d / f"{gid}_meshed.sim").write_bytes(bytes(2000))
    (d / f"{gid}_mesh_audit.json").write_text(json.dumps({"geom_id": gid, "x": "a"*80}))
    b._atomic_write_json(d / "mesh_signature.json", {"signature": b._mesh_signature(c, args, SA_DIR)})
    b._check_mesh(on, args, SA_DIR)
    args.wake_spread_deg = 10
    with pytest.raises(ValueError, match="incompatible mesh"):
        b._check_mesh(c, args, SA_DIR)


def test_sa_center_disk_and_acquisition():
    sg = _load_sa_module("sa_sampler_pairs", "standalone_geom_sampler.py")
    from sa_freestream import compute_freestream_si
    entry = sg.sample_standalone_aircraft("three_surface", seed=20261226, prop_mode="center_pusher",
                                          ct_aircraft=0.075, flow=(0.4, 2e6))
    fs = compute_freestream_si(0.4, 2e6, entry["ref_chord"])
    disk = entry["prop_disks"][0]
    assert 2 * disk["target_thrust_half_n"] == pytest.approx(0.075 * fs["q_inf_Pa"] * entry["ref_area"])
    assert disk["kq"] == 0 and not entry["dpanel_disks"][0]["swirl"]
    assert set(sg.DESCRIPTOR_KEYS_10D) <= entry["descriptors"].keys()
    with pytest.raises(ValueError, match="uncertainty_score"):
        sg.select_gap_candidates_standalone([entry], 1, mode="hybrid_active")
    with pytest.raises(ValueError, match="eligible"):
        sg.select_gap_candidates_standalone([dict(entry, q98_local_mach=1.1)], 1)


def test_standalone_geom_sampler_and_rans_ops_status() -> None:
    import subprocess
    from panel.universal_mesher import eval_kulfan_cst, mesh_geometry_universal

    # Verify zero freeAss dependency inside standalone_geom_sampler in a clean Python process
    chk_imp = subprocess.run(
        [
            sys.executable, "-B", "-c",
            f"import sys; sys.path.insert(0, {str(SA_DIR)!r}); import standalone_geom_sampler; "
            "bad = [m for m in sys.modules if 'freeass' in m.lower() or 'assembly_teacher_dataset' in m.lower()]; "
            "assert not bad, f'Unexpected freeAss imports: {bad}'",
        ],
        capture_output=True, text=True, check=True,
    )
    assert chk_imp.returncode == 0
    sg = _load_sa_module("sa_standalone_geom_sampler", "standalone_geom_sampler.py")

    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 33)))
    for kw in (
        {"tc": 0.06, "camber": 0.0},
        {"tc": 0.14, "camber": 0.04, "aft_loading": 0.025},
        {"tc": 0.20, "camber": 0.015, "aft_loading": -0.020, "r_le_scale": 1.35},
    ):
        cst, meta = sg.synthesize_cst18_airfoil(**kw)
        assert cst.shape == (18,) and np.all(np.isfinite(cst))
        zu, zl = eval_kulfan_cst(cst, xi, closed_te=True)
        assert float(np.min(zu[1:-1] - zl[1:-1])) > 2.5e-4
        assert meta["min_interior_thick"] > 1.0e-4

    # Build a multi-wing positive-y aircraft with tractor prop and mesh it cleanly
    ac = sg.sample_standalone_aircraft("canard_wing", seed=12345, prop_mode="wing_tractor", ct_aircraft=0.075)
    assert ac["half_model"] is True and ac["symmetry_factor"] == 2.0
    assert len(ac["prop_disks"]) == 1 and len(ac["dpanel_disks"]) == 1
    xyz_h, faces_h, meta_m = mesh_geometry_universal(ac["geometry3d"], half_model=True, target_faces=600, return_meta=True)
    assert len(faces_h) > 100 and float(xyz_h[:, 1].min()) >= -1e-5
    assert meta_m.get("half_model", True) is True

    # Test acquisition selector in both physics_maxpro and hybrid_active modes
    pool = []
    for i in range(6):
        c_i = sg.sample_standalone_aircraft(sg.STANDALONE_FAMILIES[i % len(sg.STANDALONE_FAMILIES)], seed=900 + i)
        c_i["uncertainty_score"] = float(i) / 5.0
        pool.append(c_i)
    sel_mp, rep_mp = sg.select_gap_candidates_standalone(pool, 3, mode="physics_maxpro", seed=0)
    sel_ha, rep_ha = sg.select_gap_candidates_standalone(pool, 3, mode="hybrid_active", lambda_unc=0.30, seed=0)
    assert len(sel_mp) == 3 and rep_mp["mode"] == "physics_maxpro"
    assert len(sel_ha) == 3 and rep_ha["mode"] == "hybrid_active"

    # Verify rans_ops.py status --json executes cleanly
    proc = subprocess.run(
        [sys.executable, "-B", str(SA_DIR / "rans_ops.py"), "status", "--fold", "0", "--json"],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(proc.stdout)
    assert st["fold_filter"] == 0 and st["n_geometries"] == 5 and st["n_cases_total"] == 20


def test_java_macro_compiles_with_local_starccm(tmp_path: Path) -> None:
    import subprocess

    siemens_root = Path(r"D:\Program Files\Siemens")
    if not siemens_root.is_dir():
        pytest.skip("Local STAR-CCM+ installation not present")
    javacs = sorted(siemens_root.rglob("javac.exe"), reverse=True)
    if not javacs:
        pytest.skip("Bundled javac.exe not found under D:\\Program Files\\Siemens")
    java_roots = sorted(siemens_root.rglob("star/lib/java/platform"), reverse=True)
    if not java_roots:
        pytest.skip("STAR-CCM+ Java API jars not found")
    plat = java_roots[0]
    cp = ";".join([
        str(plat / "modules" / "*"),
        str(plat / "modules" / "ext" / "*"),
        str(plat / "lib" / "*"),
        str(plat / "core" / "*"),
    ])
    macro = SA_DIR / "macros" / "RunSaRansCase.java"
    out_cls = tmp_path / "cls"
    out_cls.mkdir()
    proc = subprocess.run(
        [str(javacs[0]), "-proc:none", "-cp", cp, "-d", str(out_cls), str(macro)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"RunSaRansCase.java compile failed:\n{proc.stderr}\n{proc.stdout}"
    assert (out_cls / "RunSaRansCase.class").is_file()
