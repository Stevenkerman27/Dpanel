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
    assert manifest["schema"] == "dpanel.sa_rans_campaign.v1"
    assert manifest["pure_airframe"] is True
    assert manifest["half_model"] is True
    assert manifest["symmetry"] is True
    assert manifest["symmetry_factor"] == 2.0

    geoms = manifest["geometries"]
    cases = manifest["cases"]
    assert len(geoms) == 23
    assert len(cases) == 100

    geom_ids = [g["geom_id"] for g in geoms]
    assert len(set(geom_ids)) == 23
    case_ids = [c["case_id"] for c in cases]
    assert len(set(case_ids)) == 100

    # Regime breakdown
    regime_counts = {r: sum(1 for c in cases if c["regime"] == r) for r in ("A", "B", "C", "D")}
    assert regime_counts == {"A": 35, "B": 24, "C": 24, "D": 17}

    # Pure airframe (no actuator disks left)
    for g in geoms:
        assert g["pure_airframe"] is True
        assert int(g["counts"]["propulsors"]) == 0
        assert g["half_model"] is True
        assert g["symmetry_factor"] == 2.0

    # Zero-leakage pure 5-fold CV split strictly grouped by geom_id (zero separate test holdout)
    fold_sets = {k: {g["geom_id"] for g in geoms if g["cv_fold"] == k} for k in range(5)}
    all_assigned = set()
    for k in range(5):
        assert len(fold_sets[k]) >= 4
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
        assert 0.18 <= c["mach"] <= 0.58
        assert 1.5e6 <= c["reynolds"] <= 1.2e7
        t_inf = c["T_inf_K"]
        a_inf = math.sqrt(gamma * r_gas * t_inf)
        mu_exp = mu_ref * ((t_inf / t_ref) ** 1.5) * ((t_ref + s_suth) / (t_inf + s_suth))
        assert c["mu_inf_Pas"] == pytest.approx(mu_exp, rel=1e-6)
        assert c["U_inf_mps"] / a_inf == pytest.approx(c["mach"], rel=1e-6)
        re_rec = c["rho_inf"] * c["U_inf_mps"] * c["ref_chord"] / c["mu_inf_Pas"]
        assert re_rec == pytest.approx(c["reynolds"], rel=1e-6)
        assert c["P_inf_Pa"] == pytest.approx(c["rho_inf"] * r_gas * t_inf, rel=1e-6)
        assert c["first_layer_y_m_for_yplus1"] > 0.0
        assert c["prism_first_layer_thickness_m"] == pytest.approx(2.0 * c["first_layer_y_m_for_yplus1"], rel=1e-9)


def test_all_23_step_and_npz_artifacts_exist(manifest: dict) -> None:
    for g in manifest["geometries"]:
        step_p = SA_DIR / g["step_file"]
        npz_p = SA_DIR / g["dpanel_npz"]
        assert step_p.is_file() and step_p.stat().st_size > 1000, f"Invalid STEP: {step_p}"
        assert npz_p.is_file() and npz_p.stat().st_size > 1000, f"Invalid NPZ: {npz_p}"
        assert g["step_diagnostics"]["volume_m3"] > 0.0
        assert math.isfinite(g["step_diagnostics"]["volume_m3"])
        assert g["step_diagnostics"]["bbox_min"][1] >= -1e-3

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


def test_batch_runner_shards_and_command_builder(manifest: dict) -> None:
    batch_mod = _load_sa_module("sa_batch_runner", "run_starccm_batch.py")
    seen: list[str] = []
    for i in range(4):
        sub = batch_mod.select_cases(manifest, shard=(i, 4))
        assert len(sub) == 25
        seen.extend(c["case_id"] for c in sub)
    assert len(set(seen)) == 100

    cmd = batch_mod.build_starccm_command(
        manifest["cases"][0],
        sa_dir=SA_DIR,
        results_dir=SA_DIR / "results",
        macro_path=SA_DIR / "macros" / "RunSaRansCase.java",
        starccm_exe="starccm+",
        np_cores=16,
    )
    assert cmd[0] == "starccm+"
    assert "-batch" in cmd and "-power" in cmd
    assert any(tok.startswith("-Dcase.id=") for tok in cmd)
    assert any(tok.startswith("-Dcase.y_plus1_centroid=") for tok in cmd)


def _write_mock_case(
    results_dir: Path,
    case_meta: dict,
    *,
    flip_normals: bool = False,
    converged: bool = True,
    mean_yplus: float = 0.85,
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
                "schema": "dpanel.sa_rans_case_result.v1",
                "case_id": case_id,
                "geom_id": case_meta["geom_id"],
                "convergence": {
                    "iterations": 850,
                    "max_iters": 2500,
                    "converged_cauchy": converged,
                    "cl_asymptotic_satisfied": converged,
                    "cd_asymptotic_satisfied": converged,
                },
                "loads": {
                    "CL": loads["CL"],
                    "CD": loads["CD"],
                    "CD_pressure": loads["CD_pressure"],
                    "CD_friction": loads["CD_friction"],
                    "CM_y": loads["CMy"],
                },
                "diagnostics": {
                    "mean_yplus": mean_yplus,
                    "max_yplus": mean_yplus * 2.1,
                    "q995_local_mach": q995_mach,
                    "max_local_mach": q995_mach + 0.05,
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
    # c0: clean valid (solid-outward normals)
    _write_mock_case(res_dir, c0, flip_normals=False)
    # c1: valid with STAR-CCM+ fluid-outward normals (auto-detected & flipped cleanly)
    _write_mock_case(res_dir, c1, flip_normals=True)
    # c2: fails y+ gate
    _write_mock_case(res_dir, c2, mean_yplus=4.5)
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
    assert set(surf_m.keys()) == {"centers", "areas", "normals", "cp", "cf"}
    assert spec0.extra_meta["gates"]["wet_wall_reintegration"]["passed"] is True
    assert spec0.extra_meta["gates"]["projection_load_preserving"]["passed"] is True

    # c1 detected inverted fluid-outward normal sign cleanly
    spec1 = accepted[1]
    assert spec1.extra_meta["gates"]["wet_wall_reintegration"]["normal_flipped"] is True

    # Rejected cases report exact failing gates
    rej_map = {r["case_id"]: r for r in rejected}
    assert rej_map[c2["case_id"]]["gates"]["yplus_mean"]["passed"] is False
    assert rej_map[c3["case_id"]]["gates"]["cauchy_converged"]["passed"] is False
    assert rej_map[c3["case_id"]]["gates"]["subsonic_mach_q995"]["passed"] is False
    assert rej_map[c3["case_id"]]["gates"]["cf_tangency"]["passed"] is False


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
    cp = ";".join([str(plat / "modules" / "*"), str(plat / "lib" / "*"), str(plat / "core" / "*")])
    macro = SA_DIR / "macros" / "RunSaRansCase.java"
    out_cls = tmp_path / "cls"
    out_cls.mkdir()
    proc = subprocess.run(
        [str(javacs[0]), "-proc:none", "-cp", cp, "-d", str(out_cls), str(macro)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"RunSaRansCase.java compile failed:\n{proc.stderr}\n{proc.stdout}"
    assert (out_cls / "RunSaRansCase.class").is_file()
