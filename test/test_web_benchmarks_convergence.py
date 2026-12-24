"""Tests for Web UI benchmark/Euler geometry loading and multi-density mesh convergence."""
from __future__ import annotations

import json

import pytest

from tools.web import benchmarks, pipeline, solve_runner


def test_parse_size_list_and_benchmark_catalog():
    assert benchmarks.parse_size_list("0.35") == [0.35]
    assert benchmarks.parse_size_list("0.55, 0.35, 0.22") == [0.55, 0.35, 0.22]
    assert benchmarks.parse_size_list("screen, design, check") == ["screen", "design", "check"]
    assert benchmarks.parse_size_list("4x12, 8x24, 12x40") == ["4x12", "8x24", "12x40"]

    with pytest.raises(ValueError):
        benchmarks.parse_size_list("0.3, 0.3")
    with pytest.raises(ValueError):
        benchmarks.parse_size_list("0.01")

    items = benchmarks.list_benchmarks()
    ids = {item["id"] for item in items}
    for req in (
        "design_crm",
        "design_bwb",
        "design_joined_wing",
        "design_box_wing",
        "design_twin_tail",
        "design_downstream_body",
        "euler_tapered_round_fixed_m25",
        "euler_tapered_round_fixed_m0",
        "euler_tapered_round_free_m25",
        "euler_tapered_round_free_m0",
        "euler_ellipse",
        "euler_crescent",
        "euler_ellipse_double",
        "euler_crescent_double",
        "vspaero_rect",
        "eng_tandem",
        "tier_taper10",
        "amr_taper10",
        "amr_tandem",
        "prop_vspaero_tractor",
        "prop_prowim_conv",
        "prop_prowim_tip",
    ):
        assert req in ids
    assert "euler_tapered" not in ids


@pytest.mark.parametrize(
    "bench_id",
    [
        pytest.param(item["id"], marks=pytest.mark.macro)
        if item["id"].startswith(("freeass:", "dataset:"))
        else item["id"]
        for item in benchmarks.list_benchmarks()
    ],
)
def test_load_benchmark_job_populates_geometry_mesh_cp_and_readonly(tmp_path, monkeypatch, bench_id):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    job = pipeline.new_job()
    record = pipeline.load_benchmark(job, {"id": bench_id})
    assert record["readonly"] is True
    assert job.readonly is True
    assert record["build"]["design"]["name"] == bench_id
    assert len(record["mesh"]["faces"]) > 0
    assert (tmp_path / job.run_dir.name / "mesh" / "surface.json").is_file()
    res = record["result"]
    assert res["benchmark_id"] == bench_id
    assert res["readonly"] is True
    assert res.get("device_label")
    assert res.get("options", {}).get("device_used")
    assert float(res.get("seconds") or 0.0) > 0.0
    if bench_id in (
        "design_crm", "design_bwb", "design_joined_wing", "design_box_wing", "design_twin_tail",
        "amr_taper10", "amr_tandem", "euler_tapered_round_free_m25", "euler_tapered_round_free_m0",
        "eng_tandem", "eng_swept30", "eng_canard", "eng_crm_design", "eng_taper10",
    ):
        assert res["mode"] == "free"
        assert res["wake_method"] == "filament"
    elif bench_id in ("vspaero_rect", "vspaero_swept30", "prop_prowim_conv", "prop_prowim_tip"):
        assert res["mode"] == "free_polar"
        assert res["wake_method"] == "filament"
    elif bench_id in ("vspaero_elliptic", "prop_vspaero_tractor"):
        assert res["mode"] == "fixed_polar"
    elif bench_id.startswith("dataset:"):
        ci = res["dataset_case"]["case_info"]
        assert res["mode"] == ("preview" if ci.get("preview_only") else "free_filament")
    elif bench_id.startswith("freeass:"):
        assert res["mode"] == "free"
        if res["mode"] == "free":
            assert res["wake_method"] == "filament"
            assert int(res.get("wake_panels") or 0) > 0
            assert len(res["field"].get("wake_faces") or []) == int(res["wake_panels"])
    else:
        assert res["mode"] == "fixed"
    assert ("convergence" in res) or ("reference_polars" in res) or ("dataset_case" in res)
    assert res["field"] is not None
    assert len(res["field"]["cp"]) == len(res["field"]["faces"]) > 0
    for row in res.get("density_rows") or []:
        assert row.get("size_label")
        assert int(row["panels"]) > 0
        assert row["field"] is not None and len(row["field"]["cp"]) == row["panels"]
    for row in res.get("polar") or []:
        assert row["field"] is not None and len(row["field"]["cp"]) > 0


def test_multi_lifting_serialization_and_solve_runner_euler(tmp_path):
    mesh, meta = benchmarks.build_benchmark_mesh("euler_tapered_round_fixed_m25", "4x12")
    surf_dict = benchmarks.mesh_to_surface_dict(mesh, bench_id="euler_tapered_round_fixed_m25", meta=meta)
    surf_path = tmp_path / "surface.json"
    surf_path.write_text(json.dumps(surf_dict), encoding="utf-8")

    out_dir = tmp_path / "solve"
    solve_runner.main(
        ["--surface", str(surf_path), "--out", str(out_dir), "--wake", "fixed", "--alpha", "4", "--mach", "0.25"]
    )
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert res["panels"] == 264
    assert res["mach"] == pytest.approx(0.25)
    assert res["CDi"] > 0.0
    assert res["span_efficiency"] is not None
    assert len(res["field"]["cp"]) == 264


@pytest.mark.macro
def test_pipeline_multi_density_mesh_convergence_on_euler_tapered(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    ro_job = pipeline.new_job()
    pipeline.load_benchmark(ro_job, {"id": "euler_tapered_round_fixed_m25"})
    assert ro_job.readonly is True
    job, unlocked = pipeline.unlock_job(ro_job)
    assert job.readonly is False
    assert unlocked["readonly"] is False
    assert unlocked["result"] is None

    pipeline.run_mesh(job, {"alpha": 4.0, "sizes": ["4x12", "8x24"]})
    assert job.state == "meshed", job.error
    assert len(job.mesh_info["multi_meshes"]) == 2
    assert [m["panels"] for m in job.mesh_info["multi_meshes"]] == [264, 936]
    assert all(m.get("size_label") for m in job.mesh_info["multi_meshes"])

    pipeline.run_job(
        job,
        {
            "alpha": 4.0,
            "sizes": ["4x12", "8x24"],
            "wake": "fixed",
            "mach": 0.25,
            "device": "cpu",
            "ncpu": 2,
        },
    )
    assert job.state == "done", job.error
    res = job.result
    assert len(res["density_rows"]) == 2
    assert [r["panels"] for r in res["density_rows"]] == [264, 936]
    assert all(r.get("size_label") for r in res["density_rows"])
    assert res["convergence"]["kind"] == "mesh"
    assert "CL" in res["convergence"]["references"]
    assert res.get("reference_polars") is None
    assert res["density_rows"][1]["field"] is not None


def test_http_endpoints_benchmark_readonly_unlock_and_static_ui(tmp_path, monkeypatch):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    from tools.web import server

    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert "/review/wake" not in html
        assert 'id="designName"' not in html
        assert 'id="benchmarkName"' in html
        assert 'id="unlockCase"' in html
        assert '<option value="compare" hidden disabled>极曲线</option>' in html
        assert 'id="polarSeriesBar"' in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/benchmarks", timeout=5) as resp:
            bench_data = json.loads(resp.read().decode("utf-8"))
        assert any(item["id"] == "euler_ellipse_double" for item in bench_data["benchmarks"])
        assert any(item["id"] == "design_crm" for item in bench_data["benchmarks"])

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=json.dumps({"id": "euler_ellipse_double"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            loaded = json.loads(resp.read().decode("utf-8"))
        assert loaded["readonly"] is True
        assert loaded["result"]["benchmark_id"] == "euler_ellipse_double"
        assert loaded["result"]["convergence"]["references"]["span_efficiency"][0]["value"] == pytest.approx(1.342)

        # Read-only benchmark job rejects mesh/solve mutations with 409
        for endpoint, payload in (
            ("/api/mesh", {"job": loaded["id"], "size": "4x12", "alpha": 4.0}),
            ("/api/solve", {"job": loaded["id"], "size": "8x32", "alpha": 4.0}),
        ):
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}{endpoint}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(bad_req, timeout=5)
            assert err.value.code == 409

        # Unlocking creates a fresh editable job while leaving loaded benchmark intact
        unlock_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/unlock",
            data=json.dumps({"job": loaded["id"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(unlock_req, timeout=5) as resp:
            unlocked = json.loads(resp.read().decode("utf-8"))
        assert unlocked["id"] != loaded["id"]
        assert unlocked["readonly"] is False
        assert unlocked["result"] is None

        # Unlocking a P2-Prop benchmark preserves its default actuator disks for editing.
        prop_ro = pipeline.new_job()
        prop_rec = pipeline.load_benchmark(prop_ro, {"id": "prop_prowim_conv"})
        assert prop_rec["result"]["options"]["disks"]
        _, prop_unlocked = pipeline.unlock_job(prop_ro)
        assert prop_unlocked["mesh_options"]["disks"] == prop_rec["result"]["options"]["disks"]

        # Verify VSPAERO tractor benchmark includes full disk geometry, mirror disk, propulsion counts, and reference_area.
        vsp_prop_ro = pipeline.new_job()
        vsp_prop_rec = pipeline.load_benchmark(vsp_prop_ro, {"id": "prop_vspaero_tractor"})
        vsp_res = vsp_prop_rec["result"]
        assert vsp_res["reference_area"] == pytest.approx(4.0)
        assert vsp_res["propulsion"]["n_disks"] == 1
        assert vsp_res["propulsion"]["n_physical_disks"] == 2
        for fld in (vsp_res["field"], *[row["field"] for row in vsp_res["polar"]]):
            assert len(fld["disks"]) == 2
            assert all(isinstance(d.get("center"), list) and d.get("diameter", 0) > 0 for d in fld["disks"])
            assert any(d.get("is_mirror") for d in fld["disks"])
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify stacked biplane mutual Trefftz CDi & span efficiency via solve_runner
    mesh, meta = benchmarks.build_benchmark_mesh("euler_ellipse_double", "4x12")
    surf_path = tmp_path / "biplane.json"
    surf_path.write_text(json.dumps(benchmarks.mesh_to_surface_dict(mesh, "euler_ellipse_double", meta)), encoding="utf-8")
    out = tmp_path / "biplane_solve"
    solve_runner.main(
        ["--surface", str(surf_path), "--out", str(out), "--wake", "fixed", "--alpha", "4", "--mach", "0.2"]
    )
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert res["CDi_method"] == "parallel_mutual_sheets"
    assert 1.25 < res["span_efficiency"] < 1.40


def test_benchmark_numeric_size_uses_physical_dimensions():
    # TUD-PROWIM Model II (chord=0.24 m, full span 1.496 m): size=0.1 m maps to physical scale (4x14, h̄~0.107 m),
    # not full-scale 30x100 (12,232 faces).
    mesh_conv, meta_conv = benchmarks.build_benchmark_mesh("prop_prowim_conv", 0.1)
    assert meta_conv["tag"] == "4x14"
    assert len(mesh_conv.faces) < 600
    assert 0.05 < meta_conv["edge_median"] < 0.15

    mesh_fine, meta_fine = benchmarks.build_benchmark_mesh("prop_prowim_tip", 0.05)
    assert meta_fine["tag"] == "5x30"
    assert 0.03 < meta_fine["edge_median"] < 0.08

    # 1.0 m x 4.0 m reference wings: size=0.2 m maps to 5x20 (even span for symmetry).
    _, meta_prop = benchmarks.build_benchmark_mesh("prop_vspaero_tractor", 0.2)
    assert meta_prop["tag"] == "5x20"
    _, meta_rect = benchmarks.build_benchmark_mesh("vspaero_rect", 0.2)
    assert meta_rect["tag"] == "5x20"


def test_cancel_preserves_partial_and_previous_results(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)

    # 1) Single-density polar cancelled mid-sweep loads partial_result.json and saves summary.json
    job = pipeline.new_job()
    ro = pipeline.new_job()
    pipeline.load_benchmark(ro, {"id": "vspaero_rect"})
    job, _ = pipeline.unlock_job(ro)
    pipeline.run_mesh(job, {"size": "4x8", "alpha": 4.0})
    assert job.state == "meshed"

    def fake_solve_partial(j, surface, wake, alpha, iterations, reference, **kwargs):
        subdir = kwargs.get("solve_subdir", "solve")
        out_dir = j.run_dir / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        partial = dict(
            mode="fixed_polar",
            polar=[
                dict(alpha=0.0, CL=0.0, CDi=0.0, CD_pressure=0.001, CM_y=0.0, resolved=True),
                dict(alpha=4.0, CL=0.32, CDi=0.008, CD_pressure=0.009, CM_y=-0.01, resolved=True),
            ],
            completed_angles=2,
            requested_angles=4,
            partial=True,
            cancelled=True,
            assembly_device="cpu",
            solve_device="cpu",
        )
        (out_dir / "partial_result.json").write_text(json.dumps(partial), encoding="utf-8")
        raise pipeline.Cancelled("用户取消")

    monkeypatch.setattr(pipeline, "solve", fake_solve_partial)
    pipeline.run_job(job, {"size": "4x8", "alpha": 4.0, "alphas": [0.0, 2.0, 4.0, 6.0], "wake": "fixed", "device": "cpu"})
    assert job.state == "cancelled"
    assert job.result is not None
    assert job.result["cancelled"] is True
    assert job.result["partial"] is True
    assert len(job.result["polar"]) == 2
    assert "2/4" in job.result["warning"]
    assert (job.run_dir / "summary.json").is_file()
    reloaded = pipeline.load_run(job.run_dir.name)
    assert len(reloaded["result"]["polar"]) == 2

    # 2) Cancelled before any partial progress preserves the previous completed result on the job
    prev_result = dict(job.result)

    def fake_solve_immediate_cancel(j, *args, **kwargs):
        (j.run_dir / kwargs.get("solve_subdir", "solve") / "partial_result.json").unlink(missing_ok=True)
        raise pipeline.Cancelled("用户取消")

    monkeypatch.setattr(pipeline, "solve", fake_solve_immediate_cancel)
    pipeline.run_job(job, {"size": "4x8", "alpha": 4.0, "wake": "fixed", "device": "cpu"})
    assert job.state == "cancelled"
    assert job.result == prev_result

    # 3) Multi-density mesh convergence cancelled on 2nd density keeps 1st completed density
    job_md, _ = pipeline.unlock_job(ro)
    pipeline.run_mesh(job_md, {"sizes": ["4x8", "6x12"], "alpha": 4.0})
    assert job_md.state == "meshed"
    calls = {"n": 0}

    def fake_solve_multi_density(j, surface, wake, alpha, iterations, reference, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return dict(mode="fixed", CL=0.31, CD=0.008, CDi=0.007, CM=-0.01,
                        assembly_device="cpu", solve_device="cpu", field={})
        raise pipeline.Cancelled("用户取消")

    monkeypatch.setattr(pipeline, "solve", fake_solve_multi_density)
    pipeline.run_job(job_md, {"sizes": ["4x8", "6x12"], "alpha": 4.0, "wake": "fixed", "device": "cpu"})
    assert job_md.state == "cancelled"
    assert job_md.result is not None
    assert job_md.result["completed_densities"] == 1
    assert job_md.result["requested_densities"] == 2
    assert len(job_md.result["density_rows"]) == 1
    assert "1/2" in job_md.result["warning"]

    # 4) Live free-wake partial snapshot writer produces a valid loadable partial_result.json
    mesh_small, meta_small = benchmarks.build_benchmark_mesh("prop_prowim_conv", "4x8")
    surf_small = tmp_path / "prowim_small.json"
    surf_small.write_text(json.dumps(benchmarks.mesh_to_surface_dict(mesh_small, "prop_prowim_conv", meta_small)), encoding="utf-8")
    partial_out = tmp_path / "live_partial.json"
    solve_runner.solve_free(
        surf_small, 4.0, 1,
        dict(area=float(mesh_small.reference_area), chord=float(mesh_small.reference_chord), point=mesh_small.reference_point.tolist()),
        wake_method="filament", assembly_device="cpu", solve_device="cpu",
        partial_out=partial_out,
        runner_meta=dict(started=0.0, ncpu=2, assembly_device="cpu", solve_device="cpu", compute_gpu_name=None),
    )
    assert partial_out.is_file()
    snap = json.loads(partial_out.read_text(encoding="utf-8"))
    assert snap["mode"] == "free"
    assert snap["partial"] is True
    assert snap["status"] == "cancelled"
    assert len(snap["history"]) >= 1
    assert "cp" in snap["field"]


def test_benchmark_track_switching_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmarks, "TRACK_CACHE_DIR", tmp_path / "track_cache")
    monkeypatch.setattr(pipeline, "RUNS", tmp_path / "runs")

    # Default free-wake benchmark exposes both tracks and defaults to track2.
    job = pipeline.new_job()
    rec = pipeline.load_benchmark(job, {"id": "design_crm"})
    res = rec["result"]
    assert res["available_tracks"] == ["track1", "track2"]
    assert res["active_track"] == "track2"
    assert res.get("solver_fingerprint")

    # Switching a fast benchmark (euler_ellipse_double) to track1 via explicit request returns fixed wake.
    job_t1 = pipeline.new_job()
    rec_t1 = pipeline.load_benchmark(job_t1, {"id": "euler_ellipse_double", "track": "track1"})
    assert rec_t1["result"]["active_track"] == "track1"
    assert rec_t1["result"]["available_tracks"] == ["track1", "track2"]
    assert rec_t1["result"]["mode"] == "fixed"

    # Invalid track raises cleanly.
    with pytest.raises(ValueError):
        benchmarks.load_benchmark_record("design_crm", track="track9")

