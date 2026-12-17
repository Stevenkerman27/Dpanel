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
    [item["id"] for item in benchmarks.list_benchmarks()],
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
    else:
        assert res["mode"] == "fixed"
    assert ("convergence" in res) or ("reference_polars" in res)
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
