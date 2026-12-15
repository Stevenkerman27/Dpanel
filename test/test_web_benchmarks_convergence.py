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
        "euler_tapered",
        "euler_ellipse",
        "euler_crescent",
        "euler_ellipse_double",
        "euler_crescent_double",
        "vspaero_rect",
        "eng_tandem",
        "tier_taper10",
        "amr_taper10",
    ):
        assert req in ids


@pytest.mark.parametrize(
    "bench_id",
    [
        "euler_tapered",
        "euler_ellipse",
        "euler_crescent",
        "euler_ellipse_double",
        "euler_crescent_double",
        "vspaero_rect",
        "eng_tandem",
        "tier_crm",
        "amr_taper10",
    ],
)
def test_load_benchmark_job_populates_geometry_mesh_and_charts(tmp_path, monkeypatch, bench_id):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    job = pipeline.new_job()
    record = pipeline.load_benchmark(job, {"id": bench_id})
    assert record["build"]["design"]["name"] == bench_id
    assert len(record["mesh"]["faces"]) > 0
    assert (tmp_path / job.run_dir.name / "mesh" / "surface.json").is_file()
    res = record["result"]
    assert res["benchmark_id"] == bench_id
    assert ("convergence" in res) or ("reference_polars" in res)


def test_multi_lifting_serialization_and_solve_runner_euler(tmp_path):
    mesh, meta = benchmarks.build_benchmark_mesh("euler_tapered", "4x12")
    surf_dict = benchmarks.mesh_to_surface_dict(mesh, bench_id="euler_tapered", meta=meta)
    surf_path = tmp_path / "surface.json"
    surf_path.write_text(json.dumps(surf_dict), encoding="utf-8")

    out_dir = tmp_path / "solve"
    solve_runner.main(
        ["--surface", str(surf_path), "--out", str(out_dir), "--wake", "fixed", "--alpha", "4", "--mach", "0.25"]
    )
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert res["panels"] == 208
    assert res["mach"] == pytest.approx(0.25)
    assert res["CDi"] > 0.0
    assert res["span_efficiency"] is not None
    assert len(res["field"]["cp"]) == 208


def test_pipeline_multi_density_mesh_convergence_on_euler_tapered(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    job = pipeline.new_job()
    pipeline.load_benchmark(job, {"id": "euler_tapered"})

    pipeline.run_mesh(job, {"alpha": 4.0, "sizes": ["4x12", "8x24"]})
    assert job.state == "meshed", job.error
    assert len(job.mesh_info["multi_meshes"]) == 2
    assert [m["panels"] for m in job.mesh_info["multi_meshes"]] == [208, 800]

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
    assert [r["panels"] for r in res["density_rows"]] == [208, 800]
    assert res["convergence"]["kind"] == "mesh"
    assert "CL" in res["convergence"]["references"]
    assert res["reference_polars"] is not None
    assert res["density_rows"][1]["field"] is not None


def test_http_endpoints_benchmark_and_multi_alpha_euler_double(tmp_path, monkeypatch):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from tools.web import server

    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/benchmarks", timeout=5) as resp:
            bench_data = json.loads(resp.read().decode("utf-8"))
        assert any(item["id"] == "euler_ellipse_double" for item in bench_data["benchmarks"])

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=json.dumps({"id": "euler_ellipse_double"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            loaded = json.loads(resp.read().decode("utf-8"))
        assert loaded["result"]["benchmark_id"] == "euler_ellipse_double"
        assert loaded["result"]["convergence"]["references"]["span_efficiency"][0]["value"] == pytest.approx(1.342)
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
