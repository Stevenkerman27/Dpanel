import json


from tools.web import params, pipeline


def sections():
    return dict(leading_edge_xyz=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                chord=[1.0, 0.5], twist_radians=[0.0, 0.0],
                cst=[[0.0] * 18, [0.0] * 18])


def test_default_geometry_is_five_section_trapezoid():
    p, _ = params.normalise({"grass_sections": params.GRASS_DEFAULTS})
    sections = p["grass_sections"]
    assert len(sections["chord"]) == 5
    assert sections["leading_edge_xyz"] == [
        [0.0, 0.0, 0.0], [0.05, 0.5, 0.05], [0.1, 1.0, 0.1],
        [0.15, 1.5, 0.15], [0.2, 2.0, 0.2],
    ]


def test_run_history_loads_complete_run_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    run_id = "20261122-120000-a1b2c3"
    run_dir = tmp_path / run_id
    (run_dir / "mesh").mkdir(parents=True)
    geometry = dict(grass_sections=sections())
    build = dict(parts=dict(wing=geometry, bodies=[]), mesh=dict(vertices=[], faces=[]))
    result = dict(CL=0.4, options=dict(size=0.2, alpha=4, wake="fixed", iterations=12))
    for name, data in (("params.json", geometry), ("bodies.json", []), ("build.json", build),
                       ("mesh_info.json", dict(panels=1)), ("mesh_options.json", dict(size=0.2, alpha=4)),
                       ("summary.json", result), ("opt_result.json", {"iterations":1}),
                       ("opt_options.json", dict(objective="induced", iterations=5))):
        (run_dir / name).write_text(json.dumps(data), encoding="utf-8")
    (run_dir / "mesh" / "surface.json").write_text(json.dumps(dict(
        coordinates=[[0, 0, 0]], faces=[[0, 0, 0]], wake_faces=[], mirror=False)), encoding="utf-8")
    (run_dir / "solve.log").write_text("solve complete\n", encoding="utf-8")

    assert [item["id"] for item in pipeline.list_runs()] == [run_id]
    loaded = pipeline.load_run(run_id)
    assert loaded["result"]["CL"] == 0.4
    assert loaded["mesh"]["size"] == 0.2
    assert loaded["mesh_info"]["panels"] == 1
    assert loaded["log"] == ["solve complete"]
