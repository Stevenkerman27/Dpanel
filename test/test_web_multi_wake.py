import copy
import json

import numpy as np
import pytest

from panel.p1_steady_free_wake import prepare_wake_material
from tools.web import params, pipeline, solve_runner


def test_partial_free_sweep_preserves_fields(tmp_path, monkeypatch):
    def solve(surface, alpha, *args, **kwargs):
        if alpha in (-5, 4):
            raise ArithmeticError("invalid wake")
        return dict(CL=alpha, CD=0., CM=0., converged=True, wall_vertices=1,
                    field=dict(vertices=[[0, 0, 0], [1, 0, alpha]], faces=[], cp=[alpha]))

    monkeypatch.setattr(solve_runner, "solve_free", solve)
    solve_runner.main(["--surface", "unused", "--out", str(tmp_path), "--wake", "free",
                       "--fields", "--alphas", "-5", "0", "4", "8"])
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    rows = result["polar"]
    assert [r["resolved"] for r in rows] == [False, True, False, True]
    assert rows[2]["error"] == "ArithmeticError: invalid wake"
    assert rows[1]["field"]["cp"] == [0]
    assert rows[3]["field"]["wake_vertices"] == [[1, 0, 8]]


@pytest.mark.parametrize("obstacle", [False, True])
def test_web_cad_wakes_share_wall_solve_and_keep_separate_circulation(tmp_path, obstacle):
    pytest.importorskip("gmsh")
    main = copy.deepcopy(params.GRASS_DEFAULTS)
    tail = copy.deepcopy(main)
    tail["chord"] = [c * .55 for c in tail["chord"]]
    tail["leading_edge_xyz"] = [[v * .52 for v in p] for p in tail["leading_edge_xyz"]]
    parts = [
        dict(kind="wing", params=dict(grass_sections=main)),
        dict(kind="wing", origin=[1.6, 0., .65], params=dict(grass_sections=tail)),
    ]
    if obstacle:
        parts.append(dict(kind="body", params=dict(center_x=2.6, center_z=0.,
                                                   length=.8, diameter=.64)))
    job = pipeline.Job(tmp_path)
    build = pipeline.build(job, dict(parts=parts))
    surface, info = pipeline.mesh_surface(job, build["params"], .22, 4., ncpu=1)
    data = json.loads(surface.read_text(encoding="utf-8"))
    assert info["wake_groups"] == 2
    assert build["parts"]["wings"][1]["origin"] == [1.6, 0., .65]
    mesh, _ = solve_runner.load_p1_model(surface, data, build["reference"])
    main_group, tail_group = mesh.groups
    assert len(mesh.faces) == 2 * info["panels"]
    assert not np.intersect1d(main_group.face_ids, tail_group.face_ids).size
    assert np.all(np.linalg.norm(main_group.gamma_hat, axis=0) > 0)
    assert np.all(np.linalg.norm(tail_group.gamma_hat, axis=0) > 0)

    fixed = solve_runner.solve_fixed(surface, 4., build["reference"])
    assert np.isfinite(fixed["field"]["cp"]).all()
    assert len(fixed["field"]["cp"]) == info["panels"]
    assert fixed["nonlinear"]["pressure_rms"] < 1e-4
    assert [row["group"] for row in fixed["group_rows"]] == ["wing", "wing_1"]
    if not obstacle:
        assert sum(row["CL_pressure"] for row in fixed["group_rows"]) == pytest.approx(fixed["CL"])
        return

    assert len(main_group.contact_pairs) > 0
    assert len(tail_group.contact_pairs) == 0
    assert main_group.te_xyz[:, 0].max() < 1.5
    xyz = main_group.wake_xyz
    material = prepare_wake_material(main_group, streamwise=True)
    ray = material.used[np.abs(xyz[material.used, 1]) < 1e-9]
    upstream = ray[np.argmax(xyz[ray, 0] * (xyz[ray, 0] < 2.6))]
    downstream = ray[xyz[ray, 0] > 2.6]
    entry = downstream[np.argmin(xyz[downstream, 0])]
    endpoint = downstream[np.argmax(xyz[downstream, 0])]
    assert upstream in material.attachments and entry in material.attachments
    assert xyz[upstream, 0] < 2.6 < xyz[entry, 0]
    lengths = material.streamwise_integral @ np.ones(len(xyz))
    assert lengths[endpoint] == pytest.approx(xyz[endpoint, 0] - xyz[entry, 0], abs=1e-8)
    free = solve_runner.solve_free(surface, 4., 1, build["reference"], wake_method="filament")
    assert (free["wake_method_requested"], free["wake_method"]) == ("filament", "sheet")
    assert free["iterations"] == 1
    assert free["history"][-1]["jump_rms"] < 1e-10
