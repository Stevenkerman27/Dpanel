import numpy as np
import pytest

from panel.p1_lifting_g2 import solve_multi, FixedWakePolarSolver
from tools.material_equilibrium import biplane


@pytest.mark.parametrize("symmetry", [True, False])
@pytest.mark.parametrize("kutta", ["pressure", "signed_speed", "potential_jump"])
def test_same_loads(symmetry, kutta):
    mesh = biplane(4, 3)
    solver = FixedWakePolarSolver(mesh, symmetry=symmetry, kutta=kutta)
    for alpha in [-5., 0., 2., 8., 20., 4.]:
        result = solver.solve(alpha)
        expected = solve_multi(mesh, alpha, symmetry=symmetry, kutta=kutta)
        for k in ("CL","CD_pressure","CM_y"):
            assert abs(result[k]-expected[k]) < 1e-10, (alpha, k, result[k], expected[k])


def test_web_active_set_changes(tmp_path):
    import json
    from tools.web.solve_runner import main
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_symmetry import mirror_faces
    mesh = make_wing(chord_panels=4, span_panels=6)
    surface = tmp_path/"surface.json"
    surface.write_text(json.dumps(dict(schema="dpanel.full_wall.v1", coordinates=mesh.xyz.tolist(),
        faces=mirror_faces(mesh.xyz,mesh.faces).tolist(), reference_area=mesh.reference_area, reference_chord=1.)))
    main(["--surface",str(surface),"--out",str(tmp_path),"--alphas","4","0","4","--ncpu","1"])
    report = json.loads((tmp_path/"result.json").read_text())
    first, zero, repeat = report["polar"]
    assert first["CDi"] > 0 and zero["CDi"] == 0
    assert abs(first["CL"]-repeat["CL"]) < 1e-10
    assert report["topologies"] == 2


def test_single_factorization(monkeypatch):
    import torch
    import panel.p1_galerkin_wall as wall
    calls = []
    def count(obj, name):
        orig = getattr(obj, name)
        def wrapped(*args, **kwargs):
            calls.append(name)
            return orig(*args, **kwargs)
        monkeypatch.setattr(obj, name, wrapped)
    count(wall, "assemble_galerkin_multi")
    count(torch.linalg, "cholesky")
    solver = FixedWakePolarSolver(biplane(4,3))
    for alpha in (2,4,6):
        solver.solve(alpha)
    assert calls.count("assemble_galerkin_multi") == calls.count("cholesky") == 1
    assert solver.warm_starts >= 1

