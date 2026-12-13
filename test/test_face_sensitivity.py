from dataclasses import replace
import numpy as np
from panel.face_sensitivity import face_sensitivity
from panel.p1_symmetry import mirror_indices
from panel.p1_lifting_g2 import solve_multi
from tools.design_library import design_mesh
from tools.web import pipeline


def test_normal_motion():
    m = design_mesh("bwb", n=4)
    loads, fields = face_sensitivity(m, 4.)
    face = np.argmax(m.xyz[m.faces, 2].mean(axis=1))
    ids = m.faces[face]
    a,b,c = m.xyz[ids]
    n = np.cross(b-a,c-a)
    d = np.zeros_like(m.xyz)
    d[ids] = n/np.linalg.norm(n)
    pair = mirror_indices(m.xyz, 1e-9)
    d[pair[ids]] = d[ids]*[1.,-1.,1.]
    d[pair == np.arange(len(d)), 1] = 0.
    def evaluate(step):
        groups = tuple(replace(g, wake_xyz=g.wake_xyz+step*d[g.wake_wall_indices]) for g in m.groups)
        res = solve_multi(replace(m, xyz=m.xyz+step*d, groups=groups),4.,kutta="pressure")
        return np.array([res["CL"],res["CD_pressure"]])
    np.testing.assert_allclose(loads, evaluate(0.), atol=1e-7)
    fd = (evaluate(1e-5)-evaluate(-1e-5))/2e-5
    np.testing.assert_allclose([fields["dCL_dn"][face], fields["dCD_dn"][face]], fd,
                               rtol=2e-4, atol=2e-6)


def test_load_geometry_then_mesh(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    job = pipeline.new_job()
    record = pipeline.load_design(job, dict(name="crm"))
    assert not record["mesh"] and not job.mesh_info and job.state == "built"
    counts = []
    for size in (.21,.14):
        assert not pipeline.mesh_matches(job,size,5)
        pipeline.run_mesh(job, dict(size=size,alpha=4))
        assert job.state == "meshed", job.error
        assert pipeline.mesh_matches(job,size,12)
        counts.append(job.mesh_info["panels"])
    assert counts[1] > counts[0]

