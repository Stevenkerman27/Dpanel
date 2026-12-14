from dataclasses import replace
import numpy as np
import pytest

from panel.adjoint_amr import adaptive_solve, frozen_gradient, insert_rows
from panel.automatic_wake import freestream_wake
from panel.p1_filament_free_wake import line_target, structured_wake, ribbon_quadrature
from panel.p1_lifting_g2 import solve_multi
from panel.p1_symmetry import mirror_indices
from panel.wake_far_field import wall_extension
from tools.concept_sweep import configuration_meshes


def model():
    return dict(configuration_meshes(engineering=True))["swept30"]


def test_wall_and_wake_adjoint():
    mesh = freestream_wake(model(), 8.)
    g, = mesh.groups
    w = g.wake_xyz.copy()
    w[structured_wake(g)[1:],2] += .01*np.arange(8)[:,None]**2
    mesh = replace(mesh, groups=(replace(g, wake_xyz=w),))
    grad = frozen_gradient(mesh, 8., "free_filament", (1.,2.))
    def objective(x, wake):
        m = replace(mesh, xyz=x, groups=(replace(g, wake_xyz=wake),))
        m = wall_extension(m, 8.)
        state = solve_multi(ribbon_quadrature(m, {g.name:structured_wake(m.groups[0])}),8.,
                            symmetry=False)
        return state["CL"]+2*state["CD_pressure"]
    rng = np.random.default_rng(42)
    for key, x in (("wall",mesh.xyz), ("wake",w)):
        d = rng.normal(size=x.shape)
        ids = g.wake_attachment_nodes
        d[g.wake_wall_indices[ids] if key=="wall" else ids] = 0
        def at(h):
            return objective(x+h*d,w) if key=="wall" else objective(mesh.xyz,w+h*d)
        fd = (at(1e-6)-at(-1e-6))/2e-6
        adj = np.sum(d*grad[key])
        print(key,abs(adj/fd-1))
        assert abs(adj/fd-1)<1e-4


def test_insert_uniform_flow():
    mesh = freestream_wake(model(),20.)
    g, = mesh.groups
    new = insert_rows(g,[0,3])
    grid = structured_wake(new)
    xyz = new.wake_xyz[grid]
    assert len(grid)==11
    np.testing.assert_array_equal(xyz[0],g.wake_xyz[g.wake_attachment_nodes])
    v = np.broadcast_to([np.cos(np.radians(20)),0.,np.sin(np.radians(20))],xyz[1:].shape)
    target = line_target(xyz,v,np.linalg.norm(np.diff(xyz,axis=0),axis=2))
    assert np.max(abs(target-xyz))<1e-12
    mirror_indices(new.wake_xyz,1e-10)


@pytest.mark.parametrize("mode", ["fixed","free_filament","free_sheet"])
def test_adaptive_round(mode):
    mesh = model()
    r = adaptive_solve(mesh, 4., wake_mode=mode, rounds=1, wake_insert_rows=1)
    m = r["mesh"]
    assert r["converged"] and len(m.faces)>len(mesh.faces)
    a,b,c = m.xyz[m.faces].transpose(1,0,2)
    assert np.all(np.linalg.norm(np.cross(b-a,c-a),axis=1)>0)
    mirror_indices(m.xyz,1e-10)
    g, = m.groups
    ids = g.wake_attachment_nodes
    np.testing.assert_array_equal(g.wake_xyz[ids],m.xyz[g.wake_wall_indices[ids]])
    assert len(structured_wake(g))==9+(mode!="fixed")
    if mode!="fixed":
        assert r["history"][0]["map_rms"]<.2

