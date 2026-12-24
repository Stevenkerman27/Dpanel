import json

import numpy as np
import pytest
import torch

from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import assemble_multi, combine_wings, solve_multi
from panel.p1_steady_free_wake import reassemble_wake_only, solve_steady_free_wake, with_wake_xyz


def fixture(two=False):
    wing=make_wing(chord_panels=3,span_panels=3,wake_panels=2,camber=.02)
    if two:
        tail=make_wing(chord_panels=3,span_panels=3,wake_panels=2,span=1.8,chord=.55)
        return combine_wings([wing,tail],names=["main","tail"],origins=[(0,0,0),(1.6,0,.35)])
    return combine_wings([wing],names=["main"],origins=[(0,0,0)])


def test_duffy_rule_does_not_use_numpy_lapack(monkeypatch):
    from panel.p1_galerkin_wall import _duffy_rule
    monkeypatch.setattr(np.linalg,"eigvalsh",lambda *args: pytest.fail("NumPy LAPACK called"))
    bary,weights=_duffy_rule(5)
    np.testing.assert_allclose(weights.sum(),.5,atol=1e-14)
    np.testing.assert_allclose(weights @ bary,np.full(3,1./6.),atol=1e-14)


@pytest.mark.parametrize("two",[False,True])
def test_changed_wake_cached_assembly_matches_full(two):
    mesh=fixture(two)
    ops=assemble_galerkin_multi(mesh,order=2)
    coordinates={}
    for group in mesh.groups:
        xyz=group.wake_xyz.copy()
        xyz[:,2]+=.03*np.maximum(xyz[:,0]-xyz[:,0].min(),0.)
        coordinates[group.name]=xyz
    changed=with_wake_xyz(mesh,coordinates)
    cached=reassemble_wake_only(changed,ops)
    full=assemble_galerkin_multi(changed,order=2)
    for key in ("A","W","M","b_xyz","J","K","grad"):
        if cached[key] is None and full[key] is None:
            continue
        np.testing.assert_allclose(cached[key],full[key],rtol=2e-12,atol=2e-12,err_msg=key)
    assert not np.allclose(ops["W"],cached["W"])


def test_free_wake_initial_state_uses_galerkin():
    mesh=fixture()
    fixed=solve_multi(mesh,5.,kutta="signed_speed",galerkin_order=2)
    result=solve_steady_free_wake(mesh,5.,kutta="signed_speed",iterations=1,
                                  galerkin_order=2)
    np.testing.assert_allclose(result["history"][0]["CL"],fixed["CL"],rtol=1e-10,atol=1e-10)
    assert result["state"]["wall_formulation"]=="galerkin"
    assert result["history"][0]["wall_dual_rms"] is not None


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_galerkin_cuda_matches_cpu():
    mesh=fixture()
    ops=assemble_galerkin_multi(mesh,order=2)
    cpu=solve_multi(mesh,5.,operators=ops,device="cpu")
    gpu=solve_multi(mesh,5.,operators=ops,device="cuda")
    for key in ("mu","gamma","CL","CD_pressure","CM_y","wall_dual_rms"):
        np.testing.assert_allclose(cpu[key],gpu[key],rtol=3e-5,atol=3e-7,err_msg=key)


@pytest.mark.macro
def test_live_fixed_wake_chord_refinement():
    values=[]
    for chord in (8,12):
        wing=make_wing(chord_panels=chord,span_panels=8,wake_length=5.,wake_panels=2)
        mesh=combine_wings([wing],reference_chord=1.,reference_area=4.,
                           reference_point=np.array([.25,0.,0.]))
        state=solve_multi(mesh,4.,max_nfev=150)
        assert state["nonlinear"]["success"]
        values.append(state["CL"])
    assert all(.2 < value < .3 for value in values)
    assert abs(values[1]-values[0])/abs(values[1]) < .03


def test_defaults_and_zero_incidence_quadrature_sensitivity():
    wing=make_wing(chord_panels=4,span_panels=4,wake_panels=2)
    mesh=combine_wings([wing])
    default=solve_multi(mesh,0.)
    fine=solve_multi(mesh,0.,galerkin_order=5)
    assert default["wall_formulation"]=="galerkin"
    assert abs(default["CL"]) < .001
    assert abs(fine["CL"]) < max(1e-13, abs(default["CL"])/5)
    with pytest.raises(TypeError,match="wall_formulation"):
        solve_multi(mesh,5.,wall_formulation="collocation")
    with pytest.raises(ValueError,match="requires Galerkin"):
        solve_multi(mesh,5.,operators=assemble_multi(mesh))


def test_web_fixed_and_free_start_on_same_weak_model(tmp_path):
    from tools.web.solve_runner import solve_fixed, solve_free
    wing=make_wing(chord_panels=3,span_panels=4,wake_panels=2)
    xyz=np.vstack([wing.xyz,wing.wake_xyz])
    wake=wing.wake_faces+len(wing.xyz)
    wall_half=wing.faces[wing.xyz[wing.faces][:,:,1].mean(axis=1)>1e-9]
    wake_half=wake[xyz[wake][:,:,1].mean(axis=1)>1e-9]
    used=np.unique(np.r_[wall_half.ravel(),wake_half.ravel(),wing.te_geo[2:]])
    indices={int(v):k for k,v in enumerate(used)}
    def remap(a):
        return np.vectorize(indices.__getitem__)(a).tolist()
    te=np.stack((wing.te_geo[2:],wing.te_geo[2:]),axis=1)
    surface=tmp_path/"surface.json"
    surface.write_text(json.dumps(dict(coordinates=xyz[used].tolist(),faces=remap(wall_half),
        wake_faces=remap(wake_half),trailing_edges=remap(te),
        gamma_stations=wing.gamma_y[2:].tolist(),reference_chord=wing.chord,
        reference_area=wing.reference_area,reference_point=[0,0,0])))
    reference=dict(area=wing.reference_area,chord=wing.chord,point=[0,0,0])
    fixed=solve_fixed(surface,4.,reference)
    free=solve_free(surface,4.,0,reference)
    filament=solve_free(surface,4.,1,reference,wake_method="filament")
    assert fixed["wall_formulation"]==free["wall_formulation"]=="galerkin"
    assert fixed["CL_gamma"] > 0. and free["CL_gamma"] > 0.
    from panel.wake_far_field import wall_extension
    from panel.automatic_wake import freestream_wake
    from panel.p1_lifting_g2 import solve_multi
    from tools.web.solve_runner import load_p1_model
    model, _ = load_p1_model(surface, json.loads(surface.read_text()), reference)
    from panel.p1_filament_free_wake import structure_cad_wake
    for reference_mesh, value in ((model, fixed), (wall_extension(model, 4.), free)):
        independent = solve_multi(reference_mesh, 4.)
        for key in ("CL","CL_gamma"):
            np.testing.assert_allclose(independent[key],value[key],rtol=1e-12,atol=1e-12)
    initial = wall_extension(freestream_wake(structure_cad_wake(model, wake_panels=8), 4.), 4.)
    np.testing.assert_allclose(solve_multi(initial,4.)["CL"],filament["history"][0]["CL"],
                               rtol=1e-10,atol=1e-10)
    assert filament["wake_method"]=="filament"
    assert filament["geometry_stable"] is None
    assert filament["iterations"]==1
    with pytest.raises(TypeError,match="wall_formulation"):
        solve_free(surface,4.,1,reference,wall_formulation="collocation",wake_method="filament")
    assert len(fixed["field"]["cp"])==len(wall_half)
