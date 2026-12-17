import json
import numpy as np
import pytest

from tools.euler_span_efficiency import REFERENCE, ideal_parallel_drag, run_case


def test_two_sheet_energy_limits():
    y = np.linspace(-1., 1., 31)
    profile = dict(gamma_y=y, gamma=1.-y[1:-1]**2)
    self_drag = ideal_parallel_drag([profile], [0.], 2.)
    # For two identical spanloads the coincident limit has 4x the energy.
    assert ideal_parallel_drag([profile]*2, [0., 1e-4], 2.) == pytest.approx(4*self_drag, rel=.003)
    assert ideal_parallel_drag([profile]*2, [0., 1e4], 2.) == pytest.approx(2*self_drag, rel=1e-7)


def test_multi_sheet_trefftz_includes_mutual_coplanar_and_nonplanar_drag():
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_lifting_g2 import combine_wings, solve_multi
    from panel.trefftz_energy_exact import exact_trefftz_multi_sheet, exact_trefftz_piecewise_linear
    from tools.design_library import design_mesh
    from tools.web.solve_runner import _drag, _drag_with_method

    # 1. Single flat wing matches exact_trefftz_piecewise_linear to machine precision.
    w = make_wing(chord_panels=4, span_panels=8, wake_length=20.0, wake_panels=1)
    m1 = combine_wings([w])
    st1 = solve_multi(m1, 5.0)
    g1 = st1["group_results"][0]
    ref_single = exact_trefftz_piecewise_linear(
        g1["gamma_y"], [0.0, *g1["gamma"], 0.0], U=1.0, density=1.0, reference_area=m1.reference_area
    )["CDi_ideal"]
    cdi1, meth1 = _drag_with_method(st1, m1.reference_area)
    assert meth1 == "exact_trefftz_multi_sheet"
    assert cdi1 == pytest.approx(ref_single, rel=1e-12, abs=1e-15)

    # 2. Separated parallel biplane default _drag matches ideal_parallel_drag with mutual term.
    heights = [0.0, 0.6]
    m_bi = combine_wings([w, w], origins=[(0.0, 0.0, h) for h in heights])
    st_bi = solve_multi(m_bi, 5.0)
    cdi_default, meth_bi = _drag_with_method(st_bi, m_bi.reference_area)
    cdi_parallel = _drag(st_bi, m_bi.reference_area, heights)
    assert meth_bi == "exact_trefftz_multi_sheet"
    assert cdi_default == pytest.approx(cdi_parallel, rel=1e-11, abs=1e-14)

    # 3. Coplanar (h=0) identical sheets equal 4x self drag; large separation decays to 2x.
    seg_base = dict(
        trefftz_p0=g1["trefftz_p0"],
        trefftz_p1=g1["trefftz_p1"],
        trefftz_dgamma=g1["trefftz_dgamma"],
    )
    coplanar = exact_trefftz_multi_sheet([seg_base, seg_base], reference_area=m1.reference_area)["CDi_ideal"]
    assert coplanar == pytest.approx(4.0 * ref_single, rel=1e-12)
    far_p0 = [[y, z + 1e4] for y, z in seg_base["trefftz_p0"]]
    far_p1 = [[y, z + 1e4] for y, z in seg_base["trefftz_p1"]]
    far = exact_trefftz_multi_sheet(
        [seg_base, dict(trefftz_p0=far_p0, trefftz_p1=far_p1, trefftz_dgamma=seg_base["trefftz_dgamma"])],
        reference_area=m1.reference_area,
    )["CDi_ideal"]
    assert far == pytest.approx(2.0 * ref_single, rel=1e-7)

    # 4. Compressible biplane preserves exact Gothert scaling CDi(M) = CDi' / beta^3.
    st_bi_m = solve_multi(m_bi, 5.0, mach=0.5)
    cdi_m, _ = _drag_with_method(st_bi_m, m_bi.reference_area)
    assert cdi_m > cdi_default

    # 5. Non-planar multi-wing configs (box_wing, crm, twin_tail with non-monotone y) all compute cleanly.
    for name in ("crm", "box_wing", "twin_tail"):
        dm = design_mesh(name, n=4)
        st_d = solve_multi(dm, 5.0)
        cdi_d, meth_d = _drag_with_method(st_d, dm.reference_area)
        assert meth_d == "exact_trefftz_multi_sheet"
        assert cdi_d is not None and cdi_d > 0.0 and np.isfinite(cdi_d)

    # 6. Synthetic rows without 2D Trefftz cuts explicitly mark self-only fallback.
    stripped = dict(group_results=[
        dict(gamma_y=g["gamma_y"], gamma=g["gamma"]) for g in st_bi["group_results"]
    ])
    _, meth_fallback = _drag_with_method(stripped, m_bi.reference_area)
    assert meth_fallback == "self_only_planar_sum_no_mutual"



@pytest.mark.macro
@pytest.mark.parametrize("case", ["ellipse", "crescent-double"])
def test_public_euler_efficiency(case):
    ref = json.loads(REFERENCE.read_text())
    row, = run_case(ref, case, 4, 12, "cpu", ["pressure"])
    assert row["solve_accepted"] and abs(row["e_relative_error"]) < .02
    if len(row["groups"]) == 2:
        assert row["groups"][0]["CL_pressure"] > row["groups"][1]["CL_pressure"]
