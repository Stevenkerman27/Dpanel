import pytest

from tools.variational_circulation import section


def test_attached_limits_and_independent_pressure_integral():
    sharp = section(.001, 4.)
    assert sharp["gamma"] == pytest.approx(sharp["sharp_limit"], rel=.001)
    assert abs(section(1., 4.)["gamma"]) < 1e-10
    assert abs(section(.05, 0.)["gamma"]) < 1e-10
    for d in (.001, .05, .5):
        positive = section(d, 4.)
        assert positive["curvature"] > 0
        assert positive["cl_pressure"] == pytest.approx(positive["cl_gamma"], abs=1e-5)
        assert section(d, -4.)["gamma"] == pytest.approx(-positive["gamma"], abs=1e-9)
        assert section(d, 4., order=256)["gamma"] == pytest.approx(positive["gamma"], abs=1e-5)
