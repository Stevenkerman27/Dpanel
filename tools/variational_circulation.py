"""Attached 2-D modified Zhukovsky family: Taha (2026), equations 20-23."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import roots_legendre


def section(bluntness, alpha_deg, *, order=128, thickness=.1):
    """Unit speed, C=1, clockwise circulation positive. Integrate to infinity."""
    if not 0 < bluntness <= 1 or order < 8 or thickness < 0:
        raise ValueError("Use 0 < D <= 1, nonnegative thickness and order >= 8")
    eps = 4*thickness/(3*np.sqrt(3))
    a = 1+eps
    k = (1-bluntness)/(1+bluntness)
    alpha = np.deg2rad(alpha_deg)
    u = np.exp(-1j*alpha)
    q, w = roots_legendre(order)
    # Gauss points on both semicircles, clustered at nose and tail.
    theta = np.pi/2 * np.r_[q+1, -q-1]
    wt = np.pi/2 * np.tile(w, 2)
    ray = np.exp(1j*theta)
    r = 2*a/(1-q[:, None])
    zeta = r*ray
    weight = .5*r**3/a*w[:, None]*wt

    def fields(z):
        jac = 1-k/(z-eps)**2
        dj = 2*k/(z-eps)**3
        v0 = (u-u.conjugate()*(a/z)**2)/jac
        v1 = 1j*a/z/jac
        d0 = (2*u.conjugate()*a*a/z**3-v0*dj)/jac
        d1 = (-1j*a/z**2-v1*dj)/jac
        return v0, v1, d0, d1, jac

    # |acceleration|^2 dA = |v dv/dzeta|^2 dA_zeta; g = Gamma/(2 pi a).
    v0, v1, d0, d1, _ = fields(zeta)
    acc = (v0*d0, v0*d1+v1*d0, v1*d1)
    coef = np.zeros(5)
    for i, ai in enumerate(acc):
        for j, aj in enumerate(acc):
            coef[i+j] += .5*np.sum(weight*(ai*aj.conjugate()).real)
    cost = Polynomial(coef)
    roots = cost.deriv().roots()
    minima = [s.real for s in roots if abs(s.imag) < 1e-9 and cost.deriv(2)(s.real) > 0]
    g = min(minima, key=cost)
    gamma = 2*np.pi*a*g
    # Independent wall pressure integral on the mapped circle.
    v0, v1, _, _, jac = fields(a*ray)
    cp = 1-abs(v0+g*v1)**2
    force = -np.sum(wt*cp*jac*a*ray)
    chord = 2*a+k*(1+1/(1+2*eps))
    return dict(D=bluntness, tau=thickness, alpha_deg=alpha_deg, order=order, gamma=gamma,
                sharp_limit=4*np.pi*a*np.sin(alpha), minima=len(minima),
                curvature=cost.deriv(2)(g)/(2*np.pi*a)**2,
                cl_pressure=(force*u).imag/chord, cl_gamma=2*gamma/chord)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["rounding"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [section(d, alpha, order=n) for d in (.001, .01, .05, .1, .25, .5, 1.)
            for alpha in (-4., 0., 4.) for n in (64, 128, 256)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("D, Gamma/Gamma_K (4 deg), change 128 -> 256")
    for mid, fine in zip(rows[7::9], rows[8::9]):
        print("%.3f %+.7f %.3g" % (fine["D"], fine["gamma"]/fine["sharp_limit"],
              abs(fine["gamma"]-mid["gamma"])/fine["sharp_limit"]))


if __name__ == "__main__":
    main()
