"""Half-ray doublet strip influence with a P1 jump on its release segment."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import torch


@lru_cache(maxsize=8)
def _span_rule(order):
    x, w = np.polynomial.legendre.leggauss(order)
    t = (1.+x)*.5
    return t, .5*w[:, None]*np.stack((1.-t, t), axis=1)


def _ray_moments(axial, transverse, core, direction, *, velocity):
    """Streamwise integral of 1/R³ and optionally its field gradient."""
    b2 = (transverse*transverse).sum(-1)+core*core
    radius = torch.sqrt(b2+axial.square())
    away = axial < 0.
    # Upstream, avoid cancellation of 1 + axial / radius. Downstream,
    # rationalize radius - axial to preserve accuracy close to a ray.
    delta = torch.where(away, radius-axial, torch.ones_like(radius))
    b2_down = torch.where(away, torch.ones_like(b2), b2)
    if bool((~away & (b2 == 0.)).any()):
        raise ValueError('Unregularized field point lies on a quadrature ray')
    moment = torch.where(away, 1./(radius*delta), (1.+axial/radius)/b2_down)
    if not velocity:
        return moment, None
    dr = (transverse+axial[..., None]*direction)/radius[..., None]
    grad_up = -moment[..., None]*(dr/radius[..., None]+(dr-direction)/delta[..., None])
    inv_r3 = radius.pow(-3)
    grad_down = (direction*inv_r3[..., None]
                 - transverse*((axial*inv_r3+2.*moment)/b2_down)[..., None])
    gradient = torch.where(away[..., None], grad_up, grad_down)
    return moment, gradient


def _geometry(targets, starts, ends, direction, core, target_block):
    if target_block < 1 or not math.isfinite(core) or core < 0.:
        raise ValueError('Invalid wake quadrature or core')
    points = torch.as_tensor(targets, dtype=torch.float64)
    a, b, d = [torch.as_tensor(v, dtype=points.dtype, device=points.device)
               for v in (starts, ends, direction)]
    if (points.ndim != 2 or points.shape[-1] != 3 or a.ndim != 2 or a.shape[-1] != 3
            or b.shape != a.shape or d.shape != (3,) or not len(a) or not len(points)):
        raise ValueError('Expected field points, matching release segments and one direction')
    if not all(bool(torch.isfinite(v).all()) for v in (points, a, b, d)) or not bool(d.norm() > 0.):
        raise ValueError('Strip geometry needs finite coordinates and a nonzero direction')
    d = d/d.norm()
    edge = b-a
    normal = torch.linalg.cross(edge, d.expand_as(edge))
    if bool((normal.norm(dim=-1) <= 1e-12*edge.norm(dim=-1)).any()):
        raise ValueError('Wake release segment has zero projected span')
    return points, a, edge, d, normal


def _log_gap(r, d, radius, *, velocity):
    """ln(|r| - r·d), with a rationalized downstream branch and gradient."""
    s = (r*d).sum(-1)
    near = s > 0.
    conjugate = radius+torch.where(near, s, -s)
    v = r-s[..., None]*d
    b2 = torch.where(near, v.square().sum(-1), torch.ones_like(s))
    log = torch.where(near, b2.log()-conjugate.log(), conjugate.log())
    if not velocity:
        return log, None
    dr = r/radius[..., None]
    grad = torch.where(near[..., None], 2*v/b2[..., None]-(dr+d)/conjugate[..., None],
                       (dr-d)/conjugate[..., None])
    return log, grad


def _strip_exact_block(part, a, edge, d, normal, core, velocity):
    span = normal.norm(dim=-1)
    n = normal/span[:, None]
    u = torch.linalg.cross(d.expand_as(n), n)
    s0 = part[:, None]-a
    z = (s0*n).sum(-1)
    # A core is equivalent to evaluating the sharp integral at a displaced
    # normal coordinate, then multiplying its numerator by z/z_core.
    z_eval = torch.sqrt(z.square()+core*core) if core else z
    r0 = s0+(z_eval-z)[..., None]*n
    r1 = r0-edge
    radius0, radius1 = r0.norm(dim=-1), r1.norm(dim=-1)
    axial = (edge*d).sum(-1)
    t = (r0*u).sum(-1)/span
    on_sheet = None
    if not core:
        tolerance = 8.*torch.finfo(part.dtype).eps*torch.maximum(radius0, radius1)
        on_sheet = ((z.abs() <= tolerance) & (t >= 0.) & (t <= 1.)
                    & ((r0*d).sum(-1)-t*axial >= -tolerance)).any()
    v0, v1 = -r0/radius0[..., None], -r1/radius1[..., None]
    t0, t1 = torch.linalg.cross(v1, d.expand_as(v1)), torch.linalg.cross(d.expand_as(v0), v0)
    # The far edge has collapsed to the common direction d on the unit sphere.
    det = (v0*t0).sum(-1)
    den = 1.+(v0*v1+(v0+v1)*d).sum(-1)
    omega = -2.*torch.atan2(det, den)

    ed = edge/edge.norm(dim=-1, keepdim=True)
    # Spanwise first moment = a boundary integral of 1/R. The two ray
    # logarithms have the same divergent term, which cancels analytically.
    log0, dg0 = _log_gap(r0, d, radius0, velocity=velocity)
    log1, dg1 = _log_gap(r1, d, radius1, velocity=velocity)
    # Integrate 1/R along the finite release edge. Using one signed direction
    # for both endpoints cancels the transverse log on its collinear extension.
    sign = torch.where(((r0+r1)*ed).sum(-1) >= 0., -1., 1.)
    ed_signed = ed*sign[..., None]
    l0, g0 = _log_gap(r0, ed_signed, radius0, velocity=velocity)
    l1, g1 = _log_gap(r1, ed_signed, radius1, velocity=velocity)
    factor = -axial*sign/edge.norm(dim=-1)
    boundary = log0-log1+factor*(l0-l1)
    wl = torch.stack((1.-t, t), dim=-1)
    moment = z_eval*boundary/span
    out = wl*omega[..., None]+torch.stack((moment, -moment), dim=-1)
    if not velocity:
        return ((z/z_eval)[..., None]*out if core else out)/(4.*math.pi), None, on_sheet

    def d_unit(r, v, t):
        return -(t-v*(v*t).sum(-1, keepdim=True))/r[..., None]

    ddet = d_unit(radius0, v0, t0)+d_unit(radius1, v1, t1)
    dden = d_unit(radius0, v0, v1+d)+d_unit(radius1, v1, v0+d)
    dw = -2.*(den[..., None]*ddet-det[..., None]*dden)/(den.square()+det.square())[..., None]
    db = dg0-dg1+factor[..., None]*(g0-g1)
    dt = u/span[:, None]
    dm = (n*boundary[..., None]+z_eval[..., None]*db)/span[:, None]
    term = dm-omega[..., None]*dt
    gradient = wl[..., None]*dw[..., None, :]+torch.stack((term, -term), dim=-2)
    if core:
        ratio = z/z_eval
        dn = gradient @ n[..., None]
        gradient = ratio[..., None, None]*(gradient+(ratio-1.)[..., None, None]*dn*n[:, None])
        gradient = gradient+(out*(core*core/z_eval.pow(3))[..., None])[..., None]*n[:, None]
        out = ratio[..., None]*out
    return out/(4.*math.pi), gradient/(4.*math.pi), on_sheet


def straight_strip_influence(targets, starts, ends, direction, *, core=0., order=None,
                             target_block=128, velocity=False):
    r"""Return two endpoint influence columns per oriented release segment.

    The strip is X(t,s)=start+t*(end-start)+s*d, t in [0,1], s in [0,∞),
    with a common unit direction d. The signed area vector is (end-start)×d;
    reversing the release segment reverses the normal and swaps the columns.
    The doublet sign agrees with DPanel's D=-Ω/(4π).

    The closed form uses a solid angle and the first spanwise moment reduced
    to three boundary integrals. Set `order` to compare with Gauss quadrature
    in span. A positive core softens the potential and its gradient with the
    same kernel; it does not reproduce the sharp jump on the sheet. This is
    an influence operator and does not check whether a strip penetrates a wall.
    """
    points, a, edge, d, normal = _geometry(targets, starts, ends, direction, core, target_block)
    if order is None:
        phi, grad, on_sheet = zip(*(_strip_exact_block(part, a, edge, d, normal, core, velocity)
                                    for part in points.split(target_block)))
        phi = torch.cat(phi)
        grad = torch.cat(grad) if velocity else None
        if not core and bool(torch.stack(on_sheet).any()):
            raise ValueError('Unregularized field point lies on the wake sheet')
        if not bool(torch.isfinite(phi).all()) or (velocity and not bool(torch.isfinite(grad).all())):
            raise ValueError('Non-finite straight wake influence')
        return phi, grad
    if order < 2:
        raise ValueError('Invalid wake quadrature order')
    t, weights = [torch.as_tensor(v, dtype=points.dtype, device=points.device) for v in _span_rule(order)]
    locations = a[:, None]+t[None, :, None]*edge[:, None]
    phi, grad = [], []
    for part in points.split(target_block):
        r = part[:, None, None]-locations
        axial = (r*d).sum(-1)
        transverse = r-axial[..., None]*d
        height = (r*normal[:, None]).sum(-1)
        integral, gradient = _ray_moments(axial, transverse, core, d, velocity=velocity)
        phi.append((height*integral) @ weights/(4.*math.pi))
        if velocity:
            df = height[..., None]*gradient+integral[..., None]*normal[:, None]
            grad.append(torch.einsum('psqc,qi->psic', df, weights)/(4.*math.pi))
    return torch.cat(phi), torch.cat(grad) if velocity else None
