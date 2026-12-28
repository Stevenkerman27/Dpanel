import numpy as np
import torch

from panel.p1_analytic_sheet_velocity import AnalyticSheetField
from panel.p1_batched_influence import block_rows, source_invariants
from panel.p1_implicit_wake import straight_strip_influence


def test_ray_strip_agrees_with_long_p1_sheet_potential_and_velocity():
    start = np.array([-0.21, -.58, .12])
    end = np.array([.17, .63, -.03])
    d = np.array([1., 0., .16])
    d /= np.linalg.norm(d)
    points = np.array([[-.72, .13, .53], [.28, -.71, .37], [.6, .27, -.39]])
    gamma = np.array([.4, 1.2])
    # The finite surface has a P1 spanwise jump constant along the extrusion.
    v = np.array([start, end, start+3200*d, end+3200*d])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    values = gamma[np.array([0, 1, 0, 1])][faces]
    target = torch.as_tensor(points)
    src = source_invariants(v[faces])
    exact_phi = torch.einsum('pfa,fa->p', block_rows(target, src, slice(None), torch=torch),
                             torch.as_tensor(values))
    field = AnalyticSheetField([(v, faces, values)], freestream=(0., 0., 0.))
    exact_vel = field.evaluate_many(points)
    phi, grad = straight_strip_influence(points, start[None], end[None], d, velocity=True)
    gt = torch.as_tensor(gamma)
    np.testing.assert_allclose(phi[:, 0] @ gt, exact_phi, atol=2e-8, rtol=1e-6)
    np.testing.assert_allclose(torch.einsum('pic,i->pc', grad[:, 0], gt),
                               exact_vel, atol=2e-8, rtol=1e-6)


def test_regularized_intersecting_strips_superpose_and_differentiate():
    points = torch.tensor([[.8, .0, .02], [.4, -.08, .1]], dtype=torch.float64, requires_grad=True)
    start = [[0., -.8, -.05], [.1, -.7, .08]]
    end = [[0., .8, .08], [.1, .7, -.05]]
    gamma = torch.tensor([[.3, .7], [-.2, .5]], dtype=torch.float64)
    phi, grad = straight_strip_influence(points, start, end, [1., 0., 0.], core=.1, velocity=True)
    total = torch.einsum('psi,si->p', phi, gamma)
    automatic, = torch.autograd.grad(total.sum(), points)
    torch.testing.assert_close(torch.einsum('psic,si->pc', grad, gamma), automatic)
    reversed_phi, reversed_grad = straight_strip_influence(
        points, end, start, [1., 0., 0.], core=.1, velocity=True)
    torch.testing.assert_close(reversed_phi.flip(2), -phi)
    torch.testing.assert_close(reversed_grad.flip(2), -grad)


def test_oblique_strips_match_finite_p1_operator_close_to_release():
    from panel.p1_assembly_torch import wake_operator

    starts = np.array([[0., -.4, .05], [.11, .04, .02]])
    ends = np.array([[.18, .04, .02], [.2, .61, -.01]])
    direction = np.array([1., 0., 0.])
    points = np.array([[.08, -.19, .037], [.1, .035, .021], [.6, .22, .017], [1.45, -.12, -.01]])
    length = 1.3
    nodes = np.stack((starts, ends, starts+length*direction, ends+length*direction), axis=1)
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    triangles = nodes[:, faces].reshape(-1, 3, 3)
    dofs = (np.array([0, 1, 0, 1])[faces][None]+2*np.arange(2)[:, None, None]).reshape(-1, 3)
    w = wake_operator(triangles, points, torch.eye(4, dtype=torch.float64), mode='nodal',
                      face_dofs=dofs, ndof=4)
    start_phi, _ = straight_strip_influence(points, starts, ends, direction)
    end_phi, _ = straight_strip_influence(points, nodes[:, 2], nodes[:, 3], direction)
    torch.testing.assert_close((start_phi-end_phi).reshape(-1, 4), w, atol=1e-10, rtol=1e-9)
