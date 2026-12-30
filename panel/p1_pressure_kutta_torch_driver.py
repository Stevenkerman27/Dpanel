"""Torch driver for the nonlinear pressure-Kutta solve (issue #92, slice S3).

The production pressure-Kutta path (panel/p1_lifting_g1.py:492-526,
panel/p1_lifting_g2.py:294-316) solves

    min_t  || [ B ; w * J_pressure(N t) ] - [ bw ; 0 ] ||,   state = N t,

where N spans the null space of the Kutta rows J, B is the weighted wall block
and J_pressure is the top/bottom trailing-edge velocity difference. The reference
solver is scipy.optimize.least_squares (trust-region-reflective, ftol=xtol=gtol=1e-11,
max_nfev=80, analytic Jacobian); the numpy "structured" alternative is
panel/p1_pressure_kutta_reduced.py. This slice ports the *structured* algorithm to
torch, because a torch process cannot call into NumPy/SciPy LAPACK at all (0xC0000005,
docs/archive/issue/ISSUE92_PHASE1_WAKE_EVALUATOR.md section 6f) and because the structured step is
the one with a documented convergence path.

Two pieces live here:

* TorchPressureModel - the trailing-edge pressure residual and its derivatives
  from matched upper and lower velocity maps.
* solve_pressure_kutta_torch - reduce by the torch null space (S2), hand the
  pre-factorised problem to TorchStructuredPressureKutta (S1), and return the full
  state. No NumPy or SciPy call is made anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from panel.p1_pressure_kutta_torch import TorchStructuredPressureKutta
from panel.p1_rank_aware_torch import null_space

__all__ = ["TorchPressureModel", "TorchPressureSolve", "solve_pressure_kutta_torch"]


class TorchPressureModel:
    """Squared-speed difference between the two banks at each TE station.

    Optionally includes an external rotational velocity bias ``velocity_bias``
    ``(v_top, v_bottom)`` of shape ``(stations, 3)`` and total-pressure jump
    difference ``dcp0_diff = dCp0_top - dCp0_bottom`` of shape ``(stations,)``
    for actuator-disk slipstream coupling.
    """

    def __init__(self, velocity_maps, n_unknown, *, device=None, dtype=torch.float64,
                 velocity_bias=None, dcp0_diff=None, forward_branch: bool = False):
        top, bottom = (torch.as_tensor(value, dtype=dtype, device=device)
                       for value in velocity_maps)
        if top.ndim != 3 or top.shape[1] != 3 or not top.numel() or bottom.shape != top.shape:
            raise ValueError("Recovered TE maps must have matching nonempty (stations,3,wall_dofs) shapes")
        self.n_pressure, _, self.n_wall = top.shape
        self.n_unknown = int(n_unknown)
        if self.n_unknown < self.n_wall:
            raise ValueError("n_unknown cannot be smaller than the wall block")
        self.velocity_maps = (top, bottom)
        self.forward_branch = bool(forward_branch)
        self._last_signs: tuple[torch.Tensor, torch.Tensor] | None = None
        self.velocity_bias = None
        self.dcp0_diff = None
        self.set_bias(velocity_bias, dcp0_diff)

    def set_bias(self, velocity_bias=None, dcp0_diff=None):
        """Update optional TE tangential velocity bias and Bernoulli jump difference."""
        ref = self.velocity_maps[0]
        if velocity_bias is None:
            self.velocity_bias = None
        else:
            vt, vb = (torch.as_tensor(v, dtype=ref.dtype, device=ref.device) for v in velocity_bias)
            if vt.shape != (self.n_pressure, 3) or vb.shape != (self.n_pressure, 3):
                raise ValueError("velocity_bias entries must have shape (stations, 3)")
            self.velocity_bias = (vt, vb)
        if dcp0_diff is None:
            self.dcp0_diff = None
        else:
            dd = torch.as_tensor(dcp0_diff, dtype=ref.dtype, device=ref.device).reshape(-1)
            if dd.shape != (self.n_pressure,):
                raise ValueError("dcp0_diff must have shape (stations,)")
            self.dcp0_diff = dd

    def paired_velocity(self, state):
        """Upper/lower reconstructed vectors used for branch and scale checks."""
        top = self.velocity_maps[0] @ state[:self.n_wall]
        bottom = self.velocity_maps[1] @ state[:self.n_wall]
        if self.velocity_bias is not None:
            top = top + self.velocity_bias[0]
            bottom = bottom + self.velocity_bias[1]
        return top, bottom

    def reference_scale(self, state):
        top, bottom = self.paired_velocity(state)
        return float(torch.maximum((top * top).sum(dim=1).max(),
                                    (bottom * bottom).sum(dim=1).max()))

    def _branch_signs(self, vt: torch.Tensor, vb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        st = torch.ones_like(vt)
        sb = torch.ones_like(vb)
        if self.forward_branch:
            st[:, 0] = torch.where(vt[:, 0] >= 0.0, 1.0, -1.0)
            sb[:, 0] = torch.where(vb[:, 0] >= 0.0, 1.0, -1.0)
        return st, sb

    def __call__(self, state):
        top, bottom = self.paired_velocity(state)
        if self.forward_branch:
            st, sb = self._branch_signs(top, bottom)
            self._last_signs = (st.detach(), sb.detach())
            res = (st * (top ** 2)).sum(dim=1) - (sb * (bottom ** 2)).sum(dim=1)
        else:
            res = (top ** 2).sum(dim=1) - (bottom ** 2).sum(dim=1)
        if self.dcp0_diff is not None:
            res = res - self.dcp0_diff
        return res

    def quadratic_part(self, delta_state, state=None):
        """Pure homogeneous quadratic term ||T ds||^2 - ||B ds||^2 for local Taylor increments."""
        top = self.velocity_maps[0] @ delta_state[:self.n_wall]
        bottom = self.velocity_maps[1] @ delta_state[:self.n_wall]
        if self.forward_branch:
            if isinstance(state, tuple):
                state = None
            if state is not None:
                st, sb = self._branch_signs(*self.paired_velocity(state))
            elif self._last_signs is not None:
                st, sb = self._last_signs
            else:
                st = sb = None
            if st is not None:
                return (st * (top ** 2)).sum(dim=1) - (sb * (bottom ** 2)).sum(dim=1)
        return (top ** 2).sum(dim=1) - (bottom ** 2).sum(dim=1)

    def jacobian(self, state):
        top, bottom = self.velocity_maps
        vt, vb = self.paired_velocity(state)
        if self.forward_branch:
            st, sb = self._branch_signs(vt, vb)
            self._last_signs = (st.detach(), sb.detach())
            vt = st * vt
            vb = sb * vb
        wall = 2. * (torch.einsum("pi,pij->pj", vt, top) - torch.einsum("pi,pij->pj", vb, bottom))
        zeros = state.new_zeros((self.n_pressure, self.n_unknown - self.n_wall))
        return torch.cat((wall, zeros), dim=1)

    def reduced_curvature(self, residual, basis, state=None):
        """Sum p_i * Hessian(p_i) in reduced coordinates."""
        top, bottom = (operator @ basis[:self.n_wall] for operator in self.velocity_maps)
        weights_t = residual[:, None, None]
        weights_b = residual[:, None, None]
        if self.forward_branch:
            if isinstance(state, tuple):
                state = None
            if state is not None:
                st, sb = self._branch_signs(*self.paired_velocity(state))
            elif self._last_signs is not None:
                st, sb = self._last_signs
            else:
                st = sb = None
            if st is not None:
                weights_t = weights_t * st[:, :, None]
                weights_b = weights_b * sb[:, :, None]
        columns = basis.shape[1]
        return 2. * (top.reshape(-1, columns).T @ (weights_t * top).reshape(-1, columns)
                     - bottom.reshape(-1, columns).T @ (weights_b * bottom).reshape(-1, columns))


@dataclass
class TorchPressureSolve:
    """Full state plus the reduced solve that produced it."""

    state: "torch.Tensor"
    reduced: "torch.Tensor"
    reduction: "torch.Tensor"
    result: object
    solver: object = None


def solve_pressure_kutta_torch(*, wall_operator, wall_rhs, kutta_operator, pressure_model,
                               x0, weight=5., max_nfev=80, rcond=1e-11, device=None,
                               dtype=torch.float64, cache=None, reduction=None):
    """Reduced pressure-Kutta solve on tensors; returns the full state.

    Parameters are the production objects: the weighted wall block and its right
    hand side, the Kutta row block whose null space is the feasible subspace,
    the trailing-edge pressure model, and the linear initial state.
    """
    device = torch.device(device) if device is not None else torch.device("cpu")
    wall = torch.as_tensor(wall_operator, dtype=dtype, device=device)
    rhs = torch.as_tensor(wall_rhs, dtype=dtype, device=device).reshape(-1)
    kutta = torch.as_tensor(kutta_operator, dtype=dtype, device=device)
    start = torch.as_tensor(x0, dtype=dtype, device=device).reshape(-1)
    if wall.ndim != 2 or kutta.ndim != 2:
        raise ValueError("wall_operator and kutta_operator must be two-dimensional")
    if wall.shape[1] != kutta.shape[1] or start.shape[0] != wall.shape[1]:
        raise ValueError("wall_operator, kutta_operator and x0 disagree on the unknown count")
    if wall.shape[0] != rhs.shape[0]:
        raise ValueError("wall_rhs must have one entry per wall row")
    solver = cache.get("solver") if cache is not None else None
    if solver is None:
        from time import perf_counter
        start_factor = perf_counter()
        if reduction is None:
            reduction = null_space(kutta, rcond=rcond, device=device, dtype=dtype)
        else:
            reduction = torch.as_tensor(reduction, dtype=dtype, device=device)
        if reduction.shape[1] == 0:
            raise ValueError("All independent mu/Gamma DOFs consumed by constraints")
        solver = TorchStructuredPressureKutta(wall_operator=wall, reduction=reduction,
                                              wall_rhs=rhs, pressure=pressure_model,
                                              pressure_jacobian=pressure_model.jacobian,
                                              weight=weight, device=device, dtype=dtype)
        if cache is not None:
            cache["solver"] = solver
            cache["factor_seconds"] += perf_counter()-start_factor
    else:
        reduction = solver.N
        solver.update_rhs(rhs)
        solver.pressure = pressure_model
        solver.pressure_jacobian = pressure_model.jacobian
    reduced0 = reduction.mT @ start
    result = solver.solve(reduced0, max_nfev=max_nfev)
    state = reduction @ result.x
    return TorchPressureSolve(state=state, reduced=result.x, reduction=reduction,
                              result=result, solver=solver)
