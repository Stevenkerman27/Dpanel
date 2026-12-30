"""Torch backend for the structured pressure-Kutta Gauss-Newton solve.

Route B (issue #92 comment 6569612502) requires the steady P1 solve to run in a
single PyTorch process: once torch has executed an op, the next NumPy/SciPy
LAPACK call in that interpreter dies with 0xC0000005 (measured, see
docs/archive/issue/ISSUE92_PHASE1_WAKE_EVALUATOR.md section 6f). The NumPy/SciPy backend
therefore cannot be used from inside a torch solve; this module is the torch
replacement for the reduced pressure-Kutta path, slice S1 of
docs/archive/issue/ISSUE92_TORCH_PORT_MAP.md.

Same algebra as panel/p1_pressure_kutta_reduced.py, call for call: the wall
block is factorised once by QR, the Gauss-Newton step is a Woodbury solve in
the pressure space, the stopping tests are scipy's gtol/ftol/xtol followed by
the relative-optimality and stagnation rules, and the line search is Armijo
backtracking. Only the linear algebra changes:

    np.linalg.qr                     -> torch.linalg.qr
    scipy.linalg.solve_triangular    -> torch.linalg.solve_triangular
    np.linalg.solve                  -> torch.linalg.solve
    np.linalg.norm                   -> torch.linalg.vector_norm
    scipy.optimize.OptimizeResult    -> TorchPressureResult (dataclass below)

The pressure residual and its Jacobian are supplied as callables that take and
return torch tensors. That is deliberate: the torch path must not hand NumPy
arrays back and forth, so the caller owns its torch implementation of the
pressure model. Nothing in this module imports scipy or calls NumPy linear
algebra.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

__all__ = ["TorchPressureResult", "TorchStructuredPressureKutta",
           "solve_structured_pressure_torch"]


@dataclass
class TorchPressureResult:
    """Mirror of the SciPy OptimizeResult fields the callers consume."""

    x: "torch.Tensor"
    fun: "torch.Tensor"
    cost: float
    optimality: float
    status: int
    success: bool
    message: str
    nfev: int
    nit: int
    relative_optimality: float = float("nan")
    backtracks: int = 0
    schur_size: int = 0
    free_dofs: int = 0
    method: str = "structured_gauss_newton_woodbury_torch"
    precompute_seconds: float | None = None
    history: list = field(default_factory=list)


def _fast_svd(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use CPU ATen SVD for small CUDA FP64 matrices (cuSOLVER launch dominates <= 256)."""
    if matrix.is_cuda and not matrix.requires_grad and max(matrix.shape) <= 256:
        U, s, Vh = torch.linalg.svd(matrix.detach().cpu(), full_matrices=False)
        dev = matrix.device
        return U.to(device=dev), s.to(device=dev), Vh.to(device=dev)
    return torch.linalg.svd(matrix, full_matrices=False)


def _as_tensor(value, name, dtype=torch.float64):
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, dtype=dtype)
    if value.dtype != dtype:
        value = value.to(dtype)
    if value.ndim != 2:
        raise ValueError("%s must be two-dimensional" % name)
    if not bool(torch.isfinite(value).all()):
        raise ValueError("%s contains non-finite entries" % name)
    return value


class TorchStructuredPressureKutta:
    """Pre-factorised pressure-Kutta Gauss-Newton step, torch implementation.

    Parameters mirror StructuredPressureKutta except that the pressure callables
    are torch-native:

    pressure : callable
        pressure(v) -> tensor, with v the full state (length n_unknown) and the
        result a one-dimensional tensor of length n_pressure.
    pressure_jacobian : callable
        pressure_jacobian(v) -> (n_pressure, n_unknown) tensor; only the mu
        columns are used, as in the reference Jacobian.
    """

    def __init__(self, *, wall_operator, reduction, wall_rhs, pressure,
                 pressure_jacobian, weight=5., device=None, dtype=torch.float64):
        self.dtype = dtype
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        B = _as_tensor(wall_operator, "wall_operator", dtype)
        N = _as_tensor(reduction, "reduction", dtype)
        if B.shape[1] != N.shape[0]:
            raise ValueError("wall_operator and reduction disagree on the unknown count")
        bw = torch.as_tensor(wall_rhs, dtype=dtype)
        if bw.ndim == 2 and bw.shape[1] == 1:
            bw = bw.reshape(-1)
        if bw.ndim != 1:
            raise ValueError("wall_rhs must have one entry per wall row")
        bw = bw.to(self.device)
        if bw.shape[0] != B.shape[0]:
            raise ValueError("wall_rhs must have one entry per wall row")
        if not bool(torch.isfinite(bw).all()):
            raise ValueError("wall_rhs contains non-finite entries")
        weight = float(weight)
        if not torch.isfinite(torch.tensor(weight)) or weight <= 0:
            raise ValueError("weight must be positive and finite")
        self.B = B.to(self.device)
        self.N = N.to(self.device)
        self.bw = bw
        self.pressure = pressure
        self.pressure_jacobian = pressure_jacobian
        self.weight = weight
        self.n_full = int(B.shape[1])
        self.n_free = int(N.shape[1])
        probe = torch.zeros(self.n_full, dtype=dtype, device=self.device)
        self.n_pressure = int(torch.as_tensor(self.pressure(probe)).reshape(-1).numel())
        M = self.B @ self.N
        Q, R = torch.linalg.qr(M, mode="reduced")
        diag = R.diagonal().abs()
        if diag.numel():
            if float(diag.min()) <= 1e-14 * max(float(diag.max()), 1e-300):
                raise ValueError(
                    "wall block is rank deficient after reduction (cond %.3e)"
                    % (float(diag.max()) / max(float(diag.min()), 1e-300)))
        self._M = M
        self._Q = Q
        self._R = R
        self._M_frobenius = float(torch.linalg.vector_norm(M))
        self.precompute_seconds = None
        self.condition_number_M = (float(diag.max() / diag.min())
                                   if diag.numel() and float(diag.min()) > 0 else None)

    # -- residual pieces -------------------------------------------------
    def update_rhs(self, rhs):
        """Change only the incidence-dependent RHS, retaining the wall QR."""
        self.bw = rhs

    def wall_response(self, rhs):
        vector = rhs.ndim == 1
        b = rhs.unsqueeze(-1) if vector else rhs
        out = torch.linalg.solve_triangular(self._R, self._Q.mT @ b, upper=True)
        return out.squeeze(-1) if vector else out

    def _ensure_vmap_subspace(self):
        """Cache fixed 6p-dimensional whitened velocity-map subspace for TorchPressureModel."""
        if self.n_pressure == 0 or self.B.requires_grad or self.N.requires_grad:
            return None
        pm = self.pressure
        vmaps = getattr(pm, "velocity_maps", None)
        n_wall = getattr(pm, "n_wall", None)
        if vmaps is None or n_wall is None or not hasattr(pm, "_branch_signs"):
            return None
        top, bot = vmaps
        key = (id(top), id(bot))
        cached = getattr(self, "_vmap_subspace", None)
        if cached is not None and cached["key"] == key:
            return cached
        p = self.n_pressure
        n_w = int(n_wall)
        Nw = self.N[:n_w]
        top_d = top.to(device=self.device, dtype=self.dtype).reshape(3 * p, n_w)
        bot_d = bot.to(device=self.device, dtype=self.dtype).reshape(3 * p, n_w)
        TN = top_d @ Nw
        BN = bot_d @ Nw
        TBN = torch.cat((TN, BN), dim=0)
        W_TB = torch.linalg.solve_triangular(self._R.mT, TBN.mT, upper=False)
        if self.n_free > 6 * p:
            Q_TB, R_TB = torch.linalg.qr(W_TB, mode="reduced")
        else:
            Q_TB, R_TB = None, W_TB
        m_sub = int(R_TB.shape[0])
        cached = {
            "key": key,
            "top_ref": top,
            "bot_ref": bot,
            "TN": TN.reshape(p, 3, self.n_free),
            "BN": BN.reshape(p, 3, self.n_free),
            "Q_TB": Q_TB,
            "RT": R_TB[:, : 3 * p].reshape(m_sub, p, 3),
            "RB": R_TB[:, 3 * p :].reshape(m_sub, p, 3),
        }
        self._vmap_subspace = cached
        return cached

    def _split(self, z):
        sub = self._ensure_vmap_subspace()
        if sub is not None:
            pm = self.pressure
            wall = self._M @ z - self.bw
            vt = torch.einsum("pdf,f->pd", sub["TN"], z)
            vb = torch.einsum("pdf,f->pd", sub["BN"], z)
            if pm.velocity_bias is not None:
                vt = vt + pm.velocity_bias[0]
                vb = vb + pm.velocity_bias[1]
            if pm.forward_branch:
                st, sb = pm._branch_signs(vt, vb)
                pm._last_signs = (st.detach(), sb.detach())
                p = (st * (vt * vt)).sum(dim=1) - (sb * (vb * vb)).sum(dim=1)
            else:
                st = sb = None
                p = (vt * vt).sum(dim=1) - (vb * vb).sum(dim=1)
            if pm.dcp0_diff is not None:
                p = p - pm.dcp0_diff
            return (vt, vb, st, sb), wall, p
        v = self.N @ z
        wall = self._M @ z - self.bw
        p = torch.as_tensor(self.pressure(v), dtype=self.dtype, device=self.device).reshape(-1)
        if p.numel() != self.n_pressure:
            raise ValueError("pressure residual changed size between iterations")
        return v, wall, p

    def residual(self, z):
        _, wall, p = self._split(z)
        return torch.cat((wall, self.weight * p))

    def cost(self, z):
        r = self.residual(z)
        return 0.5 * float(r @ r)

    def gradient_from_split(self, v, wall, p):
        sub = self._ensure_vmap_subspace()
        if sub is not None and isinstance(v, tuple):
            vt, vb, st, sb = v
            vt_s, vb_s = (st * vt, sb * vb) if st is not None else (vt, vb)
            at = (2.0 * self.weight) * vt_s
            ab = (2.0 * self.weight) * vb_s
            F = torch.einsum("pd,pdf->pf", at, sub["TN"]) - torch.einsum("pd,pdf->pf", ab, sub["BN"])
            self._pending_y_sub = (
                torch.einsum("mpd,pd->mp", sub["RT"], at)
                - torch.einsum("mpd,pd->mp", sub["RB"], ab)
            )
            return self._M.T @ wall + F.T @ (self.weight * p), F
        self._pending_y_sub = None
        P = torch.as_tensor(self.pressure_jacobian(v), dtype=self.dtype, device=self.device)
        if P.shape[0] != self.n_pressure or P.shape[1] != self.n_full:
            raise ValueError("pressure_jacobian must be (n_pressure, n_unknown)")
        F = self.weight * (P @ self.N)
        return self._M.T @ wall + F.T @ (self.weight * p), F

    def gradient(self, z):
        v, wall, p = self._split(z)
        return self.gradient_from_split(v, wall, p)

    # -- structured step --------------------------------------------------
    def _apply_inverse_gram(self, value):
        """Solve (M^T M) x = value through the QR factor, column-wise if needed."""
        arr = (value if isinstance(value, torch.Tensor)
               else torch.as_tensor(value, dtype=self.dtype, device=self.device))
        # torch.linalg.solve_triangular needs a matrix right-hand side, unlike
        # scipy, so a vector is promoted to one column and squeezed back.
        vector = arr.ndim == 1
        if vector:
            arr = arr.unsqueeze(-1)
        # Same elimination order as the reference: R^T first, then R. The other
        # order solves (R R^T)^-1 and is not a descent direction.
        forward = torch.linalg.solve_triangular(self._R.transpose(0, 1), arr, upper=False)
        out = torch.linalg.solve_triangular(self._R, forward, upper=True)
        return out.squeeze(-1) if vector else out

    @staticmethod
    def _orthogonal_split(U, vec):
        """Project vec onto col(U) and its complement with one CGS2 refinement."""
        proj = U.mT @ vec
        perp = vec - U @ proj
        corr = U.mT @ perp
        return proj + corr, perp - U @ corr

    def _svd_factor(self, F):
        """Return (Y, U, s, Vh) for Y = R^-T F^T via scaled thin SVD.

        Avoids squaring Y into S = I + Y^T Y (which loses positive definiteness
        and can trigger singular-matrix errors in float64 once ||Y|| > ~1e8,
        such as fine cosine-spaced meshes with mirrored TE stations).  For tall
        Y (n_free > 2 * n_pressure), reduce first via QR (Chan's R-SVD) so SVD
        only runs on the small p x p triangular factor. When TorchPressureModel
        subspace QR is active, QR+SVD runs strictly inside the <= 6p subspace.
        """
        sub = self._ensure_vmap_subspace()
        y_sub = getattr(self, "_pending_y_sub", None)
        self._pending_y_sub = None
        if sub is not None and y_sub is not None:
            Q_TB = sub["Q_TB"]
            n_rows = self.n_free
            n_cols = int(y_sub.shape[1])
            k = min(n_rows, n_cols)
            if y_sub.numel() == 0:
                return (
                    y_sub.new_empty((n_rows, n_cols)),
                    y_sub.new_empty((n_rows, k)),
                    y_sub.new_empty((k,)),
                    y_sub.new_empty((k, n_cols)),
                )
            scale = y_sub.abs().max()
            finite_y, pos_scale = torch.stack((
                torch.isfinite(y_sub).all(),
                scale > 0,
            )).detach().cpu().tolist()
            if not finite_y:
                return None, None, None, None
            if not pos_scale:
                return (
                    y_sub.new_zeros((n_rows, n_cols)),
                    torch.eye(n_rows, k, dtype=self.dtype, device=self.device),
                    y_sub.new_zeros((k,)),
                    torch.eye(k, n_cols, dtype=self.dtype, device=self.device),
                )
            Ys = y_sub / scale
            if int(Ys.shape[0]) > 2 * n_cols:
                Qy, Ry = torch.linalg.qr(Ys, mode="reduced")
                Ur, s_scaled, Vh = _fast_svd(Ry)
                U_sub = Qy @ Ur
            else:
                U_sub, s_scaled, Vh = _fast_svd(Ys)
            U = (Q_TB @ U_sub) if Q_TB is not None else U_sub
            s = s_scaled * scale
            if not bool(torch.isfinite(s).all()):
                return None, None, None, None
            tol = max(n_rows, n_cols) * torch.finfo(self.dtype).eps * s[0]
            s = torch.where(s > tol, s, torch.zeros_like(s))
            Y = (Q_TB @ y_sub) if Q_TB is not None else y_sub
            return Y, U, s, Vh

        Y = torch.linalg.solve_triangular(self._R.mT, F.mT, upper=False)
        n_rows, n_cols = int(Y.shape[0]), int(Y.shape[1])
        k = min(n_rows, n_cols)
        if Y.numel() == 0:
            return Y, Y.new_empty((n_rows, k)), Y.new_empty((k,)), Y.new_empty((k, n_cols))
        scale = Y.abs().max()
        finite_y, pos_scale = torch.stack((
            torch.isfinite(Y).all(),
            scale > 0,
        )).detach().cpu().tolist()
        if not finite_y:
            return None, None, None, None
        if not pos_scale:
            return (
                Y,
                torch.eye(n_rows, k, dtype=self.dtype, device=self.device),
                Y.new_zeros((k,)),
                torch.eye(k, n_cols, dtype=self.dtype, device=self.device),
            )
        Ys = Y / scale
        if n_rows > 2 * n_cols:
            Qy, Ry = torch.linalg.qr(Ys, mode="reduced")
            Ur, s_scaled, Vh = _fast_svd(Ry)
            U = Qy @ Ur
        else:
            U, s_scaled, Vh = _fast_svd(Ys)
        s = s_scaled * scale
        if not bool(torch.isfinite(s).all()):
            return None, None, None, None
        # Zero pure roundoff modes (e.g. mirrored duplicate TE stations under
        # symmetry=True) so spurious directions cannot pollute the step.
        tol = max(n_rows, n_cols) * torch.finfo(self.dtype).eps * s[0]
        s = torch.where(s > tol, s, torch.zeros_like(s))
        return Y, U, s, Vh

    def _step_from_split(self, wall, p, F):
        """Compute the Gauss-Newton step and exact directional derivative g^T w.

        Solves min_w ||[M; F] w + [wall; weight * p]||_2 directly in whitened
        coordinates v = R w from (Q^T wall, weight * p), avoiding both the
        O(||Y||^2) cancellation in I + Y^T Y and the O(||Y||) mixing of wall
        and pressure residuals inside R^-T g.
        """
        c_w = self._Q.mT @ wall
        if self.n_pressure == 0:
            w = torch.linalg.solve_triangular(self._R, (-c_w).unsqueeze(-1), upper=True).squeeze(-1)
            return w, -(c_w @ c_w)
        Y, U, s, Vh = self._svd_factor(F)
        if Y is None:
            return c_w.new_full((self.n_free,), float("nan")), c_w.new_tensor(float("nan"))
        r_p = self.weight * p
        Ut_cw, c_perp = self._orthogonal_split(U, c_w)
        V_rp = Vh @ r_p
        inv_h = 1.0 / torch.hypot(torch.ones_like(s), s)
        s_over_h = s * inv_h
        scaled_rhs = Ut_cw * inv_h + s_over_h * V_rp
        v = -c_perp + U @ (-scaled_rhs * inv_h)
        w = torch.linalg.solve_triangular(self._R, v.unsqueeze(-1), upper=True).squeeze(-1)
        slope = -(c_perp @ c_perp + torch.sum(scaled_rhs * scaled_rhs))
        self._last_lm_factors = (c_perp, U, s, Ut_cw, V_rp)
        return w, slope

    def _lm_damped_step(self, lam: float):
        """Evaluate exact Whitened Levenberg-Marquardt step ((1+lam)I + Y Y^T) v = -(c_w + Y r_p)."""
        c_perp, U, s, Ut_cw, V_rp = self._last_lm_factors
        one_p_lam = 1.0 + float(lam)
        v_perp = (-1.0 / one_p_lam) * c_perp
        denom = one_p_lam + s * s
        v_u = -(Ut_cw + s * V_rp) / denom
        v = v_perp + U @ v_u
        w = torch.linalg.solve_triangular(self._R, v.unsqueeze(-1), upper=True).squeeze(-1)
        slope = -(one_p_lam * (v_perp @ v_perp) + torch.sum(denom * (v_u * v_u)))
        return w, slope

    def step_from_gradient(self, g, F):
        """Solve (M^T M + F^T F) w = -g via scaled thin SVD of Y = R^-T F^T."""
        u = torch.linalg.solve_triangular(
            self._R.mT, (-g).unsqueeze(-1), upper=False).squeeze(-1)
        if self.n_pressure == 0:
            w = torch.linalg.solve_triangular(self._R, u.unsqueeze(-1), upper=True).squeeze(-1)
            return w, u.new_empty((0, 0))
        Y, U, s, _ = self._svd_factor(F)
        if Y is None:
            return (
                u.new_full((self.n_free,), float("nan")),
                u.new_full((self.n_pressure, self.n_pressure), float("nan")),
            )
        Ut_u, u_perp = self._orthogonal_split(U, u)
        inv_h = 1.0 / torch.hypot(torch.ones_like(s), s)
        v = u_perp + U @ ((Ut_u * inv_h) * inv_h)
        w = torch.linalg.solve_triangular(self._R, v.unsqueeze(-1), upper=True).squeeze(-1)
        S = torch.eye(self.n_pressure, dtype=self.dtype, device=self.device) + Y.mT @ Y
        return w, S

    def step(self, z):
        g, F = self.gradient(z)
        w, S = self.step_from_gradient(g, F)
        return w, g, S

    def _relative_optimality(self, g, F, r):
        jac_frobenius = torch.sqrt(
            torch.tensor(self._M_frobenius ** 2, dtype=self.dtype, device=self.device)
            + torch.sum(F * F))
        return float(torch.linalg.vector_norm(g, ord=float("inf"))
                     / max(float(jac_frobenius) * float(torch.linalg.vector_norm(r)), 1e-300))

    def _metrics_from_state(self, g, F, wall, p, r):
        """Batch all scalar diagnostics into a single device-to-host transfer."""
        vals = torch.stack((
            torch.linalg.vector_norm(g, ord=float("inf")),
            torch.sum(F * F),
            torch.linalg.vector_norm(r),
            torch.linalg.vector_norm(wall),
            torch.linalg.vector_norm(p),
        )).detach().cpu().tolist()
        g_inf, f_frob2, r_norm, wall_norm, p_norm = vals
        jac_frob = (self._M_frobenius * self._M_frobenius + f_frob2) ** 0.5
        relative = g_inf / max(jac_frob * r_norm, 1e-300)
        return (
            g_inf,
            relative,
            wall_norm / (wall.numel() ** 0.5) if wall.numel() else 0.0,
            p_norm / (p.numel() ** 0.5) if p.numel() else 0.0,
        )

    # -- driver -----------------------------------------------------------
    def solve(self, x0, *, max_nfev=100, ftol=1e-11, xtol=1e-11, gtol=1e-11,
              relative_gtol=1e-9, stagnation_gate=1e-6, stagnation_factor=1.05,
              armijo=1e-4, max_backtracks=12, record_history=True):
        z = torch.as_tensor(x0, dtype=self.dtype, device=self.device).reshape(-1).clone()
        if z.numel() != self.n_free:
            raise ValueError("x0 must have length %d" % self.n_free)
        v, wall, p = self._split(z)
        r = torch.cat((wall, self.weight * p))
        g, F = self.gradient_from_split(v, wall, p)
        nfev = 1
        history = []
        status = 0
        message = "maximum number of function evaluations exceeded"
        optimality, relative, wall_rms, p_rms = self._metrics_from_state(g, F, wall, p, r)
        cost = 0.5 * float(r @ r)
        best_relative = float("inf")
        stalled = 0
        accepted_steps = 0
        backtracks = 0
        while True:
            if record_history:
                history.append(dict(
                    iteration=accepted_steps, nfev=nfev, cost=cost,
                    gradient_inf=float(optimality),
                    gradient_relative=float(relative),
                    wall_rms=float(wall_rms),
                    pressure_rms=float(p_rms)))
            if optimality <= gtol:
                status = 1
                message = "gradient tolerance reached"
                break
            if relative <= relative_gtol:
                status = 4
                message = "relative gradient tolerance reached"
                break
            if relative <= stagnation_gate:
                if relative > stagnation_factor * best_relative:
                    stalled += 1
                    if stalled >= 2:
                        status = 5
                        message = "relative gradient stagnated"
                        break
                else:
                    stalled = 0
                best_relative = min(best_relative, relative)
            if nfev >= max_nfev:
                status = 0
                message = "maximum number of function evaluations exceeded"
                break
            w, slope_t = self._step_from_split(wall, p, F)
            step_scalars = torch.stack((
                slope_t,
                torch.linalg.vector_norm(z),
                torch.linalg.vector_norm(w),
                torch.isfinite(w).all().to(self.dtype),
            )).detach().cpu().tolist()
            slope, z_norm, w_norm, w_finite = step_scalars
            if w_finite < 0.5 or not (slope == slope and abs(slope) != float("inf")):
                status = -2
                message = "structured step is not finite"
                break
            if slope >= 0:
                status = -3
                message = "structured step is not a descent direction"
                break
            alpha = 1.0
            scale = max(1.0, z_norm)
            accepted = False
            lm_factors = getattr(self, "_last_lm_factors", None) if self.n_pressure > 0 else None
            lam_base = 1.0
            if lm_factors is not None:
                s_vec = lm_factors[2]
                pos_s = s_vec[s_vec > 0]
                if pos_s.numel() > 0:
                    lam_base = max(1e-2, float(pos_s[-1].item()) ** 2)
            w_cur = w
            slope_cur = slope
            step_norm = w_norm
            for _attempt in range(max_backtracks + 1):
                if _attempt > 0:
                    if lm_factors is not None:
                        lam_try = lam_base * (8.0 ** (_attempt - 1))
                        w_cur, slope_cur_t = self._lm_damped_step(lam_try)
                        slope_cur, cur_wnorm = torch.stack((
                            slope_cur_t,
                            torch.linalg.vector_norm(w_cur),
                        )).detach().cpu().tolist()
                        alpha_eff = 1.0
                        step_norm = cur_wnorm
                    else:
                        alpha *= 0.5
                        alpha_eff = alpha
                        step_norm = alpha_eff * w_norm
                else:
                    alpha_eff = 1.0
                    step_norm = w_norm
                trial = z + alpha_eff * w_cur
                v_t, wall_t, p_t = self._split(trial)
                r_t = torch.cat((wall_t, self.weight * p_t))
                cost_t = 0.5 * float(r_t @ r_t)
                nfev += 1
                reduction = cost - cost_t
                if abs(reduction) < 1e-10 * cost and hasattr(self.pressure, "paired_velocity"):
                    # Squared-speed Kutta is locally quadratic. At tiny steps
                    # evaluate the cost increment without subtracting two
                    # nearly equal objectives (or two nearby wall fields).
                    dw = self._M @ w_cur
                    sub_q = self._ensure_vmap_subspace()
                    if sub_q is not None and isinstance(v, tuple):
                        _, _, st_v, sb_v = v
                        vt_dw = torch.einsum("pdf,f->pd", sub_q["TN"], w_cur)
                        vb_dw = torch.einsum("pdf,f->pd", sub_q["BN"], w_cur)
                        if st_v is not None:
                            dp2 = self.weight * ((st_v * (vt_dw * vt_dw)).sum(dim=1) - (sb_v * (vb_dw * vb_dw)).sum(dim=1))
                        else:
                            dp2 = self.weight * ((vt_dw * vt_dw).sum(dim=1) - (vb_dw * vb_dw).sum(dim=1))
                    else:
                        quad_fn = getattr(self.pressure, "quadratic_part", None)
                        if quad_fn is not None:
                            try:
                                dp2 = self.weight * quad_fn(self.N @ w_cur, state=v)
                            except TypeError:
                                dp2 = self.weight * quad_fn(self.N @ w_cur)
                        else:
                            dp2 = self.weight * self.pressure(self.N @ w_cur)
                    Fw_cur = F @ w_cur
                    slope_exact = float(wall @ dw + (self.weight * p) @ Fw_cur)
                    dr = alpha_eff * torch.cat((dw, Fw_cur + alpha_eff * dp2))
                    reduction = -alpha_eff * slope_exact - (alpha_eff ** 2) * float(self.weight * p @ dp2) - 0.5 * float(dr @ dr)
                if reduction >= -armijo * alpha_eff * slope_cur:
                    accepted = True
                    break
                backtracks += 1
                if nfev >= max_nfev:
                    break
            if not accepted:
                if relative <= stagnation_gate:
                    status = 5
                    message = "relative gradient stagnated"
                else:
                    status = 0
                    message = "line search failed to reduce the residual"
                break
            z, v, wall, p, r, cost = trial, v_t, wall_t, p_t, r_t, cost_t
            g, F = self.gradient_from_split(v, wall, p)
            nfev += 1
            optimality, relative, wall_rms, p_rms = self._metrics_from_state(g, F, wall, p, r)
            accepted_steps += 1
            if ftol > 0.0 and reduction <= ftol * cost and relative <= stagnation_gate:
                status = 2
                message = "ftol termination condition is satisfied"
                break
            if xtol > 0.0 and step_norm <= xtol * (xtol + scale) and relative <= stagnation_gate:
                status = 3
                message = "xtol termination condition is satisfied"
                break
        return TorchPressureResult(
            x=z, fun=r, cost=cost, optimality=optimality, status=status,
            success=bool(status > 0), message=message, nfev=nfev, nit=accepted_steps,
            relative_optimality=relative, backtracks=backtracks,
            schur_size=self.n_pressure, free_dofs=self.n_free, history=history)


def solve_structured_pressure_torch(*, wall_operator, reduction, wall_rhs, pressure,
                                    pressure_jacobian, x0, weight=5., max_nfev=100,
                                    ftol=1e-11, xtol=1e-11, gtol=1e-11,
                                    max_backtracks=12, device=None,
                                    dtype=torch.float64):
    """Convenience wrapper: build the factorisation and run the torch driver."""
    t0 = time.perf_counter()
    problem = TorchStructuredPressureKutta(
        wall_operator=wall_operator, reduction=reduction, wall_rhs=wall_rhs,
        pressure=pressure, pressure_jacobian=pressure_jacobian, weight=weight,
        device=device, dtype=dtype)
    problem.precompute_seconds = time.perf_counter() - t0
    result = problem.solve(x0, max_nfev=max_nfev, ftol=ftol, xtol=xtol, gtol=gtol,
                           max_backtracks=max_backtracks)
    result.precompute_seconds = problem.precompute_seconds
    return result
