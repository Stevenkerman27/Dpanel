"""Unified differentiable Virtual Sensors (surface, taps, integral) and conservative projection.

All heterogeneous RANS and wind-tunnel supervision passes through linear
observation operators H_k acting identically on the coupled surface state
``(cp_hat, cf_hat)`` and on reference RANS/experimental outputs.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from .features import SurfaceGeometry, _as_batch_1d
from .rans_config import RansProjectionConfig, load_rans_mesh_smoothing_config
from ..universal_mesher import _closest_points_on_triangles


def project_tangential(vec: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
    """Project a 3D surface vector field onto the local tangent plane (``v · n == 0``)."""
    return vec - (vec * normals).sum(dim=-1, keepdim=True) * normals


def integrate_surface_loads(
    cp: torch.Tensor,
    cf: torch.Tensor,
    geom: SurfaceGeometry,
    alpha_deg: float | torch.Tensor,
    *,
    symmetry_factor: float | torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Integrate 3D thick-surface pressure and tangential skin friction into (CL, CD, CM_y).

    Moments are computed analytically via rigid-body lever arm ``(x - x_ref) x f``
    so the network never predicts redundant panel moment densities. Automatically uses
    ``geom.symmetry_factor`` (``2.0`` on ``y >= 0`` half-models) when ``symmetry_factor`` is None.
    """
    batch = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    alpha_b = _as_batch_1d(alpha_deg, batch, dtype=dtype, device=device)
    rad = torch.deg2rad(alpha_b)
    drag_axis = torch.stack((torch.cos(rad), torch.zeros_like(rad), torch.sin(rad)), dim=-1)  # [B, 3]
    lift_axis = torch.stack((-torch.sin(rad), torch.zeros_like(rad), torch.cos(rad)), dim=-1)  # [B, 3]

    if symmetry_factor is None:
        sym_b = (
            geom.symmetry_factor.to(dtype=dtype, device=device)
            if geom.symmetry_factor is not None
            else torch.ones((batch,), dtype=dtype, device=device)
        )
    else:
        sym_b = _as_batch_1d(symmetry_factor, batch, dtype=dtype, device=device)

    valid_f = geom.valid.to(dtype=dtype)
    area_1 = geom.areas * valid_f  # [B, N] unmirrored single-side area

    # Enforce strict wall tangency of skin friction.
    cf_tan = project_tangential(cf, geom.normals)
    f_press_1 = -(cp * area_1).unsqueeze(-1) * geom.normals    # [B, N, 3]
    f_fric_1 = area_1.unsqueeze(-1) * cf_tan                   # [B, N, 3]
    f_total_1 = f_press_1 + f_fric_1

    # Under mirror symmetry (sym_b > 1.5), pairing (x,y,z)<->(x,-y,z) doubles (Fx, Fz, My)
    # and cancels lateral force Fy and roll/yaw moments (Mx, Mz) identically to zero.
    is_mirror = sym_b > 1.5
    zero_b = torch.zeros_like(sym_b)
    sym_cancel = torch.where(is_mirror, zero_b, sym_b)
    f_scale = torch.stack((sym_b, sym_cancel, sym_b), dim=-1)       # [B, 3]
    m_scale = torch.stack((sym_cancel, sym_b, sym_cancel), dim=-1)  # [B, 3]

    net_total = f_total_1.sum(dim=1) * f_scale  # [B, 3]
    net_press = f_press_1.sum(dim=1) * f_scale
    net_fric = f_fric_1.sum(dim=1) * f_scale

    lever = geom.centers - geom.ref_point.unsqueeze(1)  # [B, N, 3]
    moment = torch.cross(lever, f_total_1, dim=-1).sum(dim=1) * m_scale  # [B, 3]

    s_ref = geom.ref_area.clamp_min(1e-12)
    c_ref = geom.ref_chord.clamp_min(1e-12)

    cl = (net_total * lift_axis).sum(dim=-1) / s_ref
    cd = (net_total * drag_axis).sum(dim=-1) / s_ref
    cd_pressure = (net_press * drag_axis).sum(dim=-1) / s_ref
    cd_friction = (net_fric * drag_axis).sum(dim=-1) / s_ref
    cm_y = moment[:, 1] / (s_ref * c_ref)

    return {
        "loads": torch.stack((cl, cd, cm_y), dim=-1),
        "CL": cl,
        "CD": cd,
        "CM_y": cm_y,
        "CD_pressure": cd_pressure,
        "CD_friction": cd_friction,
        "force": net_total,
    }


def _asinh_mse(pred: torch.Tensor, target: torch.Tensor, scale: float) -> torch.Tensor:
    s = float(scale)
    diff = s * (torch.asinh(pred / s) - torch.asinh(target / s))
    return diff * diff


class VirtualSensorSuite:
    """Computes masked per-sensor-type losses across heterogeneous RANS/wind-tunnel batches.

    Supported optional keys in ``targets`` dict:
      - ``surface_cp`` ``[B, N]`` + ``has_surface_cp`` ``[B]`` bool
      - ``surface_cf`` ``[B, N, 3]`` + ``has_surface_cf`` ``[B]`` bool
      - ``tap_face_idx`` ``[B, M, K]`` long, ``tap_weights`` ``[B, M, K]``,
        ``tap_cp`` ``[B, M]``, ``tap_mask`` ``[B, M]`` bool
      - ``integral_loads`` ``[B, 3]`` ``(CL, CD, CM_y)`` + ``integral_mask`` ``[B, 3]`` bool
    """

    def __init__(
        self,
        *,
        cp_asinh_scale: float = 1.0,
        cf_scale: float = 0.005,
        integral_floors: tuple[float, float, float] = (0.10, 0.01, 0.05),
        cd_under_weight: float = 1.25,
    ) -> None:
        self.cp_asinh_scale = float(cp_asinh_scale)
        self.cf_scale = float(cf_scale)
        self.integral_floors = tuple(float(v) for v in integral_floors)
        self.cd_under_weight = float(cd_under_weight)

    @staticmethod
    def sample_taps(
        cp: torch.Tensor,
        tap_face_idx: torch.Tensor,
        tap_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Linearly interpolate surface ``cp [B, N]`` onto probe points ``[B, M]``."""
        batch, m_taps, k = tap_face_idx.shape
        gathered = torch.gather(cp, 1, tap_face_idx.reshape(batch, m_taps * k)).reshape(batch, m_taps, k)
        return (gathered * tap_weights).sum(dim=-1)

    def evaluate(
        self,
        cp_hat: torch.Tensor,
        cf_hat: torch.Tensor,
        geom: SurfaceGeometry,
        alpha_deg: float | torch.Tensor,
        targets: dict[str, torch.Tensor],
        *,
        symmetry_factor: float | torch.Tensor | None = None,
        return_integral_parts: bool = False,
    ) -> dict[str, object]:
        """Evaluate all present virtual sensors and return per-sensor loss & active flags."""
        dtype, device = cp_hat.dtype, cp_hat.device
        valid_f = geom.valid.to(dtype=dtype)
        area_w = geom.areas * valid_f
        if "surface_support" in targets:
            # Unsupported interpolation points carry no local supervision.
            # Never modify geometry, integrated loads or evaluation areas.
            area_w = area_w * targets["surface_support"].to(dtype=dtype, device=device)
        supported = area_w.sum(dim=1) > 0
        area_norm = area_w / area_w.sum(dim=1, keepdim=True).clamp_min(1e-12)  # [B, N]

        losses: dict[str, torch.Tensor] = {}
        active: dict[str, bool] = {}
        counts: dict[str, int] = {}
        integral_parts = {}

        # Batched active-count read reduces GPU->CPU syncs to a single transfer per step.
        count_tensors: dict[str, torch.Tensor] = {}
        has_cp_t = None
        if "surface_cp" in targets and "has_surface_cp" in targets:
            has_cp_t = targets["has_surface_cp"].to(dtype=torch.bool, device=device) & supported
            count_tensors["surface_cp"] = has_cp_t.sum()
        has_cf_t = None
        if "surface_cf" in targets and "has_surface_cf" in targets:
            has_cf_t = targets["has_surface_cf"].to(dtype=torch.bool, device=device) & supported
            count_tensors["surface_cf"] = has_cf_t.sum()
        tap_mask_t = None
        if all(k in targets for k in ("tap_face_idx", "tap_weights", "tap_cp", "tap_mask")):
            tap_mask_t = targets["tap_mask"].to(dtype=torch.bool, device=device)
            count_tensors["taps"] = tap_mask_t.sum()
            count_tensors["tap_cases"] = tap_mask_t.any(dim=1).sum()
        int_mask_t = None
        if "integral_loads" in targets and "integral_mask" in targets:
            int_mask_t = targets["integral_mask"].to(dtype=torch.bool, device=device)
            count_tensors["integral"] = int_mask_t.sum()

        if count_tensors:
            c_keys = list(count_tensors.keys())
            c_vals = torch.stack([count_tensors[k] for k in c_keys]).detach().cpu().tolist()
            counts = {k: int(v) for k, v in zip(c_keys, c_vals)}

        # 1a. Dense surface Cp sensor.
        if has_cp_t is not None:
            if counts["surface_cp"] > 0:
                tgt = targets["surface_cp"].to(dtype=dtype, device=device)
                per_case = (_asinh_mse(cp_hat, tgt, self.cp_asinh_scale) * area_norm).sum(dim=1)
                losses["surface_cp"] = per_case[has_cp_t].mean()
                active["surface_cp"] = True
            else:
                losses["surface_cp"] = cp_hat.new_zeros(())
                active["surface_cp"] = False

        # 1b. Dense surface Cf sensor (tangential projection removes unreachable normal component).
        if has_cf_t is not None:
            if counts["surface_cf"] > 0:
                tgt_raw = targets["surface_cf"].to(dtype=dtype, device=device)
                tgt = project_tangential(tgt_raw, geom.normals)
                cf_pred_tan = project_tangential(cf_hat, geom.normals)
                err = ((cf_pred_tan - tgt) / self.cf_scale).square().mean(dim=-1)
                per_case = (err * area_norm).sum(dim=1)
                losses["surface_cf"] = per_case[has_cf_t].mean()
                active["surface_cf"] = True
            else:
                losses["surface_cf"] = cp_hat.new_zeros(())
                active["surface_cf"] = False

        # 2. Sparse pressure-tap / section-strip sensor.
        if tap_mask_t is not None:
            if counts["taps"] > 0:
                # One vote per case, shared equally across observed faces. Dense
                # taps still constrain their local interpolation within each face.
                idx = targets["tap_face_idx"].to(dtype=torch.long, device=device)
                weights = targets["tap_weights"].to(dtype=dtype, device=device)
                idx = idx.masked_fill(~tap_mask_t[..., None], 0)
                weights = weights.masked_fill(~tap_mask_t[..., None], 0)
                pred_taps = self.sample_taps(cp_hat, idx, weights)
                tgt_taps = targets["tap_cp"].to(dtype=dtype, device=device).masked_fill(~tap_mask_t, 0)
                sq = _asinh_mse(pred_taps, tgt_taps, self.cp_asinh_scale)
                primary = idx.gather(-1, weights.argmax(-1, keepdim=True)).squeeze(-1)
                valid = tap_mask_t.to(dtype=dtype)
                hits = torch.zeros_like(cp_hat).scatter_add_(1, primary, valid)
                mass = valid / hits.gather(1, primary).clamp_min(1)
                loss_case = (sq * mass).sum(1) / mass.sum(1).clamp_min(1)
                losses["taps"] = loss_case[tap_mask_t.any(1)].mean()
                active["taps"] = True
            else:
                losses["taps"] = cp_hat.new_zeros(())
                active["taps"] = False

        # 3. Integrated global loads sensor (CL, CD, CM_y with per-channel mask).
        loads_dict = integrate_surface_loads(
            cp_hat, cf_hat, geom, alpha_deg, symmetry_factor=symmetry_factor
        )
        if int_mask_t is not None:
            if counts["integral"] > 0:
                tgt = targets["integral_loads"].to(dtype=dtype, device=device)
                pred = loads_dict["loads"]
                floors = torch.tensor(self.integral_floors, dtype=dtype, device=device).view(1, 3)
                diff = pred - tgt
                rel_sq = (diff / tgt.abs().clamp_min(floors)).square()
                # Mildly penalize drag under-prediction on channel 1 (CD).
                cd_mult = torch.where(diff[:, 1] < 0.0, self.cd_under_weight, 1.0)
                weighted = torch.stack((rel_sq[:, 0], rel_sq[:, 1] * cd_mult, rel_sq[:, 2]), dim=-1)
                losses["integral"] = weighted[int_mask_t].mean()
                if return_integral_parts:
                    terms = weighted.masked_fill(~int_mask_t, 0.).sum(dim=0) / counts["integral"]
                    mask = int_mask_t.any(dim=0).tolist()
                    integral_parts = {k: terms[j] for j, k in enumerate(("CL", "CD", "CMy")) if mask[j]}
                active["integral"] = True
            else:
                losses["integral"] = cp_hat.new_zeros(())
                active["integral"] = False

        denominators = dict(counts)
        if "taps" in counts:
            denominators["taps"] = denominators.pop("tap_cases")
        return {"losses": losses, "active": active, "counts": counts, "denominators": denominators,
                "integral_parts": integral_parts, "loads": loads_dict}


def project_surface_field_conservative(
    src_centers: np.ndarray,
    src_areas: np.ndarray,
    src_values: np.ndarray,
    dst_centers: np.ndarray,
    dst_areas: np.ndarray,
    *,
    src_normals: np.ndarray | None = None,
    dst_normals: np.ndarray | None = None,
    normal_weight: float | None = None,
    k_nearest: int | None = None,
    power: float | None = None,
    area_flux_match_tol: float | None = None,
    config: RansProjectionConfig | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Area-weighted 6D normal-aware projection of a dense RANS surface field onto a DPanel mesh.

    When ``src_normals`` and ``dst_normals`` are provided, matching runs in 6D
    ``[x, y, z, normal_weight * L_ref * n]`` space so thin-wing upper and lower
    surfaces never mix across the trailing edge or wingtip. Unspecified parameters
    automatically load from the latest validated RANS mesh smoothing schema config.
    """
    cfg = config if config is not None else load_rans_mesh_smoothing_config().projection
    eff_nw = cfg.normal_weight if normal_weight is None else float(normal_weight)
    eff_k = cfg.k_nearest if k_nearest is None else int(k_nearest)
    eff_power = cfg.idw_power if power is None else float(power)
    eff_flux_tol = cfg.area_flux_match_tol if area_flux_match_tol is None else float(area_flux_match_tol)

    sc = np.asarray(src_centers, dtype=np.float64)
    sa = np.asarray(src_areas, dtype=np.float64)
    sv = np.asarray(src_values, dtype=np.float64)
    dc = np.asarray(dst_centers, dtype=np.float64)
    da = np.asarray(dst_areas, dtype=np.float64)

    squeeze = sv.ndim == 1
    if squeeze:
        sv = sv[:, None]
    if sc.shape[0] != sa.shape[0] or sc.shape[0] != sv.shape[0]:
        raise ValueError("Source centers, areas, and values must share length")
    if dc.shape[0] != da.shape[0]:
        raise ValueError("Destination centers and areas must share length")
    k = max(1, min(eff_k, len(dc)))

    if src_normals is not None and dst_normals is not None and eff_nw > 0.0:
        sn = np.asarray(src_normals, dtype=np.float64)
        dn = np.asarray(dst_normals, dtype=np.float64)
        span_scale = float(np.linalg.norm(dc.max(axis=0) - dc.min(axis=0)))
        nw = eff_nw * max(span_scale, 1e-6)
        sc_query = np.concatenate((sc, nw * sn), axis=1)
        dc_query = np.concatenate((dc, nw * dn), axis=1)
    else:
        sc_query = sc
        dc_query = dc

    dst_tree = cKDTree(dc_query)
    dists, idx = dst_tree.query(sc_query, k=k)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    # Normalized distribution weights sum_j w_{sj} = 1 for every source face s.
    if k == 1:
        w = np.ones_like(dists)
    else:
        exact = dists[:, 0] <= 1e-14
        w = 1.0 / np.maximum(dists, 1e-12) ** eff_power
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
        if np.any(exact):
            w[exact] = 0.0
            w[exact, 0] = 1.0

    n_dst, channels = len(dc), sv.shape[1]
    flux_accum = np.zeros((n_dst, channels), dtype=np.float64)
    area_accum = np.zeros(n_dst, dtype=np.float64)
    for j in range(k):
        wj_a = w[:, j] * sa
        np.add.at(area_accum, idx[:, j], wj_a)
        np.add.at(flux_accum, idx[:, j], wj_a[:, None] * sv)

    hit = area_accum > 1e-15
    area_rel_diff = abs(float(sa.sum()) - float(da.sum())) / max(float(sa.sum()), 1e-30)
    # Prefer local area-weighted mean to avoid spikes when fine/coarse panel area ratios differ,
    # while conserving total scalar flux when meshes share the same surface area.
    out = np.zeros((n_dst, channels), dtype=np.float64)
    if np.all(hit):
        out = flux_accum / area_accum[:, None]
        if area_rel_diff < eff_flux_tol:
            residual_flux = (sa[:, None] * sv).sum(axis=0) - (da[:, None] * out).sum(axis=0)
            out = out + residual_flux[None, :] / max(float(da.sum()), 1e-30)
    else:
        out[hit] = flux_accum[hit] / area_accum[hit, None]
        src_tree = cKDTree(sc_query)
        _, nn = src_tree.query(dc_query[~hit], k=1)
        out[~hit] = sv[nn]

    result = out[:, 0] if squeeze else out
    if return_diagnostics:
        unhit_mask = ~hit
        diag = {
            "n_src": int(len(sc)),
            "n_dst": int(n_dst),
            "unhit_faces": int(unhit_mask.sum()),
            "unhit_area_frac": float(da[unhit_mask].sum() / max(float(da.sum()), 1e-30)),
            "area_rel_diff": float(area_rel_diff),
        }
        return result, diag
    return result


def enforce_load_conservative_projection(
    cp: np.ndarray,
    cf: np.ndarray,
    dst_centers: np.ndarray,
    dst_normals: np.ndarray,
    dst_areas: np.ndarray,
    target_pressure_fx_fz_my: tuple[float, float, float],
    target_friction_fx_fz_my: tuple[float, float, float] | None = None,
    *,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    reg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Minimum area-weighted L^2 adjustment to match exact integrated (Fx, Fz, My).

    Because panel area cancels from the KKT optimality condition, the pressure
    adjustment ``dCp`` is a smooth, area-independent combination of
    ``(-n_x, -n_z, -(r_z n_x - r_x n_z))`` and the skin-friction adjustment ``dCf``
    remains strictly tangential to every destination face (``dCf · n == 0``).
    """
    eff_reg = load_rans_mesh_smoothing_config().projection.kkt_reg if reg is None else float(reg)
    cp0 = np.asarray(cp, dtype=np.float64)
    cf0 = np.asarray(cf, dtype=np.float64)
    c = np.asarray(dst_centers, dtype=np.float64)
    n = np.asarray(dst_normals, dtype=np.float64)
    a = np.asarray(dst_areas, dtype=np.float64)
    r = c - np.asarray(ref_point, dtype=np.float64)[None, :]
    a_sum = max(float(a.sum()), 1e-30)

    # 1. Pressure basis b_p [3, N]: F_x, F_z, M_y per unit (A_i * Cp_i).
    bp = np.stack(
        (
            -n[:, 0],
            -n[:, 2],
            -(r[:, 2] * n[:, 0] - r[:, 0] * n[:, 2]),
        ),
        axis=0,
    )  # [3, N]
    cur_p = (bp * (a * cp0)[None, :]).sum(axis=1)
    gap_p = np.asarray(target_pressure_fx_fz_my, dtype=np.float64) - cur_p
    gram_p_raw = (bp * a[None, :]) @ bp.T
    sv_p = np.linalg.svd(gram_p_raw, compute_uv=False)
    gram_p_cond = float(sv_p[0] / max(sv_p[-1], 1e-30)) if len(sv_p) else float("inf")
    gram_p = gram_p_raw + eff_reg * max(float(np.trace(gram_p_raw)) / 3.0, 1.0) * np.eye(3)
    lam_p = np.linalg.solve(gram_p, gap_p)
    dcp = lam_p @ bp
    cp_out = cp0 + dcp
    post_res_p = np.asarray(target_pressure_fx_fz_my, dtype=np.float64) - (bp * (a * cp_out)[None, :]).sum(axis=1)

    # 2. Tangential skin-friction projection + optional (Fx, Fz, My) closure.
    cf0_tan = cf0 - (cf0 * n).sum(axis=1, keepdims=True) * n
    gram_f_cond = 1.0
    post_res_f = np.zeros(3, dtype=np.float64)
    gap_f = np.zeros(3, dtype=np.float64)
    if target_friction_fx_fz_my is not None:
        ex = np.zeros_like(n)
        ex[:, 0] = 1.0
        ez = np.zeros_like(n)
        ez[:, 2] = 1.0
        em = np.zeros_like(n)
        em[:, 0] = r[:, 2]
        em[:, 2] = -r[:, 0]
        # Tangent projections of the 3 force/moment direction vectors: [3, N, 3].
        bf = np.stack(
            (
                ex - (ex * n).sum(axis=1, keepdims=True) * n,
                ez - (ez * n).sum(axis=1, keepdims=True) * n,
                em - (em * n).sum(axis=1, keepdims=True) * n,
            ),
            axis=0,
        )
        cur_f = np.einsum("kni,ni,n->k", bf, cf0_tan, a)
        gap_f = np.asarray(target_friction_fx_fz_my, dtype=np.float64) - cur_f
        gram_f_raw = np.einsum("kni,lni,n->kl", bf, bf, a)
        sv_f = np.linalg.svd(gram_f_raw, compute_uv=False)
        gram_f_cond = float(sv_f[0] / max(sv_f[-1], 1e-30)) if len(sv_f) else float("inf")
        gram_f = gram_f_raw + eff_reg * max(float(np.trace(gram_f_raw)) / 3.0, 1.0) * np.eye(3)
        lam_f = np.linalg.solve(gram_f, gap_f)
        dcf = np.einsum("k,kni->ni", lam_f, bf)
        # Re-project numerically to ensure machine-precision tangency.
        cf_out = cf0_tan + dcf
        cf_out = cf_out - (cf_out * n).sum(axis=1, keepdims=True) * n
        post_res_f = np.asarray(target_friction_fx_fz_my, dtype=np.float64) - np.einsum("kni,ni,n->k", bf, cf_out, a)
    else:
        dcf = np.zeros_like(cf0_tan)
        cf_out = cf0_tan

    dcp_rms = float(np.sqrt(np.sum(a * dcp * dcp) / a_sum))
    dcp_max = float(np.max(np.abs(dcp))) if len(dcp) else 0.0
    dcf_rms = float(np.sqrt(np.sum(a[:, None] * dcf * dcf) / (3.0 * a_sum)))
    dcf_max = float(np.max(np.linalg.norm(dcf, axis=1))) if len(dcf) else 0.0
    cf_norm_rms = float(np.sqrt(np.sum(a * ((cf0 * n).sum(axis=1) ** 2)) / (3.0 * a_sum)))
    rank_deficient = bool((gram_p_cond > 1e10) or (gram_f_cond > 1e10))
    post_max_res = float(max(np.max(np.abs(post_res_p)), np.max(np.abs(post_res_f))))
    diag = {
        "dcp_rms": dcp_rms,
        "dcp_max": dcp_max,
        "dcf_rms": dcf_rms,
        "dcf_max": dcf_max,
        "cf_dropped_normal_rms": cf_norm_rms,
        "pressure_gap_fx_fz_my": [float(v) for v in gap_p],
        "friction_gap_fx_fz_my": [float(v) for v in gap_f],
        "post_pressure_res_fx_fz_my": [float(v) for v in post_res_p],
        "post_friction_res_fx_fz_my": [float(v) for v in post_res_f],
        "post_max_load_residual": post_max_res,
        "gram_p_cond": gram_p_cond,
        "gram_f_cond": gram_f_cond,
        "rank_deficient": rank_deficient,
        "loads_conserved": bool((not rank_deficient) and post_max_res < 1e-6),
    }
    return cp_out, cf_out, diag


def compute_surface_loads_np(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    cp: np.ndarray,
    cf: np.ndarray,
    alpha_deg: float,
    *,
    ref_area: float = 1.0,
    ref_chord: float = 1.0,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    symmetry_factor: float = 1.0,
) -> dict[str, float]:
    """Integrate 3D surface (cp, cf) into decomposed pressure/friction loads and body forces."""
    c = np.asarray(centers, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    sym_f = float(symmetry_factor)
    a = np.asarray(areas, dtype=np.float64)
    cp_arr = np.asarray(cp, dtype=np.float64)
    cf_arr = np.asarray(cf, dtype=np.float64)
    r = c - np.asarray(ref_point, dtype=np.float64)[None, :]
    s_ref = max(float(ref_area), 1e-12)
    c_ref = max(float(ref_chord), 1e-12)

    cf_tan = cf_arr - (cf_arr * n).sum(axis=1, keepdims=True) * n
    fp = -(cp_arr[:, None] * n) * a[:, None]
    ff = cf_tan * a[:, None]
    ft = fp + ff

    sym_cancel = 0.0 if sym_f > 1.5 else sym_f
    f_scale = np.array([sym_f, sym_cancel, sym_f], dtype=np.float64)
    m_scale = np.array([sym_cancel, sym_f, sym_cancel], dtype=np.float64)

    net_p = fp.sum(axis=0) * f_scale
    net_f = ff.sum(axis=0) * f_scale
    net_t = ft.sum(axis=0) * f_scale
    mom_p = np.cross(r, fp).sum(axis=0) * m_scale
    mom_f = np.cross(r, ff).sum(axis=0) * m_scale
    mom_t = mom_p + mom_f

    rad = np.deg2rad(float(alpha_deg))
    drag_axis = np.array([np.cos(rad), 0.0, np.sin(rad)], dtype=np.float64)
    lift_axis = np.array([-np.sin(rad), 0.0, np.cos(rad)], dtype=np.float64)
    return {
        "CL": float((net_t @ lift_axis) / s_ref),
        "CD": float((net_t @ drag_axis) / s_ref),
        "CMy": float(mom_t[1] / (s_ref * c_ref)),
        "CL_pressure": float((net_p @ lift_axis) / s_ref),
        "CL_friction": float((net_f @ lift_axis) / s_ref),
        "CD_pressure": float((net_p @ drag_axis) / s_ref),
        "CD_friction": float((net_f @ drag_axis) / s_ref),
        "CMy_pressure": float(mom_p[1] / (s_ref * c_ref)),
        "CMy_friction": float(mom_f[1] / (s_ref * c_ref)),
        "Fx_p": float(net_p[0]),
        "Fz_p": float(net_p[2]),
        "My_p": float(mom_p[1]),
        "Fx_f": float(net_f[0]),
        "Fz_f": float(net_f[2]),
        "My_f": float(mom_f[1]),
    }


_DUNAVANT7_BARY = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ],
    dtype=np.float64,
)
_DUNAVANT7_WEIGHTS = np.array(
    [
        0.225000000000000,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827,
    ],
    dtype=np.float64,
)


def project_surface_field_quadrature(
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_values: np.ndarray,
    panel_xyz: np.ndarray,
    panel_faces: np.ndarray,
    *,
    k_nearest: int = 16,
    normal_weight: float = 0.15,
    power: float = 2.0,
    min_normal_dot: float = 0.15,
    thin_z_thresh: float = 0.30,
    src_areas: np.ndarray | None = None,
    return_face_support: bool = False,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Degree-5 7-point Dunavant triangle quadrature projection with hemisphere guard.

    Queries the ``k_nearest`` 3D source faces around each quadrature point of every
    destination triangle, enforces hemisphere (``n_src · n_dst > min_normal_dot``)
    and thin-wing upper/lower ``n_z`` sign compatibility, and applies only a mild
    local-panel-scaled normal tie-breaker so rounded/thin leading edges never suffer
    6D global-span ``n_x`` segregation.
    """
    sc = np.asarray(src_centers, dtype=np.float64)
    sn = np.asarray(src_normals, dtype=np.float64)
    sv = np.asarray(src_values, dtype=np.float64)
    xyz = np.asarray(panel_xyz, dtype=np.float64)
    faces = np.asarray(panel_faces, dtype=np.int64)

    squeeze = sv.ndim == 1
    if squeeze:
        sv = sv[:, None]
    if sc.shape[0] != sn.shape[0] or sc.shape[0] != sv.shape[0]:
        raise ValueError("Source centers, normals, and values must share length")

    tris = xyz[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    dst_areas = 0.5 * norm
    dst_normals = cross / np.maximum(norm[:, None], 1e-30)

    n_dst = len(faces)
    n_q = len(_DUNAVANT7_WEIGHTS)
    k = max(1, min(int(k_nearest), len(sc)))
    eff_nw = max(float(normal_weight), 0.0)
    eff_power = float(power)

    q_pts = np.einsum("gb,fbi->fgi", _DUNAVANT7_BARY, tris)  # [F_dst, 7, 3]
    tree = cKDTree(sc)
    dists, idx = tree.query(q_pts.reshape(-1, 3), k=k)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    dists = dists.reshape(n_dst, n_q, k)
    idx = idx.reshape(n_dst, n_q, k)

    sn_norm = sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-30)
    cand_n = sn_norm[idx]  # [F_dst, 7, k, 3]
    dots = np.einsum("fgki,fi->fgk", cand_n, dst_normals)
    nz_abs = np.abs(dst_normals[:, 2])[:, None, None]
    nz_sign = np.sign(dst_normals[:, 2])[:, None, None]
    min_same_side_z = np.minimum(0.20, 0.30 * nz_abs)
    z_ok = np.where(nz_abs > float(thin_z_thresh), cand_n[:, :, :, 2] * nz_sign >= min_same_side_z, True)
    valid = (dots > float(min_normal_dot)) & z_ok

    any_strict = np.any(valid, axis=-1, keepdims=True)
    fallback_mask = ~any_strict[:, :, 0]
    valid = np.where(any_strict, valid, dots > -0.20)
    any_loose = np.any(valid, axis=-1, keepdims=True)
    valid = np.where(any_loose, valid, True)

    d_eff2 = (
        dists * dists
        + (eff_nw * eff_nw) * (2.0 * dst_areas[:, None, None]) * np.maximum(0.0, 1.0 - dots)
    )
    exact = valid & (d_eff2 <= 1e-24)
    has_exact = np.any(exact, axis=-1, keepdims=True)
    w_idw = np.where(valid, 1.0 / np.maximum(d_eff2, 1e-18) ** (0.5 * eff_power), 0.0)
    w = np.where(has_exact, exact.astype(np.float64), w_idw)
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-30)

    vals_q = np.einsum("fgk,fgkc->fgc", w, sv[idx])
    out = np.einsum("fgc,g->fc", vals_q, _DUNAVANT7_WEIGHTS)
    result = out[:, 0] if squeeze else out
    if return_diagnostics:
        fb_faces = np.any(fallback_mask, axis=1)
        area_rel_diff = (
            abs(float(np.asarray(src_areas, dtype=np.float64).sum()) - float(dst_areas.sum()))
            / max(float(np.asarray(src_areas, dtype=np.float64).sum()), 1e-30)
            if src_areas is not None
            else 0.0
        )
        diag = {
            "n_src": int(len(sc)),
            "n_dst": int(n_dst),
            "unhit_faces": int(fb_faces.sum()),
            "unhit_area_frac": float(dst_areas[fb_faces].sum() / max(float(dst_areas.sum()), 1e-30)),
            "area_rel_diff": float(area_rel_diff),
        }
        if return_face_support:
            diag["surface_support"] = (~fallback_mask) @ _DUNAVANT7_WEIGHTS
        return result, diag
    return result


def project_surface_field_dual_p1(
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_values: np.ndarray,
    panel_xyz: np.ndarray,
    panel_faces: np.ndarray,
    *,
    src_points: np.ndarray | None = None,
    src_faces: np.ndarray | None = None,
    src_point_values: np.ndarray | None = None,
    k_nearest: int = 12,
    normal_weight: float = 0.15,
    power: float = 2.0,
    min_normal_dot: float = 0.20,
    thin_z_thresh: float = 0.30,
    return_face_support: bool = False,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Exact 3D point-to-triangle Dual-P1 projection blending fine-to-coarse & P1 quadrature.

    Eliminates both centroid-Voronoi staircase jumps on adaptive/variable-size panels and
    IDW peak smearing at sharp leading-edge suction peaks when vertex-level ``POINT_DATA``
    (``src_points``, ``src_faces``, ``src_point_values``) is available.
    """
    sc = np.asarray(src_centers, dtype=np.float64)
    sn = np.asarray(src_normals, dtype=np.float64)
    sa = np.asarray(src_areas, dtype=np.float64)
    sv = np.asarray(src_values, dtype=np.float64)
    xyz = np.asarray(panel_xyz, dtype=np.float64)
    faces = np.asarray(panel_faces, dtype=np.int64)

    squeeze = sv.ndim == 1
    if squeeze:
        sv = sv[:, None]
    channels = sv.shape[1]

    has_p1 = (src_points is not None) and (src_faces is not None) and (src_point_values is not None)
    if has_p1:
        sp = np.asarray(src_points, dtype=np.float64)
        sf = np.asarray(src_faces, dtype=np.int64)
        spv = np.asarray(src_point_values, dtype=np.float64)
        if spv.ndim == 1:
            spv = spv[:, None]
        src_tris = sp[sf]
        src_tri_vals = spv[sf].copy()  # [F_src, 3, C]
        # Prevent shared LE/TE crease vertices from bleeding opposite-bank Cp/Cf into P1 interpolation!
        # Any source vertex incident to faces with dot(n_i, n_avg) < 0.55 is treated as a crease vertex:
        # on triangles touching it, that corner inherits the triangle's own same-side face average
        # (from non-crease corners if available, else sv[f]).
        sn_unit = sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-30)
        v_n_sum = np.zeros((len(sp), 3), dtype=np.float64)
        for kk in range(3):
            np.add.at(v_n_sum, sf[:, kk], sn_unit * sa[:, None])
        v_n_avg = v_n_sum / np.maximum(np.linalg.norm(v_n_sum, axis=1, keepdims=True), 1e-30)
        v_min_dot = np.ones(len(sp), dtype=np.float64)
        v_max_nz = np.full(len(sp), -1.0, dtype=np.float64)
        v_min_nz = np.full(len(sp), 1.0, dtype=np.float64)
        for kk in range(3):
            d_k = np.einsum("ij,ij->i", sn_unit, v_n_avg[sf[:, kk]])
            np.minimum.at(v_min_dot, sf[:, kk], d_k)
            np.maximum.at(v_max_nz, sf[:, kk], sn_unit[:, 2])
            np.minimum.at(v_min_nz, sf[:, kk], sn_unit[:, 2])
        # Catch BOTH geometric creases (dot < 0.55) AND swept thin-wing LE/TE vertices
        # where upper (nz > +0.08) and lower (nz < -0.08) faces share a vertex despite high dot!
        is_crease_v = (v_min_dot < 0.55) | ((v_max_nz > 0.08) & (v_min_nz < -0.08))
        if np.any(is_crease_v):
            c_mask = is_crease_v[sf]  # [F_src, 3]
            non_c = ~c_mask
            n_non_c = non_c.sum(axis=1)
            # Average strictly over non-crease corners of this same face when available; else sv[f]
            sum_nc = np.einsum("fbc,fb->fc", src_tri_vals, non_c.astype(np.float64))
            face_clean = np.where(
                (n_non_c > 0)[:, None],
                sum_nc / np.maximum(n_non_c[:, None], 1.0),
                sv,
            )
            # Wait: for faces right at a sharp LE suction peak, using the face's own interior
            # non-crease value would slightly under-shoot? Better: keep sv[f] only if non_c is empty,
            # else linearly match clean same-bank face mean (face_clean is purely same-side!).
            for kk in range(3):
                mk = c_mask[:, kk]
                if np.any(mk):
                    src_tri_vals[mk, kk] = face_clean[mk]
            # Also overwrite source face average on crease-touching faces for F2C consistency
            has_c = np.any(c_mask, axis=1)
            if np.any(has_c):
                sv = sv.copy()
                sv[has_c] = src_tri_vals[has_c].mean(axis=1)
    else:
        return project_surface_field_quadrature(
            sc,
            sn,
            sv[:, 0] if squeeze else sv,
            xyz,
            faces,
            k_nearest=k_nearest,
            normal_weight=normal_weight,
            power=power,
            min_normal_dot=min_normal_dot,
            thin_z_thresh=thin_z_thresh,
            src_areas=sa,
            return_face_support=return_face_support,
            return_diagnostics=return_diagnostics,
        )

    dst_tris = xyz[faces]
    dst_ctrs = dst_tris.mean(axis=1)
    cr = np.cross(dst_tris[:, 1] - dst_tris[:, 0], dst_tris[:, 2] - dst_tris[:, 0])
    nrm_len = np.linalg.norm(cr, axis=1)
    dst_areas = 0.5 * nrm_len
    dst_normals = cr / np.maximum(nrm_len[:, None], 1e-30)
    sn_norm = sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-30)

    n_dst = len(faces)
    n_q = len(_DUNAVANT7_WEIGHTS)
    eff_nw = max(float(normal_weight), 0.0)

    # 1. Coarse-to-Fine / Exact P1 barycentric 7-point Dunavant quadrature
    k_src = max(1, min(max(8, int(k_nearest)), len(sc)))
    q_pts = np.einsum("gb,fbi->fgi", _DUNAVANT7_BARY, dst_tris)  # [F_dst, 7, 3]
    src_tree = cKDTree(sc)
    _, s_idx = src_tree.query(q_pts.reshape(-1, 3), k=k_src)
    if k_src == 1:
        s_idx = s_idx[:, None]
    s_idx = s_idx.reshape(n_dst, n_q, k_src)

    # Chunk destination faces to keep peak temporary memory small on huge VTKs
    val_c2f = np.zeros((n_dst, channels), dtype=np.float64)
    fallback_faces = 0
    support = np.empty(n_dst)
    chunk = 512
    for s0 in range(0, n_dst, chunk):
        s1 = min(n_dst, s0 + chunk)
        m_f = s1 - s0
        qi = q_pts[s0:s1]  # [m_f, 7, 3]
        idx_b = s_idx[s0:s1]  # [m_f, 7, k_src]
        dn_b = dst_normals[s0:s1]  # [m_f, 3]
        da_b = dst_areas[s0:s1]  # [m_f]

        rep_q = np.repeat(qi.reshape(-1, 3), k_src, axis=0)
        flat_s = idx_b.ravel()
        cp_flat, bary_flat = _closest_points_on_triangles(rep_q, src_tris[flat_s])
        d2 = np.sum((cp_flat - rep_q) ** 2, axis=1).reshape(m_f, n_q, k_src)
        bary = bary_flat.reshape(m_f, n_q, k_src, 3)

        cand_n = sn_norm[idx_b]
        dots = np.einsum("fgki,fi->fgk", cand_n, dn_b)
        nz_abs = np.abs(dn_b[:, 2])[:, None, None]
        nz_sign = np.sign(dn_b[:, 2])[:, None, None]
        min_same_z = np.minimum(0.20, 0.30 * nz_abs)
        z_ok = np.where(nz_abs > float(thin_z_thresh), cand_n[:, :, :, 2] * nz_sign >= min_same_z, True)
        valid = (dots > float(min_normal_dot)) & z_ok
        any_strict = np.any(valid, axis=-1, keepdims=True)
        support[s0:s1] = any_strict[:, :, 0] @ _DUNAVANT7_WEIGHTS
        fallback_faces += int(np.sum(np.any(~any_strict[:, :, 0], axis=1)))
        valid = np.where(any_strict, valid, dots > -0.20)
        any_loose = np.any(valid, axis=-1, keepdims=True)
        valid = np.where(any_loose, valid, True)

        score = d2 + (eff_nw * eff_nw) * (2.0 * da_b[:, None, None]) * np.maximum(0.0, 1.0 - dots)
        score = np.where(valid, score, np.inf)
        best_k = np.argmin(score, axis=-1)  # [m_f, 7]
        rf = np.arange(m_f)[:, None]
        rg = np.arange(n_q)[None, :]
        best_src = idx_b[rf, rg, best_k]  # [m_f, 7]
        best_bary = bary[rf, rg, best_k]  # [m_f, 7, 3]
        vals_q = np.einsum("fgb,fgbc->fgc", best_bary, src_tri_vals[best_src])
        val_c2f[s0:s1] = np.einsum("fgc,g->fc", vals_q, _DUNAVANT7_WEIGHTS)

    # 2. Fine-to-Coarse exact point-to-triangle cell integration (4 sub-points per source triangle)
    sub_bary = np.array(
        [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]],
        dtype=np.float64,
    )
    dst_tree = cKDTree(dst_ctrs)
    k_dst = max(1, min(8, n_dst))
    area_hit = np.zeros(n_dst, dtype=np.float64)
    flux_hit = np.zeros((n_dst, channels), dtype=np.float64)

    n_src = len(sf)
    s_chunk = 8192
    for s0 in range(0, n_src, s_chunk):
        s1 = min(n_src, s0 + s_chunk)
        pts_sub = np.einsum("gb,fbi->fgi", sub_bary, src_tris[s0:s1]).reshape(-1, 3)
        val_sub = np.einsum("gb,fbc->fgc", sub_bary, src_tri_vals[s0:s1]).reshape(-1, channels)
        a_sub = np.repeat(0.25 * sa[s0:s1], 4)
        n_sub = np.repeat(sn_norm[s0:s1], 4, axis=0)

        _, d_idx = dst_tree.query(pts_sub, k=k_dst)
        if k_dst == 1:
            d_idx = d_idx[:, None]
        m_sub = len(pts_sub)
        rep_p = np.repeat(pts_sub, k_dst, axis=0)
        cp_d, _ = _closest_points_on_triangles(rep_p, dst_tris[d_idx.ravel()])
        d2_d = np.sum((cp_d - rep_p) ** 2, axis=1).reshape(m_sub, k_dst)
        dn_cand = dst_normals[d_idx]
        dots_d = np.einsum("mki,mi->mk", dn_cand, n_sub)
        nz_abs_s = np.abs(n_sub[:, 2])[:, None]
        nz_sign_s = np.sign(n_sub[:, 2])[:, None]
        min_z_s = np.minimum(0.20, 0.30 * nz_abs_s)
        z_ok_d = np.where(nz_abs_s > float(thin_z_thresh), dn_cand[:, :, 2] * nz_sign_s >= min_z_s, True)
        ok_d = (dots_d > float(min_normal_dot)) & z_ok_d
        # Skip unmatched source samples rather than bleeding across opposite airfoil banks
        has_ok = np.any(ok_d, axis=1)
        if not np.any(has_ok):
            continue
        score_d = np.where(ok_d, d2_d, np.inf)
        best_pos = np.argmin(score_d[has_ok], axis=1)
        best_dst = d_idx[has_ok, best_pos]
        a_sel = a_sub[has_ok]
        np.add.at(area_hit, best_dst, a_sel)
        np.add.at(flux_hit, best_dst, a_sel[:, None] * val_sub[has_ok])

    # 3. Coverage-adaptive dual blend: exact F2C where dense, exact P1 quadrature where sparse
    cov = area_hit / np.maximum(dst_areas, 1e-18)
    theta = np.clip((cov - 0.75) / 1.25, 0.0, 1.0)
    hit = area_hit > 1e-18
    val_f2c = np.where(hit[:, None], flux_hit / np.maximum(area_hit[:, None], 1e-18), val_c2f)
    out = (1.0 - theta[:, None]) * val_c2f + theta[:, None] * val_f2c

    result = out[:, 0] if squeeze else out
    if return_diagnostics:
        area_rel_diff = abs(float(sa.sum()) - float(dst_areas.sum())) / max(float(sa.sum()), 1e-30)
        diag = {
            "n_src": int(n_src),
            "n_dst": int(n_dst),
            "unhit_faces": int(fallback_faces),
            "unhit_area_frac": float(dst_areas[~hit].sum() / max(float(dst_areas.sum()), 1e-30)),
            "area_rel_diff": float(area_rel_diff),
            "dual_p1_f2c_mean_theta": float(np.mean(theta)),
            "dual_p1_used_vertex_field": True,
        }
        if return_face_support:
            diag["surface_support"] = theta + (1.0 - theta) * support
        return result, diag
    return result


def _positive_wall(points, faces, centers, normals, areas, cp, cf, point_cp, point_cf):
    """Keep the positive wet wall. Clip only straddling triangles and their fields."""
    from ..half_surface_mesh import clip_positive, snap_symmetry

    x = snap_symmetry(np.asarray(points, dtype=np.float64))
    f = np.asarray(faces, dtype=np.int64)
    if f.shape != (len(centers), 3):
        raise ValueError("Indexed RANS triangles must correspond to the supplied face fields")
    y = x[f, 1]
    positive = y.max(axis=1) > 0
    whole = positive & (y.min(axis=1) >= 0)
    cross = np.flatnonzero(positive & ~whole)
    if not positive.any():
        raise ValueError("Source contains no positive-y wetted triangles")
    if whole.all():
        return x, f, centers, normals, areas, cp, cf, point_cp, point_cf, 0
    keep = [a[whole] for a in (f, centers, normals, areas, cp, cf)]
    if not len(cross):
        return x, *keep, point_cp, point_cf, 0

    # Carry parent indices as constant channels. Input normals retain the
    # audited solid-outward convention even for reversed CFD connectivity.
    fc = f[cross]
    channels = [x[fc], np.broadcast_to(cross[:, None, None], (*fc.shape, 1))]
    nodal = point_cp is not None and point_cf is not None
    if nodal:
        channels.extend((np.asarray(point_cp)[fc, None], np.asarray(point_cf)[fc]))
    pieces = clip_positive(np.concatenate(channels, axis=-1))
    tri = pieces[:, :, :3]
    parent = pieces[:, 0, 3].astype(np.int64)
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not np.all(a > 0):
        raise ValueError("Degenerate RANS triangle at symmetry cut")
    nf = np.arange(tri.size // 3).reshape(-1, 3) + len(x)
    x = np.concatenate((x, tri.reshape(-1, 3)))
    if nodal:
        point_cp = np.concatenate((point_cp, pieces[:, :, 4].ravel()))
        point_cf = np.concatenate((point_cf, pieces[:, :, 5:].reshape(-1, 3)))
        pc, fc = point_cp[nf].mean(1), point_cf[nf].mean(1)
    else:
        pc, fc = cp[parent], cf[parent]
    extra = (nf, tri.mean(1), normals[parent], a, pc, fc)
    result = [np.concatenate((orig, part)) for orig, part in zip(keep, extra)]
    return x, *result, point_cp, point_cf, len(cross)


def project_surface_rans_to_panel(
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_cp: np.ndarray,
    src_cf: np.ndarray,
    panel_xyz: np.ndarray,
    panel_faces: np.ndarray,
    *,
    src_points: np.ndarray | None = None,
    src_faces: np.ndarray | None = None,
    src_point_cp: np.ndarray | None = None,
    src_point_cf: np.ndarray | None = None,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    normal_weight: float | None = None,
    k_nearest: int | None = None,
    power: float | None = None,
    preserve_loads: bool | None = None,
    reg: float | None = None,
    config: RansProjectionConfig | None = None,
    return_face_support: bool = False,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Dataset-agnostic Dual-P1 / 7-point Dunavant hemisphere projection of RANS (cp, cf).

    Uses ``project_surface_field_dual_p1`` when vertex-level ``POINT_DATA`` is provided
    and the active schema selects ``dual_p1*``, eliminating both centroid-Voronoi jumps
    and IDW peak smearing while keeping 100% backward compatibility with face-only inputs.
    """
    cfg = config if config is not None else load_rans_mesh_smoothing_config().projection
    eff_nw = cfg.normal_weight if normal_weight is None else float(normal_weight)
    eff_k = cfg.k_nearest if k_nearest is None else int(k_nearest)
    eff_power = cfg.idw_power if power is None else float(power)
    eff_preserve = cfg.preserve_loads if preserve_loads is None else bool(preserve_loads)
    eff_reg = cfg.kkt_reg if reg is None else float(reg)

    src_centers_arr = np.asarray(src_centers, dtype=np.float64)
    src_normals_arr = np.asarray(src_normals, dtype=np.float64)
    src_areas_arr = np.asarray(src_areas, dtype=np.float64)
    src_cp_arr = np.asarray(src_cp, dtype=np.float64)
    src_cf_arr = np.asarray(src_cf, dtype=np.float64)

    tris = np.asarray(panel_xyz, dtype=np.float64)[np.asarray(panel_faces, dtype=np.int64)]
    dst_centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    dst_areas = 0.5 * norm
    dst_normals = cross / np.maximum(norm[:, None], 1e-30)

    dst_scale = max(float(np.ptp(tris.reshape(-1, 3), axis=0).max()), 1e-6)
    dst_is_half = bool(
        len(dst_centers) > 0
        and float(tris[:, :, 1].min()) >= -1e-7 * dst_scale
        and float(dst_centers[:, 1].max()) > 1e-3 * dst_scale
    )

    src_faces_use = np.asarray(src_faces, dtype=np.int64) if src_faces is not None else None
    indexed = src_faces_use is not None and src_points is not None
    src_is_half = bool(np.min(src_centers_arr[:, 1]) >= -1e-4 * dst_scale)
    n_cross = 0
    if dst_is_half and indexed:
        src_is_half = bool(np.min(np.asarray(src_points)[src_faces_use, 1]) >= -1e-4 * dst_scale)
        (src_points, src_faces_use, src_centers_arr, src_normals_arr, src_areas_arr,
         src_cp_arr, src_cf_arr, src_point_cp, src_point_cf, n_cross) = _positive_wall(
            src_points, src_faces_use, src_centers_arr, src_normals_arr, src_areas_arr,
            src_cp_arr, src_cf_arr, src_point_cp, src_point_cf)
    else:
        # A face-only export has no edges to clip. Never let the unused side
        # influence conservative correction of the positive wall.
        sn_len = np.maximum(np.linalg.norm(src_normals_arr, axis=1), 1e-30)
        cap = ((np.abs(src_centers_arr[:, 1]) <= 1e-5 * dst_scale)
               & (np.abs(src_normals_arr[:, 1]) / sn_len > 0.998))
        keep = ~cap
        if dst_is_half:
            keep &= src_centers_arr[:, 1] >= 0.
        if not keep.any():
            raise ValueError("Source contains no matching wet wall")
        if not keep.all():
            src_centers_arr, src_normals_arr, src_areas_arr, src_cp_arr, src_cf_arr = (
                a[keep] for a in (src_centers_arr, src_normals_arr, src_areas_arr, src_cp_arr, src_cf_arr))
            if src_faces_use is not None:
                src_faces_use = src_faces_use[keep]
    target_load_scale = 2.0 if not dst_is_half and src_is_half else 1.0
    src_vals = np.column_stack((src_cp_arr, src_cf_arr))

    has_p1 = (
        cfg.projection_version.startswith("dual_p1")
        and src_points is not None
        and src_faces_use is not None
        and src_point_cp is not None
        and src_point_cf is not None
    )
    if has_p1:
        src_pt_vals = np.concatenate(
            (np.asarray(src_point_cp, dtype=np.float64)[:, None], np.asarray(src_point_cf, dtype=np.float64)),
            axis=1,
        )
        proj, proj_diag = project_surface_field_dual_p1(
            src_centers_arr,
            src_normals_arr,
            src_areas_arr,
            src_vals,
            panel_xyz,
            panel_faces,
            src_points=src_points,
            src_faces=src_faces_use,
            src_point_values=src_pt_vals,
            k_nearest=eff_k,
            normal_weight=eff_nw,
            power=eff_power,
            return_face_support=True,
            return_diagnostics=True,
        )
    else:
        proj, proj_diag = project_surface_field_quadrature(
            src_centers_arr,
            src_normals_arr,
            src_vals,
            panel_xyz,
            panel_faces,
            k_nearest=eff_k,
            normal_weight=eff_nw,
            power=eff_power,
            src_areas=src_areas_arr,
            return_face_support=True,
            return_diagnostics=True,
        )
    cp_out = proj[:, 0].astype(np.float64)
    cf_out = proj[:, 1:4].astype(np.float64)
    actual_method = "dual_p1" if has_p1 else "quadrature_7pt"
    fallback_used = bool(cfg.projection_version.startswith("dual_p1") and not has_p1)
    fallback_reason = "missing_vertex_point_data" if fallback_used else None
    diag: dict[str, object] = dict(proj_diag)
    diag["projection_version"] = cfg.projection_version
    diag["projection_method_actual"] = actual_method
    diag["fallback_used"] = fallback_used
    diag["fallback_reason"] = fallback_reason
    diag["k_nearest"] = int(eff_k)
    diag["normal_weight"] = float(eff_nw)
    diag["idw_power"] = float(eff_power)
    diag["preserve_loads"] = bool(eff_preserve)
    support = np.clip(diag.pop("surface_support"), 0., 1.)
    diag["strict_support_area_fraction"] = float(dst_areas @ support / max(dst_areas.sum(), 1e-30))
    if return_face_support:
        diag["surface_support"] = support.astype(np.float32)
    diag["crossing_triangles"] = n_cross
    diag["half_selection"] = ("indexed_cut" if indexed else "face_centers") if dst_is_half else "full"
    diag["src_half_model"] = bool(src_is_half)
    diag["dst_half_model"] = bool(dst_is_half)
    diag["src_symmetry_factor"] = 2.0 if src_is_half else 1.0
    diag["dst_symmetry_factor"] = 2.0 if dst_is_half else 1.0

    if eff_preserve:
        before_cp = cp_out.copy()
        before_cf = cf_out.copy()
        src_l = compute_surface_loads_np(
            src_centers_arr,
            src_normals_arr,
            src_areas_arr,
            src_cp_arr,
            src_cf_arr,
            alpha_deg=0.0,
            ref_point=ref_point,
        )
        cp_out, cf_out, cons_diag = enforce_load_conservative_projection(
            cp_out,
            cf_out,
            dst_centers,
            dst_normals,
            dst_areas,
            target_pressure_fx_fz_my=(
                target_load_scale * src_l["Fx_p"],
                target_load_scale * src_l["Fz_p"],
                target_load_scale * src_l["My_p"],
            ),
            target_friction_fx_fz_my=(
                target_load_scale * src_l["Fx_f"],
                target_load_scale * src_l["Fz_f"],
                target_load_scale * src_l["My_f"],
            ),
            ref_point=ref_point,
            reg=eff_reg,
        )
        diag.update(cons_diag)
        weights = dst_areas / max(dst_areas.sum(), 1e-30)
        diag["correction_cp_rms"] = float(np.sqrt(weights @ (before_cp - cp_out)**2))
        diag["correction_cf_rms"] = float(np.sqrt(weights @ ((before_cf - cf_out)**2).sum(1)))
    else:
        a_sum = max(float(dst_areas.sum()), 1e-30)
        cf_n = (cf_out * dst_normals).sum(axis=1)
        diag["cf_dropped_normal_rms"] = float(np.sqrt(np.sum(dst_areas * cf_n * cf_n) / (3.0 * a_sum)))

    if return_diagnostics:
        return cp_out, cf_out, diag
    return cp_out, cf_out
