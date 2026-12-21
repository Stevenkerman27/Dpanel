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


def project_tangential(vec: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
    """Project a 3D surface vector field onto the local tangent plane (``v · n == 0``)."""
    return vec - (vec * normals).sum(dim=-1, keepdim=True) * normals


def integrate_surface_loads(
    cp: torch.Tensor,
    cf: torch.Tensor,
    geom: SurfaceGeometry,
    alpha_deg: float | torch.Tensor,
    *,
    symmetry_factor: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Integrate 3D thick-surface pressure and tangential skin friction into (CL, CD, CM_y).

    Moments are computed analytically via rigid-body lever arm ``(x - x_ref) x f``
    so the network never predicts redundant panel moment densities.
    """
    batch = geom.centers.shape[0]
    dtype, device = geom.centers.dtype, geom.centers.device
    alpha_b = _as_batch_1d(alpha_deg, batch, dtype=dtype, device=device)
    rad = torch.deg2rad(alpha_b)
    drag_axis = torch.stack((torch.cos(rad), torch.zeros_like(rad), torch.sin(rad)), dim=-1)  # [B, 3]
    lift_axis = torch.stack((-torch.sin(rad), torch.zeros_like(rad), torch.cos(rad)), dim=-1)  # [B, 3]

    valid_f = geom.valid.to(dtype=dtype)
    eff_area = geom.areas * valid_f * float(symmetry_factor)  # [B, N]

    # Enforce strict wall tangency of skin friction.
    cf_tan = project_tangential(cf, geom.normals)
    f_press = -(cp * eff_area).unsqueeze(-1) * geom.normals    # [B, N, 3]
    f_fric = eff_area.unsqueeze(-1) * cf_tan                   # [B, N, 3]
    f_total = f_press + f_fric

    net_total = f_total.sum(dim=1)  # [B, 3]
    net_press = f_press.sum(dim=1)
    net_fric = f_fric.sum(dim=1)

    lever = geom.centers - geom.ref_point.unsqueeze(1)  # [B, N, 3]
    moment = torch.cross(lever, f_total, dim=-1).sum(dim=1)  # [B, 3]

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
        symmetry_factor: float = 1.0,
    ) -> dict[str, object]:
        """Evaluate all present virtual sensors and return per-sensor loss & active flags."""
        dtype, device = cp_hat.dtype, cp_hat.device
        valid_f = geom.valid.to(dtype=dtype)
        area_w = geom.areas * valid_f
        area_norm = area_w / area_w.sum(dim=1, keepdim=True).clamp_min(1e-12)  # [B, N]

        losses: dict[str, torch.Tensor] = {}
        active: dict[str, bool] = {}
        counts: dict[str, int] = {}

        # 1a. Dense surface Cp sensor.
        if "surface_cp" in targets and "has_surface_cp" in targets:
            has_cp = targets["has_surface_cp"].to(dtype=torch.bool, device=device)
            n_cp = int(has_cp.sum().item())
            counts["surface_cp"] = n_cp
            if n_cp > 0:
                tgt = targets["surface_cp"].to(dtype=dtype, device=device)
                per_case = (_asinh_mse(cp_hat, tgt, self.cp_asinh_scale) * area_norm).sum(dim=1)
                losses["surface_cp"] = per_case[has_cp].mean()
                active["surface_cp"] = True
            else:
                losses["surface_cp"] = cp_hat.new_zeros(())
                active["surface_cp"] = False

        # 1b. Dense surface Cf sensor (tangential projection removes unreachable normal component).
        if "surface_cf" in targets and "has_surface_cf" in targets:
            has_cf = targets["has_surface_cf"].to(dtype=torch.bool, device=device)
            n_cf = int(has_cf.sum().item())
            counts["surface_cf"] = n_cf
            if n_cf > 0:
                tgt_raw = targets["surface_cf"].to(dtype=dtype, device=device)
                tgt = project_tangential(tgt_raw, geom.normals)
                cf_pred_tan = project_tangential(cf_hat, geom.normals)
                err = ((cf_pred_tan - tgt) / self.cf_scale).square().mean(dim=-1)
                per_case = (err * area_norm).sum(dim=1)
                losses["surface_cf"] = per_case[has_cf].mean()
                active["surface_cf"] = True
            else:
                losses["surface_cf"] = cp_hat.new_zeros(())
                active["surface_cf"] = False

        # 2. Sparse pressure-tap / section-strip sensor.
        if all(k in targets for k in ("tap_face_idx", "tap_weights", "tap_cp", "tap_mask")):
            tap_mask = targets["tap_mask"].to(dtype=torch.bool, device=device)
            n_taps = int(tap_mask.sum().item())
            counts["taps"] = n_taps
            if n_taps > 0:
                pred_taps = self.sample_taps(
                    cp_hat,
                    targets["tap_face_idx"].to(dtype=torch.long, device=device),
                    targets["tap_weights"].to(dtype=dtype, device=device),
                )
                tgt_taps = targets["tap_cp"].to(dtype=dtype, device=device)
                sq = _asinh_mse(pred_taps, tgt_taps, self.cp_asinh_scale)
                losses["taps"] = sq[tap_mask].mean()
                active["taps"] = True
            else:
                losses["taps"] = cp_hat.new_zeros(())
                active["taps"] = False

        # 3. Integrated global loads sensor (CL, CD, CM_y with per-channel mask).
        loads_dict = integrate_surface_loads(
            cp_hat, cf_hat, geom, alpha_deg, symmetry_factor=symmetry_factor
        )
        if "integral_loads" in targets and "integral_mask" in targets:
            int_mask = targets["integral_mask"].to(dtype=torch.bool, device=device)
            n_int = int(int_mask.sum().item())
            counts["integral"] = n_int
            if n_int > 0:
                tgt = targets["integral_loads"].to(dtype=dtype, device=device)
                pred = loads_dict["loads"]
                floors = torch.tensor(self.integral_floors, dtype=dtype, device=device).view(1, 3)
                diff = pred - tgt
                rel_sq = (diff / tgt.abs().clamp_min(floors)).square()
                # Mildly penalize drag under-prediction on channel 1 (CD).
                cd_mult = torch.where(diff[:, 1] < 0.0, self.cd_under_weight, 1.0)
                weighted = torch.stack((rel_sq[:, 0], rel_sq[:, 1] * cd_mult, rel_sq[:, 2]), dim=-1)
                losses["integral"] = weighted[int_mask].mean()
                active["integral"] = True
            else:
                losses["integral"] = cp_hat.new_zeros(())
                active["integral"] = False

        return {"losses": losses, "active": active, "counts": counts, "loads": loads_dict}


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
    a = np.asarray(areas, dtype=np.float64) * float(symmetry_factor)
    cp_arr = np.asarray(cp, dtype=np.float64)
    cf_arr = np.asarray(cf, dtype=np.float64)
    r = c - np.asarray(ref_point, dtype=np.float64)[None, :]
    s_ref = max(float(ref_area), 1e-12)
    c_ref = max(float(ref_chord), 1e-12)

    cf_tan = cf_arr - (cf_arr * n).sum(axis=1, keepdims=True) * n
    fp = -(cp_arr[:, None] * n) * a[:, None]
    ff = cf_tan * a[:, None]
    ft = fp + ff

    net_p = fp.sum(axis=0)
    net_f = ff.sum(axis=0)
    net_t = ft.sum(axis=0)
    mom_p = np.cross(r, fp).sum(axis=0)
    mom_f = np.cross(r, ff).sum(axis=0)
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


def project_surface_rans_to_panel(
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_cp: np.ndarray,
    src_cf: np.ndarray,
    panel_xyz: np.ndarray,
    panel_faces: np.ndarray,
    *,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    normal_weight: float | None = None,
    k_nearest: int | None = None,
    power: float | None = None,
    preserve_loads: bool | None = None,
    reg: float | None = None,
    config: RansProjectionConfig | None = None,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Dataset-agnostic 6D normal-aware projection of RANS (cp, cf) onto any closed panel mesh.

    Unspecified parameters automatically load from the latest validated RANS mesh
    smoothing schema config (``rans_mesh_smoothing_latest.json``). When
    ``preserve_loads=True``, applies area-weighted minimum-L2 KKT adjustment so the
    destination mesh exactly reproduces the source mesh's integrated pressure and tangential
    skin-friction ``(Fx, Fz, My)`` (and hence ``CL, CD_p, CD_f, CMy`` at every angle of attack).
    """
    cfg = config if config is not None else load_rans_mesh_smoothing_config().projection
    eff_nw = cfg.normal_weight if normal_weight is None else float(normal_weight)
    eff_k = cfg.k_nearest if k_nearest is None else int(k_nearest)
    eff_power = cfg.idw_power if power is None else float(power)
    eff_preserve = cfg.preserve_loads if preserve_loads is None else bool(preserve_loads)
    eff_reg = cfg.kkt_reg if reg is None else float(reg)

    src_vals = np.concatenate(
        (np.asarray(src_cp, dtype=np.float64)[:, None], np.asarray(src_cf, dtype=np.float64)),
        axis=1,
    )
    tris = np.asarray(panel_xyz, dtype=np.float64)[np.asarray(panel_faces, dtype=np.int64)]
    dst_centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    dst_areas = 0.5 * norm
    dst_normals = cross / np.maximum(norm[:, None], 1e-30)

    proj, proj_diag = project_surface_field_conservative(
        src_centers,
        src_areas,
        src_vals,
        dst_centers,
        dst_areas,
        src_normals=src_normals,
        dst_normals=dst_normals,
        normal_weight=eff_nw,
        k_nearest=eff_k,
        power=eff_power,
        area_flux_match_tol=cfg.area_flux_match_tol,
        config=cfg,
        return_diagnostics=True,
    )
    cp_out = proj[:, 0].astype(np.float64)
    cf_out = proj[:, 1:4].astype(np.float64)
    diag: dict[str, object] = dict(proj_diag)
    diag["projection_version"] = cfg.projection_version
    diag["k_nearest"] = int(eff_k)
    diag["normal_weight"] = float(eff_nw)
    diag["idw_power"] = float(eff_power)
    diag["preserve_loads"] = bool(eff_preserve)

    if eff_preserve:
        src_l = compute_surface_loads_np(
            src_centers,
            src_normals,
            src_areas,
            src_cp,
            src_cf,
            alpha_deg=0.0,
            ref_point=ref_point,
        )
        cp_out, cf_out, cons_diag = enforce_load_conservative_projection(
            cp_out,
            cf_out,
            dst_centers,
            dst_normals,
            dst_areas,
            target_pressure_fx_fz_my=(src_l["Fx_p"], src_l["Fz_p"], src_l["My_p"]),
            target_friction_fx_fz_my=(src_l["Fx_f"], src_l["Fz_f"], src_l["My_f"]),
            ref_point=ref_point,
            reg=eff_reg,
        )
        diag.update(cons_diag)
    else:
        a_sum = max(float(dst_areas.sum()), 1e-30)
        cf_n = (cf_out * dst_normals).sum(axis=1)
        diag["cf_dropped_normal_rms"] = float(np.sqrt(np.sum(dst_areas * cf_n * cf_n) / (3.0 * a_sum)))

    if return_diagnostics:
        return cp_out, cf_out, diag
    return cp_out, cf_out
