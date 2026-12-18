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
    cf_tan = cf - (cf * geom.normals).sum(dim=-1, keepdim=True) * geom.normals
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

        # 1a. Dense surface Cp sensor.
        if "surface_cp" in targets and "has_surface_cp" in targets:
            has_cp = targets["has_surface_cp"].to(dtype=torch.bool, device=device)
            if bool(has_cp.any()):
                tgt = targets["surface_cp"].to(dtype=dtype, device=device)
                per_case = (_asinh_mse(cp_hat, tgt, self.cp_asinh_scale) * area_norm).sum(dim=1)
                losses["surface_cp"] = per_case[has_cp].mean()
                active["surface_cp"] = True
            else:
                losses["surface_cp"] = cp_hat.new_zeros(())
                active["surface_cp"] = False

        # 1b. Dense surface Cf sensor.
        if "surface_cf" in targets and "has_surface_cf" in targets:
            has_cf = targets["has_surface_cf"].to(dtype=torch.bool, device=device)
            if bool(has_cf.any()):
                tgt = targets["surface_cf"].to(dtype=dtype, device=device)
                err = ((cf_hat - tgt) / self.cf_scale).square().mean(dim=-1)
                per_case = (err * area_norm).sum(dim=1)
                losses["surface_cf"] = per_case[has_cf].mean()
                active["surface_cf"] = True
            else:
                losses["surface_cf"] = cp_hat.new_zeros(())
                active["surface_cf"] = False

        # 2. Sparse pressure-tap / section-strip sensor.
        if all(k in targets for k in ("tap_face_idx", "tap_weights", "tap_cp", "tap_mask")):
            tap_mask = targets["tap_mask"].to(dtype=torch.bool, device=device)
            if bool(tap_mask.any()):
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
            if bool(int_mask.any()):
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

        return {"losses": losses, "active": active, "loads": loads_dict}


def project_surface_field_conservative(
    src_centers: np.ndarray,
    src_areas: np.ndarray,
    src_values: np.ndarray,
    dst_centers: np.ndarray,
    dst_areas: np.ndarray,
    *,
    k_nearest: int = 1,
    power: float = 2.0,
) -> np.ndarray:
    """Area-conservatively project a dense RANS surface field onto a DPanel mesh.

    Every source triangle ``s`` distributes its area-integrated flux ``A_s * v_s``
    to its ``k_nearest`` closest destination panel centers with normalized weights
    ``sum_d w_{sd} = 1``. Dividing by the destination panel's accumulated area
    preserves local values on matched surfaces, and when ``src_areas.sum()`` equals
    ``dst_areas.sum()`` the surface integral ``sum_d A_d * v_d`` is conserved.
    Any unhit destination panel receives its nearest-source value directly.
    """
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
    k = max(1, min(int(k_nearest), len(dc)))

    dst_tree = cKDTree(dc)
    dists, idx = dst_tree.query(sc, k=k)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    # Normalized distribution weights sum_j w_{sj} = 1 for every source face s.
    if k == 1:
        w = np.ones_like(dists)
    else:
        exact = dists[:, 0] <= 1e-14
        w = 1.0 / np.maximum(dists, 1e-12) ** float(power)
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
    # Exact conservative flux density: integral_dst = sum_d (da_d * v_dst_d) == sum_s (sa_s * sv_s)
    # whenever all destination panels are hit and sum(da) == sum(sa).
    out = np.zeros((n_dst, channels), dtype=np.float64)
    if np.all(hit):
        # Preserve exact area integral directly against dst_areas while checking density consistency.
        out = flux_accum / np.maximum(da[:, None], 1e-30)
        # If local area ratio deviates strongly (coarse/fine geometric mismatch), use local
        # accumulated area mean + global additive flux correction to avoid spikes.
        ratio = area_accum / np.maximum(da, 1e-30)
        if np.any((ratio < 0.5) | (ratio > 2.0)):
            mean_v = flux_accum / area_accum[:, None]
            residual_flux = (sa[:, None] * sv).sum(axis=0) - (da[:, None] * mean_v).sum(axis=0)
            out = mean_v + residual_flux[None, :] / max(float(da.sum()), 1e-30)
    else:
        out[hit] = flux_accum[hit] / area_accum[hit, None]
        src_tree = cKDTree(sc)
        _, nn = src_tree.query(dc[~hit], k=1)
        out[~hit] = sv[nn]
        residual_flux = (sa[:, None] * sv).sum(axis=0) - (da[:, None] * out).sum(axis=0)
        out = out + residual_flux[None, :] / max(float(da.sum()), 1e-30)

    return out[:, 0] if squeeze else out
