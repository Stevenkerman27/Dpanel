"""5-Fold unseen-geometry wake-feature, regularization, and Fast-mode cascade diagnostic study (Option A).

Reuses the 151 L1-converged 7-dataset precomputed records from ``runs/studies/overfit_optA_v5/precompute``
(25 distinct ``COCOANet`` multi-component aircraft = 92 cases, plus 32 geometries = 59 cases across
``blendednet``, ``double_delta``, ``optiwing3d``, ``mf_vortexnet``, ``uav_aid``, and ``prowim``) and
partitions EVERY dataset strictly by geometry entity into 5 zero-leakage cross-validation folds.

All static geometry, v5 derived physics, and Uhlman wake-corridor tensors are precomputed ONCE per fold
into a compact (<150 MB) GPU-resident tensor pool so all 6 F_a arms + 1 PanelSurrogateNet train without
redundant per-epoch Python/CPU feature recomputation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityAugmentedLagrangian,
    DerivedPanelFeatures,
    PanelOutlet,
    PanelSurrogateNet,
    SurfaceGeometry,
    SurfaceOperatorTrunk,
    VirtualSensorSuite,
    build_derived_features,
    build_geometry_features,
    count_parameters,
    feature_dims,
    feature_mach_index,
    fit_masked_zscore,
    integrate_surface_loads,
    project_tangential,
    saturate_panel_cp,
    surface_gradient_k3,
    surface_h1_norm,
)
from panel.neural.backbones import _init_linear_weights
from panel.neural.features import _rosenhead_ray_vel, trailing_edge_jump
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _asinh_mse,
    _build_diff_geom,
    _collate_cases,
    _to_device,
    _vjp_gradient_metrics,
    build_balanced_sampler,
    load_unified_cv_records,
)

FA_ARMS: tuple[str, ...] = (
    "direct_no_panel",
    "no_wake_hint_h1_1",
    "v5_current_h1_1",
    "v5_current_h1_0",
    "v5_uhlman_corridor_h1_1",
    "v5_uhlman_corridor_h1_0",
)


def build_geometry_disjoint_5folds(recs: list[dict], *, seed: int = 42) -> list[dict[str, object]]:
    """Partition all 151 records into 5 strict geometry-disjoint folds stratified per dataset."""
    by_ds_geom: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_ds_geom[str(r["dataset"])][str(r["geom_name"])].append(r)

    fold_geoms: list[set[tuple[str, str]]] = [set() for _ in range(5)]
    rng = random.Random(seed)

    for ds in sorted(by_ds_geom.keys()):
        g_map = by_ds_geom[ds]
        g_items = []
        for gn, glist in g_map.items():
            n_wg = int(max(int(x.get("n_wake_groups", 0)) for x in glist))
            cls = [
                abs(float(x["loads_rans"][0]))
                for x in glist
                if x.get("loads_rans") is not None and np.isfinite(float(x["loads_rans"][0]))
            ]
            mean_cl = float(np.mean(cls)) if cls else 0.0
            g_items.append((n_wg, round(mean_cl, 4), gn))
        g_items.sort()
        for b0 in range(0, len(g_items), 5):
            chunk = g_items[b0 : b0 + 5]
            perm = list(range(5))
            rng.shuffle(perm)
            ds_counts = [
                sum(len(by_ds_geom[ds][g_prev]) for (d_prev, g_prev) in fold_geoms[f] if d_prev == ds)
                for f in range(5)
            ]
            order_folds = sorted(range(5), key=lambda f: (ds_counts[f], perm[f]))
            for (_, _, gn), f_idx in zip(chunk, order_folds):
                fold_geoms[f_idx].add((ds, gn))

    for i in range(5):
        for j in range(i + 1, 5):
            if fold_geoms[i] & fold_geoms[j]:
                raise RuntimeError(f"Cross-fold geometry leak between fold {i} and {j}")

    folds_out = []
    for f_idx in range(5):
        val_set = fold_geoms[f_idx]
        tr_recs = [r for r in recs if (str(r["dataset"]), str(r["geom_name"])) not in val_set]
        va_recs = [r for r in recs if (str(r["dataset"]), str(r["geom_name"])) in val_set]
        cocoa_va_g = sorted({str(r["geom_name"]) for r in va_recs if r["dataset"] == "cocoanet"})
        folds_out.append({
            "fold": f_idx,
            "n_train": len(tr_recs),
            "n_val": len(va_recs),
            "n_val_cocoanet_cases": sum(1 for r in va_recs if r["dataset"] == "cocoanet"),
            "val_cocoanet_geoms": cocoa_va_g,
            "train_recs": tr_recs,
            "val_recs": va_recs,
        })
    return folds_out


def compute_uhlman_wake_corridor_channels(
    geom: SurfaceGeometry,
    phi_panel: torch.Tensor,
    alpha_deg: torch.Tensor,
) -> torch.Tensor:
    """Compute 2 C^inf causal deflected-wake ribbon channels ``[B, N, 2]``:

      0. ``psi_uhlman`` : Rotational Bernoulli total-head jump proxy ~ sum_s (w_s * Gamma_s^2) / (d_perp^2 + sigma_u^2).
      1. ``psi_wake_q`` : Schlichting viscous wake dynamic-pressure shadow ~ sum_s (w_s / sqrt(z_par + 0.12)) * exp(-d_perp^2 / (2 sigma_v^2)).
    """
    bsz, n_faces, _ = geom.centers.shape
    dtype, device = geom.centers.dtype, geom.centers.device
    out = torch.zeros((bsz, n_faces, 2), dtype=dtype, device=device)

    has_te = (
        geom.te_top_face is not None
        and geom.te_bot_face is not None
        and geom.te_pos_a is not None
        and geom.te_pos_b is not None
        and geom.te_comp_id is not None
        and geom.te_valid is not None
        and geom.te_valid.shape[1] > 0
        and bool(geom.te_valid.any())
    )
    if not has_te:
        return out

    inv_l = 1.0 / geom.ref_length.clamp_min(1e-12)
    x_norm = geom.centers * inv_l[:, None, None]
    te_v = geom.te_valid.to(dtype=torch.bool, device=device)
    gamma_te = trailing_edge_jump(geom, phi_panel)
    pos_a = geom.te_pos_a.to(dtype=dtype, device=device) * inv_l[:, None, None]
    pos_b = geom.te_pos_b.to(dtype=dtype, device=device) * inv_l[:, None, None]
    te_cid = geom.te_comp_id.to(dtype=torch.long, device=device)
    rad = torch.deg2rad(alpha_deg.to(dtype=dtype, device=device))
    u_inf_all = torch.stack((torch.cos(rad), torch.zeros_like(rad), torch.sin(rad)), dim=-1)
    sym_half = (
        (geom.symmetry_factor > 1.5)
        if geom.symmetry_factor is not None
        else torch.zeros((bsz,), dtype=torch.bool, device=device)
    )
    mir_sgn = torch.tensor([1.0, -1.0, 1.0], dtype=dtype, device=device)

    for b in range(bsz):
        if not bool(te_v[b].any()):
            continue
        tm = te_v[b]
        pa_b = pos_a[b, tm]
        pb_b = pos_b[b, tm]
        gt_b = gamma_te[b, tm]
        cid_b = te_cid[b, tm]
        if pa_b.shape[0] == 0:
            continue

        if bool(sym_half[b].item()):
            on_a0 = (pa_b[:, 1].abs() <= 1e-6) & (pb_b[:, 1].abs() > 1e-6)
            on_b0 = (pb_b[:, 1].abs() <= 1e-6) & (pa_b[:, 1].abs() > 1e-6)
            pa_pos = torch.where(on_a0.unsqueeze(-1), pb_b * mir_sgn, pa_b)
            pb_pos = torch.where(on_b0.unsqueeze(-1), pa_b * mir_sgn, pb_b)
            off = ~(on_a0 | on_b0)
            if bool(off.any()):
                pa_full = torch.cat((pa_pos, pb_b[off] * mir_sgn), dim=0)
                pb_full = torch.cat((pb_pos, pa_b[off] * mir_sgn), dim=0)
                gt_full = torch.cat((gt_b, gt_b[off]), dim=0)
                cid_full = torch.cat((cid_b, cid_b[off]), dim=0)
            else:
                pa_full, pb_full, gt_full, cid_full = pa_pos, pb_pos, gt_b, cid_b
        else:
            pa_full, pb_full, gt_full, cid_full = pa_b, pb_b, gt_b, cid_b

        unique_cids = torch.unique(cid_full)
        if unique_cids.numel() <= 1:
            continue

        valid_m = geom.valid[b]
        if not bool(valid_m.any()):
            continue

        pm_full = 0.5 * (pa_full + pb_full)
        e_span = pb_full - pa_full
        sw_full = torch.sqrt((e_span * e_span).sum(dim=-1) + 1e-8)
        t_hat = e_span / sw_full.unsqueeze(-1)
        n_te_full = pa_full.shape[0]
        u_b = u_inf_all[b]

        rc_full = (0.04 + 0.65 * sw_full).clamp(min=0.04, max=0.20)
        o_all = torch.cat((pb_full, pa_full), dim=0)
        g_all = torch.cat((gt_full, -gt_full), dim=0)
        r_all = torch.cat((rc_full, rc_full), dim=0)
        df_all = u_b.unsqueeze(0).expand(2 * n_te_full, 3)
        probe_pts = pm_full + 0.35 * u_b.unsqueeze(0)
        v_ind = _rosenhead_ray_vel(
            probe_pts.unsqueeze(0), o_all.unsqueeze(0), df_all.unsqueeze(0),
            g_all.unsqueeze(0), (r_all * 1.5).unsqueeze(0),
        )[0]
        v_raw = u_b.unsqueeze(0) + v_ind
        v_x = F.softplus((v_raw[:, 0] - 0.35) / 0.15) * 0.15 + 0.35
        v_def = torch.stack((v_x, v_raw[:, 1], v_raw[:, 2]), dim=-1)
        d_def = v_def / torch.sqrt((v_def * v_def).sum(dim=-1, keepdim=True) + 1e-8)
        n_sheet_raw = torch.cross(d_def, t_hat, dim=-1)
        n_sheet = n_sheet_raw / torch.sqrt((n_sheet_raw * n_sheet_raw).sum(dim=-1, keepdim=True) + 1e-8)

        pts_q = x_norm[b, valid_m]
        uhlman_acc = pts_q.new_zeros((pts_q.shape[0],))
        wake_q_acc = pts_q.new_zeros((pts_q.shape[0],))
        tau_min = 0.015

        for u_tc in unique_cids.tolist():
            s_m = cid_full == int(u_tc)
            if not bool(s_m.any()):
                continue
            pm_g = pm_full[s_m]
            sw_g = sw_full[s_m]
            gt_g = gt_full[s_m]
            t_g = t_hat[s_m]
            d_g = d_def[s_m]
            ns_g = n_sheet[s_m]

            d3_sq = ((pts_q[:, None, :] - pm_g[None, :, :]) ** 2).sum(dim=-1)
            d_min2 = (-tau_min * torch.logsumexp(-d3_sq / tau_min, dim=1)).clamp_min(0.0)
            r_excl = (1.35 * sw_g.mean()).clamp(min=0.04, max=0.22)
            gate_nonself = 1.0 - torch.exp(-((d_min2 / (r_excl * r_excl)) ** 2))

            rel = pts_q[:, None, :] - pm_g[None, :, :]
            z_par = (rel * d_g[None, :, :]).sum(dim=-1)
            eta = (rel * t_g[None, :, :]).sum(dim=-1)
            d_eta = F.relu(eta.abs() - 0.5 * sw_g[None, :])
            h_n = (rel * ns_g[None, :, :]).sum(dim=-1)
            d_perp2 = h_n * h_n + d_eta * d_eta

            gate_down = torch.sigmoid((z_par - 0.06) / 0.02)
            z_pos = F.softplus(z_par / 0.05) * 0.05

            sig_u = (0.75 * sw_g).clamp(min=0.06, max=0.22)
            kern_u = (sw_g * (gt_g * gt_g))[None, :] / (d_perp2 + (sig_u * sig_u)[None, :])
            uhlman_g = (gate_down * kern_u).sum(dim=1)

            sig_v2 = (0.045 * 0.045) + 0.015 * z_pos
            kern_q = (sw_g[None, :] / torch.sqrt(z_pos + 0.12)) * torch.exp(-d_perp2 / (2.0 * sig_v2))
            wake_q_g = (gate_down * kern_q).sum(dim=1)

            uhlman_acc = uhlman_acc + gate_nonself * uhlman_g
            wake_q_acc = wake_q_acc + gate_nonself * wake_q_g

        out[b, valid_m, 0] = torch.asinh(uhlman_acc / 0.08)
        out[b, valid_m, 1] = torch.asinh(wake_q_acc / 0.25)

    return out * geom.valid.to(dtype=dtype).unsqueeze(-1)


def prepare_arm_derived_live(
    arm: str,
    geom: SurfaceGeometry,
    outlet: PanelOutlet,
    alpha_deg: torch.Tensor,
    mach: torch.Tensor,
    reynolds: torch.Tensor,
) -> DerivedPanelFeatures:
    """Compute arm-specific DerivedPanelFeatures from live PanelOutlet (used once for caching or Fast Mode)."""
    if arm == "direct_no_panel":
        rad = torch.deg2rad(alpha_deg.to(dtype=geom.centers.dtype, device=geom.centers.device))
        u_inf = torch.stack((torch.cos(rad), torch.zeros_like(rad), torch.sin(rad)), dim=-1)
        u_tan0 = project_tangential(u_inf[:, None, :].expand_as(geom.centers), geom.normals)
        zero_cp = torch.zeros_like(outlet.cp)
        null_out = PanelOutlet(cp=zero_cp, u_e=u_tan0, phi=zero_cp)
        d = build_derived_features(geom, null_out, alpha_deg, mach, reynolds, feature_version="v5")
        return replace(d, phys_features=torch.zeros_like(d.phys_features), cp_panel=zero_cp, phi_panel=zero_cp)

    d = build_derived_features(geom, outlet, alpha_deg, mach, reynolds, feature_version="v5")
    if arm.startswith("no_wake_hint"):
        pf = d.phys_features[..., :13].clone()
        pf[..., 10:12] = 0.0
        return replace(d, phys_features=pf)
    if arm.startswith("v5_current"):
        return replace(d, phys_features=d.phys_features[..., :13])
    if arm.startswith("v5_uhlman_corridor"):
        return d
    raise ValueError(f"Unknown ablation arm {arm!r}")


def _slice_geom(g: SurfaceGeometry, idx: torch.Tensor, f_lim: int) -> SurfaceGeometry:
    def _sl_face(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t[idx, :f_lim]

    def _sl_1d(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t[idx]

    return SurfaceGeometry(
        centers=g.centers[idx, :f_lim],
        normals=g.normals[idx, :f_lim],
        areas=g.areas[idx, :f_lim],
        neighbors=g.neighbors[idx, :f_lim].clamp_max(max(f_lim - 1, 0)),
        neighbor_mask=g.neighbor_mask[idx, :f_lim],
        valid=g.valid[idx, :f_lim],
        ref_area=g.ref_area[idx],
        ref_chord=g.ref_chord[idx],
        ref_length=g.ref_length[idx],
        ref_point=g.ref_point[idx],
        component_id=_sl_face(g.component_id),
        symmetry_factor=_sl_1d(g.symmetry_factor),
        te_top_face=None if g.te_top_face is None else g.te_top_face[idx].clamp_max(max(f_lim - 1, 0)),
        te_bot_face=None if g.te_bot_face is None else g.te_bot_face[idx].clamp_max(max(f_lim - 1, 0)),
        te_pos_a=_sl_1d(g.te_pos_a),
        te_pos_b=_sl_1d(g.te_pos_b),
        te_comp_id=_sl_1d(g.te_comp_id),
        te_valid=_sl_1d(g.te_valid),
        disk_vel=_sl_face(g.disk_vel),
        disk_dcp0=_sl_face(g.disk_dcp0),
    )


def _slice_targets(tgt: dict[str, torch.Tensor], idx: torch.Tensor, f_lim: int) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in tgt.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k in ("surface_cp", "surface_cf", "surface_mask", "surface_support"):
            out[k] = v[idx, :f_lim]
        elif k == "tap_face_idx":
            out[k] = v[idx].clamp_max(max(f_lim - 1, 0))
        else:
            out[k] = v[idx]
    return out


class CachedSplitPool:
    """GPU-resident precomputed split pool eliminating 900x redundant static feature rebuilds."""

    def __init__(self, recs: list[dict], *, seed: int, device: torch.device) -> None:
        ds = PrecomputedAeroDataset(recs, seed=seed)
        full_b = _to_device(_collate_cases([ds[i] for i in range(len(ds))]), device)
        self.n_cases = len(recs)
        self.device = device
        self.batch = full_b
        g = full_b["geom"]
        out = full_b["outlet"]
        alpha = full_b["alpha_deg"]
        mach = full_b["mach"]
        reyn = full_b["reynolds"]

        with torch.no_grad():
            # Compute static v5 features + s_tilde + Uhlman channels + direct_no_panel baseline ONCE in chunks of 16
            gf_l, gc_l, st_l, rx_l = [], [], [], []
            pf15_l, cp_l, ue_l, gcp_l, ml_l, cfb_l, mlm_l, s1_l, t2_l, phi_l = ([] for _ in range(10))
            dir_cfb_l, dir_s1_l, dir_t2_l = [], [], []

            for s0 in range(0, self.n_cases, 16):
                s1 = min(self.n_cases, s0 + 16)
                id_c = torch.arange(s0, s1, dtype=torch.long, device=device)
                f_c = int(g.valid[id_c].sum(dim=1).max().item())
                f_pad = g.centers.shape[1]
                g_c = _slice_geom(g, id_c, f_pad)
                o_c = PanelOutlet(
                    cp=out.cp[id_c],
                    u_e=out.u_e[id_c],
                    phi=None if out.phi is None else out.phi[id_c],
                )
                a_c, m_c, r_c = alpha[id_c], mach[id_c], reyn[id_c]
                gf, gc, s_t, rx, sec_st = build_geometry_features(
                    g_c, a_c, m_c, r_c, feature_version="v5", return_section_stats=True
                )
                d_v5 = build_derived_features(
                    g_c, o_c, a_c, m_c, r_c,
                    precomputed_geom=(gf, gc, s_t, rx),
                    section_stats=sec_st,
                    feature_version="v5",
                )
                d_dir = prepare_arm_derived_live("direct_no_panel", g_c, o_c, a_c, m_c, r_c)

                gf_l.append(d_v5.geom_features)
                gc_l.append(d_v5.global_cond)
                st_l.append(s_t)
                rx_l.append(d_v5.re_x)
                pf15_l.append(d_v5.phys_features)
                cp_l.append(d_v5.cp_panel)
                ue_l.append(d_v5.u_e_tan)
                gcp_l.append(d_v5.grad_cp)
                ml_l.append(d_v5.m_loc)
                cfb_l.append(d_v5.cf_base)
                mlm_l.append(d_v5.max_local_mach)
                s1_l.append(d_v5.s1_hat)
                t2_l.append(d_v5.t2_hat)
                phi_l.append(d_v5.phi_panel)

                dir_cfb_l.append(d_dir.cf_base)
                dir_s1_l.append(d_dir.s1_hat)
                dir_t2_l.append(d_dir.t2_hat)
                _ = f_c

            self.geom_features = torch.cat(gf_l, dim=0)
            self.global_cond = torch.cat(gc_l, dim=0)
            self.s_tilde = torch.cat(st_l, dim=0)
            self.re_x = torch.cat(rx_l, dim=0)
            self.phys_15 = torch.cat(pf15_l, dim=0)
            self.cp_panel = torch.cat(cp_l, dim=0)
            self.u_e_tan = torch.cat(ue_l, dim=0)
            self.grad_cp = torch.cat(gcp_l, dim=0)
            self.m_loc = torch.cat(ml_l, dim=0)
            self.cf_base = torch.cat(cfb_l, dim=0)
            self.max_local_mach = torch.cat(mlm_l, dim=0)
            self.s1_hat = torch.cat(s1_l, dim=0)
            self.t2_hat = torch.cat(t2_l, dim=0)
            self.phi_panel = torch.cat(phi_l, dim=0)

            self.dir_cf_base = torch.cat(dir_cfb_l, dim=0)
            self.dir_s1_hat = torch.cat(dir_s1_l, dim=0)
            self.dir_t2_hat = torch.cat(dir_t2_l, dim=0)

    def get_subbatch(self, idx: torch.Tensor, arm: str | None = None) -> dict[str, object]:
        g_all = self.batch["geom"]
        f_lim = max(int(g_all.valid[idx].sum(dim=1).max().item()), 1)
        v_lim = max(int(self.batch["vert_valid"][idx].sum(dim=1).max().item()), 1)
        g_sub = _slice_geom(g_all, idx, f_lim)
        tgt_sub = _slice_targets(self.batch["targets"], idx, f_lim)
        out_sub = PanelOutlet(
            cp=self.batch["outlet"].cp[idx, :f_lim],
            u_e=self.batch["outlet"].u_e[idx, :f_lim],
            phi=None if self.batch["outlet"].phi is None else self.batch["outlet"].phi[idx, :f_lim],
        )
        res: dict[str, object] = {
            "idx": idx,
            "geom": g_sub,
            "xyz": self.batch["xyz"][idx, :v_lim],
            "faces": self.batch["faces"][idx, :f_lim].clamp_max(max(v_lim - 1, 0)),
            "vert_valid": self.batch["vert_valid"][idx, :v_lim],
            "has_vjp": self.batch["has_vjp"][idx],
            "load_grad_xyz": self.batch["load_grad_xyz"][idx, :, :v_lim],
            "outlet": out_sub,
            "targets": tgt_sub,
            "alpha_deg": self.batch["alpha_deg"][idx],
            "mach": self.batch["mach"][idx],
            "panel_mach": self.batch["panel_mach"][idx],
            "reynolds": self.batch["reynolds"][idx],
            "precomputed_geom": (
                self.geom_features[idx, :f_lim],
                self.global_cond[idx],
                self.s_tilde[idx, :f_lim],
                self.re_x[idx, :f_lim],
            ),
            "ref_w_cross_asinh": self.phys_15[idx, :f_lim, 10],
            "datasets": [self.batch["datasets"][int(i)] for i in idx.detach().cpu().tolist()],
            "geom_names": [self.batch["geom_names"][int(i)] for i in idx.detach().cpu().tolist()],
            "case_names": [self.batch["case_names"][int(i)] for i in idx.detach().cpu().tolist()],
        }
        if arm is not None:
            gf = self.geom_features[idx, :f_lim]
            gc = self.global_cond[idx]
            if arm == "direct_no_panel":
                z_cp = torch.zeros_like(self.cp_panel[idx, :f_lim])
                res["derived"] = DerivedPanelFeatures(
                    geom_features=gf,
                    phys_features=torch.zeros((len(idx), f_lim, 13), dtype=gf.dtype, device=gf.device),
                    global_cond=gc,
                    cp_panel=z_cp,
                    u_e_tan=torch.zeros_like(self.u_e_tan[idx, :f_lim]),
                    grad_cp=torch.zeros_like(self.grad_cp[idx, :f_lim]),
                    m_loc=z_cp,
                    re_x=self.re_x[idx, :f_lim],
                    cf_base=self.dir_cf_base[idx, :f_lim],
                    max_local_mach=torch.zeros_like(self.max_local_mach[idx]),
                    s1_hat=self.dir_s1_hat[idx, :f_lim],
                    t2_hat=self.dir_t2_hat[idx, :f_lim],
                    phi_panel=z_cp,
                    feature_version="v5",
                )
            else:
                if arm.startswith("no_wake_hint"):
                    pf = self.phys_15[idx, :f_lim, :13].clone()
                    pf[..., 10:12] = 0.0
                elif arm.startswith("v5_current"):
                    pf = self.phys_15[idx, :f_lim, :13]
                elif arm.startswith("v5_uhlman_corridor"):
                    pf = self.phys_15[idx, :f_lim, :15]
                else:
                    raise ValueError(f"Unknown arm {arm!r}")
                res["derived"] = DerivedPanelFeatures(
                    geom_features=gf,
                    phys_features=pf,
                    global_cond=gc,
                    cp_panel=self.cp_panel[idx, :f_lim],
                    u_e_tan=self.u_e_tan[idx, :f_lim],
                    grad_cp=self.grad_cp[idx, :f_lim],
                    m_loc=self.m_loc[idx, :f_lim],
                    re_x=self.re_x[idx, :f_lim],
                    cf_base=self.cf_base[idx, :f_lim],
                    max_local_mach=self.max_local_mach[idx],
                    s1_hat=self.s1_hat[idx, :f_lim],
                    t2_hat=self.t2_hat[idx, :f_lim],
                    phi_panel=self.phi_panel[idx, :f_lim],
                    feature_version="v5",
                )
        return res


class AblationCorrectionNet(SurfaceOperatorTrunk):
    """Exact ``AphynityCorrectionNet`` architecture supporting arbitrary ``phys_dim`` for controlled ablations."""

    def __init__(
        self,
        *,
        phys_dim: int,
        head_mode: str = "kirchhoff",
        width: int = 64,
        heads: int = 4,
        layers: int = 2,
        slices: tuple[int, ...] = (16, 8),
        edge_width: int = 24,
        include_normal_dot: bool = True,
        suction_saturation: bool = True,
    ) -> None:
        geom_dim, _, cond_dim = feature_dims("v5")
        in_dim = geom_dim + int(phys_dim) + cond_dim
        super().__init__(
            in_dim=in_dim,
            width=width,
            heads=heads,
            slice_list=list(slices),
            ffn_ratio=2,
            dropout=0.0,
            use_local_k3=True,
            edge_width=edge_width,
            include_normal_dot=include_normal_dot,
            phys_skip_dim=int(phys_dim),
            cond_dim=cond_dim,
        )
        self.phys_dim = int(phys_dim)
        self.head_mode = str(head_mode)
        self.include_normal_dot = bool(include_normal_dot)
        self.suction_saturation = bool(suction_saturation)
        self.cf_output_scale = 0.01
        self.out_norm = nn.LayerNorm(width)
        self.out_head = nn.Linear(width, 4)
        self.register_buffer("phys_mean", torch.zeros(int(phys_dim)))
        self.register_buffer("phys_std", torch.ones(int(phys_dim)))
        _init_linear_weights(self)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def effective_cp_base(self, derived: DerivedPanelFeatures, valid: torch.Tensor) -> torch.Tensor:
        if not self.suction_saturation or self.head_mode == "additive":
            base = derived.cp_panel
        else:
            mach_b = derived.global_cond[:, feature_mach_index("v5")]
            base = saturate_panel_cp(derived.cp_panel, mach_b)
        return base * valid.to(dtype=base.dtype)

    def forward_derived(
        self,
        geom: SurfaceGeometry,
        derived: DerivedPanelFeatures,
        alpha_deg: torch.Tensor,
        *,
        return_balance: bool = False,
    ) -> dict[str, torch.Tensor]:
        cond_exp = derived.global_cond[:, None, :].expand(-1, derived.geom_features.shape[1], -1)
        x_raw = torch.cat((derived.geom_features, derived.phys_features, cond_exp), dim=-1)
        phys_norm = (
            (derived.phys_features - self.phys_mean.to(derived.phys_features))
            / self.phys_std.to(derived.phys_features).clamp_min(1e-6)
        )
        hidden, bal = self.encode_trunk(
            x_raw,
            geom,
            phys_features=phys_norm,
            global_cond=derived.global_cond,
            cp_panel=derived.cp_panel,
            use_k3=True,
            include_normal_dot=self.include_normal_dot,
            return_balance=return_balance,
        )
        raw = self.out_head(self.out_norm(hidden))
        valid_2d = geom.valid.to(dtype=hidden.dtype)
        valid_f = valid_2d.unsqueeze(-1)
        cp_base = self.effective_cp_base(derived, geom.valid)
        if self.head_mode == "additive":
            delta_cp = raw[..., 1] * valid_2d
        else:
            alpha_cp = 0.5 * torch.tanh(raw[..., 0])
            beta_cp = raw[..., 1]
            delta_cp = (alpha_cp * cp_base + beta_cp) * valid_2d
        dcf_s1 = raw[..., 2:3] * self.cf_output_scale
        dcf_t2 = raw[..., 3:4] * self.cf_output_scale
        y_rel = derived.geom_features[..., 1]
        w_area = geom.areas * valid_2d
        area_sum = w_area.sum(dim=1, keepdim=True).clamp_min(1e-12)
        y_half = torch.sqrt(((w_area * y_rel.square()).sum(dim=1, keepdim=True) / area_sum) + 1e-6) * 2.0
        outboard = torch.tanh(y_rel / (0.05 * y_half).clamp_min(1e-4)).unsqueeze(-1)
        delta_cf_raw = dcf_s1 * derived.s1_hat + (dcf_t2 * outboard) * derived.t2_hat
        delta_cf = project_tangential(delta_cf_raw, geom.normals) * valid_f

        cp_hat = cp_base + delta_cp
        cf_hat = derived.cf_base + delta_cf
        loads_d = integrate_surface_loads(cp_hat, cf_hat, geom, alpha_deg)
        res = {
            "cp": cp_hat,
            "cf": cf_hat,
            "delta_cp": delta_cp,
            "delta_cf": delta_cf,
            "loads": loads_d["loads"],
            "CL": loads_d["CL"],
            "CD": loads_d["CD"],
            "CM_y": loads_d["CM_y"],
        }
        if return_balance and bal is not None:
            res["slice_balance"] = bal
        return res


@torch.no_grad()
def fit_ablation_normalizers(net: AblationCorrectionNet, arm: str, pool: CachedSplitPool) -> None:
    all_idx = torch.arange(pool.n_cases, dtype=torch.long, device=pool.device)
    sb = pool.get_subbatch(all_idx, arm=arm)
    d = sb["derived"]
    valid = sb["geom"].valid
    cond_exp = d.global_cond[:, None, :].expand(-1, d.geom_features.shape[1], -1)
    x_raw = torch.cat((d.geom_features, d.phys_features, cond_exp), dim=-1)[valid].double()
    p_raw = d.phys_features[valid].double()
    im, istd = fit_masked_zscore(x_raw.sum(0), x_raw.square().sum(0), int(x_raw.shape[0]), zero_std_tol=1e-3)
    pm, pstd = fit_masked_zscore(p_raw.sum(0), p_raw.square().sum(0), int(p_raw.shape[0]), zero_std_tol=1e-3)
    net.in_mean.copy_(im.to(net.in_mean))
    net.in_std.copy_(istd.to(net.in_std))
    net.phys_mean.copy_(pm.to(net.phys_mean))
    net.phys_std.copy_(pstd.to(net.phys_std))


@torch.no_grad()
def collect_pool_predictions(
    net: AblationCorrectionNet,
    arm: str,
    pool: CachedSplitPool,
    *,
    batch_size: int = 16,
    surrogate: PanelSurrogateNet | None = None,
) -> list[dict[str, object]]:
    """Evaluate per-case predictions on a CachedSplitPool (Exact or Fast surrogate cascade)."""
    net.eval()
    if surrogate is not None:
        surrogate.eval()
    sensors = VirtualSensorSuite()
    rows: list[dict[str, object]] = []
    for s0 in range(0, pool.n_cases, batch_size):
        s1 = min(pool.n_cases, s0 + batch_size)
        idx = torch.arange(s0, s1, dtype=torch.long, device=pool.device)
        sb = pool.get_subbatch(idx, arm=(None if surrogate is not None else arm))
        g = sb["geom"]
        if surrogate is not None:
            pred_out = surrogate(
                g, sb["alpha_deg"], sb["panel_mach"], precomputed_geom=sb["precomputed_geom"], return_balance=False
            )
            d_arm = prepare_arm_derived_live(arm, g, pred_out, sb["alpha_deg"], sb["mach"], sb["reynolds"])
        else:
            d_arm = sb["derived"]
        out = net.forward_derived(g, d_arm, sb["alpha_deg"], return_balance=False)

        t_int = sb["targets"]["integral_loads"]
        m_int = sb["targets"]["integral_mask"]
        has_cp = sb["targets"]["has_surface_cp"]
        has_cf = sb["targets"]["has_surface_cf"]
        t_cp = sb["targets"]["surface_cp"]
        t_cf = sb["targets"]["surface_cf"]
        t_mask = sb["targets"]["tap_mask"].to(torch.bool)
        pred_taps_all = (
            sensors.sample_taps(out["cp"], sb["targets"]["tap_face_idx"], sb["targets"]["tap_weights"])
            if t_mask.shape[1] > 0
            else None
        )

        for i in range(len(idx)):
            vm = g.valid[i]
            areas_i = g.areas[i, vm]
            w_i = areas_i / areas_i.sum().clamp_min(1e-12)
            ds = str(sb["datasets"][i])
            cp_rmse = None
            zones_i = None
            if bool(has_cp[i]):
                diff2 = (out["cp"][i, vm] - t_cp[i, vm]).square()
                cp_rmse = float(torch.sqrt((diff2 * w_i).sum()).item())
                if ds == "cocoanet":
                    cx = g.centers[i, vm, 0]
                    x_cut = float(cx.min() + 0.60 * max(float(cx.max() - cx.min()), 1e-6))
                    w_cross_raw = torch.sinh(sb["ref_w_cross_asinh"][i, vm]) * 0.10
                    m_up = cx < x_cut
                    m_aft_wake = (~m_up) & (w_cross_raw.abs() > 0.015)
                    m_aft_non = (~m_up) & (~m_aft_wake)
                    zones_i = {
                        zk: {
                            "sq": float((diff2[zm] * areas_i[zm]).sum().item()) if bool(zm.any()) else 0.0,
                            "area": float(areas_i[zm].sum().item()) if bool(zm.any()) else 0.0,
                        }
                        for zk, zm in (
                            ("upstream_60pct", m_up),
                            ("aft_40pct_non_wake", m_aft_non),
                            ("aft_40pct_wake_corridor", m_aft_wake),
                        )
                    }
            cf_rmse = (
                float(torch.sqrt(((out["cf"][i, vm] - t_cf[i, vm]).square().mean(dim=-1) * w_i).sum()).item())
                if bool(has_cf[i])
                else None
            )
            tap_rmse = None
            if pred_taps_all is not None and bool(t_mask[i].any()):
                tm_i = t_mask[i]
                tap_rmse = float(torch.sqrt((pred_taps_all[i, tm_i] - sb["targets"]["tap_cp"][i, tm_i]).square().mean()).item())

            rows.append({
                "dataset": ds,
                "geom_name": str(sb["geom_names"][i]),
                "case_name": str(sb["case_names"][i]),
                "alpha_deg": float(sb["alpha_deg"][i].item()),
                "mach": float(sb["mach"][i].item()),
                "cl_err": float((out["CL"][i] - t_int[i, 0]).abs().item()) if bool(m_int[i, 0]) else None,
                "cd_cts_err": float((out["CD"][i] - t_int[i, 1]).abs().item() * 1e4) if bool(m_int[i, 1]) else None,
                "cm_err": float((out["CM_y"][i] - t_int[i, 2]).abs().item()) if bool(m_int[i, 2]) else None,
                "cl_signed": float((out["CL"][i] - t_int[i, 0]).item()) if bool(m_int[i, 0]) else None,
                "cd_cts_signed": float((out["CD"][i] - t_int[i, 1]).item() * 1e4) if bool(m_int[i, 1]) else None,
                "cp_rmse": cp_rmse,
                "cf_rmse": cf_rmse,
                "tap_rmse": tap_rmse,
                "cocoa_zones": zones_i,
            })
    return rows


@torch.no_grad()
def collect_whitebox_pool_predictions(pool: CachedSplitPool, *, pg_scale: bool, batch_size: int = 16) -> list[dict[str, object]]:
    sensors = VirtualSensorSuite()
    rows: list[dict[str, object]] = []
    for s0 in range(0, pool.n_cases, batch_size):
        s1 = min(pool.n_cases, s0 + batch_size)
        idx = torch.arange(s0, s1, dtype=torch.long, device=pool.device)
        sb = pool.get_subbatch(idx, arm="v5_current_h1_1")
        g = sb["geom"]
        d_ref = sb["derived"]
        if pg_scale:
            beta2 = (1.0 - sb["mach"].square().clamp(max=0.85)).clamp_min(0.15)
            cp_use = (d_ref.cp_panel / beta2[:, None]) * g.valid.to(d_ref.cp_panel.dtype)
        else:
            cp_use = d_ref.cp_panel
        cf_use = d_ref.cf_base
        loads_d = integrate_surface_loads(cp_use, cf_use, g, sb["alpha_deg"])

        t_int = sb["targets"]["integral_loads"]
        m_int = sb["targets"]["integral_mask"]
        has_cp = sb["targets"]["has_surface_cp"]
        has_cf = sb["targets"]["has_surface_cf"]
        t_cp = sb["targets"]["surface_cp"]
        t_cf = sb["targets"]["surface_cf"]
        t_mask = sb["targets"]["tap_mask"].to(torch.bool)
        pred_taps_all = (
            sensors.sample_taps(cp_use, sb["targets"]["tap_face_idx"], sb["targets"]["tap_weights"])
            if t_mask.shape[1] > 0
            else None
        )
        for i in range(len(idx)):
            vm = g.valid[i]
            areas_i = g.areas[i, vm]
            w_i = areas_i / areas_i.sum().clamp_min(1e-12)
            ds = str(sb["datasets"][i])
            cp_rmse = None
            zones_i = None
            if bool(has_cp[i]):
                diff2 = (cp_use[i, vm] - t_cp[i, vm]).square()
                cp_rmse = float(torch.sqrt((diff2 * w_i).sum()).item())
                if ds == "cocoanet":
                    cx = g.centers[i, vm, 0]
                    x_cut = float(cx.min() + 0.60 * max(float(cx.max() - cx.min()), 1e-6))
                    w_cross_raw = torch.sinh(sb["ref_w_cross_asinh"][i, vm]) * 0.10
                    m_up = cx < x_cut
                    m_aft_wake = (~m_up) & (w_cross_raw.abs() > 0.015)
                    m_aft_non = (~m_up) & (~m_aft_wake)
                    zones_i = {
                        zk: {
                            "sq": float((diff2[zm] * areas_i[zm]).sum().item()) if bool(zm.any()) else 0.0,
                            "area": float(areas_i[zm].sum().item()) if bool(zm.any()) else 0.0,
                        }
                        for zk, zm in (
                            ("upstream_60pct", m_up),
                            ("aft_40pct_non_wake", m_aft_non),
                            ("aft_40pct_wake_corridor", m_aft_wake),
                        )
                    }
            cf_rmse = (
                float(torch.sqrt(((cf_use[i, vm] - t_cf[i, vm]).square().mean(dim=-1) * w_i).sum()).item())
                if bool(has_cf[i])
                else None
            )
            tap_rmse = None
            if pred_taps_all is not None and bool(t_mask[i].any()):
                tm_i = t_mask[i]
                tap_rmse = float(torch.sqrt((pred_taps_all[i, tm_i] - sb["targets"]["tap_cp"][i, tm_i]).square().mean()).item())

            rows.append({
                "dataset": ds,
                "geom_name": str(sb["geom_names"][i]),
                "case_name": str(sb["case_names"][i]),
                "alpha_deg": float(sb["alpha_deg"][i].item()),
                "mach": float(sb["mach"][i].item()),
                "cl_err": float((loads_d["CL"][i] - t_int[i, 0]).abs().item()) if bool(m_int[i, 0]) else None,
                "cd_cts_err": float((loads_d["CD"][i] - t_int[i, 1]).abs().item() * 1e4) if bool(m_int[i, 1]) else None,
                "cm_err": float((loads_d["CM_y"][i] - t_int[i, 2]).abs().item()) if bool(m_int[i, 2]) else None,
                "cl_signed": float((loads_d["CL"][i] - t_int[i, 0]).item()) if bool(m_int[i, 0]) else None,
                "cd_cts_signed": float((loads_d["CD"][i] - t_int[i, 1]).item() * 1e4) if bool(m_int[i, 1]) else None,
                "cp_rmse": cp_rmse,
                "cf_rmse": cf_rmse,
                "tap_rmse": tap_rmse,
                "cocoa_zones": zones_i,
            })
    return rows


def summarize_oof_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    def _agg(sub: list[dict[str, object]]) -> dict[str, float | int | None]:
        cls = [float(r["cl_err"]) for r in sub if r["cl_err"] is not None]
        cds = [float(r["cd_cts_err"]) for r in sub if r["cd_cts_err"] is not None]
        cms = [float(r["cm_err"]) for r in sub if r["cm_err"] is not None]
        cps = [float(r["cp_rmse"]) for r in sub if r["cp_rmse"] is not None]
        cfs = [float(r["cf_rmse"]) for r in sub if r["cf_rmse"] is not None]
        tps = [float(r["tap_rmse"]) for r in sub if r["tap_rmse"] is not None]
        return {
            "n_cases": len(sub),
            "CL_mae": float(np.mean(cls)) if cls else None,
            "CL_p95": float(np.percentile(cls, 95)) if cls else None,
            "CD_counts_mae": float(np.mean(cds)) if cds else None,
            "CD_counts_median": float(np.median(cds)) if cds else None,
            "CD_counts_p95": float(np.percentile(cds, 95)) if cds else None,
            "CMy_mae": float(np.mean(cms)) if cms else None,
            "Cp_rmse": float(np.mean(cps)) if cps else None,
            "Cf_rmse": float(np.mean(cfs)) if cfs else None,
            "taps_rmse": float(np.mean(tps)) if tps else None,
        }

    cocoa_rows = [r for r in rows if r["dataset"] == "cocoanet"]
    other_rows = [r for r in rows if r["dataset"] != "cocoanet"]
    zones_acc = {
        zk: {"sq": 0.0, "area": 0.0}
        for zk in ("upstream_60pct", "aft_40pct_non_wake", "aft_40pct_wake_corridor")
    }
    for r in cocoa_rows:
        z = r.get("cocoa_zones")
        if isinstance(z, dict):
            for zk in zones_acc:
                zones_acc[zk]["sq"] += float(z[zk]["sq"])
                zones_acc[zk]["area"] += float(z[zk]["area"])
    tot_area = max(sum(v["area"] for v in zones_acc.values()), 1e-12)
    zones_sum = {
        zk: {
            "area_fraction": zones_acc[zk]["area"] / tot_area,
            "Cp_rmse": math.sqrt(zones_acc[zk]["sq"] / max(zones_acc[zk]["area"], 1e-12)),
        }
        for zk in zones_acc
    }

    by_ac: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in cocoa_rows:
        by_ac[str(r["geom_name"])].append(r)
    per_aircraft = {}
    for gn in sorted(by_ac.keys()):
        sub = by_ac[gn]
        z_w_sq = sum(float((r.get("cocoa_zones") or {}).get("aft_40pct_wake_corridor", {}).get("sq", 0.0)) for r in sub)
        z_w_ar = sum(float((r.get("cocoa_zones") or {}).get("aft_40pct_wake_corridor", {}).get("area", 0.0)) for r in sub)
        per_aircraft[gn] = {
            "n_cases": len(sub),
            "CL_mae": float(np.mean([r["cl_err"] for r in sub if r["cl_err"] is not None])),
            "CD_counts_mae": float(np.mean([r["cd_cts_err"] for r in sub if r["cd_cts_err"] is not None])),
            "CMy_mae": float(np.mean([r["cm_err"] for r in sub if r["cm_err"] is not None])),
            "Cp_rmse": float(np.mean([r["cp_rmse"] for r in sub if r["cp_rmse"] is not None])),
            "wake_corridor_Cp_rmse": math.sqrt(z_w_sq / max(z_w_ar, 1e-12)) if z_w_ar > 0 else None,
        }
    worst_cd_ac = sorted(
        per_aircraft.items(), key=lambda kv: float(kv[1]["CD_counts_mae"]), reverse=True
    )[:5]

    return {
        "all_7_datasets": _agg(rows),
        "cocoanet_unseen_25_aircraft": _agg(cocoa_rows),
        "other_6_datasets_unseen": _agg(other_rows),
        "cocoanet_3zone": zones_sum,
        "worst_5_cocoanet_aircraft_by_CD": [{"geom_name": k, **v} for k, v in worst_cd_ac],
        "per_cocoanet_aircraft": per_aircraft,
    }


def train_one_fa_arm_fold(
    arm: str,
    fold_idx: int,
    tr_recs: list[dict],
    tr_pool: CachedSplitPool,
    va_pool: CachedSplitPool,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[AblationCorrectionNet, list[dict[str, object]], list[dict[str, object]]]:
    t_arm = time.perf_counter()
    run_seed = int(seed) + 100 * fold_idx
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    random.seed(run_seed)

    sampler = build_balanced_sampler(tr_recs, temperature=0.5, balance_geometry=True, seed=run_seed)
    phys_dim = 15 if arm.startswith("v5_uhlman_corridor") else 13
    head_mode = "additive" if arm == "direct_no_panel" else "kirchhoff"
    h1_weight = 0.0 if arm.endswith("_h1_0") else 1.0

    net = AblationCorrectionNet(
        phys_dim=phys_dim,
        head_mode=head_mode,
        width=64,
        heads=4,
        layers=2,
        slices=(16, 8),
    ).to(tr_pool.device)
    fit_ablation_normalizers(net, arm, tr_pool)

    sensors = VirtualSensorSuite()
    al = AphynityAugmentedLagrangian(
        tolerances={"surface_cp": 2e-3, "surface_cf": 4e-2, "taps": 2e-3, "integral": 2e-3},
        init_lambda=20.0,
        rho=25.0,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.03)

    best_score = float("inf")
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        net.train()
        sens_num: dict[str, float] = {}
        sens_den: dict[str, int] = {}
        perm = list(sampler) if sampler is not None else torch.randperm(tr_pool.n_cases).tolist()
        for b0 in range(0, len(perm), batch_size):
            idx = torch.tensor(perm[b0 : b0 + batch_size], dtype=torch.long, device=tr_pool.device)
            sb = tr_pool.get_subbatch(idx, arm=arm)
            bsz = len(idx)
            opt.zero_grad()
            out = net.forward_derived(sb["geom"], sb["derived"], sb["alpha_deg"], return_balance=True)
            sens = sensors.evaluate(out["cp"], out["cf"], sb["geom"], sb["alpha_deg"], sb["targets"])
            h1 = surface_h1_norm(out["delta_cp"], out["delta_cf"], sb["geom"], gamma_smooth=0.05)
            obj = al.compute_objective(
                float(h1_weight) * h1["h1"],
                sens["losses"],
                sens["active"],
                slice_balance=out.get("slice_balance"),
            )
            obj["total"].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            for k, v in sens["losses"].items():
                if sens["active"].get(k, False):
                    cnt = int(sens["denominators"].get(k, bsz))
                    if cnt > 0:
                        sens_num[k] = sens_num.get(k, 0.0) + float(v.detach().cpu()) * cnt
                        sens_den[k] = sens_den.get(k, 0) + cnt
        sched.step()
        if ep % 5 == 0 and sens_den:
            al.dual_step({k: float(sens_num[k] / sens_den[k]) for k in sens_num if sens_den[k] > 0})

        if ep >= max(1, epochs // 3) and (ep % 10 == 0 or ep == epochs):
            va_rows = collect_pool_predictions(net, arm, va_pool, batch_size=batch_size)
            sm = summarize_oof_rows(va_rows)["all_7_datasets"]
            sc = (
                float(sm["CL_mae"] or 0.0) / 0.02
                + float(sm["CD_counts_mae"] or 0.0) / 20.0
                + float(sm["CMy_mae"] or 0.0) / 0.03
                + float(sm["Cp_rmse"] or 0.0) / 0.10
            )
            if sc < best_score:
                best_score = sc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    oof_final = collect_pool_predictions(net, arm, va_pool, batch_size=batch_size)
    if best_state is not None:
        net.load_state_dict(best_state)
    oof_best = collect_pool_predictions(net, arm, va_pool, batch_size=batch_size)
    sm_b = summarize_oof_rows(oof_best)
    print(
        f"[fold_{fold_idx}:{arm:24s}] {time.perf_counter()-t_arm:5.1f}s params={count_parameters(net):,} best_ep={best_ep:3d} | "
        f"cocoa_CD={sm_b['cocoanet_unseen_25_aircraft']['CD_counts_mae']:.1f}cts "
        f"cocoa_Cp={sm_b['cocoanet_unseen_25_aircraft']['Cp_rmse']:.4f} "
        f"wake_Cp={sm_b['cocoanet_3zone']['aft_40pct_wake_corridor']['Cp_rmse']:.4f}",
        flush=True,
    )
    return net, oof_best, oof_final


@torch.no_grad()
def _eval_cached_surrogate(surr: PanelSurrogateNet, pool: CachedSplitPool, *, cocoa_only: bool = False, eval_vjp: bool = False) -> dict[str, float]:
    surr.eval()
    cp_r, cpm_r, ue_r, cl_e, cd_e, cm_e = [], [], [], [], [], []
    vjp_cos_l, vjp_rel_l = [], []
    for s0 in range(0, pool.n_cases, 16):
        s1 = min(pool.n_cases, s0 + 16)
        raw_idx = [
            i for i in range(s0, s1)
            if (not cocoa_only or pool.batch["datasets"][i] == "cocoanet")
        ]
        if not raw_idx:
            continue
        idx = torch.tensor(raw_idx, dtype=torch.long, device=pool.device)
        sb = pool.get_subbatch(idx)
        g = sb["geom"]
        tgt = sb["outlet"]
        if eval_vjp and bool(sb["has_vjp"].any()):
            with torch.enable_grad():
                xyz_req = sb["xyz"].detach().requires_grad_(True)
                g_d = _build_diff_geom(sb, xyz_req)
                pred_d = surr(g_d, sb["alpha_deg"], sb["panel_mach"], return_balance=False)
                zc_d = torch.zeros_like(pred_d.u_e)
                pl_d = integrate_surface_loads(pred_d.cp, zc_d, g_d, sb["alpha_deg"])
                g_list = []
                for k_l in range(3):
                    (gk,) = torch.autograd.grad(pl_d["loads"][:, k_l].sum(), xyz_req, retain_graph=(k_l < 2))
                    g_list.append(gk.detach())
                vm_g = _vjp_gradient_metrics(torch.stack(g_list, dim=1), sb["load_grad_xyz"], sb["vert_valid"], sb["has_vjp"])
                vjp_cos_l.append(vm_g["cos"].detach().cpu())
                vjp_rel_l.append(vm_g["rel_l2"].detach().cpu())
        with torch.no_grad():
            pred = surr(g, sb["alpha_deg"], sb["panel_mach"], precomputed_geom=sb["precomputed_geom"], return_balance=False)
            w = g.areas * g.valid.float()
            wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            cp_r.append(torch.sqrt(((pred.cp - tgt.cp).square() * wn).sum(dim=1)).cpu())
            wm = g.areas * (g.valid & (tgt.cp.abs() <= 10.0)).float()
            wnm = wm / wm.sum(dim=1, keepdim=True).clamp_min(1e-12)
            cpm_r.append(torch.sqrt(((pred.cp - tgt.cp).square() * wnm).sum(dim=1)).cpu())
            ue_r.append(torch.sqrt(((pred.u_e - tgt.u_e).square().mean(dim=-1) * wn).sum(dim=1)).cpu())
            zc = torch.zeros_like(pred.u_e)
            pl = integrate_surface_loads(pred.cp, zc, g, sb["alpha_deg"])
            tl = integrate_surface_loads(tgt.cp, zc, g, sb["alpha_deg"])
            cl_e.append((pl["CL"] - tl["CL"]).abs().cpu())
            cd_e.append(((pl["CD"] - tl["CD"]).abs() * 1e4).cpu())
            cm_e.append((pl["CM_y"] - tl["CM_y"]).abs().cpu())
    out = {
        "cp_rmse": float(torch.cat(cp_r).mean()),
        "cp_main_rmse": float(torch.cat(cpm_r).mean()),
        "u_e_rmse": float(torch.cat(ue_r).mean()),
        "CL_mae": float(torch.cat(cl_e).mean()),
        "CDp_counts_mae": float(torch.cat(cd_e).mean()),
        "CMy_mae": float(torch.cat(cm_e).mean()),
    }
    if vjp_cos_l:
        vc = torch.cat(vjp_cos_l, dim=0)
        vr = torch.cat(vjp_rel_l, dim=0)
        out["vjp_count"] = int(len(vr))
        out["vjp_cos_CL"] = float(vc[:, 0].mean())
        out["vjp_cos_CDp"] = float(vc[:, 1].mean())
        out["vjp_cos_CMy"] = float(vc[:, 2].mean())
        out["vjp_rel_l2"] = float(vr.mean())
    return out


def train_surrogate_fold(
    fold_idx: int,
    tr_recs: list[dict],
    tr_pool: CachedSplitPool,
    va_pool: CachedSplitPool,
    frozen_fa_v5: AblationCorrectionNet,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    t_s = time.perf_counter()
    run_seed = int(seed) + 500 + 100 * fold_idx
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    random.seed(run_seed)
    dev = tr_pool.device

    sampler = build_balanced_sampler(tr_recs, temperature=0.5, balance_geometry=True, seed=run_seed)
    surr = PanelSurrogateNet(
        width=128,
        heads=4,
        layers=3,
        slices=(16, 16, 16),
        use_local_k3=True,
        edge_width=24,
        include_normal_dot=True,
        feature_version="v5",
        gothert_wrapper=False,
        incompressible_prior=True,
    ).to(dev)

    # Fit surrogate normalizers once from cached pool (incompressible_prior=True, panel_mach=0)
    with torch.no_grad():
        all_idx = torch.arange(tr_pool.n_cases, dtype=torch.long, device=dev)
        sb0 = tr_pool.get_subbatch(all_idx)
        g0 = sb0["geom"]
        v0 = g0.valid
        _, gf0, ic0, _, _ = surr.build_surrogate_inputs(
            g0, sb0["alpha_deg"], sb0["panel_mach"], precomputed_geom=sb0["precomputed_geom"]
        )
        x_raw = torch.cat((gf0, ic0[:, None, :].expand(-1, gf0.shape[1], -1)), dim=-1)[v0].double()
        y_raw = torch.cat(
            (sb0["outlet"].cp.unsqueeze(-1), sb0["outlet"].u_e, sb0["outlet"].phi.unsqueeze(-1)),
            dim=-1,
        )[v0].double()
        im, istd = fit_masked_zscore(x_raw.sum(0), x_raw.square().sum(0), int(x_raw.shape[0]), zero_std_tol=1e-3)
        om, ostd = fit_masked_zscore(y_raw.sum(0), y_raw.square().sum(0), int(y_raw.shape[0]), zero_std_tol=1e-3)
        surr.in_mean.copy_(im.to(surr.in_mean))
        surr.in_std.copy_(istd.to(surr.in_std))
        surr.out_mean.copy_(om.to(surr.out_mean))
        surr.out_std.copy_(ostd.to(surr.out_std))

    opt = torch.optim.AdamW(surr.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.03)
    floors = torch.tensor([0.10, 0.01, 0.05], dtype=torch.float32, device=dev).view(1, 3)

    best_sc = float("inf")
    best_st = None
    has_any_vjp = bool(tr_pool.batch["has_vjp"].any())
    for ep in range(1, epochs + 1):
        surr.train()
        perm = list(sampler) if sampler is not None else torch.randperm(tr_pool.n_cases).tolist()
        for step_i, b0 in enumerate(range(0, len(perm), batch_size)):
            idx = torch.tensor(perm[b0 : b0 + batch_size], dtype=torch.long, device=dev)
            sb = tr_pool.get_subbatch(idx)
            tgt = sb["outlet"]
            opt.zero_grad()
            do_vjp = has_any_vjp and (step_i % 2 == 0) and bool(sb["has_vjp"].any())
            if do_vjp:
                xyz_req = sb["xyz"].detach().requires_grad_(True)
                g = _build_diff_geom(sb, xyz_req)
                pred, bal = surr(g, sb["alpha_deg"], sb["panel_mach"], return_balance=True)
            else:
                xyz_req = None
                g = sb["geom"]
                pred, bal = surr(
                    g, sb["alpha_deg"], sb["panel_mach"], precomputed_geom=sb["precomputed_geom"], return_balance=True
                )
            w = g.areas * g.valid.float()
            wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            cp_loss = (_asinh_mse(pred.cp, tgt.cp, scale=1.0) * wn).sum(dim=1).mean()
            u_loss = ((pred.u_e - tgt.u_e).square().mean(dim=-1) * wn).sum(dim=1).mean()
            phi_loss = (_asinh_mse(pred.phi, tgt.phi, scale=0.5) * wn).sum(dim=1).mean()
            gamma_loss = cp_loss.new_zeros(())
            if g.te_valid is not None and g.te_valid.shape[1] > 0 and bool(g.te_valid.any()):
                vm = g.te_valid.to(dtype=pred.phi.dtype)
                gp = trailing_edge_jump(g, pred.phi)
                gt = trailing_edge_jump(g, tgt.phi)
                gamma_loss = ((gp - gt).square() * vm).sum() / vm.sum().clamp_min(1.0)
            gp_s = surface_gradient_k3(pred.cp, g.centers, g.normals, g.neighbors, g.neighbor_mask, g.ref_length)
            gt_s = tr_pool.grad_cp[idx, : g.centers.shape[1]]
            grad_loss = ((torch.asinh(gp_s) - torch.asinh(gt_s)).square().mean(dim=-1) * wn).sum(dim=1).mean()
            zc = torch.zeros_like(pred.u_e)
            pl = integrate_surface_loads(pred.cp, zc, g, sb["alpha_deg"])["loads"]
            tl = integrate_surface_loads(tgt.cp, zc, g, sb["alpha_deg"])["loads"]
            load_loss = ((pl - tl) / tl.abs().clamp_min(floors)).square().mean()
            vjp_loss = cp_loss.new_zeros(())
            if do_vjp and xyz_req is not None:
                g_preds = []
                for k_l in range(3):
                    (gk,) = torch.autograd.grad(pl[:, k_l].sum(), xyz_req, create_graph=True)
                    g_preds.append(gk)
                gp_xyz = torch.stack(g_preds, dim=1)
                vm_mask = sb["has_vjp"][:, None, None, None] & sb["vert_valid"][:, None, :, None]
                gt_xyz = sb["load_grad_xyz"]
                t_norm = torch.sqrt((gt_xyz.square() * vm_mask.float()).sum(dim=(2, 3), keepdim=True).clamp_min(1e-8))
                vjp_loss = (((gp_xyz - gt_xyz) / t_norm).square() * vm_mask.float()).sum(dim=(2, 3))[sb["has_vjp"]].mean()
            tot = cp_loss + u_loss + 0.5 * phi_loss + 2.0 * gamma_loss + 0.15 * grad_loss + 0.25 * load_loss + 0.15 * vjp_loss + 2e-3 * bal
            tot.backward()
            torch.nn.utils.clip_grad_norm_(surr.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= max(1, epochs // 2) and (ep % 20 == 0 or ep == epochs):
            vm = _eval_cached_surrogate(surr, va_pool, cocoa_only=False)
            sc = vm["cp_rmse"] + vm["CL_mae"] + vm["CDp_counts_mae"] / 100.0
            if sc < best_sc:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in surr.state_dict().items()}

    if best_st is not None:
        surr.load_state_dict(best_st)
    surr_val_all = _eval_cached_surrogate(surr, va_pool, cocoa_only=False, eval_vjp=True)
    surr_val_cocoa = _eval_cached_surrogate(surr, va_pool, cocoa_only=True, eval_vjp=True)
    fast_oof_rows = collect_pool_predictions(
        frozen_fa_v5, "v5_uhlman_corridor_h1_1", va_pool, batch_size=batch_size, surrogate=surr
    )
    print(
        f"[fold_{fold_idx}:surrogate_fast     ] {time.perf_counter()-t_s:5.1f}s cocoa_inviscid_CDp={surr_val_cocoa['CDp_counts_mae']:.1f}cts "
        f"Cp={surr_val_cocoa['cp_rmse']:.4f} | fast_cascade_cocoa_CD="
        f"{summarize_oof_rows(fast_oof_rows)['cocoanet_unseen_25_aircraft']['CD_counts_mae']:.1f}cts",
        flush=True,
    )
    return {"all_val": surr_val_all, "cocoa_val": surr_val_cocoa}, fast_oof_rows


def run_worker_fold(
    manifest_path: Path,
    worker_out: Path,
    fold_idx: int,
    *,
    epochs: int,
    surrogate_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device_str: str,
) -> None:
    t_f = time.perf_counter()
    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    loaded = load_unified_cv_records(
        manifest_path, cv_mode="one_fold_overfit", fold=0, only_converged=True, require_rans=True
    )
    folds = build_geometry_disjoint_5folds(loaded["val_recs"], seed=seed)
    f_info = folds[fold_idx]

    tr_pool = CachedSplitPool(f_info["train_recs"], seed=seed + 10 * fold_idx, device=dev)
    va_pool = CachedSplitPool(f_info["val_recs"], seed=seed + 10 * fold_idx + 1, device=dev)
    print(
        f"[fold_{fold_idx}] Precomputed GPU feature pools (train={tr_pool.n_cases}, val={va_pool.n_cases}) "
        f"in {time.perf_counter()-t_f:.2f}s",
        flush=True,
    )

    wb_m0 = collect_whitebox_pool_predictions(va_pool, pg_scale=False, batch_size=batch_size)
    wb_pg = collect_whitebox_pool_predictions(va_pool, pg_scale=True, batch_size=batch_size)

    arm_best: dict[str, list[dict[str, object]]] = {}
    arm_final: dict[str, list[dict[str, object]]] = {}
    v5_h1_net: AblationCorrectionNet | None = None

    for arm in FA_ARMS:
        net, oof_b, oof_f = train_one_fa_arm_fold(
            arm,
            fold_idx,
            f_info["train_recs"],
            tr_pool,
            va_pool,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
        )
        arm_best[arm] = oof_b
        arm_final[arm] = oof_f
        if arm == "v5_uhlman_corridor_h1_1":
            v5_h1_net = net

    surr_metrics = None
    fast_rows = None
    if surrogate_epochs > 0 and v5_h1_net is not None:
        surr_metrics, fast_rows = train_surrogate_fold(
            fold_idx,
            f_info["train_recs"],
            tr_pool,
            va_pool,
            v5_h1_net,
            epochs=surrogate_epochs,
            batch_size=batch_size,
            lr=1.5e-3,
            seed=seed,
        )

    payload = {
        "fold": fold_idx,
        "n_train": f_info["n_train"],
        "n_val": f_info["n_val"],
        "val_cocoanet_geoms": f_info["val_cocoanet_geoms"],
        "wb_m0_rows": wb_m0,
        "wb_pg_rows": wb_pg,
        "arm_best_rows": arm_best,
        "arm_final_rows": arm_final,
        "surrogate_metrics": surr_metrics,
        "fast_cascade_rows": fast_rows,
    }
    worker_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = worker_out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, worker_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Fold unseen-aircraft wake & Uhlman feature ablation (Option A).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--surrogate-epochs", type=int, default=220)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--worker-fold", type=int, default=-1)
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    if args.worker_fold >= 0:
        if args.worker_out is None:
            raise ValueError("--worker-out required when --worker-fold >= 0")
        run_worker_fold(
            args.manifest,
            args.worker_out,
            int(args.worker_fold),
            epochs=int(args.epochs),
            surrogate_epochs=int(args.surrogate_epochs),
            batch_size=int(args.batch),
            lr=float(args.lr),
            seed=int(args.seed),
            device_str=str(args.device),
        )
        return

    t0 = time.perf_counter()
    work_dir = args.out.parent / "_oof5_workers"
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_paths = [work_dir / f"fold_{k}.json" for k in range(5)]

    n_par = max(1, min(int(args.workers), 5))
    print(
        f"[ablate_oof5] Launching 5-fold unseen-geometry diagnostic (parallel={n_par}, "
        f"fa_epochs={args.epochs}, surr_epochs={args.surrogate_epochs}, device={args.device}) ...",
        flush=True,
    )
    if n_par == 1:
        for k in range(5):
            run_worker_fold(
                args.manifest,
                worker_paths[k],
                k,
                epochs=int(args.epochs),
                surrogate_epochs=int(args.surrogate_epochs),
                batch_size=int(args.batch),
                lr=float(args.lr),
                seed=int(args.seed),
                device_str=str(args.device),
            )
    else:
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        for b0 in range(0, 5, n_par):
            batch_ks = list(range(b0, min(5, b0 + n_par)))
            procs = []
            for k in batch_ks:
                cmd = [
                    sys.executable, "-B", "-u", "-m", "tools.neural.ablate_wake_features_cv5",
                    "--manifest", str(args.manifest),
                    "--out", str(args.out),
                    "--worker-fold", str(k),
                    "--worker-out", str(worker_paths[k]),
                    "--epochs", str(args.epochs),
                    "--surrogate-epochs", str(args.surrogate_epochs),
                    "--batch", str(args.batch),
                    "--lr", str(args.lr),
                    "--seed", str(args.seed),
                    "--num-threads", str(args.num_threads),
                    "--device", str(args.device),
                ]
                procs.append(subprocess.Popen(cmd, env=env))
            rcs = [p.wait() for p in procs]
            if any(rc != 0 for rc in rcs):
                raise RuntimeError(f"Fold worker subprocesses failed with returncodes={rcs}")

    fold_docs = [json.loads(p.read_text(encoding="utf-8")) for p in worker_paths]
    wb_m0_all = [r for d in fold_docs for r in d["wb_m0_rows"]]
    wb_pg_all = [r for d in fold_docs for r in d["wb_pg_rows"]]
    arm_best_all = {arm: [r for d in fold_docs for r in d["arm_best_rows"][arm]] for arm in FA_ARMS}
    arm_final_all = {arm: [r for d in fold_docs for r in d["arm_final_rows"][arm]] for arm in FA_ARMS}
    fast_all = [r for d in fold_docs if d.get("fast_cascade_rows") for r in d["fast_cascade_rows"]]
    surr_folds = [d["surrogate_metrics"] for d in fold_docs if d.get("surrogate_metrics")]

    summaries_best = {arm: summarize_oof_rows(arm_best_all[arm]) for arm in FA_ARMS}
    summaries_final = {arm: summarize_oof_rows(arm_final_all[arm]) for arm in FA_ARMS}

    ref_ac = summaries_best["v5_current_h1_1"]["per_cocoanet_aircraft"]
    win_rates_vs_v5_h1_1 = {}
    for arm in FA_ARMS:
        if arm == "v5_current_h1_1":
            continue
        cur_ac = summaries_best[arm]["per_cocoanet_aircraft"]
        ac_keys = sorted(ref_ac.keys())
        win_cd = sum(1 for g in ac_keys if cur_ac[g]["CD_counts_mae"] < ref_ac[g]["CD_counts_mae"])
        win_cp = sum(1 for g in ac_keys if cur_ac[g]["Cp_rmse"] < ref_ac[g]["Cp_rmse"])
        win_wk = sum(
            1
            for g in ac_keys
            if (cur_ac[g]["wake_corridor_Cp_rmse"] or 9e9) < (ref_ac[g]["wake_corridor_Cp_rmse"] or 9e9)
        )
        win_rates_vs_v5_h1_1[arm] = {
            "n_aircraft": len(ac_keys),
            "CD_wins": win_cd,
            "Cp_wins": win_cp,
            "wake_corridor_Cp_wins": win_wk,
        }

    surr_summary = None
    if surr_folds:
        cocoa_vals = [sf["cocoa_val"] for sf in surr_folds]
        all_vals = [sf["all_val"] for sf in surr_folds]
        base_keys = ["cp_rmse", "cp_main_rmse", "u_e_rmse", "CL_mae", "CDp_counts_mae", "CMy_mae"]
        vjp_keys = ["vjp_cos_CL", "vjp_cos_CDp", "vjp_cos_CMy", "vjp_rel_l2"]
        surr_summary = {
            "all_7_datasets_inviscid_vs_dpanel": {
                **{k: float(np.mean([x[k] for x in all_vals])) for k in base_keys},
                **{k: float(np.mean([x[k] for x in all_vals if k in x])) for k in vjp_keys if any(k in x for x in all_vals)},
            },
            "cocoanet_unseen_inviscid_vs_dpanel": {
                **{k: float(np.mean([x[k] for x in cocoa_vals])) for k in base_keys},
                **{k: float(np.mean([x[k] for x in cocoa_vals if k in x])) for k in vjp_keys if any(k in x for x in cocoa_vals)},
            },
            "fast_cascade_oof": summarize_oof_rows(fast_all) if fast_all else None,
        }

    report = {
        "schema": "dpanel_optA_wake_ablation_oof5_v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "epochs": int(args.epochs),
        "surrogate_epochs": int(args.surrogate_epochs),
        "fold_partition": [
            {
                "fold": d["fold"],
                "n_train": d["n_train"],
                "n_val": d["n_val"],
                "val_cocoanet_geoms": d["val_cocoanet_geoms"],
            }
            for d in fold_docs
        ],
        "whitebox_baselines_oof": {
            "dpanel_m0_plus_cfbase": summarize_oof_rows(wb_m0_all),
            "dpanel_pg_plus_cfbase": summarize_oof_rows(wb_pg_all),
        },
        "fa_arms_oof_best_val": summaries_best,
        "fa_arms_oof_final_epoch": summaries_final,
        "head_to_head_vs_v5_current_h1_1": win_rates_vs_v5_h1_1,
        "surrogate_and_fast_mode_oof": surr_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[ablate_oof5] === COMPLETED 5-FOLD UNSEEN-GEOMETRY ABLATION IN {report['elapsed_seconds']}s ===", flush=True)
    for lbl, sm in (
        ("WB_DPanel_M0+CfBase", report["whitebox_baselines_oof"]["dpanel_m0_plus_cfbase"]),
        ("WB_DPanel_PG+CfBase", report["whitebox_baselines_oof"]["dpanel_pg_plus_cfbase"]),
        *[(arm, summaries_best[arm]) for arm in FA_ARMS],
        *(
            [("Fast_Cascade(F_hat_p+v5_h1_1)", surr_summary["fast_cascade_oof"])]
            if (surr_summary and surr_summary.get("fast_cascade_oof"))
            else []
        ),
    ):
        co = sm["cocoanet_unseen_25_aircraft"]
        al7 = sm["all_7_datasets"]
        zw = sm["cocoanet_3zone"]["aft_40pct_wake_corridor"]["Cp_rmse"]
        zu = sm["cocoanet_3zone"]["upstream_60pct"]["Cp_rmse"]
        print(
            f"  {lbl:28s} | All7: CL={al7['CL_mae']:.4f} CD={al7['CD_counts_mae']:6.1f}cts Cp={al7['Cp_rmse']:.4f} | "
            f"COCOANet(25 unseen): CL={co['CL_mae']:.4f} CD={co['CD_counts_mae']:6.1f}cts (P95 {co['CD_counts_p95']:5.1f}) "
            f"CMy={co['CMy_mae']:.4f} Cp={co['Cp_rmse']:.4f} [up={zu:.4f}, wake={zw:.4f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
