"""Reusable checkpoint lookup and dual-mode evaluation builders for dataset sampling.

Provides a single source of truth shared across ``models/rans_head`` (correction head F_a)
and ``models/panel_surrogate`` (surrogate F_hat_p) so Exact (DPanel + F_a) and Fast
(F_hat_p + F_a) modes emit identical, strictly comparable physical field bundles.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelSurrogateNet,
    VirtualSensorSuite,
    integrate_surface_loads,
    local_isentropic_mach,
    project_tangential,
)

DEFAULT_RANS_ROUTE_PRIORITY: tuple[str, ...] = (
    "route_c_fixed_v5",
    "route_c_v5_sat",
    "route_c_fixed_v4",
)
DEFAULT_SURROGATE_ROUTE_PRIORITY: tuple[str, ...] = (
    "route_d1_fixed_v5",
    "route_d1_v5_sat",
    "route_d1_fixed_v4",
)


def round_list(arr: np.ndarray, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in arr]


def opt_float(v: float | None, digits: int = 6) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), digits)


def _load_ckpt_header(path: Path) -> dict[str, Any] | None:
    try:
        meta = torch.load(path, map_location="cpu", weights_only=False)
        return meta if isinstance(meta, dict) else None
    except Exception:
        return None


def _matches_feature_version(meta: dict[str, Any] | None, required_fv: str | None) -> bool:
    if not required_fv:
        return True
    if meta is None or not isinstance(meta.get("model_config"), dict):
        return False
    return str(meta["model_config"].get("feature_version", "v5")).lower() == str(required_fv).lower()


def find_latest_checkpoint(
    models_root: Path,
    *,
    route_priority: tuple[str, ...] = DEFAULT_RANS_ROUTE_PRIORITY,
    fold: int | None = None,
    allow_one_fold: bool = True,
    required_feature_version: str | None = None,
    required_dataset_fingerprint: str | None = None,
    label: str = "RANS head",
) -> tuple[Path, bool]:
    """Locate the newest compatible checkpoint under ``models_root``.

    Compatibility comes first:
      1. When ``required_dataset_fingerprint`` is provided, prefer checkpoints trained on
         that exact dataset (matching ``fold`` five-fold OOF first, then newest compatible
         ``best.pt`` such as a 1-fold run — honestly flagged ``is_oof=False``).
      2. Fallback (when no dataset-fingerprint match exists): match ``route_priority`` and
         ``required_feature_version``.
    """
    if not models_root.is_dir():
        raise FileNotFoundError(f"{label} models directory not found: {models_root}")

    def _run_sort_key(p: Path) -> tuple[int, str]:
        direct = p / "best.pt"
        mtime_ns = direct.stat().st_mtime_ns if direct.is_file() else p.stat().st_mtime_ns
        return (int(mtime_ns), p.name)

    run_dirs = sorted(
        (p for p in models_root.iterdir() if p.is_dir()),
        key=_run_sort_key,
        reverse=True,
    )
    target_fold = 0 if fold is None else int(fold)
    header_cache: dict[Path, dict[str, Any] | None] = {}
    compat_cache: dict[Path, bool] = {}

    def _hdr(p: Path) -> dict[str, Any] | None:
        if p not in header_cache:
            header_cache[p] = _load_ckpt_header(p)
        return header_cache[p]

    def _state_dict_compatible(p: Path) -> bool:
        if p not in compat_cache:
            h = _hdr(p)
            ok = False
            if h is not None and isinstance(h.get("model_config"), dict):
                try:
                    if "correction_head" in h:
                        build_rans_hybrid(h, torch.device("cpu"))
                        ok = True
                    elif "panel_surrogate" in h:
                        build_surrogate_model(h, torch.device("cpu"))
                        ok = True
                except Exception:
                    ok = False
            compat_cache[p] = ok
        return compat_cache[p]

    def _valid_fv(p: Path) -> bool:
        return _matches_feature_version(_hdr(p), required_feature_version) and _state_dict_compatible(p)

    def _valid_dfp(p: Path, dfp: str) -> bool:
        h = _hdr(p)
        return bool(h and str(h.get("dataset_fingerprint") or "") == dfp and _matches_feature_version(h, required_feature_version))

    # Tier 1: Exact dataset_fingerprint match (prevents cross-dataset free-wake vs fixed-wake mismatch).
    if required_dataset_fingerprint:
        dfp = str(required_dataset_fingerprint)
        for route_name in route_priority:
            for rdir in run_dirs:
                low = rdir.name.lower()
                if "smoke" in low or "sanity" in low:
                    continue
                cand = rdir / route_name / f"fold_{target_fold}" / "best.pt"
                if cand.is_file() and _valid_dfp(cand, dfp):
                    return cand, (fold is not None and _hdr(cand).get("cv_mode") == "five_fold")
        for rdir in run_dirs:
            low = rdir.name.lower()
            if "smoke" in low or "sanity" in low:
                continue
            hits_fold = sorted(rdir.glob(f"**/fold_{target_fold}/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            for cand in hits_fold:
                if _valid_dfp(cand, dfp):
                    h = _hdr(cand)
                    return cand, (fold is not None and h.get("cv_mode") == "five_fold")
            if allow_one_fold:
                cand_direct = rdir / "best.pt"
                if cand_direct.is_file() and _valid_dfp(cand_direct, dfp):
                    h = _hdr(cand_direct)
                    return cand_direct, (fold is not None and h.get("cv_mode") == "five_fold" and h.get("cv_fold") == target_fold)
                hits_any = sorted(rdir.glob("**/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
                for cand in hits_any:
                    if _valid_dfp(cand, dfp):
                        h = _hdr(cand)
                        return cand, (fold is not None and h.get("cv_mode") == "five_fold" and h.get("cv_fold") == target_fold)

    # Tier 2: Legacy/fixture fallback by route priority + feature_version.
    for route_name in route_priority:
        for rdir in run_dirs:
            low = rdir.name.lower()
            if "smoke" in low or "sanity" in low:
                continue
            cand = rdir / route_name / f"fold_{target_fold}" / "best.pt"
            if cand.is_file() and _valid_fv(cand):
                return cand, (fold is not None)

    for rdir in run_dirs:
        low = rdir.name.lower()
        if "smoke" in low or "sanity" in low or "overfit" in low:
            continue
        hits = sorted(rdir.glob(f"**/fold_{target_fold}/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        for cand in hits:
            if _valid_fv(cand):
                return cand, (fold is not None)
        hits_any = sorted(
            (p for p in rdir.glob("**/best.pt") if "overfit" not in str(p).lower()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in hits_any:
            if _valid_fv(cand):
                return cand, False

    if allow_one_fold:
        for rdir in run_dirs:
            low = rdir.name.lower()
            if "smoke" in low or "sanity" in low:
                continue
            if "v5" in low or "track1" in low or "overfit" in low:
                cand = rdir / "best.pt"
                if cand.is_file() and _valid_fv(cand):
                    return cand, False
                hits_f = sorted(rdir.glob("**/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
                for h in hits_f:
                    if _valid_fv(h):
                        return h, False

    raise FileNotFoundError(
        f"No usable {label} checkpoint found under {models_root}"
        + (f" (feature_version={required_feature_version})" if required_feature_version else "")
    )


def find_optional_surrogate_checkpoint(
    models_root: Path,
    *,
    fold: int | None = None,
    required_feature_version: str | None = None,
    required_dataset_fingerprint: str | None = None,
    explicit_ckpt: str = "",
) -> tuple[Path | None, bool]:
    """Locate a compatible ``PanelSurrogateNet`` checkpoint, returning ``(None, False)`` if absent."""
    if explicit_ckpt.strip():
        p = Path(explicit_ckpt.strip())
        if not p.is_file():
            return None, False
        return p, (fold is not None)
    try:
        return find_latest_checkpoint(
            models_root,
            route_priority=DEFAULT_SURROGATE_ROUTE_PRIORITY,
            fold=fold,
            allow_one_fold=True,
            required_feature_version=required_feature_version,
            required_dataset_fingerprint=required_dataset_fingerprint,
            label="panel surrogate",
        )
    except FileNotFoundError:
        return None, False


def build_rans_hybrid(ckpt_obj: dict[str, Any], device: torch.device) -> HybridAeroModel:
    corr = AphynityCorrectionNet(**ckpt_obj["model_config"]).to(device)
    corr.load_state_dict(ckpt_obj["correction_head"])
    model = HybridAeroModel(corr).to(device).eval()
    if "trust_monitor" in ckpt_obj:
        model.trust_monitor.load_state_dict(ckpt_obj["trust_monitor"])
    if "risk_monitor" in ckpt_obj:
        model.risk_monitor.load_state_dict(ckpt_obj["risk_monitor"])
    return model


def build_surrogate_model(ckpt_obj: dict[str, Any], device: torch.device) -> PanelSurrogateNet:
    surr = PanelSurrogateNet(**ckpt_obj["model_config"]).to(device)
    surr.load_state_dict(ckpt_obj["panel_surrogate"])
    return surr.eval()


def build_dual_hybrid(
    rans_model: HybridAeroModel,
    surr_model: PanelSurrogateNet,
    surr_ckpt_obj: dict[str, Any],
) -> HybridAeroModel:
    """Attach ``surr_model`` + its calibrated fast monitors without mutating cached ``rans_model``."""
    hyb = HybridAeroModel(
        rans_model.correction_head,
        panel_surrogate=surr_model,
        trust_monitor=rans_model.trust_monitor,
        risk_monitor=rans_model.risk_monitor,
    ).eval()
    if "fast_trust_monitor" in surr_ckpt_obj:
        hyb.fast_trust_monitor.load_state_dict(surr_ckpt_obj["fast_trust_monitor"])
    if "fast_risk_monitor" in surr_ckpt_obj:
        hyb.fast_risk_monitor.load_state_dict(surr_ckpt_obj["fast_risk_monitor"])
    return hyb


def checkpoint_info_dict(
    ckpt_path: Path,
    ckpt_obj: dict[str, Any],
    *,
    repo_root: Path,
    is_oof: bool,
    fold_idx: int | None,
    inference_ms: float | None = None,
) -> dict[str, Any]:
    try:
        ckpt_rel = str(ckpt_path.relative_to(repo_root)).replace("\\", "/")
    except ValueError:
        ckpt_rel = str(ckpt_path).replace("\\", "/")
    info: dict[str, Any] = {
        "ckpt_rel": ckpt_rel,
        "feature_version": str(ckpt_obj.get("model_config", {}).get("feature_version", "v5")),
        "backbone": str(ckpt_obj.get("model_config", {}).get("backbone", "surface_operator")),
        "cv_mode": str(ckpt_obj.get("cv_mode", "")),
        "cv_fold": ckpt_obj.get("cv_fold"),
        "best_epoch": ckpt_obj.get("best_epoch"),
        "is_oof": bool(is_oof and ckpt_obj.get("cv_fold") == fold_idx and ckpt_obj.get("cv_mode") == "five_fold"),
    }
    if inference_ms is not None:
        info["inference_ms"] = round(float(inference_ms), 2)
    return info


@dataclass(frozen=True)
class CaseEvalContext:
    """Shared geometry and ground-truth tensors reused across Exact and Fast evaluations."""

    n_f: int
    f_centers: np.ndarray
    wn: np.ndarray
    normals: np.ndarray
    e_d: np.ndarray
    t_hat: np.ndarray
    has_cp_true: bool
    has_cf_true: bool
    has_mach_loc: bool
    int_mask: list[bool]
    loads_tgt: np.ndarray
    suction_saturation: bool


def build_case_eval_context(batch: dict[str, Any], xyz: np.ndarray, faces: np.ndarray, rec: dict[str, Any], ckpt_obj: dict[str, Any]) -> CaseEvalContext:
    geom = batch["geom"]
    n_f = int(geom.valid[0].sum().item())
    f_centers = xyz[faces[:n_f]].mean(axis=1)
    areas = geom.areas[0, :n_f].detach().cpu().numpy().astype(np.float64)
    wn = areas / max(float(areas.sum()), 1e-12)
    normals = geom.normals[0, :n_f].detach().cpu().numpy().astype(np.float64)

    alpha_rad = np.deg2rad(float(rec["alpha_deg"]))
    e_d = np.array([np.cos(alpha_rad), 0.0, np.sin(alpha_rad)], dtype=np.float64)
    t_raw = e_d[None, :] - (normals @ e_d)[:, None] * normals
    t_hat = t_raw / np.maximum(np.linalg.norm(t_raw, axis=1, keepdims=True), 1e-8)

    return CaseEvalContext(
        n_f=n_f,
        f_centers=f_centers,
        wn=wn,
        normals=normals,
        e_d=e_d,
        t_hat=t_hat,
        has_cp_true=bool(batch["targets"]["has_surface_cp"][0].item()),
        has_cf_true=bool(batch["targets"]["has_surface_cf"][0].item()),
        has_mach_loc=bool(float(rec["mach"]) > 1e-3),
        int_mask=[bool(v) for v in batch["targets"]["integral_mask"][0].detach().cpu().numpy().tolist()],
        loads_tgt=batch["targets"]["integral_loads"][0].detach().cpu().numpy().astype(np.float64),
        suction_saturation=bool(ckpt_obj.get("model_config", {}).get("suction_saturation", False)),
    )


def evaluate_hybrid_mode(
    out: dict[str, Any],
    batch: dict[str, Any],
    ctx: CaseEvalContext,
    *,
    inference_ms: float,
) -> dict[str, Any]:
    """Convert one ``HybridAeroModel`` forward output (Exact or Fast) into UI-ready dicts."""
    geom = batch["geom"]
    n_f = ctx.n_f
    wn = ctx.wn
    normals = ctx.normals
    e_d = ctx.e_d
    t_hat = ctx.t_hat

    with torch.no_grad():
        base_loads = integrate_surface_loads(
            out["cp_panel"], out["cf_base"], geom, batch["alpha_deg"]
        )
        panel_inv_loads = integrate_surface_loads(
            out["cp_panel"], torch.zeros_like(out["cf_base"]), geom, batch["alpha_deg"]
        )

    cp_panel_t = out["cp_panel"][0, :n_f]
    cp_base_t = out.get("cp_panel_base", out["cp_panel"])[0, :n_f]
    cp_head_t = out["cp"][0, :n_f]

    cp_panel = cp_panel_t.detach().cpu().numpy().astype(np.float64)
    cp_base = cp_base_t.detach().cpu().numpy().astype(np.float64)
    cp_head = cp_head_t.detach().cpu().numpy().astype(np.float64)
    cp_delta_panel = cp_base - cp_panel
    cp_delta_head = cp_head - cp_base

    cf_base_np = out["cf_base"][0, :n_f].detach().cpu().numpy().astype(np.float64)
    cf_head_np = out["cf"][0, :n_f].detach().cpu().numpy().astype(np.float64)
    cf_panel_mag = np.linalg.norm(cf_base_np, axis=-1)
    cf_head_mag = np.linalg.norm(cf_head_np, axis=-1)
    cf_stream_panel = np.sum(cf_base_np * t_hat, axis=-1)
    cf_stream_head = np.sum(cf_head_np * t_hat, axis=-1)
    sep_area_frac_head = float(wn[cf_stream_head < 0.0].sum())

    cp_true = None
    cp_true_list = None
    cp_err_head_list = None
    cp_delta_true_list = None
    cp_delta_err_list = None
    cp_rmse_panel = None
    cp_rmse_head = None
    cp_p95_err = None
    if ctx.has_cp_true:
        cp_true = batch["targets"]["surface_cp"][0, :n_f].detach().cpu().numpy().astype(np.float64)
        cp_err_head = cp_head - cp_true
        cp_true_list = round_list(cp_true, 5)
        cp_err_head_list = round_list(cp_err_head, 5)
        cp_delta_true_list = round_list(cp_true - cp_base, 5)
        cp_delta_err_list = round_list(cp_err_head, 5)
        cp_rmse_panel = float(np.sqrt(np.sum(wn * (cp_panel - cp_true) ** 2)))
        cp_rmse_head = float(np.sqrt(np.sum(wn * cp_err_head ** 2)))
        cp_p95_err = float(np.quantile(np.abs(cp_err_head), 0.95))

    cf_true_t = None
    cf_true_mag_list = None
    cf_err_head_list = None
    cf_stream_true_list = None
    cf_stream_err_list = None
    cf_rmse_base = None
    cf_rmse_head = None
    cf_stream_rmse_head = None
    sep_area_frac_true = None
    if ctx.has_cf_true:
        cf_true_t = project_tangential(batch["targets"]["surface_cf"], geom.normals)[0, :n_f].detach().cpu().numpy().astype(np.float64)
        cf_true_mag = np.linalg.norm(cf_true_t, axis=-1)
        cf_stream_true = np.sum(cf_true_t * t_hat, axis=-1)
        cf_true_mag_list = round_list(cf_true_mag, 6)
        cf_err_head_list = round_list(cf_head_mag - cf_true_mag, 6)
        cf_stream_true_list = round_list(cf_stream_true, 6)
        cf_stream_err_list = round_list(cf_stream_head - cf_stream_true, 6)
        cf_rmse_base = float(np.sqrt(np.sum(wn * np.mean((cf_base_np - cf_true_t) ** 2, axis=-1))))
        cf_rmse_head = float(np.sqrt(np.sum(wn * np.mean((cf_head_np - cf_true_t) ** 2, axis=-1))))
        cf_stream_rmse_head = float(np.sqrt(np.sum(wn * (cf_stream_head - cf_stream_true) ** 2)))
        sep_area_frac_true = float(wn[cf_stream_true < 0.0].sum())

    mach_panel_list = mach_head_list = mach_true_list = mach_err_list = None
    mach_rmse_panel = mach_rmse_head = None
    if ctx.has_mach_loc:
        with torch.no_grad():
            mach_panel_np = local_isentropic_mach(cp_base_t.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy().astype(np.float64)
            mach_head_np = local_isentropic_mach(cp_head_t.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy().astype(np.float64)
            mach_panel_list = round_list(mach_panel_np, 4)
            mach_head_list = round_list(mach_head_np, 4)
            if ctx.has_cp_true:
                mach_true_np = local_isentropic_mach(batch["targets"]["surface_cp"][0, :n_f].unsqueeze(0), batch["mach"])[0].detach().cpu().numpy().astype(np.float64)
                mach_err_np = mach_head_np - mach_true_np
                mach_true_list = round_list(mach_true_np, 4)
                mach_err_list = round_list(mach_err_np, 4)
                mach_rmse_panel = float(np.sqrt(np.sum(wn * (mach_panel_np - mach_true_np) ** 2)))
                mach_rmse_head = float(np.sqrt(np.sum(wn * mach_err_np ** 2)))

    cf_true_for_cd = cf_true_t if ctx.has_cf_true else np.zeros_like(cf_head_np)
    cf_panel_for_cd = cf_base_np if ctx.has_cf_true else np.zeros_like(cf_base_np)
    cf_head_for_cd = cf_head_np if ctx.has_cf_true else np.zeros_like(cf_head_np)
    cd_dens_panel = (-cp_panel[:, None] * normals + cf_panel_for_cd) @ e_d
    cd_dens_head = (-cp_head[:, None] * normals + cf_head_for_cd) @ e_d
    cd_dens_true_list = cd_dens_err_list = None
    cd_dens_rmse_panel = cd_dens_rmse_head = None
    if ctx.has_cp_true and cp_true is not None:
        cd_dens_true = (-cp_true[:, None] * normals + cf_true_for_cd) @ e_d
        cd_dens_err = cd_dens_head - cd_dens_true
        cd_dens_true_list = round_list(cd_dens_true, 5)
        cd_dens_err_list = round_list(cd_dens_err, 5)
        cd_dens_rmse_panel = float(np.sqrt(np.sum(wn * (cd_dens_panel - cd_dens_true) ** 2)))
        cd_dens_rmse_head = float(np.sqrt(np.sum(wn * cd_dens_err ** 2)))

    t_mask = batch["targets"]["tap_mask"][0].to(torch.bool)
    n_taps = int(t_mask.sum().item())
    tap_rmse_panel = tap_rmse_head = None
    taps_3d = None
    if n_taps > 0:
        suite = VirtualSensorSuite()
        tp_panel_all = suite.sample_taps(out["cp_panel"], batch["targets"]["tap_face_idx"], batch["targets"]["tap_weights"])[0]
        tp_sat_all = suite.sample_taps(out.get("cp_panel_base", out["cp_panel"]), batch["targets"]["tap_face_idx"], batch["targets"]["tap_weights"])[0]
        tp_head_all = suite.sample_taps(out["cp"], batch["targets"]["tap_face_idx"], batch["targets"]["tap_weights"])[0]
        tp_tgt_all = batch["targets"]["tap_cp"][0]
        tap_rmse_panel = float(torch.sqrt((tp_panel_all[t_mask] - tp_tgt_all[t_mask]).square().mean()).item())
        tap_rmse_head = float(torch.sqrt((tp_head_all[t_mask] - tp_tgt_all[t_mask]).square().mean()).item())

        valid_m = np.where(t_mask.detach().cpu().numpy())[0]
        t_idx_np = np.clip(batch["targets"]["tap_face_idx"][0, valid_m].detach().cpu().numpy(), 0, n_f - 1)
        t_w_np = batch["targets"]["tap_weights"][0, valid_m].detach().cpu().numpy().astype(np.float64)
        t_xyz = (ctx.f_centers[t_idx_np] * t_w_np[:, :, None]).sum(axis=1)
        tp_p = tp_panel_all[t_mask]
        tp_s = tp_sat_all[t_mask]
        tp_h = tp_head_all[t_mask]
        tp_t = tp_tgt_all[t_mask]
        tp_e = tp_h - tp_t
        taps_3d = {
            "xyz": [[round(float(v), 5) for v in row] for row in t_xyz],
            "cp_panel": round_list(tp_p.detach().cpu().numpy(), 5),
            "cp_true": round_list(tp_t.detach().cpu().numpy(), 5),
            "cp_head": round_list(tp_h.detach().cpu().numpy(), 5),
            "cp_err": round_list(tp_e.detach().cpu().numpy(), 5),
            "delta_panel": round_list((tp_s - tp_p).detach().cpu().numpy(), 5),
            "delta_true": round_list((tp_t - tp_s).detach().cpu().numpy(), 5),
            "delta_head": round_list((tp_h - tp_s).detach().cpu().numpy(), 5),
            "delta_err": round_list(tp_e.detach().cpu().numpy(), 5),
        }
        if ctx.has_mach_loc:
            with torch.no_grad():
                mp_t = local_isentropic_mach(tp_s.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy()
                mt_t = local_isentropic_mach(tp_t.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy()
                mh_t = local_isentropic_mach(tp_h.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy()
            taps_3d["mach_panel"] = round_list(mp_t, 4)
            taps_3d["mach_true"] = round_list(mt_t, 4)
            taps_3d["mach_head"] = round_list(mh_t, 4)
            taps_3d["mach_err"] = round_list(mh_t - mt_t, 4)

    guards = out.get("guards") or {}
    return {
        "inference_ms": round(float(inference_ms), 2),
        "n_taps": n_taps,
        "fields": {
            "cp": round_list(cp_panel, 5),
            "cp_rans_head": round_list(cp_head, 5),
            "cp_delta_panel": round_list(cp_delta_panel, 5),
            "cp_delta": round_list(cp_delta_head, 5),
            "cp_delta_true": cp_delta_true_list,
            "cp_delta_err": cp_delta_err_list,
            "cp_rans_true": cp_true_list,
            "cp_err_head": cp_err_head_list,
            "cf_panel": round_list(cf_panel_mag, 6),
            "cf_head": round_list(cf_head_mag, 6),
            "cf_true": cf_true_mag_list,
            "cf_err_head": cf_err_head_list,
            "cf_stream_panel": round_list(cf_stream_panel, 6),
            "cf_stream_head": round_list(cf_stream_head, 6),
            "cf_stream_true": cf_stream_true_list,
            "cf_stream_err": cf_stream_err_list,
            "mach_panel": mach_panel_list,
            "mach_head": mach_head_list,
            "mach_true": mach_true_list,
            "mach_err": mach_err_list,
            "cd_dens_panel": round_list(cd_dens_panel, 5),
            "cd_dens_head": round_list(cd_dens_head, 5),
            "cd_dens_true": cd_dens_true_list,
            "cd_dens_err": cd_dens_err_list,
            "taps_3d": taps_3d,
        },
        "loads": {
            "panel_inviscid": {
                "CL": opt_float(float(panel_inv_loads["CL"][0].item())),
                "CD": opt_float(float(panel_inv_loads["CD"][0].item())),
                "CM_y": opt_float(float(panel_inv_loads["CM_y"][0].item())),
            },
            "panel_baseline": {
                "CL": opt_float(float(base_loads["CL"][0].item())),
                "CD": opt_float(float(base_loads["CD"][0].item())),
                "CD_pressure": opt_float(float(base_loads["CD_pressure"][0].item())),
                "CD_friction": opt_float(float(base_loads["CD_friction"][0].item())),
                "CM_y": opt_float(float(base_loads["CM_y"][0].item())),
            },
            "rans_head": {
                "CL": opt_float(float(out["CL"][0].item())),
                "CD": opt_float(float(out["CD"][0].item())),
                "CD_pressure": opt_float(float(out["CD_pressure"][0].item())),
                "CD_friction": opt_float(float(out["CD_friction"][0].item())),
                "CM_y": opt_float(float(out["CM_y"][0].item())),
            },
            "rans_true": {
                "CL": opt_float(float(ctx.loads_tgt[0])) if ctx.int_mask[0] else None,
                "CD": opt_float(float(ctx.loads_tgt[1])) if ctx.int_mask[1] else None,
                "CM_y": opt_float(float(ctx.loads_tgt[2])) if ctx.int_mask[2] else None,
            },
        },
        "metrics": {
            "cp_rmse_panel": opt_float(cp_rmse_panel, 5),
            "cp_rmse_head": opt_float(cp_rmse_head, 5),
            "cp_p95_err": opt_float(cp_p95_err, 5),
            "cf_rmse_base": opt_float(cf_rmse_base, 6),
            "cf_rmse_head": opt_float(cf_rmse_head, 6),
            "cf_stream_rmse_head": opt_float(cf_stream_rmse_head, 6),
            "mach_rmse_panel": opt_float(mach_rmse_panel, 5),
            "mach_rmse_head": opt_float(mach_rmse_head, 5),
            "cd_dens_rmse_panel": opt_float(cd_dens_rmse_panel, 5),
            "cd_dens_rmse_head": opt_float(cd_dens_rmse_head, 5),
            "tap_rmse_panel": opt_float(tap_rmse_panel, 5),
            "tap_rmse_head": opt_float(tap_rmse_head, 5),
            "sep_area_frac_true": opt_float(sep_area_frac_true, 5),
            "sep_area_frac_head": opt_float(sep_area_frac_head, 5),
        },
        "guards": {
            "ood_warning": bool(guards["ood_warning"][0].item()) if "ood_warning" in guards else None,
            "shock_onset_warning": bool(guards["shock_onset_warning"][0].item()) if "shock_onset_warning" in guards else None,
            "risk_warning": bool(guards["risk_warning"][0].item()) if "risk_warning" in guards else None,
            "combined_guard_warning": bool(guards["combined_guard_warning"][0].item()) if "combined_guard_warning" in guards else None,
            "confidence": opt_float(float(guards["confidence"][0].item()), 4) if "confidence" in guards else None,
            "max_local_mach": opt_float(float(guards["max_local_mach"][0].item()), 4) if "max_local_mach" in guards else None,
            "pred_cd_err_counts": opt_float(float(guards["pred_cd_err_counts"][0].item()), 2) if "pred_cd_err_counts" in guards else None,
            "trust_monitor_calibrated": bool(guards.get("trust_monitor_calibrated", False)),
            "risk_monitor_calibrated": bool(guards.get("risk_monitor_calibrated", False)),
            "suction_saturation": ctx.suction_saturation,
        },
    }


def evaluate_surrogate_vs_exact(
    out_fast: dict[str, Any],
    out_exact: dict[str, Any],
    ctx: CaseEvalContext,
) -> dict[str, float | None]:
    """Compare standalone ``panel_surrogate`` outlet and Fast-mode loads against Exact DPanel."""
    n_f = ctx.n_f
    cp_f = out_fast["cp_panel"][0, :n_f].detach().cpu().numpy().astype(np.float64)
    cp_e = out_exact["cp_panel"][0, :n_f].detach().cpu().numpy().astype(np.float64)
    cp_rmse = float(np.sqrt(np.sum(ctx.wn * (cp_f - cp_e) ** 2)))
    return {
        "cp_rmse_vs_panel": opt_float(cp_rmse, 5),
        "swap_CL_delta": opt_float(float((out_fast["CL"][0] - out_exact["CL"][0]).item()), 5),
        "swap_CD_counts_delta": opt_float(float((out_fast["CD"][0] - out_exact["CD"][0]).item()) * 1e4, 2),
        "swap_CMy_delta": opt_float(float((out_fast["CM_y"][0] - out_exact["CM_y"][0]).item()), 5),
    }
