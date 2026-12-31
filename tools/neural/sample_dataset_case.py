"""Randomly sample one dataset case and run the latest RANS correction head on CPU.

Intended to be invoked by the Web workbench (locally or over SSH on .58).
Strictly runs on CPU so it never touches active GPU training jobs.
When a case belongs to ``fold_k`` of ``unified_cv5_manifest.json``, the sampler
automatically loads the matching out-of-fold ``fold_k/best.pt`` checkpoint so
visualized RANS-head predictions are strictly unseen-geometry OOF.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import fields, is_dataclass
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from panel.neural import (
    HybridAeroModel,
    compute_mesh_quality_metrics,
    face_connected_components,
    face_neighbors_k3,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
)
from tools.neural.contour_preview_mesh import MESHER, from_geometry, load_dataset_mesh, mesh_contour_skin
from tools.neural.dataset_eval_fields import (
    DEFAULT_RANS_ROUTE_PRIORITY,
    build_case_eval_context,
    build_dual_hybrid,
    build_rans_hybrid,
    build_surrogate_model,
    checkpoint_info_dict,
    evaluate_hybrid_mode,
    evaluate_surrogate_vs_exact,
    find_latest_checkpoint,
    find_optional_surrogate_checkpoint,
    opt_float as _opt_float,
    round_list as _round_list,
)
from tools.neural.training_common import PrecomputedAeroDataset, _collate_cases, _load_shards

DEFAULT_MANIFEST = Path("data/unified_rans_v1/unified_cv5_manifest.json")
DEFAULT_MODELS_ROOT = Path("models/rans_head")
DEFAULT_SURROGATE_MODELS_ROOT = Path("models/panel_surrogate")


def _find_latest_rans_checkpoint(
    models_root: Path,
    *,
    fold: int | None = None,
    allow_one_fold: bool = True,
    required_dataset_fingerprint: str | None = None,
) -> tuple[Path, bool]:
    """Locate the newest compatible APHYNITY RANS correction head checkpoint."""
    return find_latest_checkpoint(
        models_root,
        route_priority=DEFAULT_RANS_ROUTE_PRIORITY,
        fold=fold,
        allow_one_fold=allow_one_fold,
        required_dataset_fingerprint=required_dataset_fingerprint,
        label="RANS head",
    )


def _preferred_inference_device() -> torch.device:
    if os.environ.get("DPANEL_FORCE_CPU") != "1" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _move_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device=device)
    if is_dataclass(obj) and not isinstance(obj, type):
        return obj.__class__(**{f.name: _move_to_device(getattr(obj, f.name), device) for f in fields(obj)})
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def latest_rans_checkpoint_tag(models_root: Path = DEFAULT_MODELS_ROOT) -> str:
    """Short cache tag identifying the newest compatible local RANS head checkpoint (or 'none')."""
    try:
        ckpt_path, _ = _find_latest_rans_checkpoint(models_root, fold=None, allow_one_fold=True)
        st = ckpt_path.stat()
        return f"{ckpt_path.parent.name}_{int(st.st_mtime)}"
    except Exception:
        return "none"


def latest_neural_checkpoint_tags(
    models_root: Path = DEFAULT_MODELS_ROOT,
    surrogate_root: Path = DEFAULT_SURROGATE_MODELS_ROOT,
) -> str:
    """Combined short cache tag covering both latest RANS head and panel surrogate checkpoints."""
    r_tag = latest_rans_checkpoint_tag(models_root)
    s_tag = "none"
    try:
        sp, _ = find_optional_surrogate_checkpoint(surrogate_root, fold=None)
        if sp is not None and sp.is_file():
            st = sp.stat()
            s_tag = f"{sp.parent.name}_{int(st.st_mtime)}"
    except Exception:
        s_tag = "none"
    if r_tag == "none" and s_tag == "none":
        return "none"
    import hashlib
    h = hashlib.sha256(f"{r_tag}|{s_tag}".encode("utf-8")).hexdigest()[:12]
    return f"{h}"


def _mirror_face_values(
    half_arr: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    nn_map: np.ndarray,
    n_full: int,
) -> np.ndarray:
    full = np.empty(n_full, dtype=np.float64)
    full[pos_idx] = half_arr
    if len(neg_idx) > 0:
        full[neg_idx] = half_arr[nn_map]
    return full


def _mirror_bundle_fields(
    bundle: dict,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    nn_map: np.ndarray,
    n_full: int,
    n_half: int,
) -> dict:
    """Expand half-model per-face field lists back to full bilateral mesh length."""
    f_in = bundle.get("fields") or {}
    f_out = dict(f_in)
    for k, v in f_in.items():
        if k == "taps_3d" or not isinstance(v, list) or len(v) != n_half:
            continue
        arr = np.asarray(v, dtype=np.float64)
        digits = 6 if k.startswith("cf") else (4 if k.startswith("mach") else 5)
        f_out[k] = _round_list(_mirror_face_values(arr, pos_idx, neg_idx, nn_map, n_full), digits)
    return dict(bundle, fields=f_out)


def predict_rans_head_on_surface(
    mesh,
    state: dict,
    alpha_deg: float,
    *,
    mach: float = 0.0,
    reynolds: float = 3.0e6,
    component_id: np.ndarray | None = None,
    models_root: Path = DEFAULT_MODELS_ROOT,
    surrogate_models_root: Path = DEFAULT_SURROGATE_MODELS_ROOT,
    ckpt_path: Path | None = None,
    surrogate_ckpt_path: Path | None = None,
) -> dict | None:
    """Run the latest local RANS correction head + paired panel surrogate over a Track 1 state.

    Strictly feeds a ``y >= 0`` symmetric half-model (``symmetry_factor = 2.0``) into
    ``HybridAeroModel`` and ``PanelSurrogateNet`` per project policy; when the caller passes
    a legacy bilateral full-span mesh, slices ``y >= 0`` before inference and mirrors per-face
    predictions back onto ``y < 0`` faces via 6D normal-aware KDTree matching.
    """
    from panel.neural import (
        PanelOutlet,
        compact_surface_mesh,
        extract_mesh_wake_seam_meta,
        extract_panel_outlet_from_state,
        integrate_surface_loads,
        surface_geometry_from_xyz,
    )

    try:
        repo_root = Path(__file__).resolve().parents[2]
        is_oof = False
        if ckpt_path is None:
            ckpt_path, is_oof = _find_latest_rans_checkpoint(models_root, fold=None, allow_one_fold=True)
        if not Path(ckpt_path).is_file():
            return None
        dev = _preferred_inference_device()
        ckpt, model = _DEFAULT_STATE.load_model(Path(ckpt_path), dev)
        geom, outlet = extract_panel_outlet_from_state(
            mesh, state, alpha_deg=float(alpha_deg), mach=float(mach),
            component_id=component_id, dtype=torch.float32, device=str(dev),
        )
        c_ref = float(geom.ref_chord[0].item())
        ctrs_np = geom.centers[0].cpu().numpy()
        nrms_np = geom.normals[0].cpu().numpy()
        n_full = int(len(ctrs_np))
        is_full_bilateral = (
            float(geom.symmetry_factor[0].item()) < 1.5
            and float(ctrs_np[:, 1].min()) < -1e-4 * max(c_ref, 1e-6)
        )
        pos_idx = None
        neg_idx = None
        nn_map = None
        xyz_eval = np.asarray(mesh.xyz, dtype=np.float64)
        faces_eval = np.asarray(mesh.faces[:n_full], dtype=np.int64)
        if is_full_bilateral:
            pos_mask = ctrs_np[:, 1] >= -1e-7 * max(c_ref, 1e-6)
            if not np.any(pos_mask):
                return None
            pos_idx = np.flatnonzero(pos_mask)
            neg_idx = np.flatnonzero(~pos_mask)
            xyz_pos, faces_pos, _ = compact_surface_mesh(xyz_eval, faces_eval[pos_idx])
            nbr_p, nmask_p = face_neighbors_k3(faces_pos, xyz_pos)
            if geom.component_id is not None:
                comp_p = geom.component_id[0, pos_idx].cpu().numpy().astype(np.int64)
            else:
                comp_p = face_connected_components(nbr_p, nmask_p).numpy().astype(np.int64)
            seam_p = extract_mesh_wake_seam_meta(mesh, xyz_pos, faces_pos, comp_p)
            geom_in = _move_to_device(surface_geometry_from_xyz(
                torch.from_numpy(xyz_pos.astype(np.float32)),
                torch.from_numpy(faces_pos.astype(np.int64)),
                neighbors=nbr_p,
                neighbor_mask=nmask_p,
                ref_area=float(geom.ref_area[0].item()),
                ref_chord=c_ref,
                ref_length=c_ref,
                ref_point=tuple(float(v) for v in geom.ref_point[0].tolist()),
                component_id=torch.from_numpy(comp_p),
                symmetry_factor=2.0,
                te_top_face=seam_p["te_top_face"],
                te_bot_face=seam_p["te_bot_face"],
                te_pos_a=seam_p["te_pos_a"].to(dtype=torch.float32),
                te_pos_b=seam_p["te_pos_b"].to(dtype=torch.float32),
                te_comp_id=seam_p["te_comp_id"],
                te_valid=seam_p["te_valid"],
            ), dev)
            pos_t = torch.from_numpy(pos_idx).to(device=dev)
            cp_p = outlet.cp[:, pos_t]
            ue_p = outlet.u_e[:, pos_t, :]
            phi_p = None
            if outlet.phi is not None:
                phi_raw = outlet.phi[:, pos_t]
                wa = geom_in.areas
                phi_p = phi_raw - (phi_raw * wa).sum(dim=1, keepdim=True) / wa.sum(dim=1, keepdim=True).clamp_min(1e-12)
            outlet_in = PanelOutlet(cp=cp_p, u_e=ue_p, phi=phi_p)
            xyz_eval = xyz_pos
            faces_eval = faces_pos
            if len(neg_idx) > 0:
                from scipy.spatial import cKDTree
                nw = 0.1 * max(c_ref, 1e-6)
                k_pos = np.column_stack((
                    ctrs_np[pos_idx, 0], ctrs_np[pos_idx, 1], ctrs_np[pos_idx, 2],
                    nw * nrms_np[pos_idx, 0], nw * nrms_np[pos_idx, 1], nw * nrms_np[pos_idx, 2],
                ))
                q_neg = np.column_stack((
                    ctrs_np[neg_idx, 0], np.abs(ctrs_np[neg_idx, 1]), ctrs_np[neg_idx, 2],
                    nw * nrms_np[neg_idx, 0], nw * np.abs(nrms_np[neg_idx, 1]), nw * nrms_np[neg_idx, 2],
                ))
                _, nn_map = cKDTree(k_pos).query(q_neg, k=1)
        else:
            geom_in = geom
            outlet_in = outlet

        alpha_t = torch.tensor([float(alpha_deg)], dtype=torch.float32, device=dev)
        mach_t = torch.tensor([float(mach)], dtype=torch.float32, device=dev)
        re_t = torch.tensor([float(reynolds)], dtype=torch.float32, device=dev)
        targets = {
            "has_surface_cp": torch.tensor([False], device=dev),
            "has_surface_cf": torch.tensor([False], device=dev),
            "tap_mask": torch.zeros((1, 0), dtype=torch.bool, device=dev),
            "integral_mask": torch.zeros((1, 3), dtype=torch.bool, device=dev),
            "integral_loads": torch.zeros((1, 3), dtype=torch.float32, device=dev),
        }
        batch = {"geom": geom_in, "alpha_deg": alpha_t, "mach": mach_t, "reynolds": re_t, "targets": targets}
        ci_ctx = {"alpha_deg": float(alpha_deg), "mach": float(mach), "reynolds": float(reynolds)}
        ctx = build_case_eval_context(batch, xyz_eval, faces_eval, ci_ctx, ckpt)

        t_ex0 = time.perf_counter()
        with torch.no_grad():
            out = model(geom_in, alpha_t, mach_t, re_t, panel_outlet=outlet_in)
        exact_ms = (time.perf_counter() - t_ex0) * 1000.0
        exact_bundle = evaluate_hybrid_mode(out, batch, ctx, inference_ms=exact_ms)
        exact_bundle["loads"]["panel_inviscid"] = {
            "CL": _opt_float(float(state["CL"])),
            "CD": _opt_float(float(state.get("CD_pressure", 0.0))),
            "CM_y": _opt_float(float(state.get("CM_y", 0.0))),
        }

        cp_h_half = out["cp"][0].detach().cpu().numpy()
        dcp_half = out["delta_cp"][0].detach().cpu().numpy()
        cf_h_half = torch.linalg.norm(out["cf"][0], dim=-1).detach().cpu().numpy()
        if not (np.all(np.isfinite(cp_h_half)) and np.all(np.isfinite(dcp_half)) and np.all(np.isfinite(cf_h_half))):
            return None

        n_half = int(len(cp_h_half))
        model_info = checkpoint_info_dict(
            Path(ckpt_path), ckpt, repo_root=repo_root,
            is_oof=bool(is_oof and ckpt.get("cv_mode") == "five_fold"),
            fold_idx=ckpt.get("cv_fold"), inference_ms=exact_ms,
        )

        # Evaluate paired panel surrogate F_hat_p (if compatible) for 4-view + Exact/Fast switch.
        fast_bundle = None
        surr_info: dict = {"error": "没有兼容的代理权重"}
        avail_inputs = ["exact"]
        try:
            s_path = surrogate_ckpt_path
            s_oof = False
            if s_path is None:
                s_path, s_oof = find_optional_surrogate_checkpoint(
                    surrogate_models_root,
                    fold=ckpt.get("cv_fold") if ckpt.get("cv_mode") == "five_fold" else None,
                    required_feature_version=str(ckpt.get("model_config", {}).get("feature_version", "v5")),
                    required_dataset_fingerprint=ckpt.get("dataset_fingerprint"),
                )
            if s_path is not None and Path(s_path).is_file():
                s_ckpt, surr = _DEFAULT_STATE.load_surrogate(Path(s_path), dev)
                use_incomp = bool(
                    s_ckpt.get("model_config", {}).get("incompressible_prior")
                    or s_ckpt.get("fixed_teacher_field_policy") == "incompressible_prior_v2"
                )
                proxy_mach = torch.zeros_like(mach_t) if use_incomp else mach_t
                t_fa0 = time.perf_counter()
                with torch.no_grad():
                    pred_out = surr(geom_in, alpha_t, proxy_mach)
                if not torch.isfinite(pred_out.cp).all():
                    raise ValueError("代理压力非有限")
                surr_info = checkpoint_info_dict(
                    Path(s_path), s_ckpt, repo_root=repo_root,
                    is_oof=bool(s_oof and s_ckpt.get("cv_mode") == "five_fold"),
                    fold_idx=s_ckpt.get("cv_fold"),
                    inference_ms=(time.perf_counter() - t_fa0) * 1000.0,
                )
                if (
                    s_ckpt.get("model_config", {}).get("feature_version") == ckpt.get("model_config", {}).get("feature_version")
                    and all(s_ckpt.get(k) == ckpt.get(k) for k in ("dataset_fingerprint", "split_hash", "cv_fold"))
                ):
                    with torch.no_grad():
                        out_f = model(geom_in, alpha_t, mach_t, re_t, panel_outlet=pred_out)
                    fast_ms = (time.perf_counter() - t_fa0) * 1000.0
                    fast_bundle = evaluate_hybrid_mode(out_f, batch, ctx, inference_ms=fast_ms)
                    wa_np = geom_in.areas[0, :n_half].detach().cpu().numpy().astype(np.float64)
                    wa_n = wa_np / max(float(wa_np.sum()), 1e-12)
                    cp_ex = outlet_in.cp[0, :n_half].detach().cpu().numpy().astype(np.float64)
                    cp_fa = pred_out.cp[0, :n_half].detach().cpu().numpy().astype(np.float64)
                    rmse_vs_p = float(np.sqrt(np.sum(wa_n * (cp_fa - cp_ex) ** 2)))
                    swap_dcd = (
                        float(fast_bundle["loads"]["rans_head"]["CD"])
                        - float(exact_bundle["loads"]["rans_head"]["CD"])
                    ) * 1e4
                    surr_info["vs_panel"] = {
                        "cp_rmse_vs_panel": round(rmse_vs_p, 4),
                        "swap_CD_counts_delta": round(swap_dcd, 2),
                    }
                    avail_inputs.append("fast")
                else:
                    s_loads = integrate_surface_loads(pred_out.cp, torch.zeros_like(pred_out.u_e), geom_in, alpha_t)
                    fast_bundle = {
                        "fields": {"cp": _round_list(pred_out.cp[0, :n_half].detach().cpu().numpy(), 5)},
                        "loads": {"panel_inviscid": {k: _opt_float(float(s_loads[k][0])) for k in ("CL", "CD", "CM_y")}},
                        "metrics": {},
                        "guards": {},
                    }
                    surr_info["pair_error"] = "代理与修正头的特征或训练分折不一致"
        except Exception as s_exc:
            surr_info = {"error": str(s_exc)}

        if is_full_bilateral and pos_idx is not None and neg_idx is not None and nn_map is not None:
            exact_bundle = _mirror_bundle_fields(exact_bundle, pos_idx, neg_idx, nn_map, n_full, n_half)
            if fast_bundle is not None:
                fast_bundle = _mirror_bundle_fields(fast_bundle, pos_idx, neg_idx, nn_map, n_full, n_half)

        return {
            "cp_rans_head": exact_bundle["fields"]["cp_rans_head"],
            "cp_delta": exact_bundle["fields"]["cp_delta"],
            "cf_head": exact_bundle["fields"]["cf_head"],
            "loads_head": exact_bundle["loads"]["rans_head"],
            "ckpt_name": str(Path(ckpt_path).parent.name),
            "feature_version": str(ckpt.get("model_config", {}).get("feature_version", "unknown")),
            "is_oof": bool(is_oof and ckpt.get("cv_mode") == "five_fold"),
            "model_info": model_info,
            "surrogate_info": surr_info,
            "available_head_inputs": avail_inputs,
            "exact_bundle": exact_bundle,
            "fast_bundle": fast_bundle,
        }
    except Exception:
        return None


def _is_usable_rec(r: dict) -> bool:
    from tools.neural.precompute_engine import valid_panel_teacher
    return valid_panel_teacher(r)


def _case_summary(r: dict, *, fold_idx: int | None, split_label: str, default_ds: str) -> dict:
    return {
        "case_name": str(r.get("case_name", "")),
        "geom_name": str(r.get("geom_name", "")),
        "dataset": str(r.get("dataset", default_ds)).lower(),
        "alpha_deg": round(float(r["alpha_deg"]), 4),
        "mach": round(float(r["mach"]), 4),
        "reynolds": float(r["reynolds"]),
        "fold": fold_idx,
        "split_label": split_label,
    }


def _sort_geom_cases(cases: list[dict]) -> list[dict]:
    return sorted(
        cases,
        key=lambda x: (float(x["alpha_deg"]), float(x["mach"]), float(x["reynolds"]), str(x["case_name"])),
    )


def _parse_geom_entry(raw_g: str, fallback_ds: str) -> tuple[str, str]:
    s = str(raw_g)
    if ":" in s:
        ds_part, g_part = s.split(":", 1)
        return ds_part.lower(), g_part
    return fallback_ds.lower(), s


_RPC_PREFIX = "__RPC__:"
_DEFAULT_SHARD_CACHE_MAX = 8


def _file_sig(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (int(st.st_size), int(st.st_mtime_ns))


class _SamplerState:
    """In-process caches shared across requests in persistent ``--serve`` mode."""

    def __init__(self, *, max_shards: int = _DEFAULT_SHARD_CACHE_MAX) -> None:
        self.max_shards = int(max_shards)
        self._policy_cache: tuple[tuple[int, int] | None, dict] | None = None
        self._manifest_cache: dict[Path, tuple[tuple[int, int], dict]] = {}
        self._fold_index_cache: dict[Path, tuple[tuple[int, int], dict]] = {}
        self._geom_shards_cache: dict[tuple[Path, int | None, str, str], tuple[tuple, dict, list, dict]] = {}
        self._prowim_full_cache: dict[Path, tuple[tuple, list[dict]]] = {}
        self.shard_lru: OrderedDict[Path, tuple[tuple[int, int], str | None, list[dict]]] = OrderedDict()
        self.model_cache: dict[tuple[Path, str], tuple[tuple[int, int], dict, HybridAeroModel]] = {}
        self.surrogate_cache: dict[tuple[Path, str], tuple[tuple[int, int], dict, object]] = {}
        self.preview_cache: dict[str, tuple[tuple, object]] = {}

    def policy(self) -> dict:
        from tools.neural.precompute_engine import precompute_config_fingerprint
        # Keyed by latest solver/smoothing config files so edits invalidate cleanly.
        repo_root = Path(__file__).resolve().parents[2]
        cfg_paths = (
            repo_root / "panel" / "configs" / "dpanel_solver_latest.json",
            repo_root / "panel" / "neural" / "configs" / "rans_mesh_smoothing_latest.json",
        )
        sig = tuple(_file_sig(p) if p.is_file() else (0, 0) for p in cfg_paths)
        if self._policy_cache is None or self._policy_cache[0] != sig:
            self._policy_cache = (sig, precompute_config_fingerprint({}))
        return self._policy_cache[1]

    def load_manifest(self, manifest_path: Path) -> tuple[dict, tuple[int, int]]:
        key = manifest_path.resolve()
        sig = _file_sig(key)
        hit = self._manifest_cache.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1], sig
        data = json.loads(key.read_text(encoding="utf-8"))
        self._manifest_cache[key] = (sig, data)
        # Invalidate derived geom shard indexes tied to this manifest.
        stale = [k for k in self._geom_shards_cache if k[0] == key]
        for k in stale:
            del self._geom_shards_cache[k]
        return data, sig

    def load_fold_index(self, idx_file: Path) -> tuple[dict, tuple[int, int]]:
        key = idx_file.resolve()
        sig = _file_sig(key)
        hit = self._fold_index_cache.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1], sig
        data = json.loads(key.read_text(encoding="utf-8"))
        self._fold_index_cache[key] = (sig, data)
        return data, sig

    def read_shard(self, sp: Path, expected_fp: str | None) -> list[dict]:
        """Load shard with mtime/size LRU caching and metadata fingerprint validation (no repeated full SHA-256)."""
        key = sp.resolve()
        sig = _file_sig(key)
        policy = self.policy()
        hit = self.shard_lru.get(key)
        if hit is not None and hit[0] == sig and hit[1] == expected_fp:
            self.shard_lru.move_to_end(key)
            return hit[2]
        records = torch.load(key, map_location="cpu", weights_only=False)
        if not expected_fp or any(
            r.get("fingerprint") != expected_fp
            or any(r.get(k) != policy[k] for k in ("dpanel_solver_fp", "rans_smoothing_fp"))
            for r in records
        ):
            raise RuntimeError(f"Incompatible teacher records: {sp}")
        self.shard_lru[key] = (sig, expected_fp, records)
        self.shard_lru.move_to_end(key)
        while len(self.shard_lru) > self.max_shards:
            self.shard_lru.popitem(last=False)
        return records

    def load_model(self, ckpt_path: Path, device: torch.device) -> tuple[dict, HybridAeroModel]:
        key = (ckpt_path.resolve(), str(device))
        sig = _file_sig(key[0])
        hit = self.model_cache.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]
        ckpt = torch.load(key[0], map_location=device, weights_only=False)
        model = build_rans_hybrid(ckpt, device)
        self.model_cache[key] = (sig, ckpt, model)
        return ckpt, model

    def load_surrogate(self, ckpt_path: Path, device: torch.device) -> tuple[dict, object]:
        key = (ckpt_path.resolve(), str(device))
        sig = _file_sig(key[0])
        hit = self.surrogate_cache.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]
        ckpt = torch.load(key[0], map_location=device, weights_only=False)
        surr = build_surrogate_model(ckpt, device)
        self.surrogate_cache[key] = (sig, ckpt, surr)
        return ckpt, surr

    def get_shard_index(
        self,
        manifest_key: Path,
        manifest_sig: tuple[int, int],
        cand_folds: list[tuple[int, dict]],
        fold_filter: int | None,
        ds_low: str,
        geom_filter: str,
    ) -> tuple[dict[tuple[int, Path, str, str], list[Path]], list[tuple[int, Path, list[dict]]], dict[Path, str | None]]:
        idx_sigs: list[tuple[str, tuple[int, int]]] = []
        loaded_folds: list[tuple[int, Path, dict]] = []
        for f_idx, f_info in cand_folds:
            f_dir = Path(f_info["dir"])
            idx_file = f_dir / "completed_cases.json"
            if not idx_file.is_file():
                continue
            idx_data, isig = self.load_fold_index(idx_file)
            idx_sigs.append((str(idx_file.resolve()), isig))
            loaded_folds.append((f_idx, f_dir, idx_data))
        cache_key = (manifest_key, fold_filter, ds_low, geom_filter)
        full_sig = (manifest_sig, tuple(idx_sigs))
        hit = self._geom_shards_cache.get(cache_key)
        if hit is not None and hit[0] == full_sig:
            return hit[1], hit[2], hit[3]
        geom_shards: dict[tuple[int, Path, str, str], list[Path]] = {}
        fold_shards_info: list[tuple[int, Path, list[dict]]] = []
        fp_by_shard: dict[Path, str | None] = {}
        for f_idx, f_dir, idx_data in loaded_folds:
            shards = list(idx_data.get("shards") or [])
            idx_fp = idx_data.get("fingerprint")
            fold_shards_info.append((f_idx, f_dir, shards))
            for sh in shards:
                sp = f_dir / str(sh["file"])
                fp_by_shard[sp] = idx_fp
                if not sp.is_file():
                    continue
                for raw_g in (sh.get("geoms") or []):
                    g_ds, g_name = _parse_geom_entry(raw_g, ds_low if ds_low not in ("all", "") else "")
                    if ds_low not in ("all", "") and g_ds and g_ds != ds_low:
                        continue
                    if geom_filter and g_name != geom_filter:
                        continue
                    geom_shards.setdefault((f_idx, f_dir, g_ds, g_name), []).append(sp)
        self._geom_shards_cache[cache_key] = (full_sig, geom_shards, fold_shards_info, fp_by_shard)
        return geom_shards, fold_shards_info, fp_by_shard


_DEFAULT_STATE = _SamplerState()


def _pick_case_from_manifest(
    manifest_path: Path,
    dataset: str,
    rng: random.Random,
    *,
    fold: int | None = None,
    case_name: str | None = None,
    geom_name: str | None = None,
    state: _SamplerState | None = None,
) -> tuple[dict, int | None, str, list[dict]]:
    st = state if state is not None else _DEFAULT_STATE
    manifest_key = manifest_path.resolve()
    manifest, manifest_sig = st.load_manifest(manifest_key)
    ds_low = str(dataset).strip().lower()

    if ds_low == "prowim":
        pw_info = manifest.get("external_benchmarks", {}).get("prowim")
        if not pw_info:
            raise ValueError("PROWIM external benchmark not registered in manifest")
        pw_root = Path(pw_info["precomputed_dir"]) / "shards"
        splits = list(pw_info.get("splits", ["train", "val"]))
        pw_sig = tuple(
            (sp, _file_sig(pw_root / sp / "completed_cases.json"))
            for sp in splits
            if (pw_root / sp / "completed_cases.json").is_file()
        )
        pw_hit = st._prowim_full_cache.get(pw_root.resolve())
        if pw_hit is not None and pw_hit[0] == pw_sig:
            recs = pw_hit[1]
        else:
            recs = []
            for sp, _ in pw_sig:
                recs.extend(_load_shards(pw_root / sp, only_converged=True, require_rans=True))
            st._prowim_full_cache[pw_root.resolve()] = (pw_sig, recs)
        if not recs:
            raise ValueError("No converged PROWIM records found")
        if case_name:
            matches = [r for r in recs if str(r.get("case_name")) == case_name]
            if not matches:
                raise ValueError(f"PROWIM case not found: {case_name}")
            chosen = matches[0]
            target_geom = str(chosen.get("geom_name", ""))
        elif geom_name:
            matches = [r for r in recs if str(r.get("geom_name")) == geom_name]
            if not matches:
                raise ValueError(f"PROWIM geometry not found: {geom_name}")
            target_geom = geom_name
            chosen = rng.choice(matches)
        else:
            unique_geoms = sorted({str(r.get("geom_name", "")) for r in recs})
            target_geom = rng.choice(unique_geoms)
            chosen = rng.choice([r for r in recs if str(r.get("geom_name", "")) == target_geom])
        chosen = dict(chosen)
        chosen["dataset"] = "prowim"
        geom_cases = _sort_geom_cases([
            _case_summary(r, fold_idx=None, split_label="external_zero_shot", default_ds="prowim")
            for r in recs
            if str(r.get("geom_name", "")) == target_geom
        ])
        return chosen, None, "external_zero_shot", geom_cases

    folds_map = manifest.get("folds") or {}
    if not folds_map:
        raise ValueError(f"Manifest {manifest_path} has no folds")

    cand_folds: list[tuple[int, dict]] = []
    for f_info in folds_map.values():
        f_idx = int(f_info["fold"])
        if fold is not None and f_idx != int(fold):
            continue
        by_ds = f_info.get("by_dataset") or {}
        if ds_low in ("all", "") or int(by_ds.get(ds_low, 0)) > 0:
            cand_folds.append((f_idx, f_info))
    if not cand_folds:
        raise ValueError(f"No fold contains dataset {dataset!r}")

    geom_shards, fold_shards_info, fp_by_shard = st.get_shard_index(
        manifest_key, manifest_sig, cand_folds, fold, ds_low, geom_name or ""
    )

    def _read_shard(sp: Path) -> list[dict]:
        return st.read_shard(sp, fp_by_shard.get(sp))

    def _collect_geom_records(f_idx: int, f_dir: Path, ds_key: str, g_name: str) -> list[dict]:
        paths = geom_shards.get((f_idx, f_dir, ds_key, g_name))
        if not paths:
            # Fallback match if shard index key omitted dataset prefix or differed in dataset label.
            matched_paths: list[Path] = []
            for (fi, fd, gd, gn), ps in geom_shards.items():
                if fi == f_idx and fd == f_dir and gn == g_name and (not ds_key or gd == ds_key or not gd):
                    matched_paths.extend(ps)
            paths = list(dict.fromkeys(matched_paths))
        if not paths:
            for fi, fd, shards in fold_shards_info:
                if fi != f_idx or fd != f_dir:
                    continue
                for sh in shards:
                    sp = fd / str(sh["file"])
                    if not sp.is_file():
                        continue
                    for raw_g in (sh.get("geoms") or []):
                        _, gn = _parse_geom_entry(raw_g, ds_key)
                        if gn == g_name:
                            paths.append(sp)
                            break
        seen_names: set[str] = set()
        out_recs: list[dict] = []
        for sp in dict.fromkeys(paths):
            for r in _read_shard(sp):
                r_ds = str(r.get("dataset", "")).lower()
                if ds_key and r_ds and r_ds != ds_key:
                    continue
                if str(r.get("geom_name", "")) != g_name:
                    continue
                if not _is_usable_rec(r):
                    continue
                cn = str(r.get("case_name", ""))
                if cn in seen_names:
                    continue
                seen_names.add(cn)
                out_recs.append(r)
        return out_recs

    if case_name:
        for f_idx, f_dir, shards in fold_shards_info:
            for sh in shards:
                if case_name not in (sh.get("case_names") or []):
                    continue
                sp = f_dir / str(sh["file"])
                if not sp.is_file():
                    continue
                for r in _read_shard(sp):
                    r_ds = str(r.get("dataset", "")).lower()
                    if ds_low not in ("all", "") and r_ds != ds_low:
                        continue
                    if str(r.get("case_name")) != case_name:
                        continue
                    if not _is_usable_rec(r):
                        raise ValueError(f"Case {case_name!r} exists but is not usable (converged/panel_valid)")
                    target_geom = str(r.get("geom_name", ""))
                    target_ds = r_ds or ds_low
                    geom_recs = _collect_geom_records(f_idx, f_dir, target_ds, target_geom)
                    if not geom_recs:
                        geom_recs = [r]
                    geom_cases = _sort_geom_cases([
                        _case_summary(gr, fold_idx=f_idx, split_label=f"fold_{f_idx}", default_ds=target_ds)
                        for gr in geom_recs
                    ])
                    return r, f_idx, f"fold_{f_idx}", geom_cases
        raise ValueError(f"Could not find case_name={case_name!r} for dataset={dataset!r}")

    cand_geoms = list(geom_shards.keys())
    rng.shuffle(cand_geoms)
    for f_idx, f_dir, ds_key, g_name in cand_geoms:
        geom_recs = _collect_geom_records(f_idx, f_dir, ds_key, g_name)
        if not geom_recs:
            continue
        chosen = rng.choice(geom_recs)
        target_ds = str(chosen.get("dataset", ds_key)).lower()
        geom_cases = _sort_geom_cases([
            _case_summary(gr, fold_idx=f_idx, split_label=f"fold_{f_idx}", default_ds=target_ds)
            for gr in geom_recs
        ])
        return chosen, f_idx, f"fold_{f_idx}", geom_cases

    raise ValueError(f"Could not find any usable case for dataset={dataset!r}, geom_name={geom_name!r}, case_name={case_name!r}")


def _round_list(arr: np.ndarray, digits: int = 5) -> list[float]:
    return [round(float(v), digits) if np.isfinite(v) else 0.0 for v in np.asarray(arr, dtype=np.float64).ravel()]


def _opt_float(val: float | None, digits: int = 6) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _project_points_idw_by_side(
    pts_src: np.ndarray,
    side_src: np.ndarray,
    cp_src: np.ndarray,
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    use_abs_y: bool = False,
    mirror_y_src: bool = False,
    k: int = 4,
) -> np.ndarray:
    """Side-aware 7-point Dunavant quadrature IDW projection onto a closed panel mesh."""
    from scipy.spatial import cKDTree
    from panel.neural.sensors import _DUNAVANT7_BARY, _DUNAVANT7_WEIGHTS

    tris = xyz[faces]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nz = nrm[:, 2]
    q_pts = np.einsum("gb,fbi->fgi", _DUNAVANT7_BARY, tris)  # [F, 7, 3]
    n_f, n_q, _ = q_pts.shape

    if use_abs_y:
        q_flat = np.column_stack([q_pts[:, :, 0].ravel(), np.abs(q_pts[:, :, 1].ravel())])
        s_pts = np.column_stack([pts_src[:, 0], np.abs(pts_src[:, 1])])
        s_side = side_src
        s_cp = cp_src
    else:
        q_flat = q_pts.reshape(-1, 3)
        if mirror_y_src:
            pm = pts_src.copy()
            pm[:, 1] = -pm[:, 1]
            s_pts = np.vstack([pts_src, pm])
            s_side = np.concatenate([side_src, side_src])
            s_cp = np.concatenate([cp_src, cp_src])
        else:
            s_pts = pts_src
            s_side = side_src
            s_cp = cp_src

    q_all = q_flat.reshape(n_f, n_q, -1)
    cp_out = np.zeros(n_f, dtype=np.float64)
    for sign in (1, -1):
        f_mask = (nz >= 0.0) if sign > 0 else (nz < 0.0)
        s_mask = (s_side > 0) if sign > 0 else (s_side < 0)
        if not np.any(f_mask):
            continue
        if not np.any(s_mask):
            s_mask = np.ones(len(s_cp), dtype=bool)
        tree = cKDTree(s_pts[s_mask])
        kk = min(max(1, int(k)), int(s_mask.sum()))
        sub_q = q_all[f_mask].reshape(-1, q_all.shape[-1])
        d, idx = tree.query(sub_q, k=kk)
        if kk == 1:
            d = d[:, None]
            idx = idx[:, None]
        w = 1.0 / np.maximum(d * d, 1e-10)
        vals = s_cp[s_mask][idx]
        cp_q = ((w * vals).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-30)).reshape(-1, n_q)
        cp_out[f_mask] = cp_q @ _DUNAVANT7_WEIGHTS
    return cp_out


def _project_structured_taps_planform(
    y_stations: np.ndarray,
    xi_u: np.ndarray,
    cp_u: np.ndarray,
    xi_l: np.ndarray,
    cp_l: np.ndarray,
    y_plan: np.ndarray,
    x_le_plan: np.ndarray,
    x_te_plan: np.ndarray,
    xyz: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Reconstruct smooth surface Cp on a swept/tapered panel mesh from structured span-station taps.

    Interpolates in normalized planform coordinates ``(y, xi)`` separately on upper (``nz >= 0``)
    and lower (``nz < 0``) skins via 7-point Dunavant quadrature, eliminating Euclidean IDW
    station-striping on swept leading edges.
    """
    from panel.neural.sensors import _DUNAVANT7_BARY, _DUNAVANT7_WEIGHTS

    ys = np.asarray(y_stations, dtype=np.float64)
    ord_s = np.argsort(ys)
    ys = ys[ord_s]
    ns = len(ys)
    xi_grid = np.linspace(0.0, 1.0, 129, dtype=np.float64)

    def _build_table(xi_arr: np.ndarray, cp_arr: np.ndarray) -> np.ndarray:
        tab = np.empty((ns, len(xi_grid)), dtype=np.float64)
        for j, idx_s in enumerate(ord_s):
            xj = np.asarray(xi_arr[idx_s], dtype=np.float64)
            cj = np.asarray(cp_arr[idx_s], dtype=np.float64)
            fin = np.isfinite(xj) & np.isfinite(cj)
            xj, cj = xj[fin], cj[fin]
            if len(xj) == 0:
                tab[j] = 0.0
                continue
            ox = np.argsort(xj)
            xj, cj = xj[ox], cj[ox]
            xu, uidx = np.unique(xj, return_index=True)
            tab[j] = np.interp(xi_grid, xu, cj[uidx])
        return tab

    tab_u = _build_table(xi_u, cp_u)
    tab_l = _build_table(xi_l, cp_l)

    tris = np.asarray(xyz, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    nz = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])[:, 2]
    q_pts = np.einsum("gb,fbi->fgi", _DUNAVANT7_BARY, tris)  # [F, 7, 3]
    yq = np.abs(q_pts[:, :, 1])
    x0q = np.interp(yq, y_plan, x_le_plan)
    cq = np.maximum(np.interp(yq, y_plan, x_te_plan) - x0q, 1e-6)
    xiq = np.clip((q_pts[:, :, 0] - x0q) / cq, 0.0, 1.0)

    def _bilerp(tab: np.ndarray, y_vals: np.ndarray, xi_vals: np.ndarray) -> np.ndarray:
        yc = np.clip(y_vals, float(ys[0]), float(ys[-1]))
        if ns == 1:
            j0 = np.zeros_like(yc, dtype=np.int64)
            j1 = j0
            ty = np.zeros_like(yc)
        else:
            j1 = np.clip(np.searchsorted(ys, yc, side="right"), 1, ns - 1)
            j0 = j1 - 1
            ty = np.clip((yc - ys[j0]) / np.maximum(ys[j1] - ys[j0], 1e-12), 0.0, 1.0)
        xf = np.clip(xi_vals, 0.0, 1.0) * (len(xi_grid) - 1)
        i0 = np.clip(np.floor(xf).astype(np.int64), 0, len(xi_grid) - 2)
        tx = xf - i0
        v0 = (1.0 - tx) * tab[j0, i0] + tx * tab[j0, i0 + 1]
        v1 = (1.0 - tx) * tab[j1, i0] + tx * tab[j1, i0 + 1]
        return (1.0 - ty) * v0 + ty * v1

    cp_out = np.zeros(len(faces), dtype=np.float64)
    m_up = nz >= 0.0
    m_lo = ~m_up
    if np.any(m_up):
        cp_out[m_up] = _bilerp(tab_u, yq[m_up], xiq[m_up]) @ _DUNAVANT7_WEIGHTS
    if np.any(m_lo):
        cp_out[m_lo] = _bilerp(tab_l, yq[m_lo], xiq[m_lo]) @ _DUNAVANT7_WEIGHTS
    return cp_out


def _build_preview_payload(
    *,
    dataset: str,
    geom_name: str,
    case_name: str,
    split_label: str,
    alpha_deg: float,
    mach: float,
    reynolds: float,
    xyz: np.ndarray,
    faces: np.ndarray,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
    cp_proj: np.ndarray | None,
    loads_true: tuple[float | None, float | None, float | None],
    geom_cases: list[dict],
    t0: float,
    export_mode: str = "",
    cf_proj: np.ndarray | None = None,
    include_wake: bool = True,
) -> dict:
    mq = compute_mesh_quality_metrics(xyz, faces)
    has_cp = cp_proj is not None
    cp_list = _round_list(cp_proj, 5) if cp_proj is not None else [0.0] * len(faces)
    cp_true_list = cp_list if has_cp else None
    cl_t, cd_t, cmy_t = loads_true
    wake_overlay = {
        "wake_vertices": [],
        "wake_faces": [],
        "trailing_edges": [],
        "wake_groups": 0,
        "wake_panels": 0,
    }
    if include_wake:
        try:
            from panel.neural import build_panel_mesh
            from tools.web.wake_display import extract_wake_display_overlay

            pm_prev = build_panel_mesh(
                xyz, faces,
                ref_area=float(ref_area),
                ref_chord=float(ref_chord),
                ref_point=tuple(float(v) for v in ref_point),
                symmetry=True,
            )
            wake_overlay = extract_wake_display_overlay(pm_prev, is_fixed=True)
        except Exception:
            pass
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "schema": "dpanel_web_dataset_case_v1",
        "_native": (xyz, faces, cp_proj, cf_proj),
        "elapsed_seconds": elapsed,
        "inference_ms": round(elapsed * 1000.0, 2),
        "case_info": {
            "dataset": str(dataset),
            "geom_name": str(geom_name),
            "case_name": str(case_name),
            "split_label": str(split_label),
            "fold": None,
            "alpha_deg": float(alpha_deg),
            "mach": float(mach),
            "reynolds": float(reynolds),
            "n_vertices": int(len(xyz)),
            "n_faces": int(len(faces)),
            "n_taps": 0,
            "has_surface_cp": bool(has_cp),
            "has_surface_cf": cf_proj is not None,
            "free_wake_status": f"preview_{MESHER}",
            "preview_only": True,
            "half_model": True,
            "mesh_version": MESHER,
            "export_mode": str(export_mode),
            "mesh_quality": mq,
            "wake_groups": int(wake_overlay["wake_groups"]),
            "wake_panels": int(len(wake_overlay["wake_faces"])),
        },
        "geom_cases": geom_cases,
        "model_info": {
            "ckpt_rel": f"{MESHER}（几何半模）",
            "feature_version": f"{MESHER}_preview",
            "backbone": "preview",
            "cv_mode": "preview",
            "cv_fold": None,
            "best_epoch": 0,
            "is_oof": False,
        },
        "mesh": {
            "coordinates": xyz.tolist(),
            "faces": faces.tolist(),
            "wake_vertices": wake_overlay["wake_vertices"],
            "wake_faces": wake_overlay["wake_faces"],
            "trailing_edges": wake_overlay["trailing_edges"],
            "reference_area": float(ref_area),
            "reference_chord": float(ref_chord),
            "reference_point": [float(v) for v in ref_point],
            "mirror": False,
            "half_model": True,
        },
        "fields": {
            "cp": cp_list,
            "cp_rans_head": None,
            "cp_delta_panel": None,
            "cp_delta": None,
            "cp_delta_true": None,
            "cp_delta_err": None,
            "cp_rans_true": cp_true_list,
            "cp_err_head": None,
            "cf_panel": None,
            "cf_head": None,
            "cf_true": _round_list(np.linalg.norm(cf_proj, axis=-1), 6) if cf_proj is not None else None,
            "cf_err_head": None,
            "cf_stream_panel": None,
            "cf_stream_head": None,
            "cf_stream_true": None,
            "cf_stream_err": None,
            "mach_panel": None,
            "mach_head": None,
            "mach_true": None,
            "mach_err": None,
            "cd_dens_panel": None,
            "cd_dens_head": None,
            "cd_dens_true": None,
            "cd_dens_err": None,
            "taps_3d": None,
        },
        "loads": {
            "panel_inviscid": None,
            "panel_baseline": None,
            "rans_head": None,
            "rans_true": {
                "CL": _opt_float(cl_t),
                "CD": _opt_float(cd_t),
                "CM_y": _opt_float(cmy_t),
            },
        },
        "metrics": {
            "cp_rmse_panel": None,
            "cp_rmse_head": None,
            "cp_p95_err": None,
            "cf_rmse_base": None,
            "cf_rmse_head": None,
            "cf_stream_rmse_head": None,
            "mach_rmse_panel": None,
            "mach_rmse_head": None,
            "cd_dens_rmse_panel": None,
            "cd_dens_rmse_head": None,
            "tap_rmse_panel": None,
            "tap_rmse_head": None,
            "sep_area_frac_true": None,
            "sep_area_frac_head": None,
        },
        "guards": {
            "ood_warning": None,
            "shock_onset_warning": None,
            "risk_warning": None,
            "combined_guard_warning": None,
            "confidence": None,
            "max_local_mach": None,
            "pred_cd_err_counts": None,
            "suction_saturation": False,
        },
    }


def _preview_blendednet(
    data_root: Path,
    rng: random.Random,
    *,
    geom_name: str | None,
    case_name: str | None,
    t0: float,
    state: _SamplerState | None = None,
    include_wake: bool = True,
) -> dict:
    from tools.neural.blendednet_io import load_blendednet_cases, read_blendednet_vtk

    st = state if state is not None else _DEFAULT_STATE
    rcfg = load_rans_mesh_smoothing_config()
    bn_ext = data_root / "blendednet" / "extracted"
    dat_sig = tuple(
        (sp, _file_sig(bn_ext / sp / "case_data.dat"))
        for sp in ("train", "test")
        if (bn_ext / sp / "case_data.dat").is_file()
    )
    ck = f"bn:{bn_ext.resolve()}"
    hit = st.preview_cache.get(ck)
    if hit is not None and hit[0] == dat_sig:
        by_geom, by_case = hit[1]
    else:
        cases_by_split = {sp: load_blendednet_cases(bn_ext, sp, only_existing_vtk=True) for sp, _ in dat_sig}
        by_geom = {}
        by_case = {}
        for sp, clist in cases_by_split.items():
            for c in clist:
                by_case[c.case_name] = (sp, c)
                if c.cd > 0.0:
                    by_geom.setdefault((sp, c.geom_name), []).append(c)
        st.preview_cache[ck] = (dat_sig, (by_geom, by_case))

    def _finish(sp: str, gn: str, c_pick) -> dict:
        from panel.universal_mesher import surface_geometry_key

        surf = read_blendednet_vtk(c_pick.vtk_path)
        source_key = surface_geometry_key(surf["points"], surf["faces"])
        xyz, faces = load_dataset_mesh(
            "blendednet",
            f"{sp}_{gn}",
            source_key,
            lambda: mesh_contour_skin(surf["points"], surf["faces"]),
        )
        export_mode = MESHER
        cp_proj, cf_proj = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xyz, faces,
            src_points=surf.get("points"), src_faces=surf.get("faces"),
            src_point_cp=surf.get("cp"), src_point_cf=surf.get("cf"),
            ref_point=(0.0, 0.0, 0.0), preserve_loads=True,
        )
        glist = by_geom.get((sp, gn)) or [c_pick]
        geom_cases = _sort_geom_cases([
            {
                "case_name": str(gc.case_name),
                "geom_name": str(gc.geom_name),
                "dataset": "blendednet",
                "alpha_deg": round(float(gc.alpha_deg), 4),
                "mach": round(float(gc.mach), 4),
                "reynolds": float(gc.reynolds),
                "fold": None,
                "split_label": f"{rcfg.config_version}_{sp}",
            }
            for gc in glist
        ])
        return _build_preview_payload(
            dataset="blendednet",
            cf_proj=cf_proj,
            geom_name=gn,
            case_name=str(c_pick.case_name),
            split_label=f"{rcfg.config_version}_{sp}",
            alpha_deg=float(c_pick.alpha_deg),
            mach=float(c_pick.mach),
            reynolds=float(c_pick.reynolds),
            xyz=xyz,
            faces=faces,
            ref_area=1.0,
            ref_chord=1.0,
            ref_point=(0.0, 0.0, 0.0),
            cp_proj=cp_proj,
            loads_true=(float(c_pick.cl), float(c_pick.cd), float(c_pick.cmy)),
            geom_cases=geom_cases,
            t0=t0, include_wake=include_wake,
            export_mode=export_mode,
        )

    if case_name:
        if case_name not in by_case:
            raise ValueError(f"BlendedNet case not found: {case_name}")
        sp, c_pick = by_case[case_name]
        return _finish(sp, c_pick.geom_name, c_pick)

    if geom_name:
        matches = [(sp, gn) for (sp, gn) in by_geom if gn == geom_name]
        if not matches:
            raise ValueError(f"BlendedNet geometry not found: {geom_name}")
        sp, gn = matches[0]
        c_pick = sorted(by_geom[(sp, gn)], key=lambda c: abs(c.alpha_deg - 6.0))[0]
        return _finish(sp, gn, c_pick)

    cands = list(by_geom.keys())
    rng.shuffle(cands)
    for sp, gn in cands[:20]:
        c_list = by_geom[(sp, gn)]
        c_pick = rng.choice(c_list)
        return _finish(sp, gn, c_pick)
    raise ValueError("No valid BlendedNet v5 preview mesh found")


def _preview_double_delta(
    data_root: Path,
    rng: random.Random,
    *,
    geom_name: str | None,
    case_name: str | None,
    t0: float,
    state: _SamplerState | None = None,
    include_wake: bool = True,
) -> dict:
    from tools.neural.external_adapters import read_su2_surface_vtu

    st = state if state is not None else _DEFAULT_STATE
    rcfg = load_rans_mesh_smoothing_config()
    dd_root = data_root / "double_delta"
    dd_ext = dd_root / "extracted"
    manifest_file = dd_root / "dpanel_ready" / "manifest.json"
    msig = (_file_sig(manifest_file), rcfg.config_version)
    ck = f"dd:{manifest_file.resolve()}"
    hit = st.preview_cache.get(ck)
    if hit is not None and hit[0] == msig:
        by_geom, by_case = hit[1]
    else:
        dd_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        by_geom = {}
        by_case = {}
        for src_sp, sp_data in dd_manifest["splits"].items():
            canon_sp = "test" if src_sp == "holdout" else str(src_sp)
            dedup: dict[str, dict] = {}
            for r in sp_data["records"]:
                if str(r.get("scheme", "JST")).upper() != "JST":
                    continue
                cn_key = str(r["case_name"])
                vtu_parent = Path(str(r["surface_vtu"])).parent.name
                if cn_key not in dedup:
                    dedup[cn_key] = r
                else:
                    prev_parent = Path(str(dedup[cn_key]["surface_vtu"])).parent.name
                    if prev_parent.endswith("AOA2") and not vtu_parent.endswith("AOA2"):
                        dedup[cn_key] = r
            for r in dedup.values():
                raw_gn = str(r["geom_name"])
                full_cn = f"dd_{canon_sp}_{r['case_name']}"
                full_gn = f"dd_{raw_gn}"
                item = dict(r, _full_cn=full_cn, _full_gn=full_gn, _raw_gn=raw_gn, _sp=canon_sp)
                by_geom.setdefault((canon_sp, full_gn), []).append(item)
                by_case[full_cn] = (canon_sp, item)
        st.preview_cache[ck] = (msig, (by_geom, by_case))

    def _finish(sp: str, gn: str, r: dict) -> dict:
        from panel.universal_mesher import surface_geometry_key

        vtu_path = dd_ext / str(r["surface_vtu"])
        surf = read_su2_surface_vtu(vtu_path)
        source_key = surface_geometry_key(surf["points"], surf["faces"])
        xyz, faces = load_dataset_mesh(
            "double_delta",
            f"{sp}_{r['_raw_gn']}",
            source_key,
            lambda: mesh_contour_skin(surf["points"], surf["faces"]),
        )
        ref_pt = tuple(float(v) for v in r["ref_point"])
        cp_proj, cf_proj = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xyz, faces,
            src_points=surf.get("points"), src_faces=surf.get("faces"),
            src_point_cp=surf.get("cp"), src_point_cf=surf.get("cf"),
            ref_point=ref_pt, preserve_loads=True,
        )
        lr = r["loads_rans"]
        glist = by_geom[(sp, gn)]
        geom_cases = _sort_geom_cases([
            {
                "case_name": str(gr["_full_cn"]),
                "geom_name": str(gr["_full_gn"]),
                "dataset": "double_delta",
                "alpha_deg": round(float(gr["alpha_deg"]), 4),
                "mach": round(float(gr["mach"]), 4),
                "reynolds": float(gr["reynolds"]),
                "fold": None,
                "split_label": f"{rcfg.config_version}_{sp}",
            }
            for gr in glist
        ])
        return _build_preview_payload(
            dataset="double_delta",
            cf_proj=cf_proj,
            geom_name=gn,
            case_name=str(r["_full_cn"]),
            split_label=f"{rcfg.config_version}_{sp}",
            alpha_deg=float(r["alpha_deg"]),
            mach=float(r["mach"]),
            reynolds=float(r["reynolds"]),
            xyz=xyz,
            faces=faces,
            ref_area=float(r["ref_area"]),
            ref_chord=float(r["ref_chord"]),
            ref_point=ref_pt,
            cp_proj=cp_proj,
            loads_true=(float(lr["CL"]), float(lr["CD"]), float(lr["CMy"])),
            geom_cases=geom_cases,
            t0=t0, include_wake=include_wake,
            export_mode=f"vtu_{MESHER}",
        )

    if case_name:
        if case_name not in by_case:
            raise ValueError(f"Double-Delta case not found: {case_name}")
        sp, r = by_case[case_name]
        return _finish(sp, r["_full_gn"], r)
    if geom_name:
        matches = [(sp, gn) for (sp, gn) in by_geom if gn == geom_name or gn == f"dd_{geom_name}"]
        if not matches:
            raise ValueError(f"Double-Delta geometry not found: {geom_name}")
        sp, gn = matches[0]
        return _finish(sp, gn, rng.choice(by_geom[(sp, gn)]))
    sp, gn = rng.choice(list(by_geom.keys()))
    return _finish(sp, gn, rng.choice(by_geom[(sp, gn)]))


def _preview_optiwing3d(
    data_root: Path,
    rng: random.Random,
    *,
    geom_name: str | None,
    case_name: str | None,
    t0: float,
    state: _SamplerState | None = None,
    include_wake: bool = True,
) -> dict:
    from panel.neural.guards import DEFAULT_SHOCK_MACH_THRESHOLD
    from tools.neural.external_adapters import (
        ADAPTER_VERSION,
        OPTIWING3D_CAD_HALF_SPAN,
        apply_optiwing3d_te_shifts,
        optiwing3d_geometry,
        optiwing3d_split_npz_path,
        _stable_bytes_hash16,
    )

    st = state if state is not None else _DEFAULT_STATE
    rcfg = load_rans_mesh_smoothing_config()
    ow_root = data_root / "optiwing3d"
    split_files = tuple((sp, optiwing3d_split_npz_path(ow_root, sp)) for sp in ("train", "val", "test"))
    ow_sig = tuple((sp, _file_sig(p)) for sp, p in split_files if p.is_file())
    ck = f"ow3d:{(ow_root / 'dpanel_ready').resolve()}"
    hit = st.preview_cache.get(ck)
    if hit is not None and hit[0] == ow_sig:
        loaded, entries = hit[1]
    else:
        loaded = {}
        entries = []
        for sp, p in split_files:
            if not p.is_file():
                continue
            npz = np.load(p, allow_pickle=True)
            d = {k: np.asarray(npz[k]) for k in (
                "coords", "coef_pressure", "span_stations", "te_shifts", "case_num", "slice_num",
                "mach", "alpha_deg", "reynolds", "cl_val", "cd_val_raw", "max_local_mach",
            )}
            loaded[sp] = d
            for i in range(len(d["case_num"])):
                if float(d["max_local_mach"][i]) >= DEFAULT_SHOCK_MACH_THRESHOLD:
                    continue
                cn_i = int(d["case_num"][i])
                sn_i = int(d["slice_num"][i])
                c_hash = _stable_bytes_hash16(d["coords"][i].astype(np.float32).tobytes(), d["te_shifts"][i].astype(np.float32).tobytes())
                gn = f"ow3d_c{cn_i:04d}_s{sn_i:03d}_{c_hash[:6]}"
                cn = f"ow3d_{sp}_c{cn_i:04d}_s{sn_i:03d}_r{i:04d}"
                entries.append((sp, i, gn, cn, float(d["alpha_deg"][i]), float(d["mach"][i]), float(d["reynolds"][i])))
        st.preview_cache[ck] = (ow_sig, (loaded, entries))

    if not entries:
        raise ValueError("No subsonic OptiWing3D preview cases found")

    if case_name:
        hits = [e for e in entries if e[3] == case_name]
        if not hits:
            raise ValueError(f"OptiWing3D case not found: {case_name}")
        sp, idx, gn, cn, alpha, mach, reyn = hits[0]
    elif geom_name:
        hits = [e for e in entries if e[2] == geom_name]
        if not hits:
            raise ValueError(f"OptiWing3D geometry not found: {geom_name}")
        sp, idx, gn, cn, alpha, mach, reyn = rng.choice(hits)
    else:
        sp, idx, gn, cn, alpha, mach, reyn = rng.choice(entries)

    d = loaded[sp]
    co = d["coords"][idx]
    ys = d["span_stations"][idx]
    te = d["te_shifts"][idx]
    cp_raw = d["coef_pressure"][idx]
    ow_src = _stable_bytes_hash16(
        ADAPTER_VERSION.encode("utf-8"),
        np.asarray(co, dtype="<f8").tobytes(),
        np.asarray(te, dtype="<f8").tobytes(),
        np.asarray(ys, dtype="<f8").tobytes(),
    )
    xyz, faces = load_dataset_mesh(
        "optiwing3d", gn, ow_src, lambda: from_geometry(optiwing3d_geometry(co, ys, te))
    )
    # Project Cp directly from the exact shifted 3D lofted 192-node cross-sections (C0-smooth in y,
    # zero Voronoi station-striping, exact handling of nose wraparound & vertical LE normals).
    co_3d = apply_optiwing3d_te_shifts(co, te)
    ys_f = np.asarray(ys, dtype=np.float64)
    cp_f = np.asarray(cp_raw, dtype=np.float64)
    y_grid = np.concatenate(([0.0], ys_f, [float(OPTIWING3D_CAD_HALF_SPAN)]))
    co_pad = np.concatenate((co_3d[:1], co_3d, co_3d[-1:]), axis=0)
    cp_pad = np.concatenate((cp_f[:1], cp_f, cp_f[-1:]), axis=0)

    tris = xyz[faces]
    f_ctrs = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    f_nrms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)

    # Closed contour segments along the 192-node ADflow loop (CCW: TE->LE upper, LE->TE lower)
    i0 = np.arange(192)
    i1 = (i0 + 1) % 192
    cp_proj = np.zeros(len(faces), dtype=np.float64)
    for fi in range(len(faces)):
        px, py, pz = float(f_ctrs[fi, 0]), float(f_ctrs[fi, 1]), float(f_ctrs[fi, 2])
        fnx, fnz = float(f_nrms[fi, 0]), float(f_nrms[fi, 2])
        j = int(np.searchsorted(y_grid, py, side="right")) - 1
        j = max(0, min(j, len(y_grid) - 2))
        dy = max(float(y_grid[j + 1] - y_grid[j]), 1e-12)
        ty = float(np.clip((py - y_grid[j]) / dy, 0.0, 1.0))
        ring = (1.0 - ty) * co_pad[j] + ty * co_pad[j + 1]
        cpr = (1.0 - ty) * cp_pad[j] + ty * cp_pad[j + 1]
        a = ring[i0]
        b = ring[i1]
        ab = b - a
        seg_len2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
        valid = seg_len2 > 1e-18
        t = np.where(
            valid,
            np.clip(((px - a[:, 0]) * ab[:, 0] + (pz - a[:, 1]) * ab[:, 1]) / np.maximum(seg_len2, 1e-18), 0.0, 1.0),
            0.0,
        )
        qx = a[:, 0] + t * ab[:, 0]
        qz = a[:, 1] + t * ab[:, 1]
        d2 = (px - qx) ** 2 + (pz - qz) ** 2
        # Outward 2D normal for CCW contour (dx, dz) is (+dz, -dx)
        dot_n = ab[:, 1] * fnx - ab[:, 0] * fnz
        cand = valid & (dot_n > 0.0)
        if not np.any(cand):
            cand = valid
        d2_masked = np.where(cand, d2, np.inf)
        best = int(np.argmin(d2_masked))
        cp_proj[fi] = (1.0 - t[best]) * cpr[i0[best]] + t[best] * cpr[i1[best]]
    cl_t = float(d["cl_val"][idx])
    cd_t = float(d["cd_val_raw"][idx]) * 0.01
    same_g = [e for e in entries if e[2] == gn]
    geom_cases = _sort_geom_cases([
        {
            "case_name": e[3],
            "geom_name": e[2],
            "dataset": "optiwing3d",
            "alpha_deg": round(e[4], 4),
            "mach": round(e[5], 4),
            "reynolds": e[6],
            "fold": None,
            "split_label": f"{rcfg.config_version}_{e[0]}",
        }
        for e in same_g
    ])
    return _build_preview_payload(
        dataset="optiwing3d",
        geom_name=gn,
        case_name=cn,
        split_label=f"{rcfg.config_version}_{sp}",
        alpha_deg=alpha,
        mach=mach,
        reynolds=reyn,
        xyz=xyz,
        faces=faces,
        ref_area=5.0,
        ref_chord=1.0,
        ref_point=(0.25, 0.0, 0.0),
        cp_proj=cp_proj,
        loads_true=(cl_t, cd_t, None),
        geom_cases=geom_cases,
        t0=t0, include_wake=include_wake,
        export_mode=f"optiwing3d_{MESHER}",
    )


def _preview_mf_vortexnet(
    data_root: Path,
    rng: random.Random,
    *,
    geom_name: str | None,
    case_name: str | None,
    t0: float,
    state: _SamplerState | None = None,
    include_wake: bool = True,
) -> dict:
    from tools.neural.external_adapters import ADAPTER_VERSION, delta_wing_geometry, _mf_vortexnet_pkl_meta

    st = state if state is not None else _DEFAULT_STATE
    rcfg = load_rans_mesh_smoothing_config()
    mfv_root = data_root / "mf_vortexnet"
    ready_dir = mfv_root / "dpanel_ready"
    manifest_file = ready_dir / "manifest.json"
    msig = (_file_sig(manifest_file),)
    ck = f"mfv:{manifest_file.resolve()}"
    hit = st.preview_cache.get(ck)
    if hit is not None and hit[0] == msig:
        all_geoms, pkl_meta = hit[1]
    else:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        pkl_meta = _mf_vortexnet_pkl_meta(mfv_root)
        all_geoms = []
        for sp in ("train", "val"):
            for entry in manifest["splits"].get(sp, []):
                all_geoms.append((sp, entry))
        st.preview_cache[ck] = (msig, (all_geoms, pkl_meta))

    chosen_sp = chosen_entry = None
    chosen_idx = None
    if case_name:
        for sp, entry in all_geoms:
            gid = str(entry["geom_id"])
            prefix = f"mfv_{sp}_{gid}_c"
            if case_name.startswith(prefix):
                chosen_sp, chosen_entry = sp, entry
                chosen_idx = int(case_name[len(prefix):])
                break
        if chosen_entry is None:
            raise ValueError(f"MF-VortexNet case not found: {case_name}")
    elif geom_name:
        for sp, entry in all_geoms:
            gid = str(entry["geom_id"])
            if geom_name in (gid, f"mfv_{gid}"):
                chosen_sp, chosen_entry = sp, entry
                break
        if chosen_entry is None:
            raise ValueError(f"MF-VortexNet geometry not found: {geom_name}")
    else:
        chosen_sp, chosen_entry = rng.choice(all_geoms)

    gid = str(chosen_entry["geom_id"])
    sw = int(chosen_entry["sweep_deg"])
    naca = str(chosen_entry["naca"])
    gm = pkl_meta[(chosen_sp, gid)]
    d = np.load(ready_dir / str(chosen_entry["file"]), allow_pickle=True)
    xc = np.asarray(d["xc"], dtype=np.float64)
    yc = np.asarray(d["yc"], dtype=np.float64)
    alphas = np.asarray(d["alpha_deg"], dtype=np.float64)
    machs = np.asarray(d["mach"], dtype=np.float64)
    reynolds = np.asarray(d["reynolds"], dtype=np.float64)
    loads_cfd = np.asarray(d["loads_cfd"], dtype=np.float64)
    cp_u = np.asarray(d["cp_upper"], dtype=np.float64)
    cp_l = np.asarray(d["cp_lower"], dtype=np.float64)

    if chosen_idx is None:
        # Prefer moderate/high-alpha vortex cases when sampling if available
        chosen_idx = int(rng.randrange(len(alphas)))
    i = max(0, min(int(chosen_idx), len(alphas) - 1))

    gname = f"mfv_{gid}"
    mv_src = f"{ADAPTER_VERSION}:{sw}:{naca}:{gm['c_root']}:{gm['b_half']}"
    xyz, faces = load_dataset_mesh(
        "mf_vortexnet", gname, mv_src,
        lambda: from_geometry(delta_wing_geometry(sw, naca, gm["c_root"], gm["b_half"])),
    )
    import math
    tan_sw = math.tan(math.radians(float(sw)))
    c_root_m = float(gm["c_root"])
    b_half_m = float(gm["b_half"])
    pos_m = yc > 0.0
    if np.any(pos_m):
        y_pos = yc[pos_m]
        x_pos = xc[pos_m]
        cu_pos = cp_u[i, pos_m]
        cl_pos = cp_l[i, pos_m]
    else:
        y_pos = np.abs(yc)
        x_pos = xc
        cu_pos = cp_u[i]
        cl_pos = cp_l[i]
    y_keys = np.round(y_pos, 6)
    u_keys = np.unique(y_keys)
    y_st_list, xi_list, cpu_list, cpl_list = [], [], [], []
    for yk in u_keys:
        sel = y_keys == yk
        ym_s = float(np.mean(y_pos[sel]))
        ch_s = max(c_root_m - ym_s * tan_sw, 1e-6)
        xi_s = (x_pos[sel] - ym_s * tan_sw) / ch_s
        y_st_list.append(ym_s)
        xi_list.append(xi_s)
        cpu_list.append(cu_pos[sel])
        cpl_list.append(cl_pos[sel])
    cp_proj = _project_structured_taps_planform(
        np.asarray(y_st_list, dtype=np.float64),
        xi_list, cpu_list, xi_list, cpl_list,
        np.array([0.0, b_half_m], dtype=np.float64),
        np.array([0.0, b_half_m * tan_sw], dtype=np.float64),
        np.array([c_root_m, c_root_m], dtype=np.float64),
        xyz, faces,
    )

    cname = f"mfv_{chosen_sp}_{gid}_c{i:03d}"
    geom_cases = _sort_geom_cases([
        {
            "case_name": f"mfv_{chosen_sp}_{gid}_c{j:03d}",
            "geom_name": gname,
            "dataset": "mf_vortexnet",
            "alpha_deg": round(float(alphas[j]), 4),
            "mach": round(float(machs[j]), 4),
            "reynolds": float(reynolds[j]),
            "fold": None,
            "split_label": f"{rcfg.config_version}_{chosen_sp}",
        }
        for j in range(len(alphas))
    ])
    return _build_preview_payload(
        dataset="mf_vortexnet",
        geom_name=gname,
        case_name=cname,
        split_label=f"{rcfg.config_version}_{chosen_sp}",
        alpha_deg=float(alphas[i]),
        mach=float(machs[i]),
        reynolds=float(reynolds[i]),
        xyz=xyz,
        faces=faces,
        ref_area=float(gm["s_full"]),
        ref_chord=float(gm["c_ref"]),
        ref_point=(float(gm["xbar"]), 0.0, 0.0),
        cp_proj=cp_proj,
        loads_true=(float(loads_cfd[i, 0]), float(loads_cfd[i, 1]), float(loads_cfd[i, 2])),
        geom_cases=geom_cases,
        t0=t0, include_wake=include_wake,
        export_mode=f"mf_vortexnet_{MESHER}",
    )


def _preview_prowim(
    data_root: Path,
    rng: random.Random,
    *,
    geom_name: str | None,
    case_name: str | None,
    t0: float,
    state: _SamplerState | None = None,
    include_wake: bool = True,
) -> dict:
    from tools.neural.external_adapters import ADAPTER_VERSION, prowim_wing_geometry

    st = state if state is not None else _DEFAULT_STATE
    rcfg = load_rans_mesh_smoothing_config()
    manifest_file = data_root / "wind_tunnel" / "tud_prowim_camb" / "clean_wing_manifest.json"
    msig = (_file_sig(manifest_file), rcfg.config_version)
    ck = f"prowim:{manifest_file.resolve()}"
    hit = st.preview_cache.get(ck)
    if hit is not None and hit[0] == msig:
        by_geom, by_case = hit[1]
    else:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        by_geom = {}
        by_case = {}
        for _, cfg in sorted(manifest["configs"].items()):
            layout = str(cfg["layout"])
            sp = "train" if layout == "conventional" else "val"
            gn = f"prowim_model2_{layout}"
            for idx, pt in enumerate(cfg["prop_off_polar"]):
                cn = f"prowim_{sp}_{layout}_re{int(cfg['re_d'])//1000}k_p{idx:02d}"
                item = {
                    "case_name": cn,
                    "geom_name": gn,
                    "sp": sp,
                    "chord": float(cfg["chord"]),
                    "semi_span": float(cfg["semi_span"]),
                    "mach": float(cfg["mach_approx"]),
                    "reynolds": float(cfg["re_chord_approx"]),
                    "alpha_deg": float(pt["alpha_deg"]),
                    "CL": float(pt["CL"]),
                    "CD": float(pt["CD"]),
                }
                by_geom.setdefault(gn, []).append(item)
                by_case[cn] = item
        st.preview_cache[ck] = (msig, (by_geom, by_case))

    if case_name:
        if case_name not in by_case:
            raise ValueError(f"PROWIM case not found: {case_name}")
        item = by_case[case_name]
    elif geom_name:
        if geom_name not in by_geom:
            raise ValueError(f"PROWIM geometry not found: {geom_name}")
        item = rng.choice(by_geom[geom_name])
    else:
        gn = rng.choice(sorted(by_geom.keys()))
        item = rng.choice(by_geom[gn])

    gn = item["geom_name"]
    chord = item["chord"]
    semi_span = item["semi_span"]
    xyz, faces = load_dataset_mesh(
        "prowim", gn, f"{ADAPTER_VERSION}:{semi_span}:{chord}",
        lambda: from_geometry(prowim_wing_geometry(semi_span, chord)),
    )
    geom_cases = _sort_geom_cases([
        {
            "case_name": x["case_name"],
            "geom_name": x["geom_name"],
            "dataset": "prowim",
            "alpha_deg": round(x["alpha_deg"], 4),
            "mach": round(x["mach"], 4),
            "reynolds": x["reynolds"],
            "fold": None,
            "split_label": f"{rcfg.config_version}_{x['sp']}",
        }
        for x in by_geom[gn]
    ])
    return _build_preview_payload(
        dataset="prowim",
        geom_name=gn,
        case_name=item["case_name"],
        split_label=f"{rcfg.config_version}_{item['sp']}",
        alpha_deg=item["alpha_deg"],
        mach=item["mach"],
        reynolds=item["reynolds"],
        xyz=xyz,
        faces=faces,
        ref_area=2.0 * semi_span * chord,
        ref_chord=chord,
        ref_point=(0.25 * chord, 0.0, 0.0),
        cp_proj=None,
        loads_true=(item["CL"], item["CD"], None),
        geom_cases=geom_cases,
        t0=t0, include_wake=include_wake,
        export_mode=f"prowim_{MESHER}",
    )


def _run_preview_v4(
    args,
    rng: random.Random,
    repo_root: Path,
    t0: float,
    *,
    state: _SamplerState | None = None,
    include_wake: bool = True,
) -> dict:
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = repo_root / data_root
    ds_low = str(args.dataset).strip().lower()
    gn = args.geom_name.strip() or None
    cn = args.case_name.strip() or None
    if ds_low in ("all", ""):
        probe = cn or gn or ""
        if probe.startswith("dd_"):
            ds_low = "double_delta"
        elif probe.startswith("ow3d_"):
            ds_low = "optiwing3d"
        elif probe.startswith("mfv_"):
            ds_low = "mf_vortexnet"
        elif probe.startswith("prowim_"):
            ds_low = "prowim"
        elif probe.startswith("cocoa_"):
            ds_low = "cocoanet"
        elif probe.startswith("uav_"):
            raise ValueError("Dataset 'uav_aid' has been retired.")
        elif probe:
            ds_low = "blendednet"
        else:
            available = [ds for ds in ("blendednet", "double_delta", "optiwing3d", "mf_vortexnet", "cocoanet")
                         if (data_root / ds).is_dir()]
            if (data_root / "wind_tunnel" / "tud_prowim_camb").is_dir():
                available.append("prowim")
            if not available:
                raise FileNotFoundError("No dataset directories available")
            ds_low = rng.choice(available)

    if ds_low == "cocoanet":
        from tools.neural.raw_dataset_preview import sample
        raw = sample(data_root / ds_low, ds_low, rng, gn, cn, (state or _DEFAULT_STATE).preview_cache)
        return _build_preview_payload(**raw, t0=t0, include_wake=include_wake)
    if ds_low == "blendednet":
        return _preview_blendednet(data_root, rng, geom_name=gn, case_name=cn, t0=t0, state=state, include_wake=include_wake)
    if ds_low == "double_delta":
        return _preview_double_delta(data_root, rng, geom_name=gn, case_name=cn, t0=t0, state=state, include_wake=include_wake)
    if ds_low == "optiwing3d":
        return _preview_optiwing3d(data_root, rng, geom_name=gn, case_name=cn, t0=t0, state=state, include_wake=include_wake)
    if ds_low == "mf_vortexnet":
        return _preview_mf_vortexnet(data_root, rng, geom_name=gn, case_name=cn, t0=t0, state=state, include_wake=include_wake)
    if ds_low == "prowim":
        return _preview_prowim(data_root, rng, geom_name=gn, case_name=cn, t0=t0, state=state, include_wake=include_wake)
    raise ValueError(f"Unsupported dataset for preview_v4: {args.dataset!r}")


def sample_case_payload(
    *,
    dataset: str,
    mode: str = "preview_v4",
    data_root: str = "data",
    manifest: str = str(DEFAULT_MANIFEST),
    models_root: str = str(DEFAULT_MODELS_ROOT),
    surrogate_models_root: str = str(DEFAULT_SURROGATE_MODELS_ROOT),
    ckpt: str = "",
    surrogate_ckpt: str = "",
    fold: int = -1,
    geom_name: str = "",
    case_name: str = "",
    seed: int = -1,
    track: str = "track1",
    state: _SamplerState | None = None,
) -> dict:
    """Execute one sampling request using optional persistent in-process caches."""
    args = argparse.Namespace(
        dataset=str(dataset),
        mode=str(mode),
        data_root=str(data_root),
        manifest=str(manifest),
        models_root=str(models_root),
        surrogate_models_root=str(surrogate_models_root),
        ckpt=str(ckpt),
        surrogate_ckpt=str(surrogate_ckpt),
        fold=int(fold),
        geom_name=str(geom_name),
        case_name=str(case_name),
        seed=int(seed),
    )
    st = state if state is not None else _DEFAULT_STATE
    t0 = time.perf_counter()
    rng = random.SystemRandom() if args.seed < 0 else random.Random(int(args.seed))
    repo_root = Path(__file__).resolve().parents[2]
    eff_track = "track2" if str(track or "track1").strip().lower() == "track2" else "track1"
    if args.mode in ("preview_v4", "preview_v5", "live_fixed"):
        payload = _run_preview_v4(args, rng, repo_root, t0, state=st, include_wake=args.mode != "live_fixed")
        native = payload.pop("_native")
        if args.mode == "live_fixed":
            from tools.neural.live_fixed_preview import evaluate
            return evaluate(payload, native, st, repo_root / args.models_root,
                            repo_root / args.surrogate_models_root, t0, track=eff_track)
        return payload
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    models_root_p = Path(args.models_root)
    if not models_root_p.is_absolute():
        models_root_p = repo_root / models_root_p
    surr_root_p = Path(args.surrogate_models_root)
    if not surr_root_p.is_absolute():
        surr_root_p = repo_root / surr_root_p

    rec, fold_idx, split_label, geom_cases = _pick_case_from_manifest(
        manifest_path,
        args.dataset,
        rng,
        fold=(None if args.fold < 0 else int(args.fold)),
        case_name=(args.case_name.strip() or None),
        geom_name=(args.geom_name.strip() or None),
        state=st,
    )

    manifest_dfp = str(st.load_manifest(manifest_path)[0].get("dataset_fingerprint") or "") or None
    if args.ckpt.strip():
        ckpt_path = Path(args.ckpt)
        is_oof = (fold_idx is not None)
    else:
        ckpt_path, is_oof = _find_latest_rans_checkpoint(
            models_root_p, fold=fold_idx, required_dataset_fingerprint=manifest_dfp
        )

    torch.set_num_threads(2)
    device = _preferred_inference_device()
    ckpt_obj, model = st.load_model(ckpt_path, device)
    req_fv = str(ckpt_obj.get("model_config", {}).get("feature_version", "v5")).lower()

    if not _is_usable_rec(rec):
        raise ValueError("Expected a valid half-model free-filament record")
    ds_item = PrecomputedAeroDataset([rec])[0]
    batch = _move_to_device(_collate_cases([ds_item]), device)
    xyz = rec["xyz"].detach().cpu().numpy().astype(np.float64)
    faces = rec["faces"].detach().cpu().numpy().astype(np.int64)
    ctx = build_case_eval_context(batch, xyz, faces, rec, ckpt_obj)

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        out_exact = model(
            batch["geom"],
            batch["alpha_deg"],
            batch["mach"],
            batch["reynolds"],
            panel_outlet=batch["outlet"],
        )
    exact_ms = (time.perf_counter() - t_inf0) * 1000.0
    exact_bundle = evaluate_hybrid_mode(out_exact, batch, ctx, inference_ms=exact_ms)

    surr_info: dict | None = None
    fast_bundle: dict | None = None
    surr_path, surr_is_oof = find_optional_surrogate_checkpoint(
        surr_root_p,
        fold=fold_idx,
        required_feature_version=req_fv,
        required_dataset_fingerprint=manifest_dfp,
        explicit_ckpt=args.surrogate_ckpt,
    )
    if surr_path is not None:
        try:
            surr_ckpt_obj, surr_model = st.load_surrogate(surr_path, device)
            dual_model = build_dual_hybrid(model, surr_model, surr_ckpt_obj)
            t_fast0 = time.perf_counter()
            with torch.no_grad():
                out_fast = dual_model(
                    batch["geom"],
                    batch["alpha_deg"],
                    batch["mach"],
                    batch["reynolds"],
                    panel_outlet=None,
                )
            fast_ms = (time.perf_counter() - t_fast0) * 1000.0
            fast_bundle = evaluate_hybrid_mode(out_fast, batch, ctx, inference_ms=fast_ms)
            surr_info = checkpoint_info_dict(
                surr_path, surr_ckpt_obj, repo_root=repo_root,
                is_oof=surr_is_oof, fold_idx=fold_idx, inference_ms=fast_ms,
            )
            surr_info["vs_panel"] = evaluate_surrogate_vs_exact(out_fast, out_exact, ctx)
        except Exception as exc:
            surr_info = {"error": f"{type(exc).__name__}: {exc}", "ckpt_rel": str(surr_path)}
            fast_bundle = None

    ds_name = str(rec.get("dataset", args.dataset))
    payload = {
        "schema": "dpanel_web_dataset_case_v2",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "inference_ms": round(exact_ms, 2),
        "case_info": {
            "dataset": ds_name,
            "geom_name": str(rec.get("geom_name", "")),
            "case_name": str(rec.get("case_name", "")),
            "split_label": split_label,
            "fold": fold_idx,
            "alpha_deg": float(rec["alpha_deg"]),
            "mach": float(rec["mach"]),
            "reynolds": float(rec["reynolds"]),
            "n_vertices": int(len(xyz)),
            "n_faces": int(ctx.n_f),
            "n_taps": int(exact_bundle["n_taps"]),
            "has_surface_cp": ctx.has_cp_true,
            "has_surface_cf": ctx.has_cf_true,
            "has_surrogate": fast_bundle is not None,
            "wake_mode": rec.get("wake_mode"),
            "free_wake_status": str(rec.get("free_wake_status", "")),
        },
        "geom_cases": geom_cases,
        "model_info": checkpoint_info_dict(
            ckpt_path, ckpt_obj, repo_root=repo_root,
            is_oof=is_oof, fold_idx=fold_idx, inference_ms=exact_ms,
        ),
        "surrogate_info": surr_info,
        "available_head_inputs": ["exact", "fast"] if fast_bundle is not None else ["exact"],
        "mesh": {
            "coordinates": [[round(float(v), 5) for v in row] for row in xyz],
            "faces": faces.tolist(),
            "reference_area": float(rec.get("ref_area", 1.0)),
            "reference_chord": float(rec.get("ref_chord", 1.0)),
            "reference_point": [float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))],
            "mirror": False,
        },
        # Backward-compatible top-level exact mode outputs.
        "fields": exact_bundle["fields"],
        "loads": exact_bundle["loads"],
        "metrics": exact_bundle["metrics"],
        "guards": exact_bundle["guards"],
        "mode_outputs": {
            "exact": exact_bundle,
            "fast": fast_bundle,
        },
    }
    return payload


def _emit_rpc(obj: dict) -> None:
    sys.stdout.write(_RPC_PREFIX + json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _serve_loop() -> None:
    """Persistent JSON-lines RPC loop keeping shard indices, shards, and models warm."""
    import os

    torch.set_num_threads(2)
    state = _SamplerState()
    _emit_rpc({"ready": True, "pid": os.getpid()})
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception as exc:
            _emit_rpc({"ok": False, "error": f"Invalid JSON request: {exc}"})
            continue
        cmd = str(req.get("cmd") or "sample")
        if cmd == "ping":
            _emit_rpc({"ok": True, "pong": True, "cached_shards": len(state.shard_lru), "cached_models": len(state.model_cache)})
            continue
        if cmd == "shutdown":
            _emit_rpc({"ok": True, "bye": True})
            return
        if cmd != "sample":
            _emit_rpc({"ok": False, "error": f"Unknown cmd: {cmd!r}"})
            continue
        try:
            payload = sample_case_payload(
                dataset=str(req.get("dataset") or ""),
                mode=str(req.get("mode") or "preview_v4"),
                data_root=str(req.get("data_root") or "data"),
                manifest=str(req.get("manifest") or DEFAULT_MANIFEST),
                models_root=str(req.get("models_root") or DEFAULT_MODELS_ROOT),
                surrogate_models_root=str(req.get("surrogate_models_root") or DEFAULT_SURROGATE_MODELS_ROOT),
                ckpt=str(req.get("ckpt") or ""),
                surrogate_ckpt=str(req.get("surrogate_ckpt") or ""),
                fold=(-1 if req.get("fold") is None else int(req["fold"])),
                geom_name=str(req.get("geom_name") or ""),
                case_name=str(req.get("case_name") or ""),
                seed=(-1 if req.get("seed") is None else int(req["seed"])),
                track=str(req.get("track") or "track1"),
                state=state,
            )
            _emit_rpc({"ok": True, "payload": payload})
        except Exception as exc:
            _emit_rpc({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample one dataset case and run latest RANS head on CPU.")
    parser.add_argument("--serve", action="store_true", help="Run as a persistent JSON-lines RPC worker on stdin/stdout")
    parser.add_argument("--dataset", type=str, default="", help="blendednet|double_delta|optiwing3d|mf_vortexnet|cocoanet|prowim|all")
    parser.add_argument("--mode", choices=("preview_v4", "preview_v5", "live_fixed", "full"), default="preview_v4")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    parser.add_argument("--models-root", type=str, default=str(DEFAULT_MODELS_ROOT))
    parser.add_argument("--surrogate-models-root", type=str, default=str(DEFAULT_SURROGATE_MODELS_ROOT))
    parser.add_argument("--ckpt", type=str, default="", help="Optional explicit RANS head checkpoint path")
    parser.add_argument("--surrogate-ckpt", type=str, default="", help="Optional explicit panel surrogate checkpoint path")
    parser.add_argument("--fold", type=int, default=-1, help="Optional fold filter (-1=any)")
    parser.add_argument("--geom-name", type=str, default="", help="Optional exact geometry name")
    parser.add_argument("--case-name", type=str, default="", help="Optional exact case name")
    parser.add_argument("--seed", type=int, default=-1, help="Optional RNG seed (-1=system random)")
    args = parser.parse_args()

    if args.serve:
        _serve_loop()
        return
    if not args.dataset:
        parser.error("--dataset is required unless --serve is set")

    payload = sample_case_payload(
        dataset=args.dataset,
        mode=args.mode,
        data_root=args.data_root,
        manifest=args.manifest,
        models_root=args.models_root,
        surrogate_models_root=args.surrogate_models_root,
        ckpt=args.ckpt,
        surrogate_ckpt=args.surrogate_ckpt,
        fold=args.fold,
        geom_name=args.geom_name,
        case_name=args.case_name,
        seed=args.seed,
    )
    print("__JSON_START__")
    print(json.dumps(payload, separators=(",", ":")))
    print("__JSON_END__")


if __name__ == "__main__":
    main()
