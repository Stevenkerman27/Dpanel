"""Single-case fixed-wake Web comparisons. Never read a precomputed panel field."""
from dataclasses import fields, is_dataclass
import hashlib
import json
import os
import time

import numpy as np
import torch

from panel.neural import (build_panel_mesh, integrate_surface_loads, load_dpanel_solver_config,
                          panel_state_acceptance, solve_exact_panel_outlet)
from panel.skin_mesh import smooth_patches
from tools.neural.dataset_eval_fields import (build_case_eval_context, checkpoint_info_dict,
                                              evaluate_hybrid_mode, round_list)
from tools.web.wake_display import extract_wake_display_overlay


def _preview_device_str() -> str:
    if os.environ.get("DPANEL_FORCE_CPU") != "1" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _move_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device=device)
    if is_dataclass(obj) and not isinstance(obj, type):
        return obj.__class__(**{f.name: _move_to_device(getattr(obj, f.name), device) for f in fields(obj)})
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def _solve(st, xyz, faces, mesh, ci):
    cfg = load_dpanel_solver_config()
    digest = hashlib.sha256()
    for arr in (xyz, faces):
        digest.update(np.ascontiguousarray(arr).tobytes())
    # Track 1 fixed-wake teacher solves at incompressible panel_mach=0.0; true Mach enters F_a.
    panel_mach = 0.0
    key = (digest.digest(), cfg.fingerprint(), mesh["reference_area"], mesh["reference_chord"],
           tuple(mesh["reference_point"]), panel_mach)
    # Bound memory to one geometry factorization per persistent CPU worker.
    if getattr(st, "polar_key", None) != key:
        st.polar = None
        st.polar_key = None
        st.solved = {}
        _, labels = smooth_patches(xyz, faces)
        model = build_panel_mesh(xyz, faces, ref_area=key[2], ref_chord=key[3],
                                 ref_point=key[4], component_id=labels, solver_config=cfg)
        if not model.half_model or not model.groups:
            raise ValueError("未识别到有效半模升力面")
        st.polar = (model, {})
        st.polar_key = key
    a = ci["alpha_deg"]
    if a in st.solved:
        ci["panel_mach"] = panel_mach
        return st.solved[a], True
    model, operators = st.polar
    device = _preview_device_str()
    ci["solve_device"] = device
    ci["panel_mach"] = panel_mach
    final_model, state, geom, outlet = solve_exact_panel_outlet(
        model, a, mach=panel_mach, wake_mode="fixed", operator_cache=operators,
        compact_fixed_tail=True,
        solver_config=cfg, dtype=torch.float32, assembly_device=device, solve_device=device)
    ok, status, _ = panel_state_acceptance(state, "fixed")
    if not ok:
        raise ValueError(status)
    loads = dict(CL=float(state["CL"]), CD=float(state["CD_pressure"]), CM_y=float(state["CM_y"]))
    overlay = extract_wake_display_overlay(final_model, is_fixed=True)
    result = (geom, outlet, loads, state.get("CDi"), overlay)
    if len(st.solved) >= 12:
        st.solved.pop(next(iter(st.solved)))
    st.solved[a] = result
    return result, False


def _model(st, root, kind, device: torch.device):
    key = "correction_head" if kind == "head" else "panel_surrogate"
    loader = st.load_model if kind == "head" else st.load_surrogate
    candidates = sorted((p for p in root.rglob("best.pt")
                         if not any(x in str(p.relative_to(root)).lower() for x in ("smoke", "sanity"))),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)
    error = "没有兼容的固定尾迹权重"
    for path in candidates:
        sig = (path.stat().st_mtime_ns, path.stat().st_size)
        name = "fixed:" + str(path)
        hit = st.preview_cache.get(name)
        try:
            if not hit or hit[0] != sig:
                ck = torch.load(path, map_location="cpu", weights_only=True)
                compatible = ck.get("wake_mode") == "fixed" and key in ck
                st.preview_cache[name] = (sig, compatible)
            if not st.preview_cache[name][1]:
                continue
            ck, model = loader(path, device)
            if ck.get("wake_mode") != "fixed":
                continue
            info = checkpoint_info_dict(path, ck, repo_root=root.parent.parent, is_oof=False, fold_idx=None)
            return model, ck, info
        except Exception as exc:
            error = f"{path.parent.name}: {exc}"
    return None, {}, {"error": error}


def _predict(payload, native, st, heads, proxies, geom, outlet):
    ci = payload["case_info"]
    xyz, faces, cp, cf = native
    dev_t = torch.device(_preview_device_str())
    alpha, mach, re = [torch.tensor([ci[k]], dtype=torch.float32, device=dev_t) for k in ("alpha_deg", "mach", "reynolds")]
    true = payload["loads"]["rans_true"]
    values = [true[k] for k in ("CL", "CD", "CM_y")]
    targets = dict(has_surface_cp=torch.tensor([cp is not None], device=dev_t),
                   has_surface_cf=torch.tensor([cf is not None], device=dev_t),
                   tap_mask=torch.zeros((1, 0), dtype=torch.bool, device=dev_t),
                   integral_mask=torch.tensor([[v is not None for v in values]], device=dev_t),
                   integral_loads=torch.tensor([[v or 0. for v in values]], device=dev_t))
    for k, v in (("surface_cp", cp), ("surface_cf", cf)):
        if v is not None:
            targets[k] = torch.as_tensor(v, dtype=torch.float32, device=dev_t)[None]
    geom_d = _move_to_device(geom, dev_t)
    outlet_d = _move_to_device(outlet, dev_t)
    batch = dict(geom=geom_d, alpha_deg=alpha, mach=mach, reynolds=re, targets=targets)
    model, ck, info = _model(st, heads, "head", dev_t)
    proxy, sc, si = _model(st, proxies, "surrogate", dev_t)
    payload.update(model_info=info, surrogate_info=si)
    ctx = build_case_eval_context(batch, xyz, faces, ci, ck)

    def corrected(panel):
        start = time.perf_counter()
        out = model(geom_d, alpha, mach, re, panel_outlet=panel)
        bundle = evaluate_hybrid_mode(out, batch, ctx, inference_ms=(time.perf_counter()-start)*1000)
        json.dumps(bundle, allow_nan=False)
        return bundle

    if model is not None:
        try:
            bundle = corrected(outlet_d)
            bundle["loads"]["panel_inviscid"] = payload["loads"]["panel_inviscid"]
            payload.update(bundle)
            payload["available_head_inputs"].append("exact")
        except Exception as exc:
            info["error"] = str(exc)
    if proxy is None:
        return
    try:
        use_incomp_proxy = bool(
            sc.get("model_config", {}).get("incompressible_prior")
            or sc.get("fixed_teacher_field_policy") == "incompressible_prior_v2"
        )
        proxy_mach = torch.zeros_like(mach) if use_incomp_proxy else mach
        pred = proxy(geom_d, alpha, proxy_mach)
        if not torch.isfinite(pred.cp).all():
            raise ValueError("代理压力非有限")
        loads = integrate_surface_loads(pred.cp, torch.zeros_like(pred.u_e), geom_d, alpha)
        fast = dict(fields={"cp": round_list(pred.cp[0].detach().cpu().numpy(), 5)},
                    loads={"panel_inviscid": {k: float(loads[k][0]) for k in ("CL", "CD", "CM_y")}})
        payload["mode_outputs"]["fast"] = fast
        ci["has_surrogate"] = True
    except Exception as exc:
        si["error"] = str(exc)
        return
    if not payload["available_head_inputs"]:
        return
    if (si["feature_version"] != info["feature_version"] or
            any(sc.get(k) != ck.get(k) for k in ("dataset_fingerprint", "split_hash", "cv_fold"))):
        si["pair_error"] = "代理与修正头的特征或训练分折不一致"
        return
    try:
        fast_bundle = corrected(pred)
        wa = geom_d.areas[0].detach().cpu().numpy().astype(np.float64)
        wa_n = wa / max(float(wa.sum()), 1e-12)
        cp_ex = outlet_d.cp[0].detach().cpu().numpy().astype(np.float64)
        cp_fa = pred.cp[0].detach().cpu().numpy().astype(np.float64)
        rmse_vs_p = float(np.sqrt(np.sum(wa_n * (cp_fa - cp_ex) ** 2)))
        swap_dcd = None
        ex_cd = (payload.get("loads") or {}).get("rans_head", {}).get("CD")
        fa_cd = (fast_bundle.get("loads") or {}).get("rans_head", {}).get("CD")
        if ex_cd is not None and fa_cd is not None:
            swap_dcd = round((float(fa_cd) - float(ex_cd)) * 1e4, 2)
        si["vs_panel"] = {
            "cp_rmse_vs_panel": round(rmse_vs_p, 4),
            "swap_CD_counts_delta": swap_dcd,
        }
        payload["mode_outputs"]["fast"] = fast_bundle
        payload["available_head_inputs"].append("fast")
    except Exception as exc:
        si["pair_error"] = str(exc)


def _solve_free_w1_strands(st, xyz, faces, mesh, ci):
    cfg = load_dpanel_solver_config()
    digest = hashlib.sha256()
    for arr in (xyz, faces):
        digest.update(np.ascontiguousarray(arr).tobytes())
    key = (digest.digest(), cfg.fingerprint(), mesh["reference_area"], mesh["reference_chord"],
           tuple(mesh["reference_point"]), 0.0)
    if getattr(st, "polar_key", None) == key and getattr(st, "polar", None) is not None:
        model = st.polar[0]
    else:
        _, labels = smooth_patches(xyz, faces)
        model = build_panel_mesh(
            xyz, faces,
            ref_area=mesh["reference_area"],
            ref_chord=mesh["reference_chord"],
            ref_point=tuple(mesh["reference_point"]),
            component_id=labels,
            solver_config=cfg,
        )
        if not model.half_model or not model.groups:
            raise ValueError("未识别到有效半模升力面")
        st.polar = (model, {})
        st.polar_key = key
        st.solved = {}
    a = float(ci["alpha_deg"])
    device = _preview_device_str()
    ci["solve_device"] = device
    ci["panel_mach"] = 0.0
    final_model, state, geom, outlet = solve_exact_panel_outlet(
        model, a, mach=0.0, wake_mode="free_filament", near_wake_mode="w1_strands",
        compute_l2_diagnostics=False,
        solver_config=cfg, dtype=torch.float32, assembly_device=device, solve_device=device,
    )
    ok, status, _ = panel_state_acceptance(state, "free_filament")
    overlay = extract_wake_display_overlay(final_model, is_fixed=False)
    return geom, outlet, state, ok, status, overlay


@torch.no_grad()
def evaluate(payload, native, st, heads, proxies, t0, *, track: str = "track1"):
    from tools.web.solve_runner import _format_group_rows, _format_history_row

    ci = payload["case_info"]
    xyz, faces, cp, cf = native
    eff_track = "track2" if str(track or "track1").strip().lower() == "track2" else "track1"
    payload["active_track"] = eff_track
    payload["available_tracks"] = ["track1", "track2"]
    ci["interpolated_cp"] = ci["dataset"] in ("optiwing3d", "mf_vortexnet")
    ci.update(preview_only=False, live_fixed=(eff_track == "track1"),
              wake_mode=("free_filament" if eff_track == "track2" else "fixed"),
              has_surface_cf=cf is not None,
              free_wake_status="not_solved", has_surrogate=False, cache_hit=False)
    payload.update(model_info={}, surrogate_info={}, available_head_inputs=[], mode_outputs={})
    payload["loads"] = dict(panel_inviscid=None, panel_baseline=None, rans_head=None,
                            rans_true=payload["loads"]["rans_true"])
    payload["fields"]["cp"] = None
    if cf is not None:
        payload["fields"]["cf_true"] = round_list(np.linalg.norm(cf, axis=-1), 6)
    if eff_track == "track2":
        try:
            geom, outlet, state, ok, status, overlay = _solve_free_w1_strands(st, xyz, faces, payload["mesh"], ci)
        except Exception as exc:
            ci["solve_error"] = str(exc)
        else:
            payload["mesh"]["wake_vertices"] = overlay["wake_vertices"]
            payload["mesh"]["wake_faces"] = overlay["wake_faces"]
            payload["mesh"]["wake_strands"] = overlay.get("wake_strands") or []
            payload["mesh"]["soft_wake"] = overlay.get("soft_wake") or []
            payload["mesh"]["trailing_edges"] = overlay["trailing_edges"]
            cp_arr = outlet.cp[0].detach().cpu().numpy()
            ci.update(
                free_wake_status=str(status),
                converged=bool(ok),
                near_wake_mode="w1_strands",
                wake_groups=int(overlay["wake_groups"]),
                wake_panels=int(len(overlay["wake_faces"])),
                wake_strands_count=int(len(overlay.get("wake_strands") or [])),
            )
            payload["fields"]["cp"] = round_list(cp_arr, 5)
            payload["loads"]["panel_inviscid"] = dict(
                CL=float(state["CL"]),
                CD=float(state.get("CD_pressure", 0.0)),
                CM_y=float(state.get("CM_y", 0.0)),
            )
            payload["converged"] = bool(ok)
            payload["status"] = str(status)
            payload["iterations"] = int(state.get("free_wake_iterations", 0))
            payload["history"] = [_format_history_row(r) for r in (state.get("history") or [])]
            payload["group_rows"] = _format_group_rows(state)
            payload["balance_diagnostics"] = state.get("balance_diagnostics")
            payload["physical_equilibrium"] = state.get("physical_equilibrium")
            if cp is not None:
                payload["metrics"]["cp_rmse_panel"] = float(np.sqrt(np.average(
                    (cp_arr - cp) ** 2, weights=geom.areas[0].detach().cpu().numpy())))
        payload["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        return payload

    try:
        (geom, outlet, loads, cdi, overlay), cached = _solve(st, xyz, faces, payload["mesh"], ci)
    except Exception as exc:
        ci["solve_error"] = str(exc)
    else:
        payload["mesh"]["wake_vertices"] = overlay["wake_vertices"]
        payload["mesh"]["wake_faces"] = overlay["wake_faces"]
        payload["mesh"]["wake_strands"] = overlay.get("wake_strands") or []
        payload["mesh"]["soft_wake"] = overlay.get("soft_wake") or []
        payload["mesh"]["trailing_edges"] = overlay["trailing_edges"]
        ci.update(
            free_wake_status="fixed_completed",
            cache_hit=cached,
            CDi=cdi,
            wake_groups=int(overlay["wake_groups"]),
            wake_panels=int(len(overlay["wake_faces"])),
        )
        payload["fields"]["cp"] = round_list(outlet.cp[0].detach().cpu().numpy(), 5)
        payload["loads"]["panel_inviscid"] = loads
        if cp is not None:
            payload["metrics"]["cp_rmse_panel"] = float(np.sqrt(np.average(
                (outlet.cp[0].detach().cpu().numpy()-cp)**2, weights=geom.areas[0].detach().cpu().numpy())))
        try:
            _predict(payload, native, st, heads, proxies, geom, outlet)
        except Exception as exc:
            payload["model_info"]["error"] = str(exc)
    payload["elapsed_seconds"] = round(time.perf_counter()-t0, 3)
    return payload
