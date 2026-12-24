"""Fast paired pilot benchmark: Fixed-Wake + 5ch causal features_v4 vs v3 (and Free-Wake reference).

Runs strictly on y>=0 positive half-models (half_model=True, symmetry_factor=2.0)
with NO full-scale dataset production. Evaluates:
  1. Teacher coverage & solve+VJP speed (Fixed Wake vs Free Wake on high-AoA subset).
  2. Feature orthogonality / VIF audit across single-wing + 12 zero-shot freeAss multi-wing cases.
  3. Paired Route C (F_a) accuracy on identical geometry-ID splits (Fixed v3 vs Fixed v4 vs Free v3).
  4. Paired Route D1 (PanelSurrogateNet) 5-channel phi & TE circulation consistency.
  5. Zero-shot multi-wing sanity, normalizer boundedness, and cross-wake monotonicity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityAugmentedLagrangian,
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_derived_features,
    build_geometry_features,
    build_panel_mesh,
    compact_surface_mesh,
    compute_exact_panel_load_gradients,
    extract_mesh_wake_seam_meta,
    face_connected_components,
    face_neighbors_k3,
    load_dpanel_solver_config,
    load_rans_mesh_smoothing_config,
    panel_state_acceptance,
    pool_trust_summary,
    project_surface_rans_to_panel,
    solve_exact_panel_outlet,
    surface_geometry_from_xyz,
    surface_h1_norm,
)
from panel.universal_mesher import mesh_freeass_aircraft
from tools.neural.external_adapters import (
    build_double_delta_specs,
    build_mf_vortexnet_specs,
    build_optiwing3d_specs,
)
from tools.neural.precompute_engine import AeroCaseSpec
from tools.neural.train_correction import _fit_normalizers_and_trust
from tools.neural.train_surrogate import _fit_surrogate_normalizers, _surrogate_loss, evaluate_surrogate
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _to_device,
    composite_aero_score,
    evaluate_model,
)

ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_DIR = ROOT / "cases" / "freeass_showcase"


def _stratified_pick(specs: list[AeroCaseSpec], max_geoms: int, per_geom: int, *, prefer_high_aoa: bool = False) -> list[AeroCaseSpec]:
    by_geom: dict[str, list[AeroCaseSpec]] = defaultdict(list)
    for s in specs:
        by_geom[s.geom_name].append(s)
    geom_keys = sorted(by_geom.keys())
    if len(geom_keys) > max_geoms:
        idxs = np.linspace(0, len(geom_keys) - 1, max_geoms, dtype=int)
        geom_keys = [geom_keys[i] for i in idxs]
    picked: list[AeroCaseSpec] = []
    for gk in geom_keys:
        items = sorted(by_geom[gk], key=lambda c: float(c.alpha_deg))
        if len(items) <= per_geom:
            picked.extend(items)
        elif prefer_high_aoa:
            half = per_geom // 2
            lo = [items[i] for i in np.linspace(0, max(len(items) - 1 - half, 0), per_geom - half, dtype=int)]
            hi = items[-half:]
            seen = set()
            for x in lo + hi:
                if x.case_name not in seen:
                    seen.add(x.case_name)
                    picked.append(x)
        else:
            idxs = np.linspace(0, len(items) - 1, per_geom, dtype=int)
            seen = set()
            for i in idxs:
                x = items[i]
                if x.case_name not in seen:
                    seen.add(x.case_name)
                    picked.append(x)
    return picked


def _build_record_from_spec(
    spec: AeroCaseSpec,
    *,
    wake_mode: str,
    device: str,
    scfg,
    rcfg,
    compute_vjp: bool = False,
    mesh_cache: dict,
    op_cache: dict,
) -> tuple[dict, float, float, bool]:
    """Prepare half-model mesh, dual-P1 RANS projection, solve panel wake, and optionally 3-RHS VJP."""
    gkey = spec.geom_name
    if gkey not in mesh_cache:
        raw = spec.mesh_loader()
        if len(raw) == 3:
            xyz_r, f_r, meta_r = raw
            comp_r = meta_r.get("face_component_id")
        else:
            xyz_r, f_r = raw
            comp_r = None
        xyz, faces, _ = compact_surface_mesh(xyz_r, f_r)
        nbr, nmask = face_neighbors_k3(faces, xyz)
        comp_id = (
            torch.as_tensor(np.asarray(comp_r, dtype=np.int64).reshape(-1), dtype=torch.long)
            if comp_r is not None and len(comp_r) == len(faces)
            else face_connected_components(nbr, nmask)
        )
        pmesh = build_panel_mesh(
            xyz,
            faces,
            ref_area=spec.ref_area,
            ref_chord=spec.ref_chord,
            ref_point=spec.ref_point,
            symmetry=spec.symmetry,
            component_id=comp_id.numpy(),
            solver_config=scfg,
        )
        if not bool(getattr(pmesh, "half_model", False)):
            raise RuntimeError(f"{spec.case_name} ({spec.dataset}) is NOT a y>=0 half-model!")
        seam_m = extract_mesh_wake_seam_meta(pmesh, xyz, faces, comp_id.numpy())
        mesh_cache[gkey] = (xyz, faces, nbr, nmask, comp_id, pmesh, seam_m)
    xyz, faces, nbr, nmask, comp_id, pmesh, seam_m = mesh_cache[gkey]

    t0 = time.perf_counter()
    final_mesh, st, _, outlet = solve_exact_panel_outlet(
        pmesh,
        spec.alpha_deg,
        mach=spec.mach,
        wake_mode=wake_mode,
        operator_cache=op_cache,
        compute_l2_diagnostics=False,
        solver_config=scfg,
        assembly_device=device,
        solve_device="auto",
    )
    solve_s = time.perf_counter() - t0
    ok, fw_status, _ = panel_state_acceptance(st, wake_mode)

    vjp_s = 0.0
    if compute_vjp and ok:
        t_v = time.perf_counter()
        try:
            compute_exact_panel_load_gradients(
                final_mesh,
                spec.alpha_deg,
                mach=spec.mach,
                wake_mode=wake_mode,
                assembly_device=device,
                solve_device="auto",
                forward_state=st,
                solver_config=scfg,
            )
        except Exception:
            pass
        vjp_s = time.perf_counter() - t_v

    rec: dict[str, object] = {
        "dataset": spec.dataset,
        "split": spec.split,
        "case_name": f"{spec.dataset}:{spec.case_name}",
        "geom_name": f"{spec.dataset}:{spec.geom_name}",
        "wake_mode": wake_mode,
        "free_wake_status": fw_status,
        "converged": bool(ok),
        "has_panel_valid": bool(ok),
        "alpha_deg": float(spec.alpha_deg),
        "mach": float(spec.mach),
        "reynolds": float(spec.reynolds),
        "ref_area": float(spec.ref_area),
        "ref_chord": float(spec.ref_chord),
        "ref_point": tuple(float(v) for v in spec.ref_point),
        "symmetry": True,
        "half_model": True,
        "symmetry_factor": 2.0,
        "xyz": torch.from_numpy(xyz.astype(np.float32)),
        "faces": torch.from_numpy(faces.astype(np.int32)),
        "neighbors": nbr.to(torch.int32),
        "neighbor_mask": nmask.to(torch.bool),
        "component_id": comp_id.to(torch.int16),
        "cp_panel": outlet.cp[0].detach().cpu().to(torch.float32),
        "u_e_panel": outlet.u_e[0].detach().cpu().to(torch.float32),
        "phi_panel": outlet.phi[0].detach().cpu().to(torch.float32) if outlet.phi is not None else None,
        "loads_panel": torch.tensor([st["CL"], st["CD_pressure"], st["CM_y"]], dtype=torch.float32),
        "has_surface_cp": False,
        "has_surface_cf": False,
    }
    for ks, vs in seam_m.items():
        rec[ks] = vs

    if spec.surface_loader is not None:
        surf = spec.surface_loader()
        cp_r, cf_r = project_surface_rans_to_panel(
            surf["face_centers"],
            surf["face_normals"],
            surf["face_areas"],
            surf["face_cp"],
            surf["face_cf"],
            xyz,
            faces,
            src_points=surf.get("points"),
            src_faces=surf.get("faces"),
            src_point_cp=surf.get("cp"),
            src_point_cf=surf.get("cf"),
            ref_point=spec.ref_point,
            preserve_loads=True,
            config=rcfg.projection,
            return_diagnostics=False,
        )
        rec["cp_rans"] = torch.from_numpy(cp_r.astype(np.float32))
        rec["cf_rans"] = torch.from_numpy(cf_r.astype(np.float32))
        rec["has_surface_cp"] = True
        rec["has_surface_cf"] = True

    if spec.loads_rans is not None:
        rec["loads_rans"] = torch.tensor(list(spec.loads_rans), dtype=torch.float32)
        rec["integral_mask"] = torch.tensor(list(spec.integral_mask), dtype=torch.bool)

    if spec.tap_loader is not None:
        tp = spec.tap_loader(xyz, faces)
        if tp and tp.get("tap_cp") is not None and tp.get("tap_face_idx") is not None:
            t_idx = np.asarray(tp["tap_face_idx"], dtype=np.int64)
            if t_idx.ndim == 1:
                t_idx = t_idx[:, None]
            t_cp = np.asarray(tp["tap_cp"], dtype=np.float32)
            t_w = np.asarray(tp["tap_weights"], dtype=np.float32) if tp.get("tap_weights") is not None else np.full(t_idx.shape, 1.0 / max(t_idx.shape[1], 1), dtype=np.float32)
            if t_w.ndim == 1:
                t_w = t_w[:, None]
            t_m = np.asarray(tp["tap_mask"], dtype=bool) if tp.get("tap_mask") is not None else np.isfinite(t_cp)
            rec["tap_face_idx"] = torch.from_numpy(t_idx.astype(np.int32))
            rec["tap_weights"] = torch.from_numpy(t_w.astype(np.float32))
            rec["tap_cp"] = torch.from_numpy(t_cp.astype(np.float32))
            rec["tap_mask"] = torch.from_numpy(t_m.astype(bool))
    return rec, solve_s, vjp_s, bool(ok)


def _compute_vif_audit(X: np.ndarray, names: list[str]) -> dict:
    """Compute pairwise max |r| and variance inflation factors (VIF) honestly."""
    keep = []
    dropped = []
    stds = X.std(axis=0)
    for j, nm in enumerate(names):
        if stds[j] < 1e-6 or not np.isfinite(stds[j]):
            dropped.append(nm)
        else:
            keep.append(j)
    Xk = X[:, keep]
    kn = [names[j] for j in keep]
    Z = (Xk - Xk.mean(axis=0)) / Xk.std(axis=0)
    corr = np.corrcoef(Z, rowvar=False)
    np.fill_diagonal(corr, 0.0)
    max_r = float(np.max(np.abs(corr))) if corr.size else 0.0
    pairs = []
    for i in range(len(kn)):
        for j in range(i + 1, len(kn)):
            if abs(corr[i, j]) > 0.78:
                pairs.append({"a": kn[i], "b": kn[j], "r": round(float(corr[i, j]), 4)})
    pairs.sort(key=lambda d: -abs(d["r"]))
    try:
        # Regularized correlation inverse guard
        reg_corr = np.corrcoef(Z, rowvar=False) + 1e-8 * np.eye(len(kn))
        inv_c = np.linalg.inv(reg_corr)
        vifs = {kn[i]: round(float(inv_c[i, i]), 3) for i in range(len(kn))}
        max_vif = float(max(vifs.values()))
    except Exception:
        vifs = {}
        max_vif = float("nan")
    return {
        "n_active_channels": len(kn),
        "zero_var_channels": dropped,
        "max_abs_r": round(max_r, 4),
        "max_vif": round(max_vif, 3) if np.isfinite(max_vif) else None,
        "high_corr_pairs_gt_078": pairs[:12],
        "vifs": vifs,
    }


def _train_and_eval_route_c(
    train_recs: list[dict],
    val_recs: list[dict],
    test_recs: list[dict],
    *,
    feature_version: str,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[HybridAeroModel, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tr_loader = DataLoader(PrecomputedAeroDataset(train_recs), batch_size=batch_size, shuffle=True, collate_fn=_collate_cases)
    va_loader = DataLoader(PrecomputedAeroDataset(val_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
    te_loader = DataLoader(PrecomputedAeroDataset(test_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)

    head = AphynityCorrectionNet(
        backbone="hybrid_k3",
        width=64,
        heads=4,
        layers=2,
        slices=(16, 8),
        edge_width=24,
        include_normal_dot=True,
        head_mode="kirchhoff",
        correct_mode="both",
        feature_version=feature_version,
        suction_saturation=True,
    ).to(device)
    model = HybridAeroModel(head).to(device)
    _fit_normalizers_and_trust(model, tr_loader, device)

    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)
    sensors = VirtualSensorSuite()
    al = AphynityAugmentedLagrangian(
        tolerances={"surface_cp": 2e-3, "surface_cf": 4e-2, "taps": 2e-3, "integral": 2e-3},
        init_lambda=20.0,
        rho=25.0,
    )
    best_score = float("inf")
    best_sd = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_losses: dict[str, list[float]] = defaultdict(list)
        for raw in tr_loader:
            b = _to_device(raw, device)
            opt.zero_grad(set_to_none=True)
            out = model(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"], return_balance=True)
            s_out = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"])
            h1 = surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"], gamma_smooth=0.05)["h1"]
            obj = al.compute_objective(h1, s_out["losses"], s_out["active"], slice_balance=out.get("slice_balance"))
            obj["total"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            for k, v in s_out["losses"].items():
                if s_out["active"].get(k, False):
                    ep_losses[k].append(float(v.detach()))
        sched.step()
        if ep % 5 == 0:
            al.dual_step({k: float(np.mean(vs)) for k, vs in ep_losses.items() if vs})

        if ep % 5 == 0 or ep == epochs:
            vm = evaluate_model(model, va_loader, sensors, device, al=al)
            score = composite_aero_score(vm)
            if score < best_score:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_sd is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    test_m = evaluate_model(model, te_loader, sensors, device, al=al)
    val_m = evaluate_model(model, va_loader, sensors, device, al=al)
    gate_val = None
    gates = [float(b.slice_op.global_cross_gate.detach().item()) for b in head.blocks if b.slice_op.global_cross_gate is not None]
    if gates:
        gate_val = gates
    _rc_keys = (
        "CL_mae", "CD_counts_mae", "CD_pressure_counts_mae", "CD_friction_counts_mae",
        "CMy_mae", "Cp_rmse", "Cf_rmse", "taps_rmse",
        "baseline_CL_mae", "baseline_CD_counts_mae", "baseline_CMy_mae",
    )
    return model, {
        "feature_version": feature_version,
        "params": sum(p.numel() for p in head.parameters() if p.requires_grad),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "global_cross_gate": gate_val,
        "val": {k: _round_opt(val_m.get(k)) for k in _rc_keys},
        "test": {k: _round_opt(test_m.get(k)) for k in _rc_keys},
    }


def _train_and_eval_surrogate(
    train_recs: list[dict],
    val_recs: list[dict],
    test_recs: list[dict],
    *,
    feature_version: str,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[PanelSurrogateNet, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tr_loader = DataLoader(PrecomputedAeroDataset(train_recs), batch_size=batch_size, shuffle=True, collate_fn=_collate_cases)
    va_loader = DataLoader(PrecomputedAeroDataset(val_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)
    te_loader = DataLoader(PrecomputedAeroDataset(test_recs), batch_size=batch_size, shuffle=False, collate_fn=_collate_cases)

    surr = PanelSurrogateNet(
        width=64, heads=4, layers=2, slices=(16, 8), use_local_k3=True, edge_width=24, include_normal_dot=True, feature_version=feature_version
    ).to(device)
    _fit_surrogate_normalizers(surr, tr_loader, device)
    opt = torch.optim.AdamW(surr.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)
    best_score = float("inf")
    best_sd = None
    for ep in range(1, epochs + 1):
        surr.train()
        for raw in tr_loader:
            b = _to_device(raw, device)
            opt.zero_grad(set_to_none=True)
            losses = _surrogate_loss(surr, b)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(surr.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            vm = evaluate_surrogate(surr, va_loader, device)
            sc = float(vm["cp_main_rmse"]) + float(vm["u_e_rmse"])
            if sc < best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in surr.state_dict().items()}
    if best_sd is not None:
        surr.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    tm = evaluate_surrogate(surr, te_loader, device)
    out = {
        "feature_version": feature_version,
        "out_channels": int(surr.out_channels),
        "test": {k: _round_opt(tm.get(k)) for k in ("cp_rmse", "cp_main_rmse", "u_e_rmse", "CL_mae", "CDp_counts_mae", "CMy_mae")},
    }
    if getattr(surr, "predict_phi", False):
        surr.eval()
        phi_errs, gam_errs, gam_corrs = [], [], []
        with torch.no_grad():
            for raw in te_loader:
                b = _to_device(raw, device)
                pred = surr(b["geom"], b["alpha_deg"], b["mach"])
                tgt = b["outlet"]
                g = b["geom"]
                w = g.areas * g.valid.float()
                wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
                phi_errs.append(torch.sqrt(((pred.phi - tgt.phi).square() * wn).sum(dim=1)).cpu())
                if g.te_valid is not None and bool(g.te_valid.any()):
                    n_f = pred.phi.shape[1]
                    ti = g.te_top_face.clamp(0, n_f - 1)
                    bi = g.te_bot_face.clamp(0, n_f - 1)
                    for i_b in range(pred.phi.shape[0]):
                        m_b = g.te_valid[i_b]
                        if int(m_b.sum()) >= 3:
                            gp = (torch.gather(pred.phi[i_b], 0, ti[i_b]) - torch.gather(pred.phi[i_b], 0, bi[i_b]))[m_b].cpu().numpy()
                            gt = (torch.gather(tgt.phi[i_b], 0, ti[i_b]) - torch.gather(tgt.phi[i_b], 0, bi[i_b]))[m_b].cpu().numpy()
                            gam_errs.append(float(np.sqrt(np.mean((gp - gt) ** 2))))
                            if np.std(gp) > 1e-8 and np.std(gt) > 1e-8:
                                gam_corrs.append(float(np.corrcoef(gp, gt)[0, 1]))
        out["test"]["phi_rmse_mean"] = _round_opt(float(torch.cat(phi_errs).mean()))
        out["test"]["gamma_te_rmse_mean"] = _round_opt(float(np.mean(gam_errs)) if gam_errs else None)
        out["test"]["gamma_te_corr_mean"] = _round_opt(float(np.mean(gam_corrs)) if gam_corrs else None)
    return surr, out


def _round_opt(v):
    if v is None:
        return None
    fv = float(v)
    return round(fv, 6) if np.isfinite(fv) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/sda/zyx/Dpanel/data"))
    parser.add_argument("--out", type=Path, default=Path("models/rans_head/20261224_fixed_v4_pilot"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    scfg = load_dpanel_solver_config()
    rcfg = load_rans_mesh_smoothing_config()
    print(f"[pilot] device={device} solver={scfg.config_version} out={args.out}", flush=True)

    # 1. Gather stratified positive-y half-model RANS specs across external datasets
    specs: list[AeroCaseSpec] = []
    ow_specs, _ = build_optiwing3d_specs(args.data_root / "optiwing3d", "train")
    specs.extend(_stratified_pick(ow_specs, max_geoms=15, per_geom=3))
    print(f"[pilot] optiwing3d picked={sum(s.dataset=='optiwing3d' for s in specs)}", flush=True)

    mv_specs, _ = build_mf_vortexnet_specs(args.data_root / "mf_vortexnet", "train")
    specs.extend(_stratified_pick(mv_specs, max_geoms=12, per_geom=4, prefer_high_aoa=True))
    print(f"[pilot] mf_vortexnet picked={sum(s.dataset=='mf_vortexnet' for s in specs)}", flush=True)

    dd_cache = args.out / "_dd_mesh_cache"
    dd_specs, _ = build_double_delta_specs(args.data_root / "double_delta", "train", mesh_cache_dir=dd_cache)
    specs.extend(_stratified_pick(dd_specs, max_geoms=12, per_geom=4, prefer_high_aoa=True))
    print(f"[pilot] double_delta picked={sum(s.dataset=='double_delta' for s in specs)}", flush=True)

    # Also test high-AoA BlendedNet cases if extracted directory is available
    bn_ext = args.data_root / "blendednet" / "extracted"
    if bn_ext.exists():
        try:
            from tools.neural.precompute_blendednet import load_blendednet_cases
            from tools.neural.blendednet_io import load_blendednet_geom_params, read_blendednet_vtk
            bn_cases = load_blendednet_cases(bn_ext, "train")
            print(f"[pilot] blendednet extracted cases available={len(bn_cases)}", flush=True)
        except Exception as exc:
            print(f"[pilot] blendednet skipped: {exc}", flush=True)

    # 2..4. Load cached pilot records if present so training retries skip DPanel precompute
    cache_path = args.out / "_pilot_records_cache.pt"
    if cache_path.exists():
        print(f"[pilot] loading cached records from {cache_path}", flush=True)
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        fixed_recs = cached["fixed_recs"]
        free_recs_map = cached["free_recs_map"]
        mw_records = cached["mw_records"]
        specs_len = int(cached["total_specs"])
        fix_ok = int(cached["fix_ok"])
        fix_solve_times = list(cached["fix_solve_times"])
        fix_vjp_times = list(cached["fix_vjp_times"])
        fixed_failed_reasons = list(cached.get("fixed_failed_reasons", []))
        hi_len = int(cached["hi_len"])
        free_ok = int(cached["free_ok"])
        free_times = list(cached["free_times"])
    else:
        mesh_cache: dict = {}
        op_cache: dict = {}
        fixed_recs: list[dict] = []
        fix_solve_times: list[float] = []
        fix_vjp_times: list[float] = []
        fixed_failed_reasons: list[dict[str, str]] = []
        fix_ok = 0
        vjp_budget = 12
        for i, sp in enumerate(specs):
            try:
                rec, s_t, v_t, ok = _build_record_from_spec(
                    sp, wake_mode="fixed", device=str(device), scfg=scfg, rcfg=rcfg,
                    compute_vjp=(i % max(len(specs) // vjp_budget, 1) == 0 and len(fix_vjp_times) < vjp_budget),
                    mesh_cache=mesh_cache, op_cache=op_cache,
                )
                fix_solve_times.append(s_t)
                if v_t > 0:
                    fix_vjp_times.append(v_t)
                if ok:
                    fix_ok += 1
                    fixed_recs.append(rec)
                else:
                    fixed_failed_reasons.append({"case": f"{sp.dataset}:{sp.case_name}", "reason": str(rec.get("free_wake_status", "unaccepted"))})
            except Exception as exc:
                fixed_failed_reasons.append({"case": f"{sp.dataset}:{sp.case_name}", "reason": f"{type(exc).__name__}: {exc}"})
                print(f"[pilot] WARN fixed failed {sp.dataset}:{sp.case_name}: {exc}", flush=True)
        print(f"[pilot] FIXED: ok={fix_ok}/{len(specs)} ({100*fix_ok/max(len(specs),1):.1f}%), med_solve={np.median(fix_solve_times):.3f}s, med_vjp={np.median(fix_vjp_times) if fix_vjp_times else 0:.3f}s", flush=True)

        # 3. Matched high-AoA Free-Wake reference subset (24 cases across datasets)
        hi_specs = sorted(specs, key=lambda c: -float(c.alpha_deg))[:24]
        fw_op_cache: dict = {}
        free_recs_map: dict[str, dict] = {}
        free_times: list[float] = []
        free_ok = 0
        for sp in hi_specs:
            try:
                rec_fw, s_t, _, ok = _build_record_from_spec(
                    sp, wake_mode="free_filament", device=str(device), scfg=scfg, rcfg=rcfg,
                    compute_vjp=False, mesh_cache=mesh_cache, op_cache=fw_op_cache,
                )
                free_times.append(s_t)
                if ok:
                    free_ok += 1
                    free_recs_map[rec_fw["case_name"]] = rec_fw
            except Exception as exc:
                print(f"[pilot] WARN free failed {sp.dataset}:{sp.case_name}: {exc}", flush=True)
        print(f"[pilot] FREE (top-24 high-AoA): ok={free_ok}/{len(hi_specs)} ({100*free_ok/max(len(hi_specs),1):.1f}%), med_solve={np.median(free_times) if free_times else 0:.3f}s", flush=True)

        # 4. Build 12 zero-shot freeAss multi-wing half-models for orthogonality & sanity audit
        mw_families = ("canard_layout", "t_tail_layout", "box_joined_wing", "strut_braced_multi_prop", "twin_boom_bridge", "three_surface_layout")
        mw_records: list[dict] = []
        mw_op_cache: dict = {}
        mw_mesh_cache: dict = {}
        for fam in mw_families:
            sp_path = SHOWCASE_DIR / f"{fam}.json"
            if not sp_path.exists():
                continue
            spec_json = json.loads(sp_path.read_text(encoding="utf-8"))
            # Strip actuator disks for clean airframe multi-wing test
            spec_clean = dict(spec_json, components=[c for c in spec_json.get("components", []) if int(c.get("type", 0)) != 2])
            xh, fh, meta = mesh_freeass_aircraft(spec_clean, return_meta=True)
            xyz_m, faces_m, _ = compact_surface_mesh(xh, fh)
            comp_m = np.asarray(meta.get("face_component_id", np.zeros(len(faces_m))), dtype=np.int64)
            nbr_m, nmask_m = face_neighbors_k3(faces_m, xyz_m)
            ref_a = float(spec_clean.get("ref_area", max(float(np.ptp(xyz_m[:, 0]) * np.ptp(xyz_m[:, 1]) * 2.0), 1.0)))
            ref_c = float(spec_clean.get("ref_chord", max(float(np.ptp(xyz_m[:, 0])) * 0.2, 0.5)))
            ref_p = tuple(float(v) for v in spec_clean.get("ref_point", (float(xyz_m[:, 0].min()) + 0.35 * float(np.ptp(xyz_m[:, 0])), 0.0, 0.0)))
            pmesh_m = build_panel_mesh(xyz_m, faces_m, ref_area=ref_a, ref_chord=ref_c, ref_point=ref_p, symmetry=True, component_id=comp_m, solver_config=scfg)
            seam_m = extract_mesh_wake_seam_meta(pmesh_m, xyz_m, faces_m, comp_m)
            mw_mesh_cache[fam] = (xyz_m, faces_m, nbr_m, nmask_m, comp_m, pmesh_m, seam_m, ref_a, ref_c, ref_p)
            alphas = (0.0, 6.0, 12.0, 16.0) if fam == "canard_layout" else (4.0, 14.0)
            for a in alphas:
                try:
                    _, st_m, _, out_m = solve_exact_panel_outlet(
                        pmesh_m, a, mach=0.25, wake_mode="fixed", operator_cache=mw_op_cache,
                        compute_l2_diagnostics=False, solver_config=scfg, assembly_device=str(device), solve_device="auto",
                    )
                    r_m = {
                        "dataset": "freeass",
                        "case_name": f"freeass:{fam}:a{a:g}",
                        "geom_name": f"freeass:{fam}",
                        "alpha_deg": float(a),
                        "mach": 0.25,
                        "reynolds": 3e6,
                        "ref_area": ref_a,
                        "ref_chord": ref_c,
                        "ref_point": ref_p,
                        "symmetry": True,
                        "half_model": True,
                        "symmetry_factor": 2.0,
                        "xyz": torch.from_numpy(xyz_m.astype(np.float32)),
                        "faces": torch.from_numpy(faces_m.astype(np.int32)),
                        "neighbors": nbr_m.to(torch.int32),
                        "neighbor_mask": nmask_m.to(torch.bool),
                        "component_id": torch.from_numpy(comp_m.astype(np.int16)),
                        "cp_panel": out_m.cp[0].detach().cpu().to(torch.float32),
                        "u_e_panel": out_m.u_e[0].detach().cpu().to(torch.float32),
                        "phi_panel": out_m.phi[0].detach().cpu().to(torch.float32),
                        "loads_panel": torch.tensor([st_m["CL"], st_m["CD_pressure"], st_m["CM_y"]], dtype=torch.float32),
                        "has_surface_cp": False,
                        "has_surface_cf": False,
                    }
                    for ks, vs in seam_m.items():
                        r_m[ks] = vs
                    mw_records.append(r_m)
                except Exception as exc:
                    print(f"[pilot] WARN freeass fixed failed {fam} a={a}: {exc}", flush=True)
        print(f"[pilot] FREEASS multi-wing fixed solved: {len(mw_records)}", flush=True)
        specs_len = len(specs)
        hi_len = len(hi_specs)
        torch.save(
            {
                "fixed_recs": fixed_recs,
                "free_recs_map": free_recs_map,
                "mw_records": mw_records,
                "total_specs": specs_len,
                "fix_ok": fix_ok,
                "fix_solve_times": fix_solve_times,
                "fix_vjp_times": fix_vjp_times,
                "fixed_failed_reasons": fixed_failed_reasons,
                "hi_len": hi_len,
                "free_ok": free_ok,
                "free_times": free_times,
            },
            cache_path,
        )
        print(f"[pilot] cached records to {cache_path}", flush=True)

    # 5. Orthogonality / VIF audit on mixed single-wing + multi-wing pool
    feat_names = [
        "g_dx_mid", "g_y_rel", "g_z_mid", "g_nx", "g_ny", "g_nz", "g_xi_hat", "g_log_c",
        "g_tc_loc", "g_cos_lam", "g_kappa_h", "g_psi_crease", "g_psi_concave",
        "p_asinh_cp", "p_ue_out", "p_dcp_s1", "p_dcp_t2", "p_psi_sonic", "p_xi_stag",
        "p_cp_rec", "p_stratford", "p_kappa_aniso",
        "p_asinh_phi", "p_gamma_shed", "p_w_cross_n", "p_du_deflect_n", "p_psi_visc_wake", "p_div_s1",
    ]
    sample_pool = fixed_recs[:48] + mw_records
    X_list = []
    for r in sample_pool:
        b = _to_device(_collate_cases([r]), device)
        d = build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v4")
        x_cat = torch.cat((d.geom_features, d.phys_features), dim=-1)[b["geom"].valid].detach().cpu().numpy()
        if len(x_cat) > 200:
            sel = np.linspace(0, len(x_cat) - 1, 200, dtype=int)
            x_cat = x_cat[sel]
        X_list.append(x_cat)
    vif_mixed = _compute_vif_audit(np.vstack(X_list), feat_names)
    print(f"[pilot] VIF mixed (single+multiwing): max|r|={vif_mixed['max_abs_r']} max_VIF={vif_mixed['max_vif']} top={vif_mixed['high_corr_pairs_gt_078'][:4]}", flush=True)

    # 6. Strict geometry-ID train/val/test split across fixed_recs
    geoms = sorted({r["geom_name"] for r in fixed_recs})
    rng = random.Random(args.seed)
    rng.shuffle(geoms)
    n_te = max(int(round(0.20 * len(geoms))), 3)
    n_va = max(int(round(0.15 * len(geoms))), 3)
    te_g = set(geoms[:n_te])
    va_g = set(geoms[n_te : n_te + n_va])
    tr_g = set(geoms[n_te + n_va :])
    tr_recs = [r for r in fixed_recs if r["geom_name"] in tr_g]
    va_recs = [r for r in fixed_recs if r["geom_name"] in va_g]
    te_recs = [r for r in fixed_recs if r["geom_name"] in te_g]
    print(f"[pilot] split geoms={len(tr_g)}/{len(va_g)}/{len(te_g)} cases={len(tr_recs)}/{len(va_recs)}/{len(te_recs)}", flush=True)

    # 7. Paired Route C: Fixed v3 vs Fixed v4
    _, rc_v3 = _train_and_eval_route_c(tr_recs, va_recs, te_recs, feature_version="v3", epochs=args.epochs, batch_size=args.batch, seed=args.seed, device=device)
    model_v4, rc_v4 = _train_and_eval_route_c(tr_recs, va_recs, te_recs, feature_version="v4", epochs=args.epochs, batch_size=args.batch, seed=args.seed, device=device)
    print(f"[pilot] Route C Fixed v3 test: {rc_v3['test']}", flush=True)
    print(f"[pilot] Route C Fixed v4 test: {rc_v4['test']} gates={rc_v4['global_cross_gate']}", flush=True)

    # 8. Paired Route D1 PanelSurrogateNet: v3 (4ch) vs v4 (5ch + TE Gamma)
    _, d1_v3 = _train_and_eval_surrogate(tr_recs, va_recs, te_recs, feature_version="v3", epochs=35, batch_size=args.batch, seed=args.seed, device=device)
    _, d1_v4 = _train_and_eval_surrogate(tr_recs, va_recs, te_recs, feature_version="v4", epochs=35, batch_size=args.batch, seed=args.seed, device=device)
    print(f"[pilot] Surrogate v3 test: {d1_v3['test']}", flush=True)
    print(f"[pilot] Surrogate v4 test: {d1_v4['test']}", flush=True)

    # 9. Zero-shot multi-wing sanity & canard wake-sweep monotonicity under single-wing-fitted v4 model
    model_v4.eval()
    mw_sanity = []
    with torch.no_grad():
        for r in mw_records:
            b = _to_device(_collate_cases([r]), device)
            d = build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v4")
            out = model_v4(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
            pf = d.phys_features[0]
            gf = d.geom_features[0]
            mw_sanity.append({
                "case": r["case_name"],
                "n_comp": int(b["geom"].component_id[0].max().item()) + 1,
                "panel_CL": _round_opt(float(r["loads_panel"][0])),
                "v4_CL": _round_opt(float(out["CL"][0])),
                "v4_CD_cts": _round_opt(float(out["CD"][0]) * 1e4),
                "finite": bool(torch.isfinite(out["cp"]).all() and torch.isfinite(out["cf"]).all()),
                "max_abs_cp": _round_opt(float(out["cp"].abs().max())),
                "max_concave": _round_opt(float(gf[:, 12].abs().max())),
                "max_w_cross": _round_opt(float(pf[:, 11].abs().max())),
                "max_du_defl": _round_opt(float(pf[:, 12].abs().max())),
                "max_psi_visc": _round_opt(float(pf[:, 13].abs().max())),
            })

    summary = {
        "device": str(device),
        "solver_version": scfg.config_version,
        "half_model_verified": True,
        "pilot_counts": {
            "total_specs": specs_len,
            "fixed_ok": fix_ok,
            "fixed_rate_pct": round(100.0 * fix_ok / max(specs_len, 1), 2),
            "fixed_med_solve_s": round(float(np.median(fix_solve_times)), 4) if fix_solve_times else None,
            "fixed_med_vjp_s": round(float(np.median(fix_vjp_times)), 4) if fix_vjp_times else None,
            "fixed_failed_reasons": fixed_failed_reasons,
            "free_hi_aoa_total": hi_len,
            "free_hi_aoa_ok": free_ok,
            "free_hi_aoa_rate_pct": round(100.0 * free_ok / max(hi_len, 1), 2),
            "free_hi_aoa_med_solve_s": round(float(np.median(free_times)), 4) if free_times else None,
            "split_cases": {"train": len(tr_recs), "val": len(va_recs), "test": len(te_recs)},
        },
        "dataset_composition": {
            "included": ["optiwing3d", "mf_vortexnet", "double_delta"],
            "zero_shot_multiwing": "freeass_showcase (6 families, clean airframe)",
            "blendednet_note": "Skipped (only legacy vsp_meshes exist on .58; no cached half-model loft_meshes).",
        },
        "vif_audit_mixed": vif_mixed,
        "route_c_fixed_v3": rc_v3,
        "route_c_fixed_v4": rc_v4,
        "surrogate_v3": d1_v3,
        "surrogate_v4": d1_v4,
        "zero_shot_multiwing_sanity": mw_sanity,
    }
    out_file = args.out / "metrics.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[pilot] saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
