"""Shared dataset loading, geometry-ID splitting, collation, and evaluation for all P3 trainers.

Centralizes all data pipeline and metric logic so Route A (direct RANS), Route C
(exact fixed-wake + APHYNITY F_a), Route D1 (fast cascade F_hat_p + F_a), and
Route D2 (single-network distilled student) share identical manifest verification,
splits, real & simulated sparse-tap masks, load decomposition (pressure vs friction),
sample-weighted sensor losses, and null-safe evaluation definitions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from panel.neural import (
    AphynityAugmentedLagrangian,
    DerivedPanelFeatures,
    HybridAeroModel,
    PanelOutlet,
    SurfaceGeometry,
    VirtualSensorSuite,
    build_derived_features,
    build_risk_summary,
    face_connected_components,
    integrate_surface_loads,
    project_tangential,
    sanitize_aero_component_id,
    surface_geometry_from_xyz,
    surface_h1_norm,
)
from tools.neural.precompute_engine import (
    PRECOMPUTE_SCHEMA,
    TRAINING_WAKE_MODE,
    file_sha256,
    mesh_content_sha16,
    precompute_config_fingerprint,
    valid_panel_teacher,
    valid_half_case,
    valid_teacher_vjp,
)

VALID_PANEL_STATUSES = {"fixed_completed"}


def _asinh_mse(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    s = float(scale)
    diff = s * (torch.asinh(pred / s) - torch.asinh(target / s))
    return diff * diff


def restore_al_from_ckpt(ckpt: dict) -> AphynityAugmentedLagrangian | None:
    """Reconstruct ``AphynityAugmentedLagrangian`` tolerances/state from a saved checkpoint."""
    al_state = ckpt.get("al_state")
    if not isinstance(al_state, dict) or not al_state.get("tolerances"):
        return None
    al = AphynityAugmentedLagrangian()
    al.load_state_dict(al_state)
    return al


def require_powered_features(loaded: dict, feature_version: str) -> None:
    if feature_version != "v5" and any(
        (r.get("meta") or {}).get("prop_active")
        for key in ("train_recs", "val_recs", "test_recs") for r in loaded.get(key, [])
    ):
        raise ValueError("Powered RANS requires --feature-version v5 for slipstream inputs")


def _record_panel_valid(rec: dict) -> tuple[bool, bool]:
    """Return ``(converged_flag, status_and_panel_valid)`` with strict no-default checks."""
    return rec.get("converged") is True, valid_panel_teacher(rec, TRAINING_WAKE_MODE)


def _record_has_real_taps(rec: dict) -> bool:
    return ("tap_cp" in rec) and ("tap_face_idx" in rec)


def _record_mesh_hash(rec: dict) -> str:
    if rec.get("mesh_sha16"):
        return str(rec["mesh_sha16"])
    return mesh_content_sha16(
        rec["xyz"].detach().cpu().numpy() if torch.is_tensor(rec["xyz"]) else np.asarray(rec["xyz"]),
        rec["faces"].detach().cpu().numpy() if torch.is_tensor(rec["faces"]) else np.asarray(rec["faces"]),
    )


def _load_shards(
    shard_dir: Path,
    *,
    only_converged: bool = True,
    require_rans: bool = True,
    return_stats: bool = False,
    direct_rans: bool = False,
    require_manifest: bool = True,
) -> list[dict] | tuple[list[dict], dict[str, object]]:
    """Load precomputed shards with strict manifest, checksum, orphan, uniqueness & status checks."""
    shard_dir = Path(shard_dir)
    index_path = shard_dir / "completed_cases.json"
    current = precompute_config_fingerprint({})
    manifest_fp: str | None = None
    manifest_schema: str | None = None

    if index_path.exists():
        saved = json.loads(index_path.read_text(encoding="utf-8"))
        manifest_fp = saved.get("fingerprint")
        manifest_schema = saved.get("schema")
        if only_converged and manifest_schema == PRECOMPUTE_SCHEMA and "config" in saved:
            cfg = saved["config"]
            wm_cfg = cfg.get("wake_mode")
            if wm_cfg != TRAINING_WAKE_MODE:
                raise RuntimeError(f"Training requires a fixed-wake teacher, got {wm_cfg!r} in {index_path}")
            expected = precompute_config_fingerprint(cfg["dataset_config"])
            unsigned = {k: v for k, v in cfg.items() if k != "fingerprint"}
            config_hash = hashlib.sha256(json.dumps(unsigned, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            if (
                cfg.get("dpanel_solver_fp") != expected["dpanel_solver_fp"]
                or cfg.get("rans_smoothing_fp") != expected["rans_smoothing_fp"]
                or cfg.get("half_wall_policy") != expected["half_wall_policy"]
                or cfg.get("te_sampling_policy") != expected["te_sampling_policy"]
                or cfg.get("fixed_wake_mirror_bridge_policy") != expected["fixed_wake_mirror_bridge_policy"]
                or cfg.get("fixed_teacher_field_policy") != expected["fixed_teacher_field_policy"]
                or cfg.get("projection_version") != expected["projection_version"]
                or cfg.get("preserve_loads") != expected["preserve_loads"]
                or manifest_fp != cfg.get("fingerprint") or manifest_fp != config_hash
            ):
                raise RuntimeError(f"Incompatible Track 1 fixed-wake teacher policy: {index_path}")
        indexed_entries = list(saved.get("shards", []))
        indexed_names = [str(sh["file"]) for sh in indexed_entries]
        if len(set(indexed_names)) != len(indexed_names):
            raise RuntimeError(f"Duplicate shard entries in manifest {index_path}")
        on_disk = sorted(p.name for p in shard_dir.glob("shard_*.pt"))
        orphans = [name for name in on_disk if name not in set(indexed_names)]
        if orphans:
            raise RuntimeError(
                f"Unregistered orphan shard files found in {shard_dir}: {orphans[:5]}. "
                "Refusing to load unindexed shards."
            )
        shard_paths: list[Path] = []
        for sh in indexed_entries:
            sp = shard_dir / str(sh["file"])
            if not sp.exists():
                raise RuntimeError(f"Manifest-listed shard is missing: {sp}")
            if only_converged and not sh.get("sha256"):
                raise RuntimeError(f"Missing shard checksum for {sp}")
            if sh.get("sha256"):
                actual_sha = file_sha256(sp)
                if actual_sha != str(sh["sha256"]):
                    raise RuntimeError(
                        f"Shard SHA-256 mismatch for {sp}: manifest={sh['sha256']} vs disk={actual_sha}"
                    )
            shard_paths.append(sp)
    else:
        if require_manifest:
            raise RuntimeError(
                f"Missing completed_cases.json manifest in {shard_dir}; refusing unverified shard glob."
            )
        shard_paths = sorted(shard_dir.glob("shard_*.pt"))

    records: list[dict] = []
    seen_case_ids: set[tuple[str, str, str]] = set()
    seen_fp: str | None = manifest_fp
    seen_schema: str | None = manifest_schema
    stats: dict[str, object] = {
        "total": 0,
        "kept": 0,
        "rejected_unconverged": 0,
        "unpaired_rans": 0,
        "rejected_status": 0,
        "rejected_nonfinite": 0,
        "rejected_missing_rans": 0,
        "valid_vjp": 0,
        "dataset_fingerprint": manifest_fp,
        "n_shards": len(shard_paths),
    }

    for p in shard_paths:
        items = torch.load(p, map_location="cpu", weights_only=False)
        for rec in items:
            stats["total"] = int(stats["total"]) + 1
            cid = (
                str(rec.get("dataset", "")),
                str(rec.get("split", "")),
                str(rec.get("case_name", "")),
            )
            if cid in seen_case_ids:
                raise RuntimeError(
                    f"Duplicate case identity {cid!r} detected while loading shards from {shard_dir} ({p.name})"
                )
            seen_case_ids.add(cid)

            rec_fp = rec.get("fingerprint")
            if rec_fp is not None:
                if seen_fp is None:
                    seen_fp = str(rec_fp)
                elif str(rec_fp) != seen_fp:
                    raise RuntimeError(
                        f"Mixed precompute fingerprints in {shard_dir}: {seen_fp!r} vs {rec_fp!r} ({p.name})"
                    )
            rec_schema = rec.get("schema")
            if rec_schema is not None:
                if seen_schema is None:
                    seen_schema = str(rec_schema)
                elif str(rec_schema) != seen_schema:
                    raise RuntimeError(
                        f"Mixed precompute schemas in {shard_dir}: {seen_schema!r} vs {rec_schema!r} ({p.name})"
                    )
            rec_wm = rec.get("wake_mode")
            if only_converged and rec_wm != TRAINING_WAKE_MODE:
                raise RuntimeError(f"Training requires a fixed-wake teacher, got {rec_wm!r} for {cid} in {p}")

            conv, panel_valid = _record_panel_valid(rec)
            meta = rec.get("meta") or {}
            # Relaxing convergence for diagnostics cannot turn an old, post-hoc
            # slipstream into a directly solved powered teacher.
            if (meta.get("prop_active") or meta.get("dpanel_disks")) and not valid_half_case(rec):
                stats["rejected_status"] = int(stats["rejected_status"]) + 1
                continue
            gates = meta.get("gates") or {}
            unpaired = (
                direct_rans and not conv and rec.get("dataset") == "multiwing_sa_rans"
                and rec_wm == TRAINING_WAKE_MODE and valid_half_case(rec)
                and meta.get("convergence_tier") in ("precision", "dataset", "legacy")
                and {"cauchy_converged", "case_identity", "cell_budget", "yplus_mean",
                     "subsonic_mach_q995", "wet_wall_reintegration", "cf_tangency",
                     "projection_load_preserving"}.issubset(gates)
                and all(g.get("passed") is True for g in gates.values())
            )
            if only_converged:
                if not conv and not unpaired:
                    stats["rejected_unconverged"] = int(stats["rejected_unconverged"]) + 1
                    continue
                if ((not panel_valid and not unpaired) or not rec_fp or not rec_schema
                        or any(rec.get(k) != current[k] for k in ("dpanel_solver_fp", "rans_smoothing_fp"))
                        or (require_manifest and (not manifest_fp or not manifest_schema))
                        or (rec_schema == PRECOMPUTE_SCHEMA and require_manifest and not saved.get("config"))):
                    stats["rejected_status"] = int(stats["rejected_status"]) + 1
                    continue

            req_keys = [] if unpaired else ["cp_panel", "u_e_panel", "loads_panel"]
            if require_rans:
                has_any_rans = (
                    ("cp_rans" in rec)
                    or ("cf_rans" in rec)
                    or ("loads_rans" in rec)
                    or _record_has_real_taps(rec)
                )
                if not has_any_rans:
                    stats["rejected_missing_rans"] = int(stats["rejected_missing_rans"]) + 1
                    continue

            present_check = req_keys + [k for k in ("cp_rans", "cf_rans", "loads_rans") if k in rec]
            finite_ok = all(k in rec and bool(torch.isfinite(torch.as_tensor(rec[k])).all()) for k in present_check)
            if finite_ok and _record_has_real_taps(rec):
                t_cp = torch.as_tensor(rec["tap_cp"])
                t_m = torch.as_tensor(rec["tap_mask"], dtype=torch.bool) if "tap_mask" in rec else torch.ones_like(t_cp, dtype=torch.bool)
                if bool(t_m.any()) and not bool(torch.isfinite(t_cp[t_m]).all()):
                    finite_ok = False
                if "tap_weights" in rec and not bool(torch.isfinite(torch.as_tensor(rec["tap_weights"])).all()):
                    finite_ok = False
            if not finite_ok:
                stats["rejected_nonfinite"] = int(stats["rejected_nonfinite"]) + 1
                continue

            stats["kept"] = int(stats["kept"]) + 1
            stats["unpaired_rans"] += int(unpaired)
            if valid_teacher_vjp(rec):
                stats["valid_vjp"] = int(stats["valid_vjp"]) + 1
            records.append(rec)

    stats["dataset_fingerprint"] = seen_fp
    if stats["rejected_nonfinite"] or stats["rejected_unconverged"] or stats["rejected_status"]:
        print(
            f"[_load_shards] {shard_dir}: kept={stats['kept']}/{stats['total']} "
            f"(unconv={stats['rejected_unconverged']}, bad_status={stats['rejected_status']}, "
            f"nonfinite={stats['rejected_nonfinite']}, valid_vjp={stats['valid_vjp']})",
            flush=True,
        )
    if return_stats:
        return records, stats
    return records


def _geometry_split_hash(
    train_geoms: list[str],
    val_geoms: list[str],
    test_geoms: list[str] | tuple[str, ...] = (),
) -> str:
    """Single canonical geometry-split hash shared by split builders, trainers, and auditors."""
    payload = {
        "train": sorted(set(train_geoms)),
        "val": sorted(set(val_geoms)),
        "test": sorted(set(test_geoms)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _record_geom_entity(rec: dict) -> str:
    """Return canonical geometry entity ID (groups trajectory slices of one base wing)."""
    meta = rec.get("meta")
    if isinstance(meta, dict) and meta.get("geom_entity"):
        return str(meta["geom_entity"])
    return str(rec["geom_name"])


def _split_by_geometry(
    records: list[dict],
    *,
    val_fraction: float = 0.12,
    seed: int = 42,
    split_file: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    if split_file is not None:
        spec = json.loads(split_file.read_text(encoding="utf-8"))
        train_set = set(spec["train_geoms"])
        val_set = set(spec["val_geoms"])
        overlap = train_set & val_set
        if overlap:
            raise ValueError(f"Split file {split_file} has overlapping train/val geometries: {sorted(overlap)[:5]}")
        train_recs = [r for r in records if r["geom_name"] in train_set or _record_geom_entity(r) in train_set]
        val_recs = [r for r in records if r["geom_name"] in val_set or _record_geom_entity(r) in val_set]
        return train_recs, val_recs

    # Group records into connected equivalence classes unifying both geom_entity and mesh content
    # hash so alias geometries with identical surfaces (e.g. Double-Delta suffix twins) never leak
    # across train/val. Label each cluster by its lexicographically smallest entity name so
    # datasets with unique meshes retain bit-for-bit identical split ordering.
    parent: dict[str, str] = {}

    def _find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    rec_ents: list[str] = []
    seen_ent_hash: dict[str, str] = {}
    for r in records:
        ent = _record_geom_entity(r)
        rec_ents.append(ent)
        ek = f"e:{ent}"
        parent.setdefault(ek, ek)
        mh = seen_ent_hash.get(ent)
        if mh is None:
            mh = _record_mesh_hash(r)
            seen_ent_hash[ent] = mh
        hk = f"h:{mh}"
        parent.setdefault(hk, hk)
        _union(ek, hk)

    cluster_min_ent: dict[str, str] = {}
    for ent in seen_ent_hash:
        root = _find(f"e:{ent}")
        if root not in cluster_min_ent or ent < cluster_min_ent[root]:
            cluster_min_ent[root] = ent
    ent_to_cluster = {ent: cluster_min_ent[_find(f"e:{ent}")] for ent in seen_ent_hash}

    clusters = sorted(set(ent_to_cluster.values()))
    rng = random.Random(seed)
    rng.shuffle(clusters)
    n_val = max(1, int(round(len(clusters) * val_fraction))) if len(clusters) > 1 else 0
    val_clusters = set(clusters[:n_val])
    train_recs = [r for r, ent in zip(records, rec_ents) if ent_to_cluster[ent] not in val_clusters]
    val_recs = [r for r, ent in zip(records, rec_ents) if ent_to_cluster[ent] in val_clusters]
    return train_recs, val_recs


def _check_geometry_entity_isolation(
    train_recs: list[dict],
    val_recs: list[dict],
    test_recs: list[dict],
) -> None:
    """Verify neither geometry names, entity IDs, nor actual surface mesh hashes leak across splits."""
    def _collect(recs: list[dict]) -> tuple[set[str], set[str], dict[str, set[str]]]:
        names: set[str] = set()
        entities: set[str] = set()
        hashes: dict[str, set[str]] = {}
        seen_geom: set[tuple[str, str]] = set()
        for r in recs:
            ds = str(r.get("dataset", ""))
            g = str(r["geom_name"])
            ent = _record_geom_entity(r)
            names.add(f"{ds}:{g}" if ds else g)
            entities.add(f"{ds}:{ent}" if ds else ent)
            gk = (ds, g)
            if gk not in seen_geom:
                seen_geom.add(gk)
                mh = _record_mesh_hash(r)
                hashes.setdefault(mh, set()).add(f"{ds}:{g}" if ds else g)
        return names, entities, hashes

    tr_n, tr_e, tr_h = _collect(train_recs)
    va_n, va_e, va_h = _collect(val_recs)
    te_n, te_e, te_h = _collect(test_recs)

    for a_lbl, b_lbl, an, bn, ae, be, ah, bh in (
        ("train", "val", tr_n, va_n, tr_e, va_e, tr_h, va_h),
        ("train", "test", tr_n, te_n, tr_e, te_e, tr_h, te_h),
        ("val", "test", va_n, te_n, va_e, te_e, va_h, te_h),
    ):
        name_ov = an & bn
        if name_ov:
            raise ValueError(f"Geometry name leakage between {a_lbl} and {b_lbl}: {sorted(name_ov)[:5]}")
        ent_ov = ae & be
        if ent_ov:
            raise ValueError(f"Geometry entity leakage between {a_lbl} and {b_lbl}: {sorted(ent_ov)[:5]}")
        hash_ov = set(ah) & set(bh)
        if hash_ov:
            sample_h = sorted(hash_ov)[0]
            raise ValueError(
                f"Identical geometry mesh content leaked between {a_lbl} ({sorted(ah[sample_h])[:3]}) "
                f"and {b_lbl} ({sorted(bh[sample_h])[:3]}), mesh_sha16={sample_h}"
            )


def filter_records_by_domain(
    records: list[dict],
    *,
    require_shock_free_max098: bool = False,
    max_mach: float | None = None,
    alpha_range: tuple[float, float] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Filter precomputed records by explicit physical domain criteria and return drop counts."""
    kept: list[dict] = []
    dropped_shock = 0
    dropped_mach = 0
    dropped_alpha = 0
    for r in records:
        if require_shock_free_max098:
            from panel.neural.guards import DEFAULT_SHOCK_MACH_THRESHOLD

            meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
            sf = meta.get("shock_free_max098")
            if sf is False:
                dropped_shock += 1
                continue
            if sf is None:
                m_loc_val = meta.get("max_local_mach")
                if m_loc_val is None:
                    m_loc_val = meta.get("rans_q99_mach")
                if m_loc_val is not None and float(m_loc_val) >= DEFAULT_SHOCK_MACH_THRESHOLD:
                    dropped_shock += 1
                    continue
        if max_mach is not None and float(r["mach"]) > float(max_mach) + 1e-9:
            dropped_mach += 1
            continue
        if alpha_range is not None:
            a = float(r["alpha_deg"])
            if a < float(alpha_range[0]) - 1e-9 or a > float(alpha_range[1]) + 1e-9:
                dropped_alpha += 1
                continue
        kept.append(r)
    return kept, {
        "input": len(records),
        "kept": len(kept),
        "dropped_shock_max098": dropped_shock,
        "dropped_mach": dropped_mach,
        "dropped_alpha": dropped_alpha,
    }


def build_balanced_sampler(
    records: list[dict],
    *,
    temperature: float = 1.0,
    balance_geometry: bool = False,
    seed: int = 42,
) -> WeightedRandomSampler | None:
    """Build a temperature-balanced multi-dataset sampler (tau=1 uniform, tau=0.5 sqrt, tau=0 equal)."""
    tau = float(temperature)
    if not (0.0 <= tau <= 1.0):
        raise ValueError(f"balance temperature must be in [0, 1]; got {tau}")
    counts: dict[str, int] = {}
    for r in records:
        ds = str(r.get("dataset", "unknown"))
        counts[ds] = counts.get(ds, 0) + 1
    if not records or (not balance_geometry and (len(counts) <= 1 or abs(tau - 1.0) < 1e-9)):
        return None
    if balance_geometry:
        from collections import Counter
        keys = [(str(r.get("dataset", "unknown")), _record_geom_entity(r)) for r in records]
        sizes = Counter(keys)
        groups = Counter(ds for ds, _ in sizes)
        # Preserve total dataset mass n**tau, then draw an entity and a case uniformly.
        weights = [counts[ds] ** tau / (groups[ds] * sizes[ds, g]) for ds, g in keys]
    else:
        weights = [counts[str(r.get("dataset", "unknown"))] ** (tau - 1.0) for r in records]
    sample_weights = torch.tensor(weights, dtype=torch.double)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return WeightedRandomSampler(sample_weights, num_samples=len(records), replacement=True, generator=gen)


def load_multi_dataset_records(
    manifest_path: Path,
    *,
    only_converged: bool = True,
    require_rans: bool = True,
    seed: int = 42,
    overfit: bool = False,
    load_test: bool = False,
    require_manifest: bool = True,
    max_cases_per_dataset: int = 0,
) -> dict[str, object]:
    """Load and merge multiple verified precomputed datasets with strict split isolation.

    Manifest JSON format:
    ``{"datasets": [{"name": "blendednet", "precomputed_dir": "...", "split_file": "...",
                     "val_split": "val", "val_fraction": 0.12, "require_shock_free_max098": false}, ...]}``
    """
    spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries = list(spec.get("datasets", []))
    if not entries:
        raise ValueError(f"Dataset manifest {manifest_path} contains no datasets")

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    test_recs: list[dict] = []
    load_stats: dict[str, object] = {}
    fp_payload: dict[str, object] = {}

    for entry in entries:
        name = str(entry["name"])
        pre_dir = Path(entry["precomputed_dir"])
        pre_root = pre_dir / "shards"
        ds_req_rans = bool(entry.get("require_rans", require_rans))
        ds_sf = bool(entry.get("require_shock_free_max098", False))
        ds_max_m = entry.get("max_mach")
        ds_ar = tuple(entry["alpha_range"]) if entry.get("alpha_range") else None
        ds_max = int(entry.get("max_cases", max_cases_per_dataset))

        tr_raw, tr_st = _load_shards(
            pre_root / str(entry.get("train_split", "train")),
            only_converged=only_converged,
            require_rans=ds_req_rans,
            return_stats=True,
            require_manifest=require_manifest,
        )
        tr_raw, tr_flt = filter_records_by_domain(
            tr_raw, require_shock_free_max098=ds_sf, max_mach=ds_max_m, alpha_range=ds_ar
        )
        if ds_max > 0:
            tr_raw = tr_raw[:ds_max]

        val_split_name = entry.get("val_split")
        has_explicit_val = (
            bool(val_split_name) and (pre_root / str(val_split_name)).exists()
        ) or (val_split_name is None and (pre_root / "val").exists() and not entry.get("split_file"))

        va_st: dict[str, object] = {}
        va_flt: dict[str, int] = {}
        if overfit:
            ds_tr, ds_va = tr_raw, tr_raw
        elif has_explicit_val:
            vs_name = str(val_split_name or "val")
            va_raw, va_st = _load_shards(
                pre_root / vs_name,
                only_converged=only_converged,
                require_rans=ds_req_rans,
                return_stats=True,
                require_manifest=require_manifest,
            )
            va_raw, va_flt = filter_records_by_domain(
                va_raw, require_shock_free_max098=ds_sf, max_mach=ds_max_m, alpha_range=ds_ar
            )
            if ds_max > 0:
                va_raw = va_raw[:ds_max]
            ds_tr, ds_va = tr_raw, va_raw
        else:
            sf_path = Path(entry["split_file"]) if entry.get("split_file") else None
            ds_tr, ds_va = _split_by_geometry(
                tr_raw,
                val_fraction=float(entry.get("val_fraction", 0.12)),
                seed=int(entry.get("seed", seed)),
                split_file=sf_path,
            )

        ds_te: list[dict] = []
        te_st: dict[str, object] = {}
        te_flt: dict[str, int] = {}
        te_split_name = str(entry.get("test_split", "test"))
        if load_test and not overfit and (pre_root / te_split_name).exists():
            te_raw, te_st = _load_shards(
                pre_root / te_split_name,
                only_converged=only_converged,
                require_rans=ds_req_rans,
                return_stats=True,
                require_manifest=require_manifest,
            )
            ds_te, te_flt = filter_records_by_domain(
                te_raw, require_shock_free_max098=ds_sf, max_mach=ds_max_m, alpha_range=ds_ar
            )

        train_recs.extend(ds_tr)
        val_recs.extend(ds_va)
        test_recs.extend(ds_te)
        load_stats[name] = {
            "train": tr_st,
            "train_filter": tr_flt,
            "val": va_st,
            "val_filter": va_flt,
            "test": te_st,
            "test_filter": te_flt,
            "final_counts": {"train": len(ds_tr), "val": len(ds_va), "test": len(ds_te)},
        }
        fp_payload[name] = {
            "train_fp": tr_st.get("dataset_fingerprint"),
            "val_fp": va_st.get("dataset_fingerprint"),
            "require_shock_free_max098": ds_sf,
            "max_mach": ds_max_m,
            "alpha_range": ds_ar,
        }

    if not train_recs:
        raise RuntimeError(f"No valid training records loaded from manifest {manifest_path}")
    if not overfit:
        if not val_recs:
            raise ValueError(f"No valid validation records loaded from manifest {manifest_path}")
        _check_geometry_entity_isolation(train_recs, val_recs, test_recs)

    train_geoms = sorted({f"{r.get('dataset', '')}:{r['geom_name']}" for r in train_recs})
    val_geoms = sorted({f"{r.get('dataset', '')}:{r['geom_name']}" for r in val_recs})
    test_geoms = sorted({f"{r.get('dataset', '')}:{r['geom_name']}" for r in test_recs})
    combined_fp = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    split_hash = _geometry_split_hash(train_geoms, val_geoms, test_geoms)
    return {
        "train_recs": train_recs,
        "val_recs": val_recs,
        "test_recs": test_recs,
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "test_geoms": test_geoms,
        "split_hash": split_hash,
        "dataset_fingerprint": combined_fp,
        "per_dataset_fingerprints": fp_payload,
        "load_stats": load_stats,
    }


def load_unified_cv_records(
    manifest_path: Path,
    *,
    cv_mode: str = "five_fold",
    fold: int = 0,
    only_converged: bool = True,
    require_rans: bool = True,
    require_manifest: bool = True,
    analysis_only_dataset: str = "",
    direct_rans: bool = False,
) -> dict[str, object]:
    """Load unified 5-fold RANS database with strict cross-fold isolation & completeness checks.

    Modes:
      - ``"five_fold"``: ``train = union(fold_j for j != fold)``, ``val = fold_k``.
      - ``"one_fold_split"``: deterministic 80/20 geometry-entity split per dataset inside ``fold_k`` (zero leakage).
      - ``"one_fold_overfit"``: ``train = val = fold_k`` (capacity / sanity check on 1/5 multi-dataset slice).

    Each fold must contain all sources assigned to it. Older manifests without
    per-fold plans require all sources in both train and validation.
    """
    if cv_mode not in ("five_fold", "one_fold_split", "one_fold_overfit"):
        raise ValueError(f"Unsupported cv_mode {cv_mode!r}; expected 'five_fold', 'one_fold_split', or 'one_fold_overfit'")
    mp = Path(manifest_path)
    manifest_sha = file_sha256(mp)
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("schema") != "dpanel_p3_unified_cv5_v1":
        raise ValueError(
            f"Expected unified manifest schema 'dpanel_p3_unified_cv5_v1', got {manifest.get('schema')!r}"
        )
    if only_converged and manifest.get("wake_mode") != TRAINING_WAKE_MODE:
        raise ValueError(f"Training requires a fixed-wake manifest: {mp}")
    n_folds = int(manifest.get("n_folds", 5))
    f_idx = int(fold)
    if not (0 <= f_idx < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds - 1}]; got {f_idx}")
    expected_datasets = tuple(str(d) for d in manifest.get("datasets", ()))
    folds_meta = manifest["folds"]
    # An old mixed library must not silently change either model's population.
    if "multiwing_sa_rans" in expected_datasets or any(
        fm.get("planned_by_dataset", {}).get("multiwing_sa_rans") for fm in folds_meta.values()
    ):
        raise ValueError("Local multiwing RANS is excluded from shared CV; rebuild without --sa-source")

    def _load_one_fold(k: int) -> tuple[list[dict], dict[str, object]]:
        f_key = f"fold_{k}"
        fm = folds_meta[f_key]
        f_dir = Path(fm["dir"])
        idx_path = f_dir / "completed_cases.json"
        if not fm.get("populated", True) or not idx_path.exists():
            raise RuntimeError(
                f"Unified CV fold {f_key!r} is not populated on disk ({f_dir}); "
                "use --cv-mode one_fold_overfit on a populated fold or build all 5 folds first."
            )
        if fm.get("index_sha256"):
            actual_idx_sha = file_sha256(idx_path)
            if actual_idx_sha != str(fm["index_sha256"]):
                raise RuntimeError(
                    f"Unified DB index checksum mismatch for {f_key}: manifest={fm['index_sha256']} vs disk={actual_idx_sha}"
                )
        recs, st = _load_shards(
            f_dir,
            direct_rans=direct_rans,
            only_converged=only_converged,
            require_rans=require_rans,
            return_stats=True,
            require_manifest=require_manifest,
        )
        if any(r["dataset"] == "multiwing_sa_rans" for r in recs):
            raise ValueError(f"Local multiwing RANS in shared CV shards: {f_key}")
        if analysis_only_dataset:
            recs = [r for r in recs if str(r.get("dataset", "")) == analysis_only_dataset]
        elif "planned_by_dataset" in fm:
            # Small development subsets need not populate all five folds.
            missing = {ds for ds, count in fm["planned_by_dataset"].items() if count} - {
                str(r["dataset"]) for r in recs}
            if missing:
                raise ValueError(f"Missing planned datasets in {f_key}: {sorted(missing)}")
        return recs, st

    load_stats: dict[str, object] = {}
    if cv_mode == "one_fold_overfit":
        fold_recs, fold_st = _load_one_fold(f_idx)
        train_recs = fold_recs
        val_recs = fold_recs
        load_stats[f"fold_{f_idx}"] = fold_st
    elif cv_mode == "one_fold_split":
        fold_recs, fold_st = _load_one_fold(f_idx)
        load_stats[f"fold_{f_idx}"] = fold_st
        by_ds: dict[str, list[dict]] = {}
        for r in fold_recs:
            by_ds.setdefault(str(r.get("dataset", "")), []).append(r)
        train_recs = []
        val_recs = []
        for ds_name in sorted(by_ds):
            ds_recs = by_ds[ds_name]
            parent: dict[str, str] = {}

            def _find(x: str) -> str:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            rec_ents: list[str] = []
            seen_ent_hash: dict[str, str] = {}
            for r in ds_recs:
                ent = _record_geom_entity(r)
                rec_ents.append(ent)
                ek = f"e:{ent}"
                parent.setdefault(ek, ek)
                mh = seen_ent_hash.get(ent)
                if mh is None:
                    mh = _record_mesh_hash(r)
                    seen_ent_hash[ent] = mh
                hk = f"h:{mh}"
                parent.setdefault(hk, hk)
                ra, rb = _find(ek), _find(hk)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb

            cluster_min_ent: dict[str, str] = {}
            for ent in seen_ent_hash:
                root = _find(f"e:{ent}")
                if root not in cluster_min_ent or ent < cluster_min_ent[root]:
                    cluster_min_ent[root] = ent
            ent_to_cluster = {ent: cluster_min_ent[_find(f"e:{ent}")] for ent in seen_ent_hash}
            clusters = sorted(
                set(ent_to_cluster.values()),
                key=lambda c: hashlib.sha256(f"one_fold_split:f{f_idx}:{ds_name}:{c}".encode("utf-8")).hexdigest(),
            )
            if len(clusters) >= 2:
                n_val = max(1, int(round(0.20 * len(clusters))))
                n_val = min(n_val, len(clusters) - 1)
                val_clusters = set(clusters[:n_val])
            else:
                val_clusters = set()
            for r, ent in zip(ds_recs, rec_ents):
                if ent_to_cluster[ent] in val_clusters:
                    val_recs.append(r)
                else:
                    train_recs.append(r)
        _check_geometry_entity_isolation(train_recs, val_recs, [])
    else:
        train_recs = []
        val_recs = []
        for k in range(n_folds):
            recs_k, st_k = _load_one_fold(k)
            load_stats[f"fold_{k}"] = st_k
            if k == f_idx:
                val_recs.extend(recs_k)
            else:
                train_recs.extend(recs_k)
        _check_geometry_entity_isolation(train_recs, val_recs, [])

    if not train_recs or not val_recs:
        raise RuntimeError(
            f"Unified CV load produced empty split (train={len(train_recs)}, val={len(val_recs)}) "
            f"for cv_mode={cv_mode}, fold={f_idx}, analysis_only_dataset={analysis_only_dataset!r}"
        )

    tr_ds_set = {str(r.get("dataset", "")) for r in train_recs}
    va_ds_set = {str(r.get("dataset", "")) for r in val_recs}
    if not analysis_only_dataset and not all("planned_by_dataset" in fm for fm in folds_meta.values()):
        miss_tr = sorted(set(expected_datasets) - tr_ds_set)
        miss_va = sorted(set(expected_datasets) - va_ds_set)
        if miss_tr or miss_va:
            raise ValueError(
                f"Unified training forbids incomplete RANS datasets (missing train={miss_tr}, val={miss_va}). "
                "Pass --analysis-only-dataset only for explicit single-dataset diagnostics."
            )

    train_geoms = sorted({f"{r.get('dataset', '')}:{r['geom_name']}" for r in train_recs})
    val_geoms = sorted({f"{r.get('dataset', '')}:{r['geom_name']}" for r in val_recs})
    split_hash = _geometry_split_hash(train_geoms, val_geoms, [])
    return {
        "train_recs": train_recs,
        "val_recs": val_recs,
        "test_recs": [],
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "test_geoms": [],
        "split_hash": split_hash,
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "unified_manifest_sha256": manifest_sha,
        "unified_manifest_path": str(mp),
        "cv_mode": cv_mode,
        "cv_fold": f_idx,
        "analysis_only_dataset": analysis_only_dataset,
        "load_stats": load_stats,
    }


def assert_cv_ckpt_compatible(
    ckpt: dict,
    *,
    expected_cv_mode: str | None,
    expected_fold: int | None,
    expected_split_hash: str,
    label: str = "checkpoint",
) -> None:
    """Prevent cross-fold RANS leakage when pairing frozen F_a with surrogate / student trainers."""
    if ckpt.get("wake_mode") != TRAINING_WAKE_MODE:
        raise ValueError(f"Paired {label} lacks fixed-wake provenance; use a matching fixed-wake checkpoint.")
    if expected_cv_mode is None:
        return
    rec_mode = ckpt.get("cv_mode")
    rec_fold = ckpt.get("cv_fold")
    rec_split = ckpt.get("split_hash")
    if rec_mode is None or rec_fold is None:
        raise ValueError(
            f"Paired {label} is missing cv_mode/cv_fold metadata; refusing to pair with unified CV run "
            f"(expected cv_mode={expected_cv_mode!r}, fold={expected_fold})."
        )
    if str(rec_mode) != str(expected_cv_mode) or int(rec_fold) != int(expected_fold):
        raise ValueError(
            f"Cross-fold leakage blocked: paired {label} has cv_mode={rec_mode!r}, fold={rec_fold}, "
            f"but current run is cv_mode={expected_cv_mode!r}, fold={expected_fold}."
        )
    if rec_split and str(rec_split) != str(expected_split_hash):
        raise ValueError(
            f"Split mismatch blocked: paired {label} split_hash={rec_split!r} != current {expected_split_hash!r}."
        )


def load_split_records(
    precomputed_dir: Path,
    *,
    only_converged: bool = True,
    require_rans: bool = True,
    max_cases: int = 0,
    split_file: Path | None = None,
    val_fraction: float = 0.12,
    seed: int = 42,
    overfit: bool = False,
    load_test: bool = True,
    require_manifest: bool = True,
) -> dict[str, object]:
    """Load precomputed shards and enforce strict geometry-entity train/val/test isolation."""
    pre_root = Path(precomputed_dir) / "shards"
    train_all, train_load_stats = _load_shards(
        pre_root / "train",
        only_converged=only_converged,
        require_rans=require_rans,
        return_stats=True,
        require_manifest=require_manifest,
    )
    if max_cases > 0:
        train_all = train_all[:max_cases]
    if load_test and (pre_root / "test").exists():
        test_recs, test_load_stats = _load_shards(
            pre_root / "test",
            only_converged=only_converged,
            require_rans=require_rans,
            return_stats=True,
            require_manifest=require_manifest,
        )
    else:
        test_recs, test_load_stats = [], {}
    if not train_all:
        raise RuntimeError(
            f"No valid precomputed train shards found in {pre_root / 'train'} (only_converged={only_converged})"
        )

    if overfit:
        train_recs = train_all
        val_recs = train_all
        test_recs = []
    else:
        train_recs, val_recs = _split_by_geometry(
            train_all, val_fraction=val_fraction, seed=seed, split_file=split_file
        )
        if not val_recs:
            raise ValueError(
                "Formal training requires at least 2 distinct geometries for strict geometry-disjoint "
                "validation (refusing to fall back to test or train). Pass --overfit only for capacity checks."
            )
        _check_geometry_entity_isolation(train_recs, val_recs, test_recs)

    train_geoms = sorted({r["geom_name"] for r in train_recs})
    val_geoms = sorted({r["geom_name"] for r in val_recs})
    test_geoms = sorted({r["geom_name"] for r in test_recs})
    split_hash = _geometry_split_hash(train_geoms, val_geoms, test_geoms)
    return {
        "train_recs": train_recs,
        "val_recs": val_recs,
        "test_recs": test_recs,
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "test_geoms": test_geoms,
        "split_hash": split_hash,
        "dataset_fingerprint": train_load_stats.get("dataset_fingerprint"),
        "load_stats": {"train": train_load_stats, "test": test_load_stats},
    }


def _record_symmetry_factor(rec: dict) -> float | None:
    """Resolve explicit symmetry factor metadata from a precomputed shard record."""
    if "symmetry_factor" in rec and rec["symmetry_factor"] is not None:
        return float(rec["symmetry_factor"])
    if "half_model" in rec and rec["half_model"] is not None:
        return 2.0 if (bool(rec["half_model"]) and bool(rec.get("symmetry", True))) else 1.0
    return None


class PrecomputedAeroDataset(Dataset):
    """In-memory dataset of precomputed DPanel + optional projected RANS / sparse tap / load cases."""

    def __init__(
        self,
        records: list[dict],
        *,
        integral_only_geoms: set[str] | None = None,
        taps_only_geoms: set[str] | None = None,
        n_taps: int = 32,
        seed: int = 0,
    ) -> None:
        self.records = records
        self.integral_only = integral_only_geoms or set()
        self.taps_only = taps_only_geoms or set()
        self.n_taps = int(n_taps)
        rng = np.random.default_rng(seed)
        self._geom_cache: dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._derived_cache: dict[int, dict[str, object]] = {}
        self.geom_tap_indices: dict[tuple[str, str, str], np.ndarray] = {}
        self._mesh_hashes: list[str] = []

        # Precompute geometry metadata and FIXED per-geometry simulated pressure-tap ports
        # keyed by content-addressed (dataset, geom_name, mesh_sha16).
        geom_face_count: dict[tuple[str, str, str], int] = {}
        for rec in records:
            m_sha = _record_mesh_hash(rec)
            self._mesh_hashes.append(m_sha)
            gkey = (str(rec.get("dataset", "")), str(rec["geom_name"]), m_sha)
            n_f = int(rec["faces"].shape[0])
            if gkey not in geom_face_count:
                geom_face_count[gkey] = n_f
            if gkey not in self._geom_cache:
                nbr_t = rec["neighbors"].to(torch.long)
                nmask_t = rec["neighbor_mask"].to(torch.bool)
                comp_t = (
                    sanitize_aero_component_id(
                        rec["component_id"], nbr_t, nmask_t, rec["xyz"], rec["faces"]
                    )
                    if "component_id" in rec
                    else face_connected_components(nbr_t, nmask_t)
                )
                g1 = surface_geometry_from_xyz(
                    rec["xyz"].to(torch.float32),
                    rec["faces"].to(torch.long),
                    neighbors=nbr_t,
                    neighbor_mask=nmask_t,
                    ref_area=float(rec.get("ref_area", 1.0)),
                    ref_chord=float(rec.get("ref_chord", 1.0)),
                    ref_point=tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                    component_id=comp_t,
                    symmetry_factor=_record_symmetry_factor(rec),
                )
                self._geom_cache[gkey] = (
                    g1.centers[0],
                    g1.normals[0],
                    g1.areas[0],
                    comp_t,
                    float(g1.symmetry_factor[0].item()) if g1.symmetry_factor is not None else 1.0,
                )

        for gkey in sorted(geom_face_count):
            n_f = geom_face_count[gkey]
            k = min(self.n_taps, n_f)
            self.geom_tap_indices[gkey] = np.sort(rng.choice(n_f, size=k, replace=False).astype(np.int64))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        ds = str(rec.get("dataset", ""))
        gname = str(rec["geom_name"])
        gkey = (ds, gname, self._mesh_hashes[idx])
        ns_gname = f"{ds}:{gname}" if ds else gname
        mode = "full"
        if gname in self.integral_only or ns_gname in self.integral_only:
            mode = "integral_only"
        elif gname in self.taps_only or ns_gname in self.taps_only:
            mode = "taps_only"
        centers, normals, areas, comp_id, sym_fac = self._geom_cache[gkey]
        out_item = {
            **rec,
            "sensor_mode": mode,
            "tap_idx": self.geom_tap_indices[gkey],
            "_centers": centers,
            "_normals": normals,
            "_areas": areas,
            "_component_id": comp_id,
            "_symmetry_factor": sym_fac,
        }
        if idx in self._derived_cache:
            out_item["_derived"] = self._derived_cache[idx]
        return out_item

    @torch.no_grad()
    def precompute_exact_derived(
        self,
        device: torch.device,
        *,
        feature_version: str = "v5",
        batch_size: int = 16,
    ) -> None:
        """Cache static Exact-Mode ``DerivedPanelFeatures`` once on CPU across all records."""
        self._derived_cache.clear()
        n_tot = len(self.records)
        if n_tot == 0:
            return
        for s0 in range(0, n_tot, max(1, int(batch_size))):
            s1 = min(n_tot, s0 + max(1, int(batch_size)))
            items = [self[i] for i in range(s0, s1)]
            b = _to_device(_collate_cases(items), device)
            d = build_derived_features(
                b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version=feature_version
            )
            for k_i, idx in enumerate(range(s0, s1)):
                nf = int(self.records[idx]["faces"].shape[0])
                self._derived_cache[idx] = {
                    "geom_features": d.geom_features[k_i, :nf].detach().cpu(),
                    "phys_features": d.phys_features[k_i, :nf].detach().cpu(),
                    "global_cond": d.global_cond[k_i].detach().cpu(),
                    "cp_panel": d.cp_panel[k_i, :nf].detach().cpu(),
                    "u_e_tan": d.u_e_tan[k_i, :nf].detach().cpu(),
                    "grad_cp": d.grad_cp[k_i, :nf].detach().cpu(),
                    "m_loc": d.m_loc[k_i, :nf].detach().cpu(),
                    "re_x": d.re_x[k_i, :nf].detach().cpu(),
                    "cf_base": d.cf_base[k_i, :nf].detach().cpu(),
                    "max_local_mach": d.max_local_mach[k_i].detach().cpu(),
                    "s1_hat": d.s1_hat[k_i, :nf].detach().cpu() if d.s1_hat is not None else None,
                    "t2_hat": d.t2_hat[k_i, :nf].detach().cpu() if d.t2_hat is not None else None,
                    "phi_panel": d.phi_panel[k_i, :nf].detach().cpu() if d.phi_panel is not None else None,
                    "feature_version": str(d.feature_version),
                }


def _extract_real_taps(item: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Normalize optional real tap observations on a record to ``([M, K], [M, K], [M], [M])``."""
    if not _record_has_real_taps(item):
        return None
    t_idx = torch.as_tensor(item["tap_face_idx"], dtype=torch.long)
    if t_idx.ndim == 1:
        t_idx = t_idx.unsqueeze(-1)
    m, k = int(t_idx.shape[0]), int(t_idx.shape[1])
    if "tap_weights" in item:
        t_w = torch.as_tensor(item["tap_weights"], dtype=torch.float32)
        if t_w.ndim == 1:
            t_w = t_w.unsqueeze(-1)
    else:
        t_w = torch.full((m, k), 1.0 / max(k, 1), dtype=torch.float32)
    t_cp = torch.as_tensor(item["tap_cp"], dtype=torch.float32).reshape(m)
    if "tap_mask" in item:
        t_m = torch.as_tensor(item["tap_mask"], dtype=torch.bool).reshape(m)
    else:
        t_m = torch.ones((m,), dtype=torch.bool)
    t_m = t_m & torch.isfinite(t_cp) & torch.isfinite(t_w).all(dim=-1)
    t_cp_clean = torch.where(t_m, t_cp, torch.zeros_like(t_cp))
    t_w_clean = torch.where(t_m.unsqueeze(-1), t_w, torch.zeros_like(t_w))
    return t_idx, t_w_clean, t_cp_clean, t_m


def _collate_cases(batch: list[dict]) -> dict[str, object]:
    """Collate variable-face-count closed meshes and heterogeneous real/simulated sensors."""
    bsz = len(batch)
    n_max = max(int(item["faces"].shape[0]) for item in batch)
    v_max = max(int(item["xyz"].shape[0]) for item in batch)

    real_taps_list = [_extract_real_taps(item) for item in batch]
    m_taps = 1
    k_taps = 1
    for item, rt in zip(batch, real_taps_list):
        if rt is not None:
            m_taps = max(m_taps, int(rt[0].shape[0]))
            k_taps = max(k_taps, int(rt[0].shape[1]))
        elif "tap_idx" in item:
            m_taps = max(m_taps, int(len(item["tap_idx"])))

    xyz_pad = torch.zeros((bsz, v_max, 3), dtype=torch.float32)
    faces_pad = torch.zeros((bsz, n_max, 3), dtype=torch.long)
    vert_valid = torch.zeros((bsz, v_max), dtype=torch.bool)
    load_grad_xyz = torch.zeros((bsz, 3, v_max, 3), dtype=torch.float32)
    has_vjp = torch.zeros((bsz,), dtype=torch.bool)

    centers = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
    normals = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
    normals[..., 2] = 1.0
    areas = torch.zeros((bsz, n_max), dtype=torch.float32)
    neighbors = torch.zeros((bsz, n_max, 3), dtype=torch.long)
    neighbor_mask = torch.zeros((bsz, n_max, 3), dtype=torch.bool)
    component_id = torch.zeros((bsz, n_max), dtype=torch.long)
    valid = torch.zeros((bsz, n_max), dtype=torch.bool)
    ref_area = torch.ones((bsz,), dtype=torch.float32)
    ref_chord = torch.ones((bsz,), dtype=torch.float32)
    ref_point = torch.zeros((bsz, 3), dtype=torch.float32)
    symmetry_factor = torch.ones((bsz,), dtype=torch.float32)

    has_panel = torch.ones(bsz, dtype=torch.bool)
    cp_panel = torch.zeros((bsz, n_max), dtype=torch.float32)
    u_e_panel = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
    phi_panel = torch.zeros((bsz, n_max), dtype=torch.float32)
    has_any_phi = any("phi_panel" in it and it["phi_panel"] is not None for it in batch)
    has_any_te = any("te_top_face" in it and it["te_top_face"] is not None and len(it["te_top_face"]) > 0 for it in batch)
    m_te_max = max((int(len(it["te_top_face"])) for it in batch if "te_top_face" in it and it["te_top_face"] is not None), default=0) if has_any_te else 0
    te_top_face = torch.zeros((bsz, m_te_max, 2), dtype=torch.long) if has_any_te else None
    te_bot_face = torch.zeros((bsz, m_te_max, 2), dtype=torch.long) if has_any_te else None
    te_pos_a = torch.zeros((bsz, m_te_max, 3), dtype=torch.float32) if has_any_te else None
    te_pos_b = torch.zeros((bsz, m_te_max, 3), dtype=torch.float32) if has_any_te else None
    te_comp_id = torch.zeros((bsz, m_te_max), dtype=torch.long) if has_any_te else None
    te_valid = torch.zeros((bsz, m_te_max), dtype=torch.bool) if has_any_te else None
    has_any_disk_vel = any(it.get("disk_vel") is not None for it in batch)
    has_any_disk_dcp0 = any(it.get("disk_dcp0") is not None for it in batch)
    disk_vel = torch.zeros((bsz, n_max, 3), dtype=torch.float32) if has_any_disk_vel else None
    disk_dcp0 = torch.zeros((bsz, n_max), dtype=torch.float32) if has_any_disk_dcp0 else None
    cp_rans = torch.zeros((bsz, n_max), dtype=torch.float32)
    cf_rans = torch.zeros((bsz, n_max, 3), dtype=torch.float32)

    surface_support = torch.ones_like(cp_rans)
    has_surface_cp = torch.zeros((bsz,), dtype=torch.bool)
    has_surface_cf = torch.zeros((bsz,), dtype=torch.bool)
    tap_face_idx = torch.zeros((bsz, m_taps, k_taps), dtype=torch.long)
    tap_weights = torch.zeros((bsz, m_taps, k_taps), dtype=torch.float32)
    tap_cp = torch.zeros((bsz, m_taps), dtype=torch.float32)
    tap_mask = torch.zeros((bsz, m_taps), dtype=torch.bool)
    integral_loads = torch.zeros((bsz, 3), dtype=torch.float32)
    integral_mask = torch.zeros((bsz, 3), dtype=torch.bool)

    alphas = torch.zeros((bsz,), dtype=torch.float32)
    machs = torch.zeros((bsz,), dtype=torch.float32)
    panel_machs = torch.zeros((bsz,), dtype=torch.float32)
    reynolds = torch.zeros((bsz,), dtype=torch.float32)
    case_names: list[str] = []
    geom_names: list[str] = []
    datasets: list[str] = []

    for b, (item, rt) in enumerate(zip(batch, real_taps_list)):
        case_names.append(str(item.get("case_name", f"case_{b}")))
        geom_names.append(str(item.get("geom_name", f"geom_{b}")))
        datasets.append(str(item.get("dataset", "unknown")))
        n_f = int(item["faces"].shape[0])
        n_v = int(item["xyz"].shape[0])
        xyz_pad[b, :n_v] = item["xyz"].to(torch.float32)
        faces_pad[b, :n_f] = item["faces"].to(torch.long)
        vert_valid[b, :n_v] = True
        if valid_teacher_vjp(item):
            load_grad_xyz[b, :, :n_v] = item["load_grad_xyz"].to(torch.float32)
            has_vjp[b] = True
        ref_area[b] = float(item.get("ref_area", 1.0))
        ref_chord[b] = float(item.get("ref_chord", 1.0))
        rp = item.get("ref_point", (0.0, 0.0, 0.0))
        ref_point[b] = torch.as_tensor(rp, dtype=torch.float32)

        if "_centers" in item:
            centers[b, :n_f] = item["_centers"]
            normals[b, :n_f] = item["_normals"]
            areas[b, :n_f] = item["_areas"]
            component_id[b, :n_f] = item["_component_id"]
            symmetry_factor[b] = float(item.get("_symmetry_factor", 1.0))
        else:
            nbr_t = item["neighbors"].to(torch.long)
            nmask_t = item["neighbor_mask"].to(torch.bool)
            if "_sanitized_cid" in item:
                comp_t = item["_sanitized_cid"]
            elif "component_id" in item:
                comp_t = sanitize_aero_component_id(
                    item["component_id"], nbr_t, nmask_t, item["xyz"], item["faces"]
                )
                item["_sanitized_cid"] = comp_t
            else:
                comp_t = face_connected_components(nbr_t, nmask_t)
                item["_sanitized_cid"] = comp_t
            g1 = surface_geometry_from_xyz(
                item["xyz"].to(torch.float32),
                item["faces"].to(torch.long),
                neighbors=nbr_t,
                neighbor_mask=nmask_t,
                ref_area=float(ref_area[b]),
                ref_chord=float(ref_chord[b]),
                ref_point=tuple(float(v) for v in ref_point[b].tolist()),
                component_id=comp_t,
                symmetry_factor=_record_symmetry_factor(item),
            )
            centers[b, :n_f] = g1.centers[0]
            normals[b, :n_f] = g1.normals[0]
            areas[b, :n_f] = g1.areas[0]
            component_id[b, :n_f] = comp_t
            symmetry_factor[b] = float(g1.symmetry_factor[0].item()) if g1.symmetry_factor is not None else 1.0
        neighbors[b, :n_f] = item["neighbors"].to(torch.long)
        neighbor_mask[b, :n_f] = item["neighbor_mask"].to(torch.bool)
        valid[b, :n_f] = True

        has_panel[b] = item.get("has_panel_valid") is not False and "cp_panel" in item
        if "cp_panel" in item:
            cp_panel[b, :n_f] = item["cp_panel"]
            u_e_panel[b, :n_f] = item["u_e_panel"]
        if has_any_phi and item.get("phi_panel") is not None:
            phi_panel[b, :n_f] = item["phi_panel"].to(torch.float32)
        if has_any_te and item.get("te_top_face") is not None and len(item["te_top_face"]) > 0:
            mt = int(len(item["te_top_face"]))
            for key, target in (("te_top_face", te_top_face), ("te_bot_face", te_bot_face)):
                indices = item[key].long()
                if indices.shape == (mt,):  # single-edge legacy diagnostics
                    indices = indices[:, None].expand(-1, 2)
                if indices.shape != (mt, 2) or (indices < 0).any() or (indices >= n_f).any():
                    raise ValueError(f"Invalid trailing-edge support: {key}")
                target[b, :mt] = indices
            te_pos_a[b, :mt] = item["te_pos_a"].to(torch.float32)
            te_pos_b[b, :mt] = item["te_pos_b"].to(torch.float32)
            te_comp_id[b, :mt] = item["te_comp_id"].to(torch.long)
            te_valid[b, :mt] = item["te_valid"].to(torch.bool)
        if has_any_disk_vel and item.get("disk_vel") is not None:
            disk_vel[b, :n_f] = torch.as_tensor(item["disk_vel"], dtype=torch.float32)
        if has_any_disk_dcp0 and item.get("disk_dcp0") is not None:
            disk_dcp0[b, :n_f] = torch.as_tensor(item["disk_dcp0"], dtype=torch.float32)

        if "surface_support" in item:
            support = torch.as_tensor(item["surface_support"])
            if support.shape != (n_f,) or not ((support >= 0) & (support <= 1)).all():
                raise ValueError("Invalid RANS wall support")
            surface_support[b, :n_f] = support
        rec_has_cp = bool(item.get("has_surface_cp", "cp_rans" in item)) and ("cp_rans" in item)
        rec_has_cf = bool(item.get("has_surface_cf", "cf_rans" in item)) and ("cf_rans" in item)
        rec_has_loads = "loads_rans" in item
        if rec_has_cp:
            cp_rans[b, :n_f] = item["cp_rans"]
        if rec_has_cf:
            cf_rans[b, :n_f] = item["cf_rans"]
        if rec_has_loads:
            integral_loads[b] = item["loads_rans"]
            rec_int_mask = (
                item["integral_mask"].to(torch.bool)
                if "integral_mask" in item
                else torch.ones((3,), dtype=torch.bool)
            )
        else:
            rec_int_mask = torch.zeros((3,), dtype=torch.bool)

        def _assign_real_taps() -> None:
            if rt is None:
                return
            t_idx, t_w, t_cp_v, t_m = rt
            m_cur, k_cur = int(t_idx.shape[0]), int(t_idx.shape[1])
            tap_face_idx[b, :m_cur, :k_cur] = t_idx
            tap_weights[b, :m_cur, :k_cur] = t_w
            tap_cp[b, :m_cur] = t_cp_v
            tap_mask[b, :m_cur] = t_m

        smode = item.get("sensor_mode", "full")
        if smode == "full":
            has_surface_cp[b] = rec_has_cp
            has_surface_cf[b] = rec_has_cf
            integral_mask[b] = rec_int_mask
            _assign_real_taps()
        elif smode == "taps_only":
            if rt is not None:
                _assign_real_taps()
            elif rec_has_cp and "tap_idx" in item:
                t_idx = torch.as_tensor(item["tap_idx"], dtype=torch.long)
                k = len(t_idx)
                tap_face_idx[b, :k, 0] = t_idx
                tap_weights[b, :k, 0] = 1.0
                tap_cp[b, :k] = item["cp_rans"][t_idx]
                tap_mask[b, :k] = True
        elif smode == "integral_only":
            if rec_has_loads:
                integral_mask[b, 0] = bool(rec_int_mask[0])
                integral_mask[b, 1] = bool(rec_int_mask[1])
                integral_mask[b, 2] = False

        alphas[b] = float(item["alpha_deg"])
        machs[b] = float(item["mach"])
        panel_machs[b] = float(item.get("panel_mach", item["mach"]))
        reynolds[b] = float(item["reynolds"])

    geom = SurfaceGeometry(
        centers=centers,
        normals=normals,
        areas=areas,
        neighbors=neighbors,
        neighbor_mask=neighbor_mask,
        valid=valid,
        ref_area=ref_area,
        ref_chord=ref_chord,
        ref_length=ref_chord,
        ref_point=ref_point,
        component_id=component_id,
        symmetry_factor=symmetry_factor,
        te_top_face=te_top_face,
        te_bot_face=te_bot_face,
        te_pos_a=te_pos_a,
        te_pos_b=te_pos_b,
        te_comp_id=te_comp_id,
        te_valid=te_valid,
        disk_vel=disk_vel,
        disk_dcp0=disk_dcp0,
    )
    outlet = PanelOutlet(cp=cp_panel, u_e=u_e_panel, phi=(phi_panel if has_any_phi else None))
    targets = {
        "surface_support": surface_support,
        "surface_cp": cp_rans,
        "has_surface_cp": has_surface_cp,
        "surface_cf": cf_rans,
        "has_surface_cf": has_surface_cf,
        "tap_face_idx": tap_face_idx,
        "tap_weights": tap_weights,
        "tap_cp": tap_cp,
        "tap_mask": tap_mask,
        "integral_loads": integral_loads,
        "integral_mask": integral_mask,
    }
    derived_pad: DerivedPanelFeatures | None = None
    if bsz > 0 and all("_derived" in it for it in batch):
        d0 = batch[0]["_derived"]
        dg = int(d0["geom_features"].shape[-1])
        dp = int(d0["phys_features"].shape[-1])
        dc = int(d0["global_cond"].shape[-1])
        gf_p = torch.zeros((bsz, n_max, dg), dtype=torch.float32)
        pf_p = torch.zeros((bsz, n_max, dp), dtype=torch.float32)
        gc_p = torch.zeros((bsz, dc), dtype=torch.float32)
        cpp_p = torch.zeros((bsz, n_max), dtype=torch.float32)
        uet_p = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
        gcp_p = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
        ml_p = torch.zeros((bsz, n_max), dtype=torch.float32)
        rex_p = torch.full((bsz, n_max), 1e3, dtype=torch.float32)
        cfb_p = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
        mlm_p = torch.zeros((bsz,), dtype=torch.float32)
        s1_p = torch.zeros((bsz, n_max, 3), dtype=torch.float32) if d0["s1_hat"] is not None else None
        t2_p = torch.zeros((bsz, n_max, 3), dtype=torch.float32) if d0["t2_hat"] is not None else None
        ph_p = torch.zeros((bsz, n_max), dtype=torch.float32) if d0["phi_panel"] is not None else None
        for bi, it in enumerate(batch):
            dd = it["_derived"]
            nf_i = int(dd["geom_features"].shape[0])
            gf_p[bi, :nf_i] = dd["geom_features"]
            pf_p[bi, :nf_i] = dd["phys_features"]
            gc_p[bi] = dd["global_cond"]
            cpp_p[bi, :nf_i] = dd["cp_panel"]
            uet_p[bi, :nf_i] = dd["u_e_tan"]
            gcp_p[bi, :nf_i] = dd["grad_cp"]
            ml_p[bi, :nf_i] = dd["m_loc"]
            rex_p[bi, :nf_i] = dd["re_x"]
            cfb_p[bi, :nf_i] = dd["cf_base"]
            mlm_p[bi] = dd["max_local_mach"]
            if s1_p is not None and dd["s1_hat"] is not None:
                s1_p[bi, :nf_i] = dd["s1_hat"]
            if t2_p is not None and dd["t2_hat"] is not None:
                t2_p[bi, :nf_i] = dd["t2_hat"]
            if ph_p is not None and dd["phi_panel"] is not None:
                ph_p[bi, :nf_i] = dd["phi_panel"]
        derived_pad = DerivedPanelFeatures(
            geom_features=gf_p,
            phys_features=pf_p,
            global_cond=gc_p,
            cp_panel=cpp_p,
            u_e_tan=uet_p,
            grad_cp=gcp_p,
            m_loc=ml_p,
            re_x=rex_p,
            cf_base=cfb_p,
            max_local_mach=mlm_p,
            s1_hat=s1_p,
            t2_hat=t2_p,
            phi_panel=ph_p,
            feature_version=str(d0["feature_version"]),
        )
    return {
        "geom": geom,
        "derived": derived_pad,
        "xyz": xyz_pad,
        "faces": faces_pad,
        "vert_valid": vert_valid,
        "load_grad_xyz": load_grad_xyz,
        "has_vjp": has_vjp,
        "has_panel": has_panel,
        "outlet": outlet,
        "targets": targets,
        "alpha_deg": alphas,
        "mach": machs,
        "panel_mach": panel_machs,
        "reynolds": reynolds,
        "case_names": case_names,
        "geom_names": geom_names,
        "datasets": datasets,
    }


def _to_device(batch: dict, device: torch.device) -> dict:
    g = batch["geom"]
    geom_d = SurfaceGeometry(
        centers=g.centers.to(device),
        normals=g.normals.to(device),
        areas=g.areas.to(device),
        neighbors=g.neighbors.to(device),
        neighbor_mask=g.neighbor_mask.to(device),
        valid=g.valid.to(device),
        ref_area=g.ref_area.to(device),
        ref_chord=g.ref_chord.to(device),
        ref_length=g.ref_length.to(device),
        ref_point=g.ref_point.to(device),
        component_id=g.component_id.to(device) if g.component_id is not None else None,
        symmetry_factor=g.symmetry_factor.to(device) if g.symmetry_factor is not None else None,
        te_top_face=g.te_top_face.to(device) if g.te_top_face is not None else None,
        te_bot_face=g.te_bot_face.to(device) if g.te_bot_face is not None else None,
        te_pos_a=g.te_pos_a.to(device) if g.te_pos_a is not None else None,
        te_pos_b=g.te_pos_b.to(device) if g.te_pos_b is not None else None,
        te_comp_id=g.te_comp_id.to(device) if g.te_comp_id is not None else None,
        te_valid=g.te_valid.to(device) if g.te_valid is not None else None,
        disk_vel=g.disk_vel.to(device) if g.disk_vel is not None else None,
        disk_dcp0=g.disk_dcp0.to(device) if g.disk_dcp0 is not None else None,
    )
    o = batch["outlet"]
    outlet_d = PanelOutlet(
        cp=o.cp.to(device),
        u_e=o.u_e.to(device),
        phi=o.phi.to(device) if o.phi is not None else None,
    )
    d_in = batch.get("derived")
    derived_d = (
        DerivedPanelFeatures(
            geom_features=d_in.geom_features.to(device),
            phys_features=d_in.phys_features.to(device),
            global_cond=d_in.global_cond.to(device),
            cp_panel=d_in.cp_panel.to(device),
            u_e_tan=d_in.u_e_tan.to(device),
            grad_cp=d_in.grad_cp.to(device),
            m_loc=d_in.m_loc.to(device),
            re_x=d_in.re_x.to(device),
            cf_base=d_in.cf_base.to(device),
            max_local_mach=d_in.max_local_mach.to(device),
            s1_hat=d_in.s1_hat.to(device) if d_in.s1_hat is not None else None,
            t2_hat=d_in.t2_hat.to(device) if d_in.t2_hat is not None else None,
            phi_panel=d_in.phi_panel.to(device) if d_in.phi_panel is not None else None,
            feature_version=d_in.feature_version,
        )
        if d_in is not None
        else None
    )
    targets_d = {k: v.to(device) for k, v in batch["targets"].items()}
    return {
        "geom": geom_d,
        "derived": derived_d,
        "xyz": batch["xyz"].to(device),
        "faces": batch["faces"].to(device),
        "vert_valid": batch["vert_valid"].to(device),
        "load_grad_xyz": batch["load_grad_xyz"].to(device),
        "has_vjp": batch["has_vjp"].to(device),
        "has_panel": batch["has_panel"],
        "outlet": outlet_d,
        "targets": targets_d,
        "alpha_deg": batch["alpha_deg"].to(device),
        "mach": batch["mach"].to(device),
        "panel_mach": batch.get("panel_mach", batch["mach"]).to(device),
        "reynolds": batch["reynolds"].to(device),
        "case_names": batch.get("case_names", []),
        "geom_names": batch.get("geom_names", []),
        "datasets": batch.get("datasets", []),
    }


def _build_diff_geom(batch: dict, xyz_req: torch.Tensor) -> SurfaceGeometry:
    g = batch["geom"]
    return surface_geometry_from_xyz(
        xyz_req,
        batch["faces"],
        neighbors=g.neighbors,
        neighbor_mask=g.neighbor_mask,
        ref_area=g.ref_area,
        ref_chord=g.ref_chord,
        ref_length=g.ref_length,
        ref_point=g.ref_point,
        valid=g.valid,
        component_id=g.component_id,
        symmetry_factor=g.symmetry_factor,
        te_top_face=g.te_top_face,
        te_bot_face=g.te_bot_face,
        te_pos_a=g.te_pos_a,
        te_pos_b=g.te_pos_b,
        te_comp_id=g.te_comp_id,
        te_valid=g.te_valid,
        disk_vel=g.disk_vel,
        disk_dcp0=g.disk_dcp0,
    )


def _vjp_gradient_metrics(
    g_pred: torch.Tensor,
    g_tgt: torch.Tensor,
    vert_valid: torch.Tensor,
    has_vjp: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Relative L2 and cosine alignment between predicted and reference d(CL,CD,CMy)/dxyz."""
    mask_b = has_vjp.to(dtype=torch.bool)
    gp = g_pred[mask_b]
    gt = g_tgt[mask_b]
    vm = vert_valid[mask_b].to(dtype=gp.dtype)[:, None, :]

    diff2 = ((gp - gt).square().sum(dim=-1) * vm).sum(dim=-1)
    ref2 = (gt.square().sum(dim=-1) * vm).sum(dim=-1).clamp_min(1e-6)
    pred2 = (gp.square().sum(dim=-1) * vm).sum(dim=-1).clamp_min(1e-12)
    dot = ((gp * gt).sum(dim=-1) * vm).sum(dim=-1)

    rel_l2 = torch.sqrt(diff2 / ref2 + 1e-12)
    cos = dot / torch.sqrt(pred2 * ref2)
    loss = (diff2 / ref2).mean() + 0.5 * (1.0 - cos).mean()
    return {"loss": loss, "rel_l2": rel_l2, "cos": cos}


def composite_aero_score(
    val_m: dict,
    *,
    required_metrics: tuple[str, ...] = ("CL_mae", "CD_counts_mae"),
) -> float:
    """Unified multi-metric validation selection score that fails closed on missing required labels."""
    missing_req = [m for m in required_metrics if val_m.get(m) is None]
    if missing_req:
        raise ValueError(
            f"Cannot compute selection score: required validation metrics are missing (None): "
            f"{missing_req} (valid_counts={val_m.get('valid_counts')}, "
            f"missing_reasons={val_m.get('missing_reasons')})"
        )

    terms: list[float] = []
    weights = (
        ("CL_mae", 1.0),
        ("CD_counts_mae", 0.002),
        ("CD_counts_p95", 0.0005),
        ("CMy_mae", 2.0),
        ("Cp_rmse", 0.35),
        ("Cf_rmse", 25.0),
    )
    for key, w in weights:
        val = val_m.get(key)
        if val is not None:
            terms.append(w * float(val))
    if val_m.get("Cp_rmse") is None and val_m.get("taps_rmse") is not None:
        terms.append(0.35 * float(val_m["taps_rmse"]))
    if not terms:
        raise ValueError("Cannot compute selection score: zero valid metrics available")
    max_viol = val_m.get("max_constraint_violation")
    if max_viol is not None:
        terms.append(5.0 * max(0.0, float(max_viol)))
    return float(sum(terms))


def _masked_mean(vals: torch.Tensor, m: torch.Tensor, scale: float = 1.0) -> float | None:
    return float(vals[m].mean() * scale) if bool(m.any()) else None


def _masked_q95(vals: torch.Tensor, m: torch.Tensor, scale: float = 1.0) -> float | None:
    return float(torch.quantile(vals[m].double(), 0.95) * scale) if bool(m.any()) else None


@torch.no_grad()
def fit_calibrated_risk_monitor(
    model: HybridAeroModel,
    fit_loader,
    device: torch.device,
    *,
    threshold_counts: float = 25.0,
    use_fast_mode: bool = False,
) -> dict[str, float]:
    """Fit ``CalibratedRiskMonitor`` via 5-fold group CV strictly inside ``fit_loader``."""
    model.eval()
    fv = str(getattr(model, "feature_version", "v5"))
    summaries: list[torch.Tensor] = []
    cd_errs: list[torch.Tensor] = []
    has_cds: list[torch.Tensor] = []
    cp_rmses: list[torch.Tensor] = []
    has_cps: list[torch.Tensor] = []
    group_ids: list[str] = []

    for raw in fit_loader:
        b = _to_device(raw, device)
        bsz = int(b["alpha_deg"].shape[0])
        out = model(
            b["geom"],
            b["alpha_deg"],
            b["mach"],
            b["reynolds"],
            panel_outlet=None if use_fast_mode else b["outlet"],
            precomputed_derived=None if use_fast_mode else b.get("derived"),
        )
        maha_d = out["guards"].get("mahalanobis_distance")
        r_sum = build_risk_summary(
            b["geom"],
            out["derived"],
            out["delta_cp"],
            out["delta_cf"],
            mahalanobis_distance=maha_d,
            feature_version=fv,
        )
        tgt_cd = b["targets"]["integral_loads"][:, 1]
        cd_e = (out["CD"] - tgt_cd).abs() * 1e4
        h_cd = b["targets"]["integral_mask"][:, 1].to(torch.bool)

        w = b["geom"].areas * b["geom"].valid.float()
        wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cp_r = torch.sqrt(((out["cp"] - b["targets"]["surface_cp"]).square() * wn).sum(dim=1))
        h_cp = b["targets"]["has_surface_cp"].to(torch.bool)

        summaries.append(r_sum.cpu())
        cd_errs.append(cd_e.cpu())
        has_cds.append(h_cd.cpu())
        cp_rmses.append(cp_r.cpu())
        has_cps.append(h_cp.cpu())
        ds_b = b.get("datasets") or ["unknown"] * bsz
        gn_b = b.get("geom_names") or [f"geom_{i}" for i in range(bsz)]
        group_ids.extend(f"{ds}:{gn}" for ds, gn in zip(ds_b, gn_b))

    target_monitor = model.fast_risk_monitor if use_fast_mode else model.risk_monitor
    return target_monitor.fit(
        torch.cat(summaries, dim=0).to(device),
        torch.cat(cd_errs, dim=0).to(device),
        has_cd=torch.cat(has_cds, dim=0).to(device),
        cp_rmse=torch.cat(cp_rmses, dim=0).to(device),
        has_cp=torch.cat(has_cps, dim=0).to(device),
        group_ids=group_ids,
        threshold_counts=threshold_counts,
    )


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    sensors: VirtualSensorSuite,
    device: torch.device,
    *,
    al: AphynityAugmentedLagrangian | None = None,
    use_fast_mode: bool = False,
    return_per_case: bool = False,
) -> dict:
    """Evaluate any P3 aero model with sample-weighted aggregation and null-safe missing metrics."""
    model.eval()
    is_hybrid = isinstance(model, HybridAeroModel)

    cl_errs, cd_errs, cm_errs = [], [], []
    cdp_errs, cdf_errs = [], []
    base_cl_errs, base_cd_errs, base_cm_errs = [], [], []
    has_panel_all = []
    cp_rmses, cf_rmses, cf_raw_rmses = [], [], []
    tap_sq_errs_all, tap_abs_errs_all = [], []
    tap_case_sq_sums, tap_case_abs_sums, tap_case_counts = [], [], []
    has_cp_all, has_cf_all, int_mask_all = [], [], []
    alphas_all, machs_all = [], []
    datasets_all: list[str] = []
    ood_flags, ood_valid_flags, shock_flags = [], [], []
    risk_flags, risk_valid_flags, comb_flags = [], [], []
    sensor_num: dict[str, float] = {}
    sensor_den: dict[str, int] = {}
    h1_num = 0.0
    h1_den = 0
    per_case_rows: list[dict] = []

    for raw in loader:
        b = _to_device(raw, device)
        bsz = int(b["alpha_deg"].shape[0])
        if is_hybrid:
            out = model(
                b["geom"],
                b["alpha_deg"],
                b["mach"],
                b["reynolds"],
                panel_outlet=None if use_fast_mode else b["outlet"],
            )
            cp_base = out["cp_panel"]
            cf_base = out["cf_base"]
        else:
            out = model(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"])
            d_base = build_derived_features(
                b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"],
                feature_version=str(getattr(model, "feature_version", "v5")),
            )
            cp_base = d_base.cp_panel
            cf_base = d_base.cf_base

        sens = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"])
        sens_counts = sens["denominators"]
        for k, v in sens["losses"].items():
            if sens["active"].get(k, False):
                cnt = int(sens_counts.get(k, bsz))
                if cnt > 0:
                    sensor_num[k] = sensor_num.get(k, 0.0) + float(v.detach().cpu()) * cnt
                    sensor_den[k] = sensor_den.get(k, 0) + cnt

        tgt = b["targets"]["integral_loads"]
        int_m_b = b["targets"]["integral_mask"].to(torch.bool).cpu()
        cl_e_b = (out["CL"] - tgt[:, 0]).abs().cpu()
        cd_e_b = (out["CD"] - tgt[:, 1]).abs().cpu()
        cm_e_b = (out["CM_y"] - tgt[:, 2]).abs().cpu()
        cl_errs.append(cl_e_b)
        cd_errs.append(cd_e_b)
        cm_errs.append(cm_e_b)
        int_mask_all.append(int_m_b)

        tgt_surf_loads = integrate_surface_loads(
            b["targets"]["surface_cp"], b["targets"]["surface_cf"], b["geom"], b["alpha_deg"]
        )
        cdp_e_b = (out["CD_pressure"] - tgt_surf_loads["CD_pressure"]).abs().cpu()
        cdf_e_b = (out["CD_friction"] - tgt_surf_loads["CD_friction"]).abs().cpu()
        cdp_errs.append(cdp_e_b)
        cdf_errs.append(cdf_e_b)

        base_loads = integrate_surface_loads(cp_base, cf_base, b["geom"], b["alpha_deg"])
        bcl_e_b = (base_loads["CL"] - tgt[:, 0]).abs().cpu()
        bcd_e_b = (base_loads["CD"] - tgt[:, 1]).abs().cpu()
        bcm_e_b = (base_loads["CM_y"] - tgt[:, 2]).abs().cpu()
        panel_mask = b["has_panel"].cpu()
        has_panel_all.append(panel_mask)
        base_cl_errs.append(bcl_e_b)
        base_cd_errs.append(bcd_e_b)
        base_cm_errs.append(bcm_e_b)

        w = b["geom"].areas * b["geom"].valid.float()
        wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cp_r_b = torch.sqrt(((out["cp"] - b["targets"]["surface_cp"]).square() * wn).sum(dim=1)).cpu()
        cf_tgt_tan = project_tangential(b["targets"]["surface_cf"], b["geom"].normals)
        cf_r_b = torch.sqrt(((out["cf"] - cf_tgt_tan).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        cf_raw_b = torch.sqrt(((out["cf"] - b["targets"]["surface_cf"]).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        cp_rmses.append(cp_r_b)
        cf_rmses.append(cf_r_b)
        cf_raw_rmses.append(cf_raw_b)
        has_cp_b = b["targets"]["has_surface_cp"].to(torch.bool).cpu()
        has_cf_b = b["targets"]["has_surface_cf"].to(torch.bool).cpu()
        has_cp_all.append(has_cp_b)
        has_cf_all.append(has_cf_b)

        # Sparse pressure-tap evaluation (strictly masked, single GPU->CPU sync).
        t_mask_b = b["targets"]["tap_mask"].to(torch.bool)
        per_case_tap_rmse: list[float | None] = [None] * bsz
        per_case_n_taps: list[int] = [int(v) for v in t_mask_b.sum(dim=1).detach().cpu().tolist()]
        case_sq_s = torch.zeros((bsz,), dtype=torch.float64)
        case_abs_s = torch.zeros((bsz,), dtype=torch.float64)
        case_cnt_s = torch.tensor(per_case_n_taps, dtype=torch.long)
        if any(per_case_n_taps):
            pred_taps = sensors.sample_taps(out["cp"], b["targets"]["tap_face_idx"], b["targets"]["tap_weights"])
            tap_diff = (pred_taps - b["targets"]["tap_cp"]).detach().cpu()
            t_mask_cpu = t_mask_b.cpu()
            tap_sq_errs_all.append(tap_diff[t_mask_cpu].square())
            tap_abs_errs_all.append(tap_diff[t_mask_cpu].abs())
            for i in range(bsz):
                if per_case_n_taps[i] > 0:
                    di = tap_diff[i][t_mask_cpu[i]].double()
                    case_sq_s[i] = di.square().sum()
                    case_abs_s[i] = di.abs().sum()
                    per_case_tap_rmse[i] = float(torch.sqrt(di.square().mean()))
        tap_case_sq_sums.append(case_sq_s)
        tap_case_abs_sums.append(case_abs_s)
        tap_case_counts.append(case_cnt_s)
        ds_batch = b.get("datasets") or ["unknown"] * bsz
        datasets_all.extend(str(x) for x in ds_batch)

        h1_batch = float(surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"])["h1"].cpu())
        h1_num += h1_batch * bsz
        h1_den += bsz
        alphas_all.append(b["alpha_deg"].cpu())
        machs_all.append(b["mach"].cpu())

        guards = out["guards"]
        shock_b = guards["shock_onset_warning"].to(torch.float32).cpu()
        shock_flags.append(shock_b)
        q_mach_b = guards.get("q_local_mach")
        q_mach_cpu = q_mach_b.cpu() if q_mach_b is not None else None
        tm_cal = bool(guards.get("trust_monitor_calibrated", "ood_warning" in guards))
        ood_b = guards["ood_warning"].to(torch.float32).cpu() if (tm_cal and "ood_warning" in guards) else None
        maha_b = guards.get("mahalanobis_distance")
        maha_cpu = maha_b.cpu() if (tm_cal and maha_b is not None) else None
        if ood_b is not None:
            ood_flags.append(ood_b)
            ood_valid_flags.append(torch.ones((bsz,), dtype=torch.bool))
        else:
            ood_flags.append(torch.zeros((bsz,), dtype=torch.float32))
            ood_valid_flags.append(torch.zeros((bsz,), dtype=torch.bool))

        rm_cal = bool(guards.get("risk_monitor_calibrated", False))
        risk_b = guards["risk_warning"].to(torch.float32).cpu() if (rm_cal and "risk_warning" in guards) else None
        pred_cd_e_b = guards.get("pred_cd_err_counts")
        pred_cd_e_cpu = pred_cd_e_b.cpu() if (rm_cal and pred_cd_e_b is not None) else None
        if risk_b is not None:
            risk_flags.append(risk_b)
            risk_valid_flags.append(torch.ones((bsz,), dtype=torch.bool))
        else:
            risk_flags.append(torch.zeros((bsz,), dtype=torch.float32))
            risk_valid_flags.append(torch.zeros((bsz,), dtype=torch.bool))

        comb_b_raw = guards.get("combined_guard_warning")
        if comb_b_raw is not None:
            comb_b = comb_b_raw.to(torch.float32).cpu()
        else:
            comb_b = (
                (shock_b > 0.5)
                | ((ood_b > 0.5) if ood_b is not None else torch.zeros((bsz,), dtype=torch.bool))
                | ((risk_b > 0.5) if risk_b is not None else torch.zeros((bsz,), dtype=torch.bool))
            ).to(torch.float32)
        comb_flags.append(comb_b)

        if return_per_case:
            cnames = b.get("case_names") or [f"case_{i}" for i in range(bsz)]
            gnames = b.get("geom_names") or [f"geom_{i}" for i in range(bsz)]
            for i in range(bsz):
                has_cl_i = bool(int_m_b[i, 0])
                has_cd_i = bool(int_m_b[i, 1])
                has_cm_i = bool(int_m_b[i, 2])
                has_cp_i = bool(has_cp_b[i])
                has_cf_i = bool(has_cf_b[i])
                has_both_i = has_cp_i and has_cf_i
                per_case_rows.append(
                    {
                        "dataset": ds_batch[i],
                        "case_name": cnames[i],
                        "geom_name": gnames[i],
                        "alpha_deg": float(b["alpha_deg"][i].cpu()),
                        "mach": float(b["mach"][i].cpu()),
                        "reynolds": float(b["reynolds"][i].cpu()),
                        "pred_loads": [float(v) for v in out["loads"][i].detach().cpu().tolist()],
                        "tgt_loads": [
                            float(tgt[i, k].detach().cpu()) if bool(int_m_b[i, k]) else None for k in range(3)
                        ],
                        "has_CL": has_cl_i,
                        "has_CD": has_cd_i,
                        "has_CMy": has_cm_i,
                        "has_surface_cp": has_cp_i,
                        "has_surface_cf": has_cf_i,
                        "n_taps": per_case_n_taps[i],
                        "CL_err": float(cl_e_b[i]) if has_cl_i else None,
                        "CD_counts_err": float(cd_e_b[i] * 1e4) if has_cd_i else None,
                        "CD_pressure_counts_err": float(cdp_e_b[i] * 1e4) if has_both_i else None,
                        "CD_friction_counts_err": float(cdf_e_b[i] * 1e4) if has_both_i else None,
                        "CMy_err": float(cm_e_b[i]) if has_cm_i else None,
                        "base_CL_err": float(bcl_e_b[i]) if has_cl_i and panel_mask[i] else None,
                        "base_CD_counts_err": float(bcd_e_b[i] * 1e4) if has_cd_i and panel_mask[i] else None,
                        "base_CMy_err": float(bcm_e_b[i]) if has_cm_i and panel_mask[i] else None,
                        "Cp_rmse": float(cp_r_b[i]) if has_cp_i else None,
                        "Cf_rmse": float(cf_r_b[i]) if has_cf_i else None,
                        "tap_cp_rmse": per_case_tap_rmse[i],
                        "trust_monitor_calibrated": tm_cal,
                        "ood": (bool(ood_b[i] > 0.5) if ood_b is not None else None),
                        "maha_dist": (float(maha_cpu[i]) if maha_cpu is not None else None),
                        "q_local_mach": (float(q_mach_cpu[i]) if q_mach_cpu is not None else None),
                        "shock": bool(shock_b[i] > 0.5),
                        "risk_monitor_calibrated": rm_cal,
                        "risk": (bool(risk_b[i] > 0.5) if risk_b is not None else None),
                        "pred_cd_err_counts": (float(pred_cd_e_cpu[i]) if pred_cd_e_cpu is not None else None),
                        "combined_guard": bool(comb_b[i] > 0.5),
                    }
                )

    cl_e = torch.cat(cl_errs)
    cd_e = torch.cat(cd_errs)
    cm_e = torch.cat(cm_errs)
    cdp_e = torch.cat(cdp_errs)
    cdf_e = torch.cat(cdf_errs)
    bcl_e = torch.cat(base_cl_errs)
    bcd_e = torch.cat(base_cd_errs)
    bcm_e = torch.cat(base_cm_errs)
    cp_r = torch.cat(cp_rmses)
    cf_r = torch.cat(cf_rmses)
    cf_raw_r = torch.cat(cf_raw_rmses)
    int_m = torch.cat(int_mask_all, dim=0)
    base_m = int_m & torch.cat(has_panel_all)[:, None]
    cp_m = torch.cat(has_cp_all)
    cf_m = torch.cat(has_cf_all)
    surf_both = cp_m & cf_m
    aa = torch.cat(alphas_all)
    mm = torch.cat(machs_all)
    ood_cat = torch.cat(ood_flags)
    ood_v = torch.cat(ood_valid_flags)
    risk_cat = torch.cat(risk_flags)
    risk_v = torch.cat(risk_valid_flags)
    comb_cat = torch.cat(comb_flags)
    shock_cat = torch.cat(shock_flags)
    tap_sq_case = torch.cat(tap_case_sq_sums)
    tap_abs_case = torch.cat(tap_case_abs_sums)
    tap_cnt_case = torch.cat(tap_case_counts)

    mean_sens = {k: float(sensor_num[k] / sensor_den[k]) for k in sensor_num if sensor_den.get(k, 0) > 0}
    if al is not None:
        violations = al.constraint_violations(mean_sens)
        if violations:
            max_viol: float | None = max(0.0, max(float(v) for v in violations.values()))
            constraint_status = "evaluated"
        else:
            max_viol = None
            constraint_status = "no_active_constrained_sensors"
    else:
        violations = None
        max_viol = None
        constraint_status = "not_evaluated_no_tolerances"

    n_taps_total = int(sum(len(t) for t in tap_sq_errs_all))
    taps_rmse = float(torch.sqrt(torch.cat(tap_sq_errs_all).mean())) if n_taps_total > 0 else None
    taps_mae = float(torch.cat(tap_abs_errs_all).mean()) if n_taps_total > 0 else None

    valid_counts = {
        "total_cases": int(len(cl_e)),
        "panel_baseline": int(torch.cat(has_panel_all).sum()),
        "CL": int(int_m[:, 0].sum()),
        "CD": int(int_m[:, 1].sum()),
        "CMy": int(int_m[:, 2].sum()),
        "surface_cp": int(cp_m.sum()),
        "surface_cf": int(cf_m.sum()),
        "surface_both": int(surf_both.sum()),
        "taps": n_taps_total,
        "ood_calibrated": int(ood_v.sum()),
        "risk_calibrated": int(risk_v.sum()),
        "sensor_counts": dict(sensor_den),
    }
    missing_reasons: dict[str, str] = {}
    if valid_counts["CL"] == 0:
        missing_reasons["CL_mae"] = "no_integral_CL_labels"
    if valid_counts["CD"] == 0:
        missing_reasons["CD_counts_mae"] = "no_integral_CD_labels"
    if valid_counts["CMy"] == 0:
        missing_reasons["CMy_mae"] = "no_integral_CMy_labels"
    if valid_counts["surface_cp"] == 0:
        missing_reasons["Cp_rmse"] = "no_surface_cp_labels"
    if valid_counts["surface_cf"] == 0:
        missing_reasons["Cf_rmse"] = "no_surface_cf_labels"
    if valid_counts["surface_both"] == 0:
        missing_reasons["CD_pressure_counts_mae"] = "no_paired_surface_cp_cf_labels"
    if valid_counts["taps"] == 0:
        missing_reasons["taps_rmse"] = "no_active_pressure_taps"
    if valid_counts["ood_calibrated"] == 0:
        missing_reasons["ood_rate"] = "trust_monitor_uncalibrated"
    if valid_counts["risk_calibrated"] == 0:
        missing_reasons["risk_rate"] = "risk_monitor_uncalibrated"
    if max_viol is None:
        missing_reasons["max_constraint_violation"] = constraint_status

    def _subset_metrics(mask: torch.Tensor) -> dict | None:
        if not bool(mask.any()):
            return None
        sub_t_cnt = int(tap_cnt_case[mask].sum().item())
        sub_t_rmse = float(torch.sqrt(tap_sq_case[mask].sum() / sub_t_cnt)) if sub_t_cnt > 0 else None
        sub_t_mae = float(tap_abs_case[mask].sum() / sub_t_cnt) if sub_t_cnt > 0 else None
        return {
            "count": int(mask.sum()),
            "valid_CL": int((mask & int_m[:, 0]).sum()),
            "valid_CD": int((mask & int_m[:, 1]).sum()),
            "valid_CMy": int((mask & int_m[:, 2]).sum()),
            "valid_taps": sub_t_cnt,
            "CL_mae": _masked_mean(cl_e, mask & int_m[:, 0]),
            "CD_counts_mae": _masked_mean(cd_e, mask & int_m[:, 1], 1e4),
            "CD_counts_p95": _masked_q95(cd_e, mask & int_m[:, 1], 1e4),
            "CD_pressure_counts_mae": _masked_mean(cdp_e, mask & surf_both, 1e4),
            "CD_friction_counts_mae": _masked_mean(cdf_e, mask & surf_both, 1e4),
            "CMy_mae": _masked_mean(cm_e, mask & int_m[:, 2]),
            "baseline_CL_mae": _masked_mean(bcl_e, mask & base_m[:, 0]),
            "baseline_CD_counts_mae": _masked_mean(bcd_e, mask & base_m[:, 1], 1e4),
            "baseline_CMy_mae": _masked_mean(bcm_e, mask & base_m[:, 2]),
            "Cp_rmse": _masked_mean(cp_r, mask & cp_m),
            "Cf_rmse": _masked_mean(cf_r, mask & cf_m),
            "taps_rmse": sub_t_rmse,
            "taps_mae": sub_t_mae,
        }

    unique_ds = sorted(set(datasets_all))
    by_dataset = {
        ds_name: _subset_metrics(torch.tensor([d == ds_name for d in datasets_all], dtype=torch.bool))
        for ds_name in unique_ds
    }

    result: dict[str, object] = {
        "count": int(len(cl_e)),
        "valid_counts": valid_counts,
        "missing_reasons": missing_reasons,
        "CL_mae": _masked_mean(cl_e, int_m[:, 0]),
        "CD_counts_mae": _masked_mean(cd_e, int_m[:, 1], 1e4),
        "CD_counts_p95": _masked_q95(cd_e, int_m[:, 1], 1e4),
        "CD_pressure_counts_mae": _masked_mean(cdp_e, surf_both, 1e4),
        "CD_friction_counts_mae": _masked_mean(cdf_e, surf_both, 1e4),
        "CMy_mae": _masked_mean(cm_e, int_m[:, 2]),
        "baseline_CL_mae": _masked_mean(bcl_e, base_m[:, 0]),
        "baseline_CD_counts_mae": _masked_mean(bcd_e, base_m[:, 1], 1e4),
        "baseline_CMy_mae": _masked_mean(bcm_e, base_m[:, 2]),
        "Cp_rmse": _masked_mean(cp_r, cp_m),
        "Cf_rmse": _masked_mean(cf_r, cf_m),
        "Cf_raw_rmse": _masked_mean(cf_raw_r, cf_m),
        "taps_rmse": taps_rmse,
        "taps_mae": taps_mae,
        "mean_h1": float(h1_num / max(h1_den, 1)),
        "ood_rate": _masked_mean(ood_cat, ood_v),
        "risk_rate": _masked_mean(risk_cat, risk_v),
        "combined_guard_rate": float(comb_cat.mean()),
        "shock_rate": float(shock_cat.mean()),
        "sensor_losses": mean_sens,
        "constraint_status": constraint_status,
        "constraint_violations": violations,
        "max_constraint_violation": max_viol,
        "regimes": {
            "attached_low_M": _subset_metrics((aa.abs() < 8.0) & (mm < 0.35)),
            "high_subsonic_M35": _subset_metrics(mm >= 0.35),
            "high_alpha_12deg": _subset_metrics(aa.abs() >= 12.0),
        },
        "by_dataset": by_dataset,
    }
    if return_per_case:
        result["per_case"] = per_case_rows
    return result
