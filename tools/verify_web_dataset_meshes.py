"""Check one selected raw case per Web dataset in parallel, including live Track 1."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time


def _verify(args):
    dataset, seed, data_root, preview_only = args
    from tools.neural.contour_preview_mesh import MESHER
    from tools.neural.sample_dataset_case import _SamplerState, sample_case_payload
    from tools.web.dataset_cases import _format_dataset_case

    import numpy as np
    from panel.contour_skin import MAX_WALL_FACES
    from panel.skin_mesh import topology

    row = dict(dataset=dataset, seed=seed)
    start = time.perf_counter()
    try:
        state = _SamplerState()
        preview = sample_case_payload(dataset=dataset, seed=seed, mode="preview_v5", data_root=data_root, state=state)
        ci = preview["case_info"]
        xyz = np.asarray(preview["mesh"]["coordinates"])
        faces = np.asarray(preview["mesh"]["faces"])
        if not 0 < len(faces) <= MAX_WALL_FACES:
            raise ValueError(f"Preview has {len(faces)} wall faces; limit is {MAX_WALL_FACES}")
        signature, _, coherent = topology(xyz, faces)
        if not (coherent and ci["mesh_version"] == MESHER and xyz[:, 1].min() == 0
                and preview["mesh"]["half_model"] and not preview["mesh"]["mirror"]):
            raise ValueError(f"Invalid contour half-wall: {signature}")
        row.update(case=ci["case_name"], faces=len(faces), preview_seconds=time.perf_counter()-start,
                   preview_wake_groups=ci["wake_groups"], p95_ar=ci["mesh_quality"]["p95_ar"])
        payloads = [preview]
        if not preview_only:
            live = sample_case_payload(dataset=dataset, case_name=ci["case_name"],
                                       geom_name=ci["geom_name"], mode="live_fixed", data_root=data_root, state=state)
            info = live["case_info"]
            row.update(live_seconds=live["elapsed_seconds"], live_wake_groups=info["wake_groups"],
                       solve_error=info.get("solve_error"), rans_head_error=live["model_info"].get("error"))
            if live["mesh"]["faces"] != preview["mesh"]["faces"] or live["mesh"]["coordinates"] != preview["mesh"]["coordinates"]:
                raise ValueError("Wire mesh changed between preview and fixed solve")
            if live["loads"]["rans_true"] != preview["loads"]["rans_true"]:
                raise ValueError("Reference loads changed between modes")
            if not row["solve_error"]:
                from types import SimpleNamespace
                from tools.verify_blendednet_meshing import _track1_summary

                geom, outlet, _, _, _ = state.solved[info["alpha_deg"]]
                track1 = _track1_summary(geom, outlet, SimpleNamespace(**info))
                row["track1"] = track1
                if not (track1["finite"] and track1["physics_channels"] == 13 and track1["edge_strips"] > 0
                        and np.isfinite(track1["edge_jump_rms"])):
                    raise ValueError("Invalid Track 1 v5 feature or missing trailing edge jump")
            payloads.append(live)
        for payload in payloads:
            _, _, surf, result, _ = _format_dataset_case(f"dataset:{dataset}", payload, "verify")
            assert not surf["mirror"] and surf["half_model"]
            for field_name in ("cp", "cp_rans_true", "cf_true", "cp_rans_head"):
                field = result["field"].get(field_name)
                if field is not None and (len(field) != len(faces) or not np.isfinite(field).all()):
                    raise ValueError(f"Invalid face field {field_name}")
        row["ok"] = not row.get("solve_error")
    except Exception as exc:
        row.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    row["seconds"] = round(time.perf_counter()-start, 3)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from tools.web.dataset_cases import DATASET_CATALOG

    datasets = args.case or [d["key"] for d in DATASET_CATALOG if d["key"] != "all"]
    jobs = [(ds, seed, args.data_root, args.preview_only) for ds in datasets for seed in args.seed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_verify, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    raise SystemExit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
