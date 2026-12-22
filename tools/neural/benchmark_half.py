"""Measure v8 half-model execution cost (not accuracy). Checkpoints are trusted project inputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from panel.neural import features as ft
from panel.neural.exact_bridge import (
    build_panel_mesh, compute_exact_panel_load_gradients, panel_state_acceptance,
    preferred_solve_device, solve_exact_panel_outlet,
)
from tools.neural.eval_cv5_oof import _load_route_model

ROOT = Path(__file__).resolve().parents[2]


def time_call(fn, n=1, warmup=0):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(n):
        t = perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1e3 * (perf_counter() - t))
    return dict(n=n, median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                peak_extra_mib=(torch.cuda.max_memory_allocated()-base)/2**20)


def checkpoint_pair(args):
    if args.stdin_tar:
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as tar:
            pair = [tar.extractfile(m).read() for m in tar if m.isfile() and m.name.endswith("best.pt")]
    else:
        pair = [p.read_bytes() for p in (args.head, args.surrogate)]
    if len(pair) != 2:
        raise ValueError("Expected head and surrogate, in that order")
    hashes = [hashlib.sha256(b).hexdigest() for b in pair]
    if args.hashes and hashes != args.hashes:
        raise ValueError("Checkpoint hash mismatch")
    model, ck = _load_route_model("fast", io.BytesIO(pair[0]), torch.device("cuda"), io.BytesIO(pair[1]))
    if not (model.fast_trust_monitor.fitted and model.fast_risk_monitor.fitted):
        raise ValueError("Missing trained Fast monitors")
    model.requires_grad_(False)
    return model, dict(sha256=hashes, fold=ck.get("cv_fold"), features=model.feature_version)


def topology(x, f):
    nbr, mask = ft.face_neighbors_k3(f, x)
    comp = ft.face_connected_components(nbr, mask)
    return tuple(t.cuda() for t in (torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(f),
                                    nbr, mask, comp))


def geometry(inputs):
    x, f, nbr, mask, comp = inputs
    return ft.surface_geometry_from_xyz(
        x, f, neighbors=nbr, neighbor_mask=mask, component_id=comp,
        symmetry_factor=2., ref_area=2., ref_chord=1., ref_point=(0.25, 0., 0.),
    )


def fast(model, x, f, b, n):
    xyz, *other = topology(x, f)
    coords = xyz.repeat(b, 1, 1).requires_grad_(True)
    cond = [torch.full((b,), z, device="cuda") for z in (5., 0.25, 2e6)]
    stats = dict(batch=b)

    def run(grad=False):
        with torch.set_grad_enabled(grad):
            surface = geometry((coords, *other))
            result = model(surface, *cond)
            vjp = torch.autograd.grad(result["CD"].sum(), coords)[0] if grad else None
            return result, vjp

    if b == 1:
        @torch.no_grad()
        def from_numpy():
            tx, *rest = topology(x, f)
            y = model(geometry((tx[None], *rest)), *cond)
            return y["loads"].cpu(), y["guards"]["combined_guard_warning"].cpu()

        stats["topology_h2d"] = time_call(lambda: topology(x, f), n, 2)
        stats["numpy_to_cpu_loads"] = time_call(from_numpy, n, 2)

    ref, grad = run(True)
    fields = ("loads", "cp", "cf")
    baseline = [ref[k].detach() for k in fields] + [grad]
    if not all(t.isfinite().all() for t in baseline):
        raise ValueError("Nonfinite outputs")
    del ref, grad
    stats["forward"] = time_call(run, n, 4)
    stats["forward_cd_vjp"] = time_call(lambda: run(True), n, 3)

    # In-process experiment ONLY: same geometry and alpha, no cross-forward reuse.
    original = ft._spanwise_section_stats_v3
    cache = []
    def once(*a, **kw):
        if not cache:
            cache.append(original(*a, **kw))
        return cache[0]

    def variant(grad=False):
        try:
            return run(grad)
        finally:
            cache.clear()

    with patch.object(ft, "_spanwise_section_stats_v3", once):
        result, g = variant(True)
        alt = [result[k].detach() for k in fields] + [g]
        stats["reuse_max_abs"] = {k: float((a-c).abs().max()) for k, a, c in
                                  zip((*fields, "cd_vjp"), baseline, alt)}
        stats["reuse_grad_rel"] = float(torch.linalg.norm(g-baseline[-1])/baseline[-1].norm().clamp_min(1e-12))
        del alt, result, g
        stats["reuse_forward_cd_vjp"] = time_call(lambda: variant(True), n, 3)
        stats["reuse_forward"] = time_call(variant, n, 4)
    return stats


def profile_adjoint(fn):
    from panel.p1_assembly_torch import _CachedWeakDoublet
    backward = _CachedWeakDoublet.backward
    blocks = []
    zero = perf_counter()

    def timed(ctx, seed):
        tri, _, weights, *_ = ctx.saved_tensors
        torch.cuda.synchronize()
        start = perf_counter()
        result = backward(ctx, seed)
        torch.cuda.synchronize()
        stop = perf_counter()
        blocks.append(dict(wall=ctx.self_faces, src=len(tri), dst=len(weights),
                           chunk=[ctx.face_chunk, ctx.target_chunk],
                           start_ms=1e3*(start-zero), end_ms=1e3*(stop-zero),
                           ms=1e3*(stop-start)))
        return result

    with patch.object(_CachedWeakDoublet, "backward", staticmethod(timed)):
        total = time_call(fn)
    end = union = 0.
    for row in sorted(blocks, key=lambda r: r["start_ms"]):
        union += max(0., row["end_ms"]-max(row["start_ms"], end))
        end = max(end, row["end_ms"])
    return dict(total=total, backward=blocks, backward_union_ms=union)


def aircraft_meshes():
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
    rows = {}
    for name in ("canard_layout", "t_tail_layout", "box_joined_wing"):
        path = ROOT / "cases/freeass_showcase" / (name+".json")
        spec = json.loads(path.read_text(encoding="utf-8"))
        t = perf_counter()
        x, f, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(spec), half_model=True, return_meta=True)
        rows[name] = dict(ms=1e3*(perf_counter()-t), faces=len(f), vertices=len(x),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          watertight=meta["watertight"])
        print(name, rows[name], flush=True)
    return rows


def whitebox(x, f, profile=False, adjoint_only=False):
    from panel.p1_triton_kernels import triton_available
    stats = dict(dense=preferred_solve_device("cuda"), triton=triton_available("cuda"))
    def build():
        return build_panel_mesh(x, f, ref_area=2., ref_chord=1., ref_point=(0.25, 0., 0.), symmetry=True)
    pm = build()
    if not adjoint_only:
        stats["panel_setup"] = time_call(build, 3)
    ops = {}
    tags = ("free_warm", "free_cached") if adjoint_only else (
        "fixed", "fixed_warm", "free_first", "free_warm", "free_cached")
    for tag in tags:
        mode = "fixed" if tag.startswith("fixed") else "free_filament"
        cache = ops if tag in ("free_warm", "free_cached") else None
        torch.cuda.synchronize()
        t = perf_counter()
        mesh, st, _, outlet = solve_exact_panel_outlet(
            pm, 5., mach=.25, wake_mode=mode, assembly_device="cuda", solve_device="auto",
            compute_l2_diagnostics=False, operator_cache=cache)
        torch.cuda.synchronize()
        ms = 1000*(perf_counter()-t)
        valid, why, _ = panel_state_acceptance(st, mode)
        row = dict(ms=ms, accepted=valid, status=why, iterations=st.get("free_wake_iterations"),
                   loads=[float(st[k]) for k in ("CL", "CD_pressure", "CM_y")], cache_entries=len(ops))
        if tag == "free_cached" and valid:
            def adjoint():
                _, gradient, _ = compute_exact_panel_load_gradients(
                    mesh, 5., mach=.25, wake_mode=mode, assembly_device="cuda",
                    solve_device="auto", forward_state=st)
                if not gradient.isfinite().all():
                    raise ValueError("Nonfinite gradients")
            if profile:
                row["gradient_profile"] = profile_adjoint(adjoint)
            else:
                row["three_load_gradients"] = time_call(adjoint, 2)
        stats[tag] = row
        print(tag, row, flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", choices=("fast", "solver", "profile", "adjoint", "all"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--head", type=Path)
    ap.add_argument("--surrogate", type=Path)
    ap.add_argument("--stdin-tar", action="store_true", help="Stream head then surrogate best.pt")
    ap.add_argument("--hashes", nargs=2)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--target", type=int, default=1050)
    args = ap.parse_args()
    out = args.out.resolve()
    if (len(out.relative_to(ROOT/"models/rans_head").parts) < 2 or out.exists() or out.suffix != ".json"):
        ap.error("Provide a fresh .json within a models/rans_head experiment")
    if args.case in ("fast", "all") and not (args.stdin_tar or (args.head and args.surrogate)):
        ap.error("Provide paired trained checkpoints")
    torch.set_num_threads(4)
    from tools.neural.audit_half_rans import make_mesh
    x, f, meta = make_mesh("rect", args.target)
    report = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), mesh=meta,
                  mesh_sha=hashlib.sha256(x.tobytes()+f.tobytes()).hexdigest(),
                  mesh_time=time_call(lambda: make_mesh("rect", args.target), 7, 1))
    if args.case in ("fast", "all"):
        model, report["model"] = checkpoint_pair(args)
        report["fast"] = []
        for b in args.batches:
            row = fast(model, x, f, b, args.iters)
            report["fast"].append(row)
            print(b, row["forward"], row["forward_cd_vjp"], flush=True)
    if args.case in ("solver", "all"):
        report["solver"] = whitebox(x, f)
    if args.case in ("profile", "adjoint"):
        report["solver"] = whitebox(x, f, profile=True, adjoint_only=args.case == "adjoint")
        if args.case == "profile":
            report["aircraft"] = aircraft_meshes()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
