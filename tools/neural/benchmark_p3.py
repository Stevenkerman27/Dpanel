"""Throughput and geometry-VJP micro-benchmark for P3 Dual-Mode neural architecture.

Usage:
    python -m tools.neural.benchmark_p3 --batch 64 --faces 2000 --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelSurrogateNet,
    SurfaceGeometry,
    count_parameters,
)


def _measure(fn, grad_tensor: torch.Tensor, device: torch.device, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        loss = fn()
        loss.backward()
        grad_tensor.grad = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        loss = fn()
        loss.backward()
        grad_tensor.grad = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_speed_benchmark(
    *,
    batch: int = 64,
    faces: int = 2000,
    device: str = "cuda",
    surrogate_width: int = 92,
    surrogate_k3: bool = False,
    correction_width: int = 64,
    grass_ref_width: int = 128,
    edge_width: int = 24,
    iters: int = 20,
) -> dict:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(0)
    centers = torch.randn(batch, faces, 3, device=dev, requires_grad=True)
    normals = torch.nn.functional.normalize(torch.randn(batch, faces, 3, device=dev), dim=-1)
    areas = torch.rand(batch, faces, device=dev) * 0.01 + 1e-4
    nbrs = torch.randint(0, faces, (batch, faces, 3), device=dev)
    nmask = torch.ones(batch, faces, 3, dtype=torch.bool, device=dev)
    valid = torch.ones(batch, faces, dtype=torch.bool, device=dev)
    ref = torch.ones(batch, device=dev)
    ref_pt = torch.zeros(batch, 3, device=dev)
    alpha = torch.full((batch,), 6.0, device=dev)
    mach = torch.full((batch,), 0.4, device=dev)
    re = torch.full((batch,), 3e6, device=dev)

    geom = SurfaceGeometry(centers, normals, areas, nbrs, nmask, valid, ref, ref, ref, ref_pt)

    grass_ref = PanelSurrogateNet(width=grass_ref_width, heads=4, layers=2, slices=(16, 8)).to(dev).eval()
    fp_base = PanelSurrogateNet(
        width=surrogate_width, heads=4, layers=2, slices=(16, 8),
        use_local_k3=surrogate_k3, edge_width=edge_width if surrogate_k3 else None,
    ).to(dev).eval()
    fa_a = AphynityCorrectionNet(
        backbone="no_token", width=correction_width, heads=4, layers=2, slices=(16, 8)
    ).to(dev).eval()
    fa_b = AphynityCorrectionNet(
        backbone="hybrid_k3", width=correction_width, heads=4, layers=2, slices=(16, 8), edge_width=edge_width
    ).to(dev).eval()

    # Freeze network params to match generator inner-loop inference + geometry VJP.
    for mod in (grass_ref, fp_base, fa_a, fa_b):
        mod.requires_grad_(False)

    m_a = HybridAeroModel(fa_a, panel_surrogate=fp_base).eval()
    m_b = HybridAeroModel(fa_b, panel_surrogate=fp_base).eval()

    t_grass = _measure(lambda: grass_ref(geom, alpha, mach).cp.sum(), centers, dev, iters=iters)
    t_fp = _measure(lambda: fp_base(geom, alpha, mach).cp.sum(), centers, dev, iters=iters)
    t_a = _measure(lambda: m_a(geom, alpha, mach, re)["loads"].sum(), centers, dev, iters=iters)
    t_b = _measure(lambda: m_b(geom, alpha, mach, re)["loads"].sum(), centers, dev, iters=iters)

    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return {
        "device": dev_name,
        "batch": batch,
        "faces": faces,
        "widths": {
            "grass_a_ref": grass_ref_width,
            "panel_surrogate": surrogate_width,
            "surrogate_k3": surrogate_k3,
            "correction_head": correction_width,
            "edge_width": edge_width,
        },
        "params": {
            "grass_a_ref": sum(p.numel() for p in grass_ref.parameters()),
            "panel_surrogate": sum(p.numel() for p in fp_base.parameters()),
            "correction_arm_a": sum(p.numel() for p in fa_a.parameters()),
            "correction_arm_b": sum(p.numel() for p in fa_b.parameters()),
        },
        "ms_per_batch": {
            "grass_a_no_token_ref": round(t_grass, 3),
            "single_panel_surrogate": round(t_fp, 3),
            "fast_mode_arm_a": round(t_a, 3),
            "fast_mode_arm_b": round(t_b, 3),
        },
        "ms_per_aircraft": {
            "grass_a_no_token_ref": round(t_grass / batch, 4),
            "fast_mode_arm_a": round(t_a / batch, 4),
            "fast_mode_arm_b": round(t_b / batch, 4),
        },
        "ratio_vs_grass_ref": {
            "fast_mode_arm_a": round(t_a / t_grass, 3),
            "fast_mode_arm_b": round(t_b / t_grass, 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark P3 Dual-Mode GPU forward + geometry VJP throughput.")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--faces", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--surrogate-width", type=int, default=92)
    parser.add_argument("--surrogate-k3", action="store_true")
    parser.add_argument("--correction-width", type=int, default=64)
    parser.add_argument("--grass-ref-width", type=int, default=128)
    parser.add_argument("--edge-width", type=int, default=24)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    result = run_speed_benchmark(
        batch=args.batch, faces=args.faces, device=args.device,
        surrogate_width=args.surrogate_width,
        surrogate_k3=args.surrogate_k3,
        correction_width=args.correction_width,
        grass_ref_width=args.grass_ref_width,
        edge_width=args.edge_width, iters=args.iters,
    )
    print(json.dumps(result, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
