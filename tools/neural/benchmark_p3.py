"""Fair end-to-end vertex-VJP GPU throughput benchmark for P3 neural aerodynamics.

Measures identical tasks on real watertight 3D triangle meshes with vertex coordinates
``xyz [B, V, 3]`` as the differentiable input (including ``surface_geometry_from_xyz``,
derived features, network forward, rigid-body load integration, guards, and
``autograd.grad(loads.sum(), xyz)``), comparing:
  - ``grass_b_no_token_ref``: single No-Token Transolver (width=128) -> (Cp, Cf) -> loads;
  - ``single_net_k3_distill``: single No-Token + K=3 network (width=92) -> (Cp, Cf) -> loads;
  - ``fast_mode_arm_a``: PanelSurrogateNet (width=92, K=3) + AphynityCorrectionNet (no_token, width=64);
  - ``fast_mode_arm_b``: PanelSurrogateNet (width=92, K=3) + AphynityCorrectionNet (hybrid_k3, width=64).

Usage:
    python -m tools.neural.benchmark_p3 --batches 1 64 256 --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelSurrogateNet,
    count_parameters,
    face_neighbors_k3,
    integrate_surface_loads,
    surface_geometry_from_xyz,
)
from panel.p1_lifting_g1 import make_wing


class _DirectRansRefNet(nn.Module):
    """Parameter-matched direct-RANS reference predicting (Cp, tangential Cf) -> loads."""

    def __init__(
        self,
        *,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
        slices: tuple[int, ...] = (16, 8),
        use_local_k3: bool = False,
        edge_width: int = 24,
        include_normal_dot: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = PanelSurrogateNet(
            width=width,
            heads=heads,
            layers=layers,
            slices=slices,
            use_local_k3=use_local_k3,
            edge_width=edge_width if use_local_k3 else None,
            include_normal_dot=include_normal_dot,
        )

    def forward(self, geom, alpha_deg: torch.Tensor, mach: torch.Tensor, reynolds: torch.Tensor) -> dict[str, torch.Tensor]:
        # Reuses identical geometry feature extraction + tangential 3ch Cf projection + load integral.
        out = self.backbone(geom, alpha_deg, mach, return_balance=False)
        loads = integrate_surface_loads(out.cp, out.u_e * 0.01, geom, alpha_deg)
        return loads


def _load_benchmark_mesh(mesh_npz: str, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    if mesh_npz:
        npz = np.load(mesh_npz)
        return np.asarray(npz["xyz"], dtype=np.float32), np.asarray(npz["faces"], dtype=np.int64)
    # Construct a watertight wing mesh near target_faces (~1,484..2,000 faces).
    span_p = max(12, int(round((target_faces / 4.0) ** 0.5 * 1.35)))
    if span_p % 2 == 1:
        span_p += 1
    chord_p = max(10, int(round(target_faces / (4.0 * span_p))))
    wing = make_wing(chord_panels=chord_p, span_panels=span_p, span=6.0, wake_panels=2)
    return np.asarray(wing.xyz, dtype=np.float32), np.asarray(wing.faces, dtype=np.int64)


def _time_fn(
    fn,
    xyz: torch.Tensor,
    device: torch.device,
    *,
    vjp: bool,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, float]:
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        with torch.set_grad_enabled(vjp):
            val = fn(xyz)
            if vjp:
                (g,) = torch.autograd.grad(val, xyz)
                assert torch.isfinite(g).all()
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    samples_ms: list[float] = []
    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        with torch.set_grad_enabled(vjp):
            val = fn(xyz)
            if vjp:
                (g,) = torch.autograd.grad(val, xyz)
        _sync()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    p50, p95 = np.percentile(samples_ms, [50.0, 95.0]).tolist()
    return {
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "peak_vram_mb": round(peak_mb, 1),
    }


def run_speed_benchmark(
    *,
    batches: tuple[int, ...] = (1, 64),
    target_faces: int = 1500,
    mesh_npz: str = "",
    device: str = "cuda",
    surrogate_width: int = 92,
    surrogate_k3: bool = True,
    correction_width: int = 64,
    grass_ref_width: int = 128,
    edge_width: int = 24,
    iters: int = 20,
) -> dict:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(0)

    xyz_np, faces_np = _load_benchmark_mesh(mesh_npz, target_faces)
    nbr_t, mask_t = face_neighbors_k3(faces_np)
    n_verts, n_faces = int(len(xyz_np)), int(len(faces_np))

    grass_ref = _DirectRansRefNet(width=grass_ref_width, heads=4, layers=2, slices=(16, 8)).to(dev).eval()
    single_k3 = _DirectRansRefNet(
        width=surrogate_width, heads=4, layers=2, slices=(16, 8),
        use_local_k3=True, edge_width=edge_width, include_normal_dot=True,
    ).to(dev).eval()
    fp_base = PanelSurrogateNet(
        width=surrogate_width, heads=4, layers=2, slices=(16, 8),
        use_local_k3=surrogate_k3, edge_width=edge_width if surrogate_k3 else None,
        include_normal_dot=surrogate_k3,
    ).to(dev).eval()
    fa_a = AphynityCorrectionNet(
        backbone="no_token", width=correction_width, heads=4, layers=2, slices=(16, 8)
    ).to(dev).eval()
    fa_b = AphynityCorrectionNet(
        backbone="hybrid_k3", width=correction_width, heads=4, layers=2, slices=(16, 8),
        edge_width=edge_width, include_normal_dot=True,
    ).to(dev).eval()

    for mod in (grass_ref, single_k3, fp_base, fa_a, fa_b):
        mod.requires_grad_(False)

    m_a = HybridAeroModel(fa_a, panel_surrogate=fp_base).to(dev).eval()
    m_b = HybridAeroModel(fa_b, panel_surrogate=fp_base).to(dev).eval()

    faces_dev = torch.as_tensor(faces_np, dtype=torch.long, device=dev)
    nbr_dev = nbr_t.to(dev)
    mask_dev = mask_t.to(dev)

    results_by_batch: dict[str, dict] = {}
    for bsz in batches:
        xyz_b = torch.as_tensor(xyz_np, dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1, -1).contiguous()
        xyz_b = xyz_b.requires_grad_(True)
        alpha = torch.full((bsz,), 6.0, device=dev)
        mach = torch.full((bsz,), 0.4, device=dev)
        re = torch.full((bsz,), 3e6, device=dev)

        def _geom(x):
            return surface_geometry_from_xyz(x, faces_dev, neighbors=nbr_dev, neighbor_mask=mask_dev)

        fns = {
            "grass_b_no_token_ref": lambda x: grass_ref(_geom(x), alpha, mach, re)["loads"].sum(),
            "single_net_k3_distill": lambda x: single_k3(_geom(x), alpha, mach, re)["loads"].sum(),
            "fast_mode_arm_a": lambda x: m_a(_geom(x), alpha, mach, re)["loads"].sum(),
            "fast_mode_arm_b": lambda x: m_b(_geom(x), alpha, mach, re)["loads"].sum(),
        }
        entry: dict[str, dict] = {"forward": {}, "vertex_vjp": {}, "ratio_vs_grass_vjp": {}}
        for name, fn in fns.items():
            entry["forward"][name] = _time_fn(fn, xyz_b, dev, vjp=False, iters=iters)
            entry["vertex_vjp"][name] = _time_fn(fn, xyz_b, dev, vjp=True, iters=iters)
            entry["forward"][name]["ms_per_aircraft"] = round(entry["forward"][name]["p50_ms"] / bsz, 4)
            entry["vertex_vjp"][name]["ms_per_aircraft"] = round(entry["vertex_vjp"][name]["p50_ms"] / bsz, 4)
        ref_vjp = entry["vertex_vjp"]["grass_b_no_token_ref"]["p50_ms"]
        for name in fns:
            entry["ratio_vs_grass_vjp"][name] = round(entry["vertex_vjp"][name]["p50_ms"] / max(ref_vjp, 1e-6), 3)
        results_by_batch[f"B{bsz}"] = entry

    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return {
        "schema": "dpanel_p3_vertex_vjp_benchmark_v2",
        "device": dev_name,
        "torch_version": str(torch.__version__),
        "mesh_verts": n_verts,
        "mesh_faces": n_faces,
        "mesh_source": mesh_npz if mesh_npz else "make_wing",
        "widths": {
            "grass_b_no_token_ref": grass_ref_width,
            "panel_surrogate": surrogate_width,
            "surrogate_k3": surrogate_k3,
            "correction_head": correction_width,
            "edge_width": edge_width,
        },
        "params": {
            "grass_b_no_token_ref": sum(p.numel() for p in grass_ref.parameters()),
            "single_net_k3_distill": sum(p.numel() for p in single_k3.parameters()),
            "panel_surrogate": sum(p.numel() for p in fp_base.parameters()),
            "correction_arm_a": sum(p.numel() for p in fa_a.parameters()),
            "correction_arm_b": sum(p.numel() for p in fa_b.parameters()),
            "fast_mode_arm_b_total": sum(p.numel() for p in fp_base.parameters())
            + sum(p.numel() for p in fa_b.parameters()),
        },
        "benchmarks": results_by_batch,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair P3 GPU vertex-VJP throughput benchmark.")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 64])
    parser.add_argument("--faces", type=int, default=1500)
    parser.add_argument("--mesh-npz", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--surrogate-width", type=int, default=92)
    parser.add_argument("--no-surrogate-k3", action="store_true")
    parser.add_argument("--correction-width", type=int, default=64)
    parser.add_argument("--grass-ref-width", type=int, default=128)
    parser.add_argument("--edge-width", type=int, default=24)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    result = run_speed_benchmark(
        batches=tuple(args.batches),
        target_faces=args.faces,
        mesh_npz=args.mesh_npz,
        device=args.device,
        surrogate_width=args.surrogate_width,
        surrogate_k3=(not args.no_surrogate_k3),
        correction_width=args.correction_width,
        grass_ref_width=args.grass_ref_width,
        edge_width=args.edge_width,
        iters=args.iters,
    )
    print(json.dumps(result, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
