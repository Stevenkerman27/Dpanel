"""Unit and parity tests for compute device selection and full-GPU solve offload."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings
from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_steady_free_wake import solve_steady_free_wake
from tools.web import compute_devices


def test_parse_device_id_local_and_remote():
    cpu = compute_devices.parse_device_id("cpu")
    assert cpu["kind"] == "local"
    assert cpu["assembly_device"] == "cpu"
    assert cpu["solve_device"] == "cpu"

    cuda = compute_devices.parse_device_id("cuda")
    assert cuda["kind"] == "local"
    assert cuda["assembly_device"] == "cuda"
    assert cuda["solve_device"] == "cpu"

    auto = compute_devices.parse_device_id("remote:ps58:auto")
    assert auto["kind"] == "remote"
    assert auto["host_id"] == "ps58"
    assert auto["gpu_index"] is None
    assert auto["assembly_device"] == "cuda"
    assert auto["solve_device"] == "cuda"

    gpu1 = compute_devices.parse_device_id("remote:ps58:gpu1")
    assert gpu1["kind"] == "remote"
    assert gpu1["gpu_index"] == 1

    with pytest.raises(ValueError):
        compute_devices.parse_device_id("remote:unknown_host:auto")
    with pytest.raises(ValueError):
        compute_devices.parse_device_id("remote:ps58:badslot")
    with pytest.raises(ValueError):
        compute_devices.parse_device_id("tpu")


def test_discover_devices_with_mocked_remote_probe(monkeypatch):
    fake_probe = dict(
        reachable=True,
        gpus=[
            dict(index=0, name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                 total_mib=97887, free_mib=32000, utilization_gpu=50),
            dict(index=1, name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                 total_mib=97887, free_mib=97000, utilization_gpu=0),
        ],
        error=None,
    )
    monkeypatch.setattr(compute_devices, "probe_remote_host", lambda host, refresh=False, timeout=3: fake_probe)
    devices = compute_devices.discover_devices(refresh=False, default_local_threads=8)
    ids = [d["id"] for d in devices]
    assert ids[0] == "cpu"
    assert ids[1] == "cuda"
    assert "remote:ps58:auto" in ids
    assert "remote:ps58:gpu1" in ids
    assert "remote:ps58:gpu0" in ids
    # More-free GPU #1 should be listed before busier GPU #0
    assert ids.index("remote:ps58:gpu1") < ids.index("remote:ps58:gpu0")
    auto = next(d for d in devices if d["id"] == "remote:ps58:auto")
    assert auto["available"] is True
    assert auto["solve_device"] == "cuda"
    assert auto["default_ncpu"] == 2


def test_discover_devices_offline_remote_graceful(monkeypatch):
    monkeypatch.setattr(
        compute_devices,
        "probe_remote_host",
        lambda host, refresh=False, timeout=3: dict(reachable=False, gpus=[], error="Connection timed out"),
    )
    devices = compute_devices.discover_devices(refresh=False)
    remote = next(d for d in devices if d["id"] == "remote:ps58:auto")
    assert remote["available"] is False
    assert "离线" in remote["label"]


def test_short_device_label_and_metadata():
    assert compute_devices.short_device_label("cpu") == "CPU"
    assert compute_devices.short_device_label("cuda", gpu_name="NVIDIA GeForce RTX 5060") == "RTX 5060"
    assert (
        compute_devices.short_device_label(
            "remote:ps58:gpu1 (GPU#1 · RTX PRO 6000)",
        )
        == "RTX PRO 6000"
    )
    meta_cpu = compute_devices.device_metadata("cpu")
    assert meta_cpu == {"device": "cpu", "device_name": "CPU"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for solve_device parity test")
def test_full_gpu_solve_device_parity():
    wing = make_wing(chord_panels=3, span_panels=4, span=4.0, wake_panels=2)
    mesh = combine_wings([wing], reference_area=wing.reference_area,
                         reference_chord=wing.chord, reference_point=wing.reference_point,
                         origins=[(0.0, 0.0, 0.0)])

    f_cpu = solve_filament_free_wake(
        mesh, 4.0, iterations=2, relaxation=0.5, assembly_device="cuda", solve_device="cpu",
        anderson_m=0,
    )
    f_gpu = solve_filament_free_wake(
        mesh, 4.0, iterations=2, relaxation=0.5, assembly_device="cuda", solve_device="cuda",
        anderson_m=0,
    )
    assert abs(f_cpu["state"]["CL"] - f_gpu["state"]["CL"]) < 1e-11
    assert abs(f_cpu["state"]["CD_pressure"] - f_gpu["state"]["CD_pressure"]) < 1e-11
    assert f_gpu["state"]["device"] == "cuda"

    s_cpu = solve_steady_free_wake(
        mesh, 4.0, iterations=2, relaxation=0.5, assembly_device="cuda", solve_device="cpu",
        wake_device="cuda", wake_potential_backend="torch", core_radius=0.05, anderson_m=0,
    )
    s_gpu = solve_steady_free_wake(
        mesh, 4.0, iterations=2, relaxation=0.5, assembly_device="cuda", solve_device="cuda",
        wake_device="cuda", wake_potential_backend="torch", core_radius=0.05, anderson_m=0,
    )
    assert abs(s_cpu["state"]["CL"] - s_gpu["state"]["CL"]) < 1e-11
    assert abs(s_cpu["state"]["CD_pressure"] - s_gpu["state"]["CD_pressure"]) < 1e-11
    assert s_gpu["state"]["device"] == "cuda"
