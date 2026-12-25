"""Device / precision auto-selection, with torch mocked so CUDA and failure branches run anywhere."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from spire_coop.mod_bridge.device import default_cpu_threads, resolve_inference_device


def _fake_torch(cuda: bool, capability=(8, 6), mps: bool = True):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, get_device_capability=lambda _d: capability),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        device=lambda d: d,
    )


def _ok(_torch, _dev):
    return None


def test_auto_prefers_probed_cuda_with_bf16_on_ampere() -> None:
    info = resolve_inference_device("auto", "auto", None, torch_module=_fake_torch(True, (8, 0)), probe=_ok)
    assert info.device == "cuda" and info.dtype == "bf16" and info.cpu_threads == default_cpu_threads()


def test_auto_uses_fp16_on_pre_ampere_cuda() -> None:
    info = resolve_inference_device("auto", "auto", 3, torch_module=_fake_torch(True, (7, 5)), probe=_ok)
    assert info.device == "cuda" and info.dtype == "fp16" and info.cpu_threads == 3


def test_broken_cuda_falls_back_to_cpu_with_log() -> None:
    logs: list[str] = []

    def bad(_t, dev):
        raise RuntimeError("CUDA error: no kernel image is available")

    info = resolve_inference_device("auto", "auto", None, torch_module=_fake_torch(True), probe=bad, log=logs.append)
    assert info.device == "cpu" and info.dtype == "fp32" and "cuda probe failed" in info.note and logs


def test_auto_never_picks_mps_but_explicit_mps_works() -> None:
    info = resolve_inference_device("auto", "auto", None, torch_module=_fake_torch(False, mps=True), probe=_ok)
    assert info.device == "cpu" and info.dtype == "fp32"
    mps = resolve_inference_device("mps", "auto", None, torch_module=_fake_torch(False, mps=True), probe=_ok)
    assert mps.device == "mps" and mps.dtype == "fp32"
    mps16 = resolve_inference_device("mps", "fp16", None, torch_module=_fake_torch(False), probe=_ok)
    assert mps16.dtype == "fp16" and mps16.autocast_enabled


def test_mps_hybrid_is_opt_in_probes_mps_and_forces_fp32() -> None:
    probed: list[str] = []

    def record(_t, dev):
        probed.append(dev)

    info = resolve_inference_device("mps-hybrid", "fp16", None, torch_module=_fake_torch(False), probe=record)
    assert probed == ["mps"] and info.device == "mps-hybrid" and info.dtype == "fp32" and "fp16" in info.note
    assert info.torch_device == "cpu" and info.trunk_device == "mps" and not info.autocast_enabled
    plain = resolve_inference_device("mps", "auto", None, torch_module=_fake_torch(False), probe=_ok)
    assert plain.torch_device == "mps" and plain.trunk_device is None
    auto = resolve_inference_device("auto", "auto", None, torch_module=_fake_torch(False), probe=record)
    assert auto.device == "cpu" and probed == ["mps"]


def test_broken_mps_hybrid_falls_back_to_cpu() -> None:
    def bad(_t, dev):
        raise RuntimeError("MPS backend out of memory")

    info = resolve_inference_device("mps-hybrid", "auto", None, torch_module=_fake_torch(False), probe=bad)
    assert info.device == "cpu" and info.trunk_device is None and "mps-hybrid probe failed" in info.note


def test_cpu_fp16_is_downgraded_and_bad_values_rejected() -> None:
    info = resolve_inference_device("cpu", "fp16", 1, torch_module=_fake_torch(False), probe=_ok)
    assert info.dtype == "fp32" and "fp16" in info.note
    with pytest.raises(ValueError):
        resolve_inference_device("tpu", "auto", torch_module=_fake_torch(False), probe=_ok)
    with pytest.raises(ValueError):
        resolve_inference_device("cpu", "int8", torch_module=_fake_torch(False), probe=_ok)


def test_real_probe_runs_on_cpu() -> None:
    info = resolve_inference_device("cpu", "auto", 1)
    assert info.describe() == "device=cpu dtype=fp32 cpu_threads=1"


def test_auto_picks_dml_hybrid_when_cuda_unavailable_and_dml_ready() -> None:
    info = resolve_inference_device(
        "auto",
        "auto",
        None,
        torch_module=_fake_torch(False),
        probe=_ok,
        dml_probe=lambda: (True, "DirectML GPU (DX12)"),
    )
    assert info.device == "dml-hybrid"
    assert info.is_dml_hybrid
    assert info.torch_device == "cpu"
    assert info.trunk_device is None
    assert info.dtype == "fp32"
    assert info.display_label == "DirectML GPU"


def test_broken_dml_hybrid_falls_back_to_cpu() -> None:
    logs: list[str] = []
    info = resolve_inference_device(
        "dml-hybrid",
        "auto",
        None,
        torch_module=_fake_torch(False),
        probe=_ok,
        dml_probe=lambda: (False, "no DX12 adapter"),
        log=logs.append,
    )
    assert info.device == "cpu" and "dml-hybrid probe failed" in info.note and logs


def test_dml_cache_detects_weight_changes_outside_edges():
    from types import SimpleNamespace

    import torch
    from spire_coop.mod_bridge.dml_trunk import _trunk_signature

    block = SimpleNamespace(**{k: SimpleNamespace(weight=torch.zeros(256))
                               for k in ("n1", "qkv", "out", "n2", "w1", "v", "w2")})
    net = SimpleNamespace(cfg=SimpleNamespace(dim=16, n_heads=2, ffn=32),
                          blocks=[block], norm=block.n1)
    before = _trunk_signature(net)
    block.qkv.weight[128] = 1
    assert _trunk_signature(net) != before
