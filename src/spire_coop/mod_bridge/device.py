"""Inference device / precision / CPU-thread selection for the local mod server.

`--device auto` probes cuda -> cpu and runs a tiny real kernel on the GPU first, so a broken driver,
an unsupported GPU architecture or an out-of-memory card degrades to CPU with a log line instead of
crashing the server on the first decision.

Apple Silicon `mps` / `mps-hybrid` are deliberately NOT part of `auto`. Measured on an M4 Pro with
103 real v0.115 frames (batch 1, the mod's only workload, fp32, game closed):
  - `mps`: Global B2 p50 ~100-110 ms vs ~21-25 ms on CPU. The front-end (entity decoding, mechanism
    features, structured obs) issues ~4.5k tiny ops per frame; each costs ~5-20 us to dispatch on MPS
    vs ~1 us on CPU. These are not host syncs (the ~450 `_local_scalar_dense` calls per frame read
    CPU-wrapped Python scalars in comparisons); new token counts also trigger MPS graph rebuilds
    (p95 600-750 ms).
  - `mps-hybrid` (front-end + heads on CPU, the 6 transformer blocks on MPS): identical argmax,
    |dprob| <= 5e-7, but only ~5-15% faster p50 back-to-back and no faster with realistic idle gaps
    between decisions (GPU clocks down), so it stays opt-in.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

DEVICE_CHOICES = ("auto", "cuda", "cuda-hybrid", "dml-hybrid", "mps", "mps-hybrid", "cpu")
HYBRID_DEVICE = "mps-hybrid"
CUDA_HYBRID_DEVICE = "cuda-hybrid"
DML_HYBRID_DEVICE = "dml-hybrid"
DTYPE_CHOICES = ("auto", "fp32", "bf16", "fp16")


@dataclass(frozen=True)
class InferenceDevice:
    device: str  # "cuda" / "cuda:1" / "mps" / "cpu", or "mps-hybrid" (front-end + heads on cpu, trunk blocks on mps)
    dtype: str  # "fp32" / "bf16" / "fp16" (autocast precision; weights stay fp32)
    cpu_threads: int
    note: str = ""  # why this device/dtype was chosen (fallback reasons), for the startup log

    @property
    def device_type(self) -> str:
        return self.device.split(":", 1)[0]

    @property
    def torch_device(self) -> str:
        """Device holding the batch, the front-end and the heads (cpu for hybrid modes)."""
        return "cpu" if self.device in (HYBRID_DEVICE, CUDA_HYBRID_DEVICE, DML_HYBRID_DEVICE) else self.device

    @property
    def trunk_device(self) -> str | None:
        """Separate torch device for the transformer blocks, or None when single-device or ONNX DirectML."""
        if self.device == HYBRID_DEVICE:
            return "mps"
        if self.device == CUDA_HYBRID_DEVICE:
            return "cuda"
        return None

    @property
    def is_dml_hybrid(self) -> bool:
        return self.device == DML_HYBRID_DEVICE

    @property
    def display_label(self) -> str:
        if self.device == DML_HYBRID_DEVICE:
            return "DirectML GPU"
        if self.device.startswith("cuda"):
            return "CUDA GPU"
        if self.device.startswith("mps"):
            return "Apple MPS"
        return "CPU"

    @property
    def autocast_enabled(self) -> bool:
        return self.dtype != "fp32"

    def describe(self) -> str:
        return f"device={self.device} dtype={self.dtype} cpu_threads={self.cpu_threads}"


def default_cpu_threads() -> int:
    # Measured on Apple M4 Pro: 1 / 2 / 4 threads gave p50 21.0 / 22.5 / 22.6 ms (Global B2) and
    # 25.0 / 26.1 / 26.5 ms (M1) -- batch-1 frames are too small to scale, and the game needs the
    # cores. 2 keeps a little headroom for slower x86 cores.
    return min(2, max(1, (os.cpu_count() or 2) // 2))


def _probe_kernel(torch: Any, device: str) -> None:
    """Runs the op families the policy uses (embedding_bag, scatter/index_add, matmul) on `device`."""
    dev = torch.device(device)
    w = torch.randn(16, 8, device=dev)
    idx = torch.tensor([0, 3, 5, 7], device=dev)
    off = torch.tensor([0, 2], device=dev)
    bag = torch.nn.functional.embedding_bag(idx, w, off, mode="sum")
    acc = torch.zeros(4, 8, device=dev).index_add(0, torch.tensor([1, 2], device=dev), bag)
    out = (acc @ w.T).sum()
    float(out.item())


def _cuda_dtype(torch: Any, device: str) -> str:
    major, _minor = torch.cuda.get_device_capability(torch.device(device))
    # bf16 tensor cores exist from Ampere (SM 8.0); older cards emulate bf16 slowly -> fp16 autocast.
    return "bf16" if int(major) >= 8 else "fp16"


def _auto_dtype(torch: Any, device_type: str, device: str) -> str:
    if device_type == "cuda":
        return _cuda_dtype(torch, device)
    # MPS: fp16/bf16 autocast measured ~1.8x slower than MPS fp32 (and less accurate).
    # mps-hybrid: the batch lives on cpu, so it is always fp32 (see resolve_inference_device).
    # CPU: bf16 autocast measured 3-6x slower than fp32 on Apple Silicon.
    return "fp32"


def resolve_inference_device(
    requested_device: str = "auto",
    requested_dtype: str = "auto",
    cpu_threads: int | None = None,
    *,
    torch_module: Any | None = None,
    probe: Callable[[Any, str], None] | None = None,
    dml_probe: Callable[[], tuple[bool, str]] | None = None,
    log: Callable[[str], None] | None = None,
) -> InferenceDevice:
    """Pick a working device + precision. `torch_module` / `probe` / `dml_probe` are injectable for tests."""
    explicit_mock = torch_module is not None
    if torch_module is None:
        import torch as torch_module  # noqa: PLC0415
    torch = torch_module
    run_probe = probe or _probe_kernel
    emit = log or (lambda _msg: None)

    def _run_dml_probe() -> tuple[bool, str]:
        if dml_probe is not None:
            return dml_probe()
        if explicit_mock:
            return False, "mocked"
        from spire_coop.mod_bridge.dml_trunk import probe_directml

        return probe_directml()

    req = str(requested_device).strip().lower()
    if req not in DEVICE_CHOICES and not req.startswith("cuda:"):
        raise ValueError(f"Unsupported --device {requested_device!r}; expected one of {DEVICE_CHOICES}")
    req_dtype = str(requested_dtype).strip().lower()
    if req_dtype not in DTYPE_CHOICES:
        raise ValueError(f"Unsupported --dtype {requested_dtype!r}; expected one of {DTYPE_CHOICES}")

    if req == "auto":
        candidates = []
        if torch.cuda.is_available():
            candidates.append("cuda")
        candidates.append(DML_HYBRID_DEVICE)
        candidates.append("cpu")
    else:
        candidates = [req]

    notes: list[str] = []
    chosen = "cpu"
    for cand in candidates:
        if cand == "cpu":
            chosen = "cpu"
            break
        if cand == DML_HYBRID_DEVICE:
            ok, detail = _run_dml_probe()
            if ok:
                chosen = DML_HYBRID_DEVICE
                break
            if req == DML_HYBRID_DEVICE:
                msg = f"{DML_HYBRID_DEVICE} probe failed ({detail}); falling back"
                notes.append(msg)
                emit(f"[spire-coop-mod-server] {msg}")
            continue
        try:
            probe_target = "mps" if cand == HYBRID_DEVICE else ("cuda" if cand == CUDA_HYBRID_DEVICE else cand)
            run_probe(torch, probe_target)
            chosen = cand
            break
        except Exception as exc:  # broken driver / unsupported arch / OOM -> next candidate
            msg = f"{cand} probe failed ({type(exc).__name__}: {exc}); falling back"
            notes.append(msg)
            emit(f"[spire-coop-mod-server] {msg}")
    else:
        chosen = "cpu"

    dev_type = chosen.split(":", 1)[0]
    if req_dtype == "auto":
        dtype = _auto_dtype(torch, dev_type, chosen)
    else:
        dtype = req_dtype
        if dev_type == "cpu" and dtype == "fp16":
            notes.append("fp16 autocast is not supported on cpu; using fp32")
            dtype = "fp32"
        elif chosen in (HYBRID_DEVICE, CUDA_HYBRID_DEVICE, DML_HYBRID_DEVICE) and dtype != "fp32":
            # The batch device is cpu, where bf16/fp16 autocast is slow or unsupported.
            notes.append(f"{dtype} autocast is not supported with {chosen}; using fp32")
            dtype = "fp32"

    threads = int(cpu_threads) if cpu_threads is not None and int(cpu_threads) > 0 else default_cpu_threads()
    return InferenceDevice(device=chosen, dtype=dtype, cpu_threads=threads, note="; ".join(notes))


def apply_torch_runtime(info: InferenceDevice, *, torch_module: Any | None = None) -> None:
    """Applies process-wide torch settings implied by `info` (CPU thread pool size)."""
    if torch_module is None:
        import torch as torch_module  # noqa: PLC0415
    torch_module.set_num_threads(int(info.cpu_threads))


def place_trunk_on_device(model: Any, info: InferenceDevice) -> None:
    """For mps-hybrid: moves the student's transformer blocks (and M1's per-block seat FiLM) to
    `info.trunk_device`. Call after the model was moved to `info.torch_device`; no-op otherwise."""
    if info.trunk_device is None:
        return
    import torch  # noqa: PLC0415

    dev = torch.device(info.trunk_device)
    base = getattr(model, "base", model)  # MultiSeatSpireStudent wraps SpireToE2EStudent as `.base`
    base.blocks.to(dev)
    base.trunk_device = dev
    seat_film = getattr(model, "seat_film", None)
    if seat_film is not None:
        seat_film.to(dev)


def set_model_amp_dtype(model: Any, dtype: str) -> None:
    """Points the student's autocast at bf16 or fp16 (`SpireToE2EStudent.amp_dtype`)."""
    import torch  # noqa: PLC0415

    target = torch.float16 if dtype == "fp16" else torch.bfloat16
    for mod in (model, getattr(model, "base", None), getattr(model, "encoder", None)):
        if mod is not None and hasattr(mod, "amp_dtype"):
            mod.amp_dtype = target
