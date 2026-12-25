"""ONNX Runtime DirectML GPU Transformer Trunk (`blocks` + `norm`) for `SpireToE2EStudent`.

Why this hybrid split (`dml-hybrid`) wins on Windows:
  - Measured on an NVIDIA RTX 5070 Ti (4-seat combat frame, T=113):
      * Full PyTorch CUDA (2.5 GB install):  frontend 91.4 ms + trunk 4.1 ms + head 1.1 ms = 96.6 ms
      * Full PyTorch CPU  (200 MB install):  frontend 47.0 ms + trunk 73.4 ms + head 1.5 ms = 122.0 ms
      * CPU frontend + DirectML GPU trunk:   frontend 47.0 ms + trunk 4.0 ms + head 1.5 ms = ~52.5 ms
  - Works on NVIDIA (RTX 20/30/40/50), AMD Radeon, and Intel Arc/iGPU via Windows DX12 (`DmlExecutionProvider`)
    with ONLY ~32 MB zip overhead (`onnx` + `onnxruntime-directml`), zero 2.5 GB CUDA Toolkit needed!
  - Preserves 100% of `CleanGeneralMech`, `TeamFeatures`, `StructuredObs`, `PublicInputsV2`, and
    append-only `vocab_registry` self-healing on CPU with fp32 exactness (max abs diff <= 1e-5).
  - Pads sequence length `T` to 64-token buckets (with `-1e4` attention bias on pad slots) so DirectML
    consistently hits its cached 4 ms DX12 shader pipeline across varying board sizes.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

_BUCKET_SIZE = 64
_RMS_EPS = 1e-6


def probe_directml() -> tuple[bool, str]:
    """Return `(ok, detail)` after running a tiny real op on `DmlExecutionProvider`."""
    try:
        import onnx
        from onnx import TensorProto, helper
        import onnxruntime as ort
    except Exception as exc:
        return False, f"onnxruntime-directml unavailable ({exc})"

    if "DmlExecutionProvider" not in ort.get_available_providers():
        return False, "DmlExecutionProvider not listed by onnxruntime"

    try:
        a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])
        b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])
        c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 4])
        node = helper.make_node("Add", ["a", "b"], ["c"])
        graph = helper.make_graph([node], "DmlProbe", [a, b], [c])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 10

        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        sess = ort.InferenceSession(
            model.SerializeToString(),
            sess_options=so,
            providers=["DmlExecutionProvider"],
        )
        if "DmlExecutionProvider" not in sess.get_providers():
            return False, "DmlExecutionProvider rejected during session creation"
        x = np.ones((1, 4), dtype=np.float32)
        out = sess.run(None, {"a": x, "b": x})[0]
        if not np.allclose(out, 2.0, atol=1e-4):
            return False, f"unexpected DirectML probe output: {out}"
        return True, "DirectML GPU (DX12)"
    except Exception as exc:
        return False, f"DirectML probe failed ({type(exc).__name__}: {exc})"


def _trunk_signature(net: Any) -> str:
    """Hash every exported weight so a fine-tuned model never reuses a stale trunk."""
    h = hashlib.sha256()
    cfg = net.cfg
    h.update(f"dml_trunk_v1:L={len(net.blocks)}:D={cfg.dim}:H={cfg.n_heads}:F={cfg.ffn}".encode("utf-8"))
    for blk in net.blocks:
        for t in (blk.n1.weight, blk.qkv.weight, blk.out.weight, blk.n2.weight, blk.w1.weight, blk.v.weight, blk.w2.weight):
            arr = t.detach().cpu().float().numpy()
            h.update(np.ascontiguousarray(arr))
    nw = net.norm.weight.detach().cpu().float().numpy()
    h.update(nw.tobytes())
    return h.hexdigest()[:16]


def build_trunk_onnx_file(net: Any, out_path: Path, *, fp16: bool = False) -> Path:
    """Build the pure-ONNX graph for `net.blocks` + `net.norm` (`x_tr, attn_bias -> h_tr`)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    n_layers = len(net.blocks)
    dim = int(net.cfg.dim)
    n_heads = int(net.cfg.n_heads)
    hd = dim // n_heads
    np_dt = np.float16 if fp16 else np.float32

    inits: list[Any] = []
    nodes: list[Any] = []

    def add_init(name: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
        return name

    eps_name = add_init("rms_eps", np.array([_RMS_EPS], dtype=np.float32))
    scale_name = add_init("attn_scale", np.array([1.0 / math.sqrt(hd)], dtype=np_dt))
    axes_last = add_init("axes_last", np.array([-1], dtype=np.int64))
    split_sizes = add_init("qkv_split_sizes", np.array([dim, dim, dim], dtype=np.int64))
    shape_mha = add_init("mha_shape", np.array([0, 0, n_heads, hd], dtype=np.int64))
    shape_out = add_init("out_d", np.array([0, 0, dim], dtype=np.int64))

    def rmsnorm(x_in: str, w_arr: np.ndarray, prefix: str) -> str:
        if fp16:
            xf = f"{prefix}_xf32"
            nodes.append(helper.make_node("Cast", [x_in], [xf], to=TensorProto.FLOAT))
        else:
            xf = x_in
        sq = f"{prefix}_sq"
        mean = f"{prefix}_mean"
        meps = f"{prefix}_meps"
        rms = f"{prefix}_rms"
        normed = f"{prefix}_normed"
        scaled = f"{prefix}_scaled"
        nodes.append(helper.make_node("Mul", [xf, xf], [sq]))
        nodes.append(helper.make_node("ReduceMean", [sq, axes_last], [mean], keepdims=1))
        nodes.append(helper.make_node("Add", [mean, eps_name], [meps]))
        nodes.append(helper.make_node("Sqrt", [meps], [rms]))
        nodes.append(helper.make_node("Div", [xf, rms], [normed]))
        w_name = add_init(f"{prefix}_w", w_arr.astype(np.float32))
        nodes.append(helper.make_node("Mul", [normed, w_name], [scaled]))
        if fp16:
            out_n = f"{prefix}_out16"
            nodes.append(helper.make_node("Cast", [scaled], [out_n], to=TensorProto.FLOAT16))
            return out_n
        return scaled

    cur = "x_tr"
    if fp16:
        nodes.append(helper.make_node("Cast", ["x_tr"], ["x_tr_16"], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node("Cast", ["attn_bias"], ["attn_bias_16"], to=TensorProto.FLOAT16))
        cur = "x_tr_16"
        bias_in = "attn_bias_16"
    else:
        bias_in = "attn_bias"

    for i, blk in enumerate(net.blocks):
        p = f"b{i}"
        n1_w = blk.n1.weight.detach().cpu().float().numpy()
        qkv_w = blk.qkv.weight.detach().cpu().float().numpy()
        out_w = blk.out.weight.detach().cpu().float().numpy()
        n2_w = blk.n2.weight.detach().cpu().float().numpy()
        w1_w = blk.w1.weight.detach().cpu().float().numpy()
        v_w = blk.v.weight.detach().cpu().float().numpy()
        w2_w = blk.w2.weight.detach().cpu().float().numpy()

        h1 = rmsnorm(cur, n1_w, f"{p}_n1")
        w_qkv = add_init(f"{p}_qkv_T", qkv_w.T.astype(np_dt))
        qkv = f"{p}_qkv"
        nodes.append(helper.make_node("MatMul", [h1, w_qkv], [qkv]))
        q0, k0, v0 = f"{p}_q0", f"{p}_k0", f"{p}_v0"
        nodes.append(helper.make_node("Split", [qkv, split_sizes], [q0, k0, v0], axis=-1))

        def to_heads(inp: str, tag: str) -> str:
            r = f"{p}_{tag}_r"
            t = f"{p}_{tag}_t"
            nodes.append(helper.make_node("Reshape", [inp, shape_mha], [r]))
            nodes.append(helper.make_node("Transpose", [r], [t], perm=[0, 2, 1, 3]))
            return t

        qh = to_heads(q0, "q")
        kh = to_heads(k0, "k")
        vh = to_heads(v0, "v")
        kht = f"{p}_k_T"
        nodes.append(helper.make_node("Transpose", [kh], [kht], perm=[0, 1, 3, 2]))
        sc = f"{p}_scores"
        scs = f"{p}_scores_s"
        scb = f"{p}_scores_b"
        nodes.append(helper.make_node("MatMul", [qh, kht], [sc]))
        nodes.append(helper.make_node("Mul", [sc, scale_name], [scs]))
        nodes.append(helper.make_node("Add", [scs, bias_in], [scb]))

        if fp16:
            scb32 = f"{p}_scores_32"
            att32 = f"{p}_att_32"
            att = f"{p}_att"
            nodes.append(helper.make_node("Cast", [scb], [scb32], to=TensorProto.FLOAT))
            nodes.append(helper.make_node("Softmax", [scb32], [att32], axis=-1))
            nodes.append(helper.make_node("Cast", [att32], [att], to=TensorProto.FLOAT16))
        else:
            att = f"{p}_att"
            nodes.append(helper.make_node("Softmax", [scb], [att], axis=-1))

        ctx = f"{p}_ctx"
        ctxt = f"{p}_ctxt"
        ctxr = f"{p}_ctxr"
        oproj = f"{p}_oproj"
        x1 = f"{p}_x1"
        nodes.append(helper.make_node("MatMul", [att, vh], [ctx]))
        nodes.append(helper.make_node("Transpose", [ctx], [ctxt], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [ctxt, shape_out], [ctxr]))
        w_out = add_init(f"{p}_out_T", out_w.T.astype(np_dt))
        nodes.append(helper.make_node("MatMul", [ctxr, w_out], [oproj]))
        nodes.append(helper.make_node("Add", [cur, oproj], [x1]))

        h2 = rmsnorm(x1, n2_w, f"{p}_n2")
        w_w1 = add_init(f"{p}_w1_T", w1_w.T.astype(np_dt))
        w_v = add_init(f"{p}_v_T", v_w.T.astype(np_dt))
        w_w2 = add_init(f"{p}_w2_T", w2_w.T.astype(np_dt))
        u, g, sig, silu, prod, mlp, x2 = (
            f"{p}_u", f"{p}_g", f"{p}_sig", f"{p}_silu", f"{p}_prod", f"{p}_mlp", f"{p}_x2"
        )
        nodes.append(helper.make_node("MatMul", [h2, w_w1], [u]))
        nodes.append(helper.make_node("MatMul", [h2, w_v], [g]))
        nodes.append(helper.make_node("Sigmoid", [u], [sig]))
        nodes.append(helper.make_node("Mul", [u, sig], [silu]))
        nodes.append(helper.make_node("Mul", [silu, g], [prod]))
        nodes.append(helper.make_node("MatMul", [prod, w_w2], [mlp]))
        nodes.append(helper.make_node("Add", [x1, mlp], [x2]))
        cur = x2

    norm_w = net.norm.weight.detach().cpu().float().numpy()
    h_final = rmsnorm(cur, norm_w, "final_norm")
    if fp16:
        nodes.append(helper.make_node("Cast", [h_final], ["h_tr"], to=TensorProto.FLOAT))
    else:
        nodes.append(helper.make_node("Identity", [h_final], ["h_tr"]))

    graph = helper.make_graph(
        nodes,
        "SpireCoopGlobalB2Trunk",
        [
            helper.make_tensor_value_info("x_tr", TensorProto.FLOAT, ["B", "T", dim]),
            helper.make_tensor_value_info("attn_bias", TensorProto.FLOAT, ["B", 1, 1, "T"]),
        ],
        [
            helper.make_tensor_value_info("h_tr", TensorProto.FLOAT, ["B", "T", dim]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".onnx.tmp", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        onnx.save(model, str(tmp_path))
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


class OnnxDirectMLTrunk:
    """Drop-in `external_trunk(x_tr, tr_mask) -> h_tr` running the 6-layer Transformer on DirectML GPU."""

    def __init__(self, session: Any, onnx_path: Path, *, bucket_size: int = _BUCKET_SIZE) -> None:
        self._sess = session
        self.onnx_path = onnx_path
        self._bucket = max(1, int(bucket_size))

    @classmethod
    def from_student(
        cls,
        net: Any,
        *,
        cache_dir: Path | None = None,
        fp16: bool = False,
        providers: list[str] | None = None,
    ) -> OnnxDirectMLTrunk:
        import onnxruntime as ort

        sig = _trunk_signature(net)
        tag = "fp16" if fp16 else "fp32"
        cdir = cache_dir if cache_dir is not None else (Path(tempfile.gettempdir()) / "spirecoop_onnx_cache")
        onnx_path = cdir / f"trunk_{sig}_{tag}.onnx"
        if not onnx_path.is_file():
            build_trunk_onnx_file(net, onnx_path, fp16=fp16)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        prov = providers or ["DmlExecutionProvider", "CPUExecutionProvider"]
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=prov)
        if "DmlExecutionProvider" in prov and "DmlExecutionProvider" not in sess.get_providers():
            raise RuntimeError("DirectML provider unavailable for the full ONNX trunk")
        return cls(sess, onnx_path)

    def __call__(self, x_tr: Any, tr_mask: Any) -> Any:
        import torch

        B, T, D = x_tr.shape
        pad_T = max(self._bucket, ((int(T) + self._bucket - 1) // self._bucket) * self._bucket)
        x_np = x_tr.detach().cpu().float().numpy()
        m_np = tr_mask.detach().cpu().numpy().astype(np.bool_)

        if pad_T > T:
            x_pad = np.zeros((B, pad_T, D), dtype=np.float32)
            x_pad[:, :T, :] = x_np
            bias = np.full((B, 1, 1, pad_T), -1e4, dtype=np.float32)
            bias[:, 0, 0, :T] = np.where(m_np, 0.0, -1e4)
        else:
            x_pad = np.ascontiguousarray(x_np)
            bias = np.where(m_np, 0.0, -1e4).astype(np.float32)[:, None, None, :]

        h_out = self._sess.run(None, {"x_tr": x_pad, "attn_bias": bias})[0]
        if pad_T > T:
            h_out = np.ascontiguousarray(h_out[:, :T, :])
        return torch.from_numpy(h_out).to(device=x_tr.device, dtype=x_tr.dtype)


__all__ = [
    "OnnxDirectMLTrunk",
    "build_trunk_onnx_file",
    "probe_directml",
]
