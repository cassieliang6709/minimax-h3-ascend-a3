"""Measure this A3's real BF16 peak on the shapes H3 actually uses.

Settles the MFU question: published peaks for 910C range 235-390 TFLOPS/die,
so the utilisation figures derived from them disagree. Run with both dies idle.
"""
import json
import sys

import torch
import torch_npu

DIE = int(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.npu.set_device(DIE)


def timed(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / iters / 1e3  # seconds


def gemm(m, k, n):
    a = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
    b = torch.randn(k, n, dtype=torch.bfloat16, device="npu")
    secs = timed(lambda: torch.mm(a, b))
    return {"shape": [m, k, n], "ms": round(secs * 1e3, 3),
            "tflops": round(2 * m * k * n / secs / 1e12, 1)}


def attention(seq, heads, dim):
    q, k, v = (torch.randn(1, seq, heads, dim, dtype=torch.bfloat16, device="npu")
               for _ in range(3))
    op = torch.ops.npu.npu_fused_infer_attention_score

    def run():
        op(q, k, v, num_heads=heads, input_layout="BSND", scale=dim ** -0.5)

    secs = timed(run, warmup=3, iters=10)
    return {"shape": [seq, heads, dim], "ms": round(secs * 1e3, 3),
            "tflops": round(4 * seq * seq * heads * dim / secs / 1e12, 1)}


out = {
    "device": torch_npu.npu.get_device_name(DIE),
    # Square GEMMs for the ceiling, then the real H3 DiT TP2 shapes
    # (16450 tokens: qkv 5376->21504/2, fc1 5376->28672/2, fc2 14336/2->5376).
    "gemm": [gemm(*s) for s in [
        (8192, 8192, 8192), (16384, 16384, 16384),
        (16450, 5376, 10752), (16450, 5376, 14336), (16450, 7168, 5376),
    ]],
    # TP2 gives each die 28 of the 56 heads; DP2 would give all 56.
    "attention": [attention(16450, h, 128) for h in (28, 56)],
}
print(json.dumps(out, indent=2))
