"""How much room is left in the DiT's non-matmul kernels.

Each of these moves tens of megabytes per call and does a few flops per byte, so the
only ceiling that matters is HBM bandwidth. Measure the bandwidth first, then measure
each kernel and report the fraction of it they reach: a kernel already at 90% cannot
be rewritten faster in any language, and saying so needs this number, not an opinion.

  torchrun --nproc_per_node=1 bench_elementwise.py   # single die is enough
"""

import json
import sys
import time

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

sys.path.insert(0, "/opt/atomgit/h3_lab/vllm-omni")

T, H = 16528, 5376          # packed tokens, hidden size (not TP-split at this point)
FFN = 14336                 # per die after TP2, gate and up together
HEADS, HEAD_DIM = 28, 128   # per die after TP2
MOD_ROWS = 3                # unique condition rows the AdaLN projection produces
BF16 = torch.bfloat16


def timed(fn, iters=20, warm=5):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - t0) / iters)
    return best


def main():
    torch.npu.set_device(torch.device("npu:0"))
    out = {}

    # --- the ceiling: a plain device-to-device copy of the same working set
    src = torch.empty(T, H, dtype=BF16, device="npu")
    dst = torch.empty_like(src)
    ms = timed(lambda: dst.copy_(src)) * 1e3
    moved = src.numel() * 2 * 2  # read plus write
    peak = moved / (ms / 1e3) / 1e12
    out["copy"] = {"ms": round(ms, 4), "GiB": round(moved / 1024 ** 3, 3), "TB_s": round(peak, 3)}
    print("copy", json.dumps(out["copy"]), flush=True)
    del dst
    torch.npu.empty_cache()

    from vllm_omni.diffusion.layers.indexed_modulation import (
        indexed_gate,
        indexed_gate_rms_norm_scale_shift,
        rms_norm_indexed_scale_shift,
    )
    from vllm_omni.diffusion.layers.activation import SiluAndMul

    x = torch.randn(T, H, dtype=BF16, device="npu")
    branch = torch.randn(T, H, dtype=BF16, device="npu")
    weight = torch.randn(H, dtype=BF16, device="npu")
    gate = torch.randn(MOD_ROWS, H, dtype=BF16, device="npu")
    shift = torch.randn(MOD_ROWS, H, dtype=BF16, device="npu")
    scale = torch.randn(MOD_ROWS, H, dtype=BF16, device="npu")
    idx = torch.randint(0, MOD_ROWS, (T,), dtype=torch.int64, device="npu")
    eps = 1e-6

    row = T * H * 2  # bytes in one [T, H] bf16 tensor
    cases = {
        # name: (callable, bytes that must cross HBM)
        "rms_norm_indexed_scale_shift": (
            lambda: rms_norm_indexed_scale_shift(x, weight, shift, scale, idx, eps), 2 * row),
        "indexed_gate_rms_norm_scale_shift": (
            lambda: indexed_gate_rms_norm_scale_shift(x, gate, branch, weight, shift, scale, idx, eps), 4 * row),
        "indexed_gate": (
            lambda: indexed_gate(x, gate, branch, idx), 3 * row),
    }

    act = SiluAndMul()
    ffn = torch.randn(T, FFN, dtype=BF16, device="npu")
    cases["SiluAndMul"] = (lambda: act(ffn), T * FFN * 2 + T * (FFN // 2) * 2)

    try:
        from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qk_norm_rope
        qkv = torch.randn(T, HEADS * 3 * HEAD_DIM, dtype=BF16, device="npu")
        rope = torch.randn(T, HEAD_DIM, dtype=torch.float32, device="npu")
        qn = torch.randn(HEAD_DIM, dtype=BF16, device="npu")
        kn = torch.randn(HEAD_DIM, dtype=BF16, device="npu")
        cases["fused_qk_norm_rope"] = (
            lambda: fused_qk_norm_rope(qkv, HEADS, HEADS, HEADS, HEAD_DIM, eps, qn, kn, rope),
            2 * qkv.numel() * 2)
    except Exception as exc:  # noqa: BLE001 - report and keep the other numbers
        out["fused_qk_norm_rope"] = {"error": repr(exc)[:200]}
        print("fused_qk_norm_rope skipped:", out["fused_qk_norm_rope"]["error"], flush=True)

    for name, (fn, moved) in cases.items():
        try:
            ms = timed(fn) * 1e3
            achieved = moved / (ms / 1e3) / 1e12
            out[name] = {
                "ms": round(ms, 4),
                "GiB": round(moved / 1024 ** 3, 3),
                "TB_s": round(achieved, 3),
                "pct_of_copy": round(100 * achieved / peak, 1),
                "ms_per_image": round(ms * 300, 1),
            }
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": repr(exc)[:200]}
        print(name, json.dumps(out[name]), flush=True)

    print("ELEM_JSON " + json.dumps(out), flush=True)
    print("ELEM_DONE", flush=True)


if __name__ == "__main__":
    main()
