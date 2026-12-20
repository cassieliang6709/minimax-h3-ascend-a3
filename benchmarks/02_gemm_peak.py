#!/usr/bin/env python3
"""
02_gemm_peak.py -- pure BF16 dense matmul peak on one die (Ascend 910C).

Answers: what BF16 GEMM throughput (TFLOPS) does one die actually deliver,
both for square M=N=K shapes {4096, 8192, 16384} and for the four real
MiniMax-H3-Image DiT linear shapes at token count 16512:
  qkv:      in=5376  -> out=21504
  out_proj: in=7168  -> out=5376
  fc1:      in=5376  -> out=28672
  fc2:      in=14336 -> out=5376
This is the compute-roofline ceiling to compare 03_attn_timing.py and real
model forward passes against.

Never crashes the whole run: each shape is wrapped so one OOM or kernel
error just gets logged and the next shape still runs.
"""
import json
import os
import sys
import time
import traceback

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.environ.get("RESULTS_FILE", os.path.join(SCRIPT_DIR, "results.jsonl"))
TS = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

WARMUP_ITERS = int(os.environ.get("GEMM_WARMUP_ITERS", "5"))
TIMED_ITERS = int(os.environ.get("GEMM_TIMED_ITERS", "10"))
DEVICE = "npu:0"


def emit(stage, data):
    rec = {"probe": "02_gemm_peak", "timestamp": TS, "stage": stage, **data}
    print(f"\n--- {stage} ---")
    print(json.dumps(rec, indent=2, default=str))
    try:
        with open(RESULTS_FILE, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception as e:
        print(f"WARN: could not append to results file: {e}", file=sys.stderr)


print("=== 02_gemm_peak.py : BF16 dense matmul peak (single die) ===")
print(f"timestamp: {TS}")
print(f"warmup_iters={WARMUP_ITERS} timed_iters={TIMED_ITERS}")

try:
    import torch
    import torch_npu  # noqa: F401 -- registers the npu backend
except Exception as e:
    emit("import_failure", {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
    print("FATAL: cannot import torch/torch_npu, aborting", file=sys.stderr)
    sys.exit(0)

try:
    torch.npu.set_device(0)
except Exception as e:
    emit("set_device_failure", {"error": f"{type(e).__name__}: {e}"})


def safe_empty_cache():
    try:
        torch.npu.empty_cache()
    except Exception:
        pass


def timed_matmul(a, b, warmup, iters):
    """Return (best_seconds, all_seconds), properly synchronized around each call."""
    for _ in range(warmup):
        c = torch.matmul(a, b)
    torch.npu.synchronize()
    del c
    times = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        c = torch.matmul(a, b)
        torch.npu.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        del c
    return min(times), times


def run_square_shape(dim):
    M = N = K = dim
    a = b = None
    try:
        a = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
        b = torch.randn(K, N, dtype=torch.bfloat16, device=DEVICE)
        best_s, all_s = timed_matmul(a, b, WARMUP_ITERS, TIMED_ITERS)
        flops = 2.0 * M * N * K
        best_tflops = flops / best_s / 1e12
        emit(f"square_{dim}", {
            "M": M, "N": N, "K": K,
            "warmup_iters": WARMUP_ITERS, "timed_iters": TIMED_ITERS,
            "best_seconds": round(best_s, 6),
            "all_seconds": [round(t, 6) for t in all_s],
            "best_tflops": round(best_tflops, 2),
        })
    except Exception as e:
        emit(f"square_{dim}_failure", {"M": M, "N": N, "K": K,
                                        "error": f"{type(e).__name__}: {e}",
                                        "traceback": traceback.format_exc()})
    finally:
        del a, b
        safe_empty_cache()


def run_dit_shape(name, tokens, in_dim, out_dim):
    a = w = None
    try:
        a = torch.randn(tokens, in_dim, dtype=torch.bfloat16, device=DEVICE)
        w = torch.randn(in_dim, out_dim, dtype=torch.bfloat16, device=DEVICE)
        best_s, all_s = timed_matmul(a, w, WARMUP_ITERS, TIMED_ITERS)
        flops = 2.0 * tokens * in_dim * out_dim
        best_tflops = flops / best_s / 1e12
        emit(f"dit_{name}", {
            "name": name, "tokens": tokens, "in_dim": in_dim, "out_dim": out_dim,
            "warmup_iters": WARMUP_ITERS, "timed_iters": TIMED_ITERS,
            "best_seconds": round(best_s, 6),
            "all_seconds": [round(t, 6) for t in all_s],
            "best_tflops": round(best_tflops, 2),
        })
    except Exception as e:
        emit(f"dit_{name}_failure", {"name": name, "tokens": tokens,
                                      "in_dim": in_dim, "out_dim": out_dim,
                                      "error": f"{type(e).__name__}: {e}",
                                      "traceback": traceback.format_exc()})
    finally:
        del a, w
        safe_empty_cache()


for dim in (4096, 8192, 16384):
    run_square_shape(dim)

TOKENS = 16512
DIT_SHAPES = [
    ("qkv", TOKENS, 5376, 21504),
    ("out_proj", TOKENS, 7168, 5376),
    ("fc1", TOKENS, 5376, 28672),
    ("fc2", TOKENS, 14336, 5376),
]
for name, tokens, in_dim, out_dim in DIT_SHAPES:
    run_dit_shape(name, tokens, in_dim, out_dim)

print("\n=== 02_gemm_peak.py done ===")
