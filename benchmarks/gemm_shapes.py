"""Per-layer GEMM cost at the real TP2 shapes, one chip.

The earlier run used N=8064 for QKV and K=2688 for out_proj. Both were wrong: the
packed QKV is 28 heads x 128 x 3 = 10752 and out_proj takes 28 x 128 = 3584 per chip.
"""

import json
import time

import torch
import torch_npu

S, HIDDEN, FFN_TP, QKV_TP, ATTN_TP = 16512, 5376, 7168, 10752, 3584
out = {"device": torch_npu.npu.get_device_name(0)}


def bench(m, k, n, iters=10):
    a = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
    b = torch.randn(k, n, dtype=torch.bfloat16, device="npu")
    for _ in range(3):
        torch.matmul(a, b)
    torch_npu.npu.synchronize()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            torch.matmul(a, b)
        torch_npu.npu.synchronize()
        best = min(best, (time.perf_counter() - t0) / iters)
    del a, b
    torch_npu.npu.empty_cache()
    return round(best * 1e3, 3), round(2 * m * n * k / best / 1e12, 1)


shapes = {
    "qkv": (S, HIDDEN, QKV_TP),
    "out": (S, ATTN_TP, HIDDEN),
    "fc1": (S, HIDDEN, FFN_TP),
    "fc2": (S, FFN_TP, HIDDEN),
}
total = 0.0
for name, shape in shapes.items():
    ms, tf = bench(*shape)
    out[name] = {"shape": list(shape), "ms": ms, "tflops": tf}
    total += ms
    print(name, out[name], flush=True)

out["per_layer_ms"] = round(total, 3)
out["gemm_s_per_image"] = round(total * 300 / 1000, 2)
print("GEMM_JSON " + json.dumps(out))
print("GEMM_DONE")
