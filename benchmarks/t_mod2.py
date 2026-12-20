"""Hand-written kernel against the upstream Triton one, at the tiling mode we ship.

The earlier run of t_mod.py never recorded which VLLM_OMNI_NPU_MODULATION_TILED was
in effect, and the module reads that variable once at import time, so the 2.38x it
reported may have been against the default kernel rather than against mode 4, which
start.sh now turns on. Run this once per mode, in its own process, and compare like
with like. Paths come from the environment so the same file works on CANNLab (where
the package lives inside the unpacked image rootfs) and on a Model Agent container.
"""
import ctypes
import json
import os
import time

import torch
import torch_npu  # noqa: F401 - registers the npu backend

from vllm_omni.diffusion.layers.indexed_modulation import rms_norm_indexed_scale_shift

torch.npu.set_device(torch.device("npu:0"))
LIB = os.environ.get("H3_MOD_SO", "/mnt/workspace/ac/libh3mod.so")
lib = ctypes.CDLL(LIB)
lib.rms_norm_indexed_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 6 + \
    [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
CORES, H, M, EPS = 40, 5376, 3, 1e-6


def mine(x, w, sh, sc, idx):
    y = torch.empty_like(x)
    st = torch_npu.npu.current_stream().npu_stream
    lib.rms_norm_indexed_launch(
        CORES, ctypes.c_void_p(st),
        *[ctypes.c_void_p(t.data_ptr()) for t in (y, x, w, sh, sc, idx)],
        x.shape[0], H, M, ctypes.c_float(EPS), ctypes.c_float(1.0 / H))
    return y


def ms(fn, n=20):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t) * 1000 / n


mode = os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED", "unset")
res = {}
for T in (16431, 16528):
    torch.manual_seed(0)
    g = dict(dtype=torch.bfloat16, device="npu")
    x = torch.randn(T, H, **g)
    w = torch.randn(H, **g)
    sh = torch.randn(M, H, **g)
    sc = torch.randn(M, H, **g)
    idx = torch.randint(0, M, (T,), dtype=torch.int64, device="npu")
    ref = rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS)
    got = mine(x, w, sh, sc, idx)
    torch.npu.synchronize()
    d = (got.float() - ref.float()).abs()
    row = {"mode": mode,
           "bit_identical": bool(torch.equal(got, ref)),
           "max_abs": round(d.max().item(), 8),
           "differing": int((got != ref).sum().item()),
           "ms_mine": round(ms(lambda: mine(x, w, sh, sc, idx)), 4),
           "ms_upstream": round(ms(lambda: rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS)), 4)}
    row["speedup"] = round(row["ms_upstream"] / row["ms_mine"], 3)
    res[T] = row
    print(f"T={T} " + json.dumps(row), flush=True)
    del x, w, sh, sc, idx, ref, got
    torch.npu.empty_cache()

print("MOD2_JSON " + json.dumps({"mode": mode, "rows": res}))
print("MOD2_DONE " + mode)
