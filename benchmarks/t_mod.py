"""Correctness and speed of the hand-written kernel against the upstream Triton one."""
import ctypes, json, os, sys, time, torch, torch_npu  # noqa: F401
sys.path.insert(0, "/opt/atomgit/h3_lab/vllm-omni")
from vllm_omni.diffusion.layers.indexed_modulation import rms_norm_indexed_scale_shift

torch.npu.set_device(torch.device("npu:0"))
lib = ctypes.CDLL("/opt/atomgit/ac/libh3mod.so")
lib.rms_norm_indexed_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 6 + \
    [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
CORES, H, M, EPS = 40, 5376, 3, 1e-6


def mine(x, w, sh, sc, idx):
    y = torch.empty_like(x)
    st = torch_npu.npu.current_stream().npu_stream
    lib.rms_norm_indexed_launch(CORES, ctypes.c_void_p(st), *[ctypes.c_void_p(t.data_ptr())
                                for t in (y, x, w, sh, sc, idx)], x.shape[0], H, M, ctypes.c_float(EPS), ctypes.c_float(1.0 / H))
    return y


def ms(fn, n=20):
    for _ in range(3):
        fn()
    torch.npu.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t) * 1000 / n


res = {}
for T in (1, 41, 16431, 16528):
    torch.manual_seed(0)
    g = dict(dtype=torch.bfloat16, device="npu")
    x = torch.randn(T, H, **g); w = torch.randn(H, **g)
    sh = torch.randn(M, H, **g); sc = torch.randn(M, H, **g)
    idx = torch.randint(0, M, (T,), dtype=torch.int64, device="npu")
    ref = rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS)
    got = mine(x, w, sh, sc, idx)
    torch.npu.synchronize()
    d = (got.float() - ref.float()).abs()
    row = {"bit_identical": bool(torch.equal(got, ref)), "max_abs": round(d.max().item(), 8),
           "differing": int((got != ref).sum().item())}
    if T > 1000:
        row["ms_mine"] = round(ms(lambda: mine(x, w, sh, sc, idx)), 4)
        row["ms_upstream"] = round(ms(lambda: rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS)), 4)
    res[T] = row
    print(f"T={T} " + json.dumps(row), flush=True)
print("MOD_DONE " + os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED", "unset"), flush=True)
