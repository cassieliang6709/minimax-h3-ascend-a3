"""Does VLLM_OMNI_NPU_MODULATION_TILED=4 give bit-identical output on this part?

The upstream gate says parity was measured per chip part and this part is not on the
list, so the fast mode is off by default here. Turning it on is only safe if the
bits match the whole-row kernel it replaces.
"""
import json, os, sys, torch, torch_npu  # noqa: F401
sys.path.insert(0, "/opt/atomgit/h3_lab/vllm-omni")
from vllm_omni.diffusion.layers.indexed_modulation import (
    indexed_gate, indexed_gate_rms_norm_scale_shift, rms_norm_indexed_scale_shift)

torch.npu.set_device(torch.device("npu:0"))
H, M, EPS = 5376, 3, 1e-6
BF16 = torch.bfloat16
res = {}

def run(mode, fn):
    if mode is None:
        os.environ.pop("VLLM_OMNI_NPU_MODULATION_TILED", None)
    else:
        os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = mode
    return fn()

for T in (16528, 16431, 41, 1):
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=BF16, device="npu")
    branch = torch.randn(T, H, dtype=BF16, device="npu")
    w = torch.randn(H, dtype=BF16, device="npu")
    g = torch.randn(M, H, dtype=BF16, device="npu")
    sh = torch.randn(M, H, dtype=BF16, device="npu")
    sc = torch.randn(M, H, dtype=BF16, device="npu")
    idx = torch.randint(0, M, (T,), dtype=torch.int64, device="npu")

    ops = {
        "rms_norm_indexed_scale_shift": lambda: (rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS),),
        "indexed_gate_rms_norm_scale_shift": lambda: indexed_gate_rms_norm_scale_shift(x, g, branch, w, sh, sc, idx, EPS),
        "indexed_gate": lambda: (indexed_gate(x, g, branch, idx),),
    }
    for name, fn in ops.items():
        base = [t.clone() for t in run("0", fn)]
        out = {}
        for mode in ("1", "2", "4"):
            got = run(mode, fn)
            diffs = [(a.float() - b.float()).abs().max().item() for a, b in zip(got, base)]
            equal = all(torch.equal(a, b) for a, b in zip(got, base))
            out[mode] = {"bit_identical": bool(equal), "max_abs": round(max(diffs), 8)}
        res[f"T{T}/{name}"] = out
        print(f"T={T} {name}", json.dumps(out), flush=True)
    del x, branch, w, g, sh, sc, idx
    torch.npu.empty_cache()

bad = {k: v for k, v in res.items() for m, r in v.items() if not r["bit_identical"]}
print("PARITY_SUMMARY " + json.dumps({"all_modes_bit_identical": not bad,
      "mode4_bit_identical": all(v["4"]["bit_identical"] for v in res.values())}))
print("PARITY_JSON " + json.dumps(res))
print("PARITY_DONE")
