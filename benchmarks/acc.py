"""Which reduction order is closer to the truth, not just which differs.

The fast modulation modes change how the sum of squares is accumulated, so the bits
move. That is only a problem if they move away from the exact answer. Reference is
fp64 on the same inputs.
"""
import json, os, sys, torch, torch_npu  # noqa: F401
sys.path.insert(0, "/opt/atomgit/h3_lab/vllm-omni")
from vllm_omni.diffusion.layers.indexed_modulation import (
    indexed_gate_rms_norm_scale_shift, rms_norm_indexed_scale_shift)

torch.npu.set_device(torch.device("npu:0"))
T, H, M, EPS = 16528, 5376, 3, 1e-6
BF16 = torch.bfloat16
torch.manual_seed(0)
x = torch.randn(T, H, dtype=BF16, device="npu")
branch = torch.randn(T, H, dtype=BF16, device="npu")
w = torch.randn(H, dtype=BF16, device="npu")
g = torch.randn(M, H, dtype=BF16, device="npu")
sh = torch.randn(M, H, dtype=BF16, device="npu")
sc = torch.randn(M, H, dtype=BF16, device="npu")
idx = torch.randint(0, M, (T,), dtype=torch.int64, device="npu")


def ref_norm_affine(src):
    """fp64 on the host: the exact value the bf16 kernels are rounding toward."""
    n = src.double().cpu()
    n = n * torch.rsqrt(n.pow(2).mean(-1, keepdim=True) + EPS)
    n = w.double().cpu() * n
    return n * (1.0 + sc.double().cpu()[idx.cpu()]) + sh.double().cpu()[idx.cpu()]


ref_a = ref_norm_affine(x)
residual_exact = (x.double().cpu() + g.double().cpu()[idx.cpu()] * branch.double().cpu())
ref_b = ref_norm_affine(residual_exact.to(BF16).npu())

res = {}
for mode in ("0", "1", "2", "4"):
    os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = mode
    row = {}
    for name, got, ref in (
        ("rms_norm_indexed_scale_shift", rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS), ref_a),
        ("indexed_gate_rms_norm_scale_shift",
         indexed_gate_rms_norm_scale_shift(x, g, branch, w, sh, sc, idx, EPS)[1], ref_b),
    ):
        d = (got.double().cpu() - ref).abs()
        row[name] = {
            "max_abs": round(d.max().item(), 8),
            "mean_abs": round(d.mean().item(), 10),
            "rel_rms": round((d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), 10),
        }
    res[mode] = row
    print("mode", mode, json.dumps(row), flush=True)

best = {n: min(res, key=lambda m: res[m][n]["rel_rms"]) for n in res["0"]}
print("ACC_BEST " + json.dumps(best), flush=True)
print("ACC_DONE", flush=True)
