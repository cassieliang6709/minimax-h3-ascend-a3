"""Decide the attention kernel: speed AND numerical error, at the real H3 shape.

Run inside the competition image (needs mindiesd + torch_npu):
  bash /mnt/workspace/文生图/cannlab/n5_host_env.sh python3 -u laser_vs_fia.py

Shapes come from the N5 sources: 56 heads total / 28 per chip at TP2, head_dim 128,
S = 16384 image tokens + text. The reference is fp32 SDPA on the same inputs, so the
two kernels are compared against the same ground truth rather than against each other.
"""

import json
import time

import torch
import torch_npu

NH, S, HD = 28, 16512, 128
SCALE = HD ** -0.5
out = {"device": torch_npu.npu.get_device_name(0), "shape": [1, NH, S, HD]}


def timed(fn, iters=5, warm=2):
    for _ in range(warm):
        fn()
    torch_npu.npu.synchronize()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch_npu.npu.synchronize()
        best = min(best, (time.perf_counter() - t0) / iters)
    return best


def err(got, ref):
    """Max and mean absolute error against the fp32 reference, plus relative size."""
    g, r = got.float(), ref.float()
    d = (g - r).abs()
    return {
        "max_abs": round(d.max().item(), 8),
        "mean_abs": round(d.mean().item(), 10),
        "ref_rms": round(r.pow(2).mean().sqrt().item(), 6),
        "rel_rms": round((d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item(), 10),
    }


torch.manual_seed(0)
# Realistic post-QK-norm activations: unit-scale, with a heavy tail so the fp16
# range question is actually exercised rather than assumed away.
q = (torch.randn(1, NH, S, HD) * 1.0).bfloat16().npu()
k = (torch.randn(1, NH, S, HD) * 1.0).bfloat16().npu()
v = (torch.randn(1, NH, S, HD) * 1.0).bfloat16().npu()
v_flat = v.view(-1)
v_flat[: v_flat.numel() // 1000] *= 1e-4  # tail that fp16 subnormals would clip
out["v_abs_min_nonzero"] = float(v.float().abs()[v.float().abs() > 0].min())
out["v_abs_max"] = float(v.float().abs().max())

# --- reference: fp32 SDPA, chunked over queries so 16512^2 never materialises at once
ref = torch.empty(1, NH, S, HD, dtype=torch.float32, device="npu")
kf, vf = k.float(), v.float()
CH = 1024
for i in range(0, S, CH):
    qi = q[:, :, i : i + CH].float()
    logits = torch.matmul(qi, kf.transpose(-1, -2)) * SCALE
    ref[:, :, i : i + CH] = torch.matmul(logits.softmax(dim=-1), vf)
    del logits
del kf, vf
torch_npu.npu.empty_cache()

# --- candidate 1: the bf16 FIA path N5 uses today
fia_op = torch.ops.npu.npu_fused_infer_attention_score


def run_fia():
    o, _ = fia_op(q, k, v, num_heads=NH, input_layout="BNSD", scale=SCALE,
                  pre_tokens=2147483647, next_tokens=2147483647, sparse_mode=0, inner_precise=0)
    return o


fia_out = run_fia()
out["fia"] = {"ms": round(timed(run_fia) * 1e3, 2), "err": err(fia_out, ref)}
out["fia"]["tflops"] = round(4 * NH * S * S * HD / (out["fia"]["ms"] / 1e3) / 1e12, 1)
print("fia", json.dumps(out["fia"]), flush=True)
del fia_out
torch_npu.npu.empty_cache()

# --- candidate 2: MindIE-SD laser attention (casts V to fp16, keeps Q/K bf16)
try:
    from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
    from mindiesd.layers.flash_attn.common import AttentionParam

    param = AttentionParam(
        batch_size=1, head_num=NH, head_dim=HD, q_seqlen=S, kv_seqlen=S,
        dtype=torch.bfloat16, head_first=True, has_mask=False,
    )
    out["laser_supported"] = AscendLaserAttention.is_supported_shape(param)

    def run_laser():
        return AscendLaserAttention.forward_attn_bnsd(param, q, k, v, None, SCALE)

    laser_out = run_laser()
    out["laser"] = {"ms": round(timed(run_laser) * 1e3, 2), "err": err(laser_out, ref)}
    out["laser"]["tflops"] = round(4 * NH * S * S * HD / (out["laser"]["ms"] / 1e3) / 1e12, 1)
    print("laser", json.dumps(out["laser"]), flush=True)
except Exception as exc:  # noqa: BLE001 - report, do not abort the other results
    out["laser"] = {"error": repr(exc)[:300]}
    print("laser failed:", out["laser"]["error"], flush=True)

# --- what a full image would cost with each kernel (50 layers x 6 steps)
GEMM_MS = 26.88  # qkv 8.809 + out 2.534 + fc1 10.384 (gate+up) + fc2 5.150, measured
for name in ("fia", "laser"):
    if "ms" in out.get(name, {}):
        dit = (GEMM_MS + out[name]["ms"]) * 300 / 1000
        out[name]["dit_s_per_image"] = round(dit, 2)
        out[name]["score_if_no_overhead"] = round(15000 / (15 * dit), 1)

print("LASER_JSON " + json.dumps(out))
print("LASER_DONE")
