"""Does slicing K/V down to the valid length put laser back on its fast path?

With K/V exactly `valid` rows long a square call runs at 21.45 ms; with the same
valid length but K/V still carrying the padded row count it runs at 30.45 ms, which
is FIA's own speed and explains why the end-to-end arm gained nothing. Slicing is
numerically free (laser_diag2 showed bit-equal results), so the only question is
whether the two 118 MB copies cost less than the 9 ms they might buy back.
"""
import json
import time

import torch
import torch_npu  # noqa: F401 - registers the npu backend

from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
from mindiesd.layers.flash_attn.common import AttentionParam

NH, HD = 28, 128
SCALE = HD ** -0.5
FIA = torch.ops.npu.npu_fused_infer_attention_score
SHAPES = [(6176, 6153), (16512, 16487), (16528, 16504)]


def param_for(sq, sk):
    kw = dict(batch_size=1, head_num=NH, head_dim=HD, q_seqlen=sq, kv_seqlen=sk,
              dtype=torch.bfloat16, head_first=True)
    if "has_mask" in getattr(AttentionParam, "__dataclass_fields__", ()):
        kw["has_mask"] = False
    return AttentionParam(**kw)


def best_ms(fn, iters=4, rounds=3):
    out = 1e9
    for _ in range(rounds):
        torch_npu.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch_npu.npu.synchronize()
        out = min(out, (time.perf_counter() - t0) / iters * 1e3)
    return round(out, 3)


def gap(got, want):
    d = (got.float() - want.float()).abs()
    return round((d.pow(2).mean().sqrt() / want.float().pow(2).mean().sqrt()).item(), 8)


for ROWS, VALID in SHAPES:
    torch.manual_seed(0)
    q = torch.randn(1, NH, ROWS, HD).bfloat16().npu()
    k = torch.randn(1, NH, ROWS, HD).bfloat16().npu()
    v = torch.randn(1, NH, ROWS, HD).bfloat16().npu()
    common = dict(num_heads=NH, num_key_value_heads=NH, scale=SCALE, pre_tokens=2147483647,
                  next_tokens=2147483647, sparse_mode=0, inner_precise=0)
    kv_arg = {"actual_seq_lengths_kv": [VALID]}
    p_sq, p_direct = param_for(VALID, VALID), param_for(ROWS, VALID)

    def fia_server():
        return FIA(q, k, v, input_layout="BNSD_BSND", **kv_arg, **common)[0]

    def slice_only():
        return k[:, :, :VALID].contiguous(), v[:, :, :VALID].contiguous()

    def laser_direct_sliced():
        kk, vv = k[:, :, :VALID].contiguous(), v[:, :, :VALID].contiguous()
        return AscendLaserAttention.forward_attn_bnsd(p_direct, q, kk, vv, None, SCALE).transpose(1, 2)

    def laser_split_sliced():
        kk, vv = k[:, :, :VALID].contiguous(), v[:, :, :VALID].contiguous()
        head = AscendLaserAttention.forward_attn_bnsd(
            p_sq, q[:, :, :VALID].contiguous(), kk, vv, None, SCALE)
        out = torch.empty(1, NH, ROWS, HD, dtype=q.dtype, device=q.device)
        out[:, :, :VALID] = head
        out[:, :, VALID:] = FIA(q[:, :, VALID:].contiguous(), kk, vv,
                                input_layout="BNSD", **common)[0]
        return out.transpose(1, 2)

    ref = fia_server()
    row = {"rows": ROWS, "valid": VALID, "fia_server_ms": best_ms(fia_server)}
    row["slice_only_ms"] = best_ms(slice_only)
    for name, fn in (("laser_direct_sliced", laser_direct_sliced),
                     ("laser_split_sliced", laser_split_sliced)):
        try:
            got = fn()
            row[name] = {"ms": best_ms(fn), "vs_fia": gap(got, ref)}
            row[name]["gain_ms"] = round(row["fia_server_ms"] - row[name]["ms"], 3)
            del got
        except Exception as exc:  # noqa: BLE001
            row[name] = {"error": repr(exc)[:160]}
    print("SLICE " + json.dumps(row), flush=True)
    del q, k, v, ref
    torch_npu.npu.empty_cache()

print("SLICE_DONE")
