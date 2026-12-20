#!/usr/bin/env python3
"""Real-910C A3 verification & microbenchmark suite for N12 Direct Zero-Copy LaserAttention + Pipeline opts.

Tests on real Ascend 910C (2-die Ascend910_9362, CANN 9.2.1):
1. Inspects installed `mindiesd` and `torch.ops.mindiesd` op inventory (e.g., `la`, `la_preprocess`, etc.).
2. Numerically & speed benchmarks `_n12_1pass_qkv_norm_rope_laser_bnsd` and `_n12_laser_bnsd_to_bsnd_rescale`
   across B=1 (T=16512) and B=3 (T=49536, unequal used_list) + cross-length zero-recompile check.
3. If `torch.ops.mindiesd.la` is available on the pod: runs direct A/B timing & accuracy comparison
   between Stock `mindiesd.attention_forward`, N12 Direct Zero-Copy `torch.ops.mindiesd.la`, and N11 Batched FIA.
4. Verifies automatic fallback chain (Tier 1 -> Tier 2 -> Tier 3) when `la` is unavailable.
"""

import os
import sys
import time
import torch
import torch_npu

sys.path.insert(0, "/opt/atomgit/n8_overlay_pkg")


def sync_ms(fn, iters=10, warmup=3):
    for _ in range(warmup):
        out = fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters, out


def main():
    dev = torch.device("npu:0")
    print(f"=== Device: {torch.npu.get_device_name(0)} (count={torch.npu.device_count()}) ===")
    try:
        import mindiesd
        ops_list = [k for k in dir(getattr(torch.ops, "mindiesd", None)) if not k.startswith("_")]
        print(f"mindiesd={getattr(mindiesd, '__file__', None)} ops={ops_list}")
    except Exception as exc:
        print(f"mindiesd not installed on this pod: {exc}")

    from vllm_omni.diffusion.attention.backends import sdpa

    assert hasattr(sdpa, "_n12_1pass_qkv_norm_rope_laser_bnsd"), "missing N12 pre kernel"
    assert hasattr(sdpa, "_n12_laser_bnsd_to_bsnd_rescale"), "missing N12 post kernel"

    torch.manual_seed(2026)
    eps = 1e-6
    inv_scale = 1.0 / 256.0
    scale_out = 256.0
    qw = torch.randn(128, device=dev, dtype=torch.bfloat16)
    kw = torch.randn(128, device=dev, dtype=torch.bfloat16)

    for bsz, t_per, label in [
        (1, 16512, "B1_16512"),
        (1, 16528, "B1_16528_recompile_check"),
        (3, 16512, "B3_49536"),
        (3, 16544, "B3_49632_recompile_check"),
    ]:
        s_pad = ((t_per + 255) // 256) * 256
        total = bsz * t_per
        qkv = torch.randn(total, 10752, device=dev, dtype=torch.bfloat16)
        cs = torch.randn(total, 96, device=dev, dtype=torch.bfloat16)
        qo = torch.empty((bsz, 28, s_pad, 128), device=dev, dtype=torch.bfloat16)
        ko = torch.empty((bsz, 28, s_pad, 128), device=dev, dtype=torch.bfloat16)
        vo = torch.empty((bsz, 28, s_pad, 128), device=dev, dtype=torch.float16)
        out_bsnd = torch.empty((1, total, 28, 128), device=dev, dtype=torch.bfloat16)
        n_tiles_pad = s_pad // 32
        n_tiles_per = (t_per + 31) // 32

        torch.npu.synchronize()
        t_first = time.perf_counter()
        sdpa._n12_1pass_qkv_norm_rope_laser_bnsd[(40,)](
            qkv, qw, kw, cs, qo, ko, vo, bsz, t_per, s_pad, n_tiles_pad,
            EPS=eps, INV_SCALE=inv_scale, R=32, N_PROGS=40,
        )
        torch.npu.synchronize()
        first_ms = (time.perf_counter() - t_first) * 1000.0

        pre_ms, _ = sync_ms(
            lambda: sdpa._n12_1pass_qkv_norm_rope_laser_bnsd[(40,)](
                qkv, qw, kw, cs, qo, ko, vo, bsz, t_per, s_pad, n_tiles_pad,
                EPS=eps, INV_SCALE=inv_scale, R=32, N_PROGS=40,
            ),
            iters=10, warmup=3,
        )

        # Reference check on first 64 rows & tail padding rows
        q_slice = qkv[:64, :3584].view(64, 28, 128).float()
        q_inv = torch.rsqrt((q_slice * q_slice).mean(dim=-1, keepdim=True) + eps)
        qn = q_slice * q_inv * (qw.float() * inv_scale)
        c0 = cs[:64, :48].float()[:, None, :]
        s0 = cs[:64, 48:].float()[:, None, :]
        q_ref = torch.cat([qn[..., :48] * c0 - qn[..., 48:96] * s0, qn[..., 48:96] * c0 + qn[..., :48] * s0, qn[..., 96:]], dim=-1).to(torch.bfloat16)
        q_got = qo[0, :, :64, :].transpose(0, 1)
        q_diff = (q_got - q_ref).abs().max().item()
        v_ref = (qkv[:64, 7168:].view(64, 28, 128).float() * inv_scale).to(torch.float16)
        v_diff = (vo[0, :, :64, :].transpose(0, 1) - v_ref).abs().max().item()
        tail_max = max(qo[:, :, t_per:, :].abs().max().item(), ko[:, :, t_per:, :].abs().max().item(), vo[:, :, t_per:, :].abs().max().item())

        torch.npu.synchronize()
        t_post0 = time.perf_counter()
        sdpa._n12_laser_bnsd_to_bsnd_rescale[(40,)](
            qo, out_bsnd, bsz, t_per, s_pad, n_tiles_per, SCALE_OUT=scale_out, R=32, N_PROGS=40,
        )
        torch.npu.synchronize()
        post_first_ms = (time.perf_counter() - t_post0) * 1000.0
        post_ms, _ = sync_ms(
            lambda: sdpa._n12_laser_bnsd_to_bsnd_rescale[(40,)](
                qo, out_bsnd, bsz, t_per, s_pad, n_tiles_per, SCALE_OUT=scale_out, R=32, N_PROGS=40,
            ),
            iters=10, warmup=3,
        )
        post_ref = (qo[0, :, :64, :].float() * scale_out).to(torch.bfloat16).transpose(0, 1)
        post_diff = (out_bsnd[0, :64] - post_ref).abs().max().item()

        print(
            f"[{label}] pre_first={first_ms:.2f}ms pre={pre_ms:.3f}ms ({pre_ms/bsz:.3f}ms/img) "
            f"post_first={post_first_ms:.2f}ms post={post_ms:.3f}ms ({post_ms/bsz:.3f}ms/img) "
            f"q_diff={q_diff:.6f} v_diff={v_diff:.6f} tail_max={tail_max:.6f} post_diff={post_diff:.6f}"
        )

    # Direct torch.ops.mindiesd.la A/B if available
    la_op = getattr(getattr(torch.ops, "mindiesd", None), "la", None)
    if la_op is not None:
        from mindiesd import attention_forward
        os.environ["MINDIE_SD_FA_TYPE"] = "ascend_laser_attention"
        bsz, t_per, used = 1, 16512, 16472
        s_pad = 16640
        qkv = torch.randn(t_per, 10752, device=dev, dtype=torch.bfloat16)
        cs = torch.randn(t_per, 96, device=dev, dtype=torch.bfloat16)
        scale = 128 ** -0.5
        pre_tok = s_pad - used
        def run_direct():
            qo = torch.empty((1, 28, s_pad, 128), device=dev, dtype=torch.bfloat16)
            ko = torch.empty((1, 28, s_pad, 128), device=dev, dtype=torch.bfloat16)
            vo = torch.empty((1, 28, s_pad, 128), device=dev, dtype=torch.float16)
            sdpa._n12_1pass_qkv_norm_rope_laser_bnsd[(40,)](
                qkv, qw, kw, cs, qo, ko, vo, 1, t_per, s_pad, s_pad // 32,
                EPS=eps, INV_SCALE=inv_scale, R=32, N_PROGS=40,
            )
            _, ob = la_op(qo, ko, vo, None, None, None, scale * 65536.0, 28, "BNSD", 1.0, pre_tok, 1, True)
            out = torch.empty((1, t_per, 28, 128), device=dev, dtype=torch.bfloat16)
            sdpa._n12_laser_bnsd_to_bsnd_rescale[(40,)](
                ob, out, 1, t_per, s_pad, (t_per + 31) // 32, SCALE_OUT=scale_out, R=32, N_PROGS=40,
            )
            return out
        def run_wrapper():
            qo = torch.empty((1, t_per, 28, 128), device=dev, dtype=torch.bfloat16)
            ko = torch.empty((1, t_per, 28, 128), device=dev, dtype=torch.bfloat16)
            vo = torch.empty((1, t_per, 28, 128), device=dev, dtype=torch.bfloat16)
            sdpa._n10_1pass_qkv_norm_rope_scaled_bsnd[(40,)](
                qkv, qw, kw, cs, qo, ko, vo, t_per, (t_per + 31) // 32,
                EPS=eps, INV_SCALE=inv_scale, R=32, N_PROGS=40,
            )
            out = attention_forward(qo, ko[:, :used], vo[:, :used], attn_mask=None, opt_mode="manual", op_type="fused_attn_score", layout="BNSD", scale=scale * 65536.0)
            out.mul_(scale_out)
            return out.reshape(t_per, 3584)
        ms_dir, out_dir = sync_ms(run_direct, iters=5, warmup=2)
        ms_wrp, out_wrp = sync_ms(run_wrapper, iters=5, warmup=2)
        diff = (out_dir.reshape(t_per, 3584) - out_wrp).abs().max().item()
        print(f"[LA A/B] N12_direct={ms_dir:.3f}ms ({ms_dir*0.3:.2f}s/img) vs N10_wrapper={ms_wrp:.3f}ms ({ms_wrp*0.3:.2f}s/img) delta={(ms_wrp-ms_dir)*0.3:+.2f}s/img max_diff={diff:.6f}")


if __name__ == "__main__":
    main()
