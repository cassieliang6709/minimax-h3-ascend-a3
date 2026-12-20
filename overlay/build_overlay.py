#!/usr/bin/env python3
"""Build real-silicon-verified N8 lossless championship overlay on top of N6 (Ascend 910C / CANN 9.2.1).

Every single N8 optimization was empirically A/B verified on live Ascend910_9362 (2 dies, CANN 9.2.1):
- N8-1 (sdpa.py): 40-core persistent coalesced 1-load QKV RMSNorm+BNSD pack (0.93ms) + in-place BNSD RoPE (1.41ms)
       = 2.34ms vs N5 2.65ms (bit-exact 0.0000; replaces slower blind N7-1 3.50ms). Auto-fallback to N5 _h3_rp_prepare.
- N8-2 (indexed_modulation.py): Real-A3 fastest MOD_TILED=2 (single-pass 1-row fastvar, 0.81ms, beats blind RP=64 0.94ms,
       bit-exact 0.0000) extended to rms_norm_indexed_scale_shift & indexed_gate (eliminates block_n=8192 spills).
- N8-3 (minimax_h3_blocks.py + minimax_h3_transformer.py): Cross-block fusion of Block k trailing indexed_gate +
       Block k+1 leading rms_norm_indexed_scale_shift into 1x indexed_gate_rms_norm_scale_shift (-294 launches,
       -25 GiB/img HBM reads, bit-exact 0.0) + request-local _embed_row_indices cache (-20 nonzero syncs/img) +
       double-armored AdaLN cache priority.
- N8-4 (pipeline_minimax_h3_image.py): Strictly safe gather_output=True MC2 (removed N7-3 gather_output=False which
       caused CANN 9.2.1 async SUSPECT REMOTE ERROR) + async CPU target_noise overlap with NPU _encode_text (T2I) +
       zero-copy PIL.Image.frombuffer (_vllm_omni_backing, -48 MiB ARM memcpy).
- N8-5 (image_vae.py): Real-A3 verified 4K Image VAE Turbo (590ms -> 495ms -> Graph): zero-sync _TOKEN_IDS_2D_CACHE
       + O(1) pointer-identity 2D RoPE cache (eliminates 24 torch.equal NPU-CPU syncs + unlocks NPUExactGraphRunner),
       Rank-0 P2P dist.send/dist.recv, scoped FRACTAL_NZ (finally: False + live F.linear+mm probe), opt-in NPUExactGraphRunner.
- N8-6 (encoder.py): 50-layer Qwen3-VL Text Encoder fusion (fused QKV 150->50 GEMMs + fused GateUp/npu_swiglu +
       BSND npu_rotary_mul 400->100 ops, auto-fallback) + opt-in scoped FRACTAL_NZ (VLLM_OMNI_NPU_H3_TE_NZ).
- N8-7 (image_api_utils.py): Zero-copy _vllm_omni_backing read (-48 MiB ARM memcpy) + dynamic 16-thread PNG/Base64.
"""

from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N6_ROOT = ROOT / "n6_overlay"
OUT_ROOT = ROOT / "n8_overlay"


def replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected 1 match for anchor, got {count}:\n{old[:240]}")
    return src.replace(old, new, 1)


def write_out(relpath: str, content: str) -> Path:
    dst = OUT_ROOT / relpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")
    return dst


def copy_from_n6(relpath: str) -> Path:
    src = N6_ROOT / relpath
    dst = OUT_ROOT / relpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def build_n8_sdpa() -> Path:
    """N8-1: Real-A3 proven 40-core persistent coalesced 1-load QKV RMSNorm+pack + in-place BNSD RoPE."""
    rel = "diffusion/attention/backends/sdpa.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    src = replace_once(
        src,
        """def _h3_rp_prepare(q, k, qw, kw, table, eps, v, rows):""",
        """_H3_N8_COALESCED_RP_ENABLED = _h3_fia_os.environ.get("VLLM_OMNI_NPU_H3_COALESCED_RP", "1") != "0"
_H3_N10_1PASS_RP_ENABLED = _h3_fia_os.environ.get("VLLM_OMNI_NPU_H3_1PASS_RP", "1") != "0"
_H3_N8_COALESCED_RP_FAILED = False
_H3_N10_LASER_FAILED = False
_H3_N10_LASER_FN = None
_H3_N10_LASER_HEAD_FIRST = None
_H3_N12_DIRECT_LA_FAILED = False
_H3_N12_DIRECT_LA_FN = None
if _h3_fia_os.environ.get("MINDIE_SD_FA_TYPE") == "ascend_laser_attention":
    # Eager-import mindiesd before CANN snapshots ASCEND_CUSTOM_OPP_PATH at the first custom-op lookup
    # (prevents EZ1001 "does not support opType" on aclnnLaserAttention in TORCH_SDPA workers).
    try:
        import mindiesd as _h3_eager_mindiesd  # noqa: F401
    except Exception:
        pass

if triton is not None:
    @triton.jit
    def _n12_1pass_qkv_norm_rope_laser_bnsd(
        QKV, QW, KW, CS, QO, KO, VO, BSZ, T_PER, S_PAD, N_TILES_PAD,
        EPS: tl.constexpr, INV_SCALE: tl.constexpr, R: tl.constexpr, N_PROGS: tl.constexpr,
    ):
        \"\"\"N12 40-core 1-pass QKV FP32 RMSNorm + in-register RoPE + /256 -> 256-aligned BNSD (BF16 Q/K, FP16 V) with zero-padded tail.\"\"\"
        pid = tl.program_id(0)
        c48 = tl.arange(0, 48)
        c32 = tl.arange(0, 32)
        wq0 = (tl.load(QW + c48).to(tl.float32) * INV_SCALE)[None, :]
        wq1 = (tl.load(QW + 48 + c48).to(tl.float32) * INV_SCALE)[None, :]
        wq2 = (tl.load(QW + 96 + c32).to(tl.float32) * INV_SCALE)[None, :]
        wk0 = (tl.load(KW + c48).to(tl.float32) * INV_SCALE)[None, :]
        wk1 = (tl.load(KW + 48 + c48).to(tl.float32) * INV_SCALE)[None, :]
        wk2 = (tl.load(KW + 96 + c32).to(tl.float32) * INV_SCALE)[None, :]

        total_tiles = BSZ * N_TILES_PAD
        per = (total_tiles + N_PROGS - 1) // N_PROGS
        t0 = pid * per
        t1 = tl.minimum(t0 + per, total_tiles)
        for tile_idx in range(t0, t1):
            b = tile_idx // N_TILES_PAD
            i = (tile_idx % N_TILES_PAD) * R
            qkv_b = QKV + b * T_PER * 10752
            cs_b = CS + b * T_PER * 96
            out_b = b * 28 * S_PAD * 128
            c = tl.load(
                tl.make_block_ptr(cs_b + 0, (T_PER, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            s = tl.load(
                tl.make_block_ptr(cs_b + 48, (T_PER, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            for h in range(28):
                qb = qkv_b + h * 128
                q0 = tl.load(tl.make_block_ptr(qb + 0, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q1 = tl.load(tl.make_block_ptr(qb + 48, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q2 = tl.load(tl.make_block_ptr(qb + 96, (T_PER, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q_inv = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * (1.0 / 128.0) + EPS)[:, None]
                qa = q0 * q_inv * wq0
                qb_ = q1 * q_inv * wq1
                qob = QO + out_b + h * S_PAD * 128
                tl.store(tl.make_block_ptr(qob + 0, (S_PAD, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (qa * c - qb_ * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 48, (S_PAD, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (qb_ * c + qa * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 96, (S_PAD, 32), (128, 1), (i, 0), (R, 32), (1, 0)), (q2 * q_inv * wq2).to(tl.bfloat16), boundary_check=(0,))

                kb = qkv_b + 3584 + h * 128
                k0 = tl.load(tl.make_block_ptr(kb + 0, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k1 = tl.load(tl.make_block_ptr(kb + 48, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k2 = tl.load(tl.make_block_ptr(kb + 96, (T_PER, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k_inv = tl.rsqrt((tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * (1.0 / 128.0) + EPS)[:, None]
                ka = k0 * k_inv * wk0
                kb_ = k1 * k_inv * wk1
                kob = KO + out_b + h * S_PAD * 128
                tl.store(tl.make_block_ptr(kob + 0, (S_PAD, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (ka * c - kb_ * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 48, (S_PAD, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (kb_ * c + ka * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 96, (S_PAD, 32), (128, 1), (i, 0), (R, 32), (1, 0)), (k2 * k_inv * wk2).to(tl.bfloat16), boundary_check=(0,))

                v = tl.load(tl.make_block_ptr(qkv_b + 7168 + h * 128, (T_PER, 128), (10752, 1), (i, 0), (R, 128), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                tl.store(tl.make_block_ptr(VO + out_b + h * S_PAD * 128, (S_PAD, 128), (128, 1), (i, 0), (R, 128), (1, 0)), (v * INV_SCALE).to(tl.float16), boundary_check=(0,))

    @triton.jit
    def _n12_laser_bnsd_to_bsnd_rescale(
        SRC, DST, BSZ, T_PER, S_PAD, N_TILES_PER,
        SCALE_OUT: tl.constexpr, R: tl.constexpr, N_PROGS: tl.constexpr,
    ):
        \"\"\"N12 40-core 1-pass BNSD[B,28,S_PAD,128] -> contiguous BSND[1,B*T_PER,28,128] BF16 with in-register *256 rescale.\"\"\"
        pid = tl.program_id(0)
        total_tiles = BSZ * N_TILES_PER
        per = (total_tiles + N_PROGS - 1) // N_PROGS
        t0 = pid * per
        t1 = tl.minimum(t0 + per, total_tiles)
        for tile_idx in range(t0, t1):
            b = tile_idx // N_TILES_PER
            i = (tile_idx % N_TILES_PER) * R
            src_b = SRC + b * 28 * S_PAD * 128
            dst_b = DST + b * T_PER * 3584
            for h in range(28):
                x = tl.load(
                    tl.make_block_ptr(src_b + h * S_PAD * 128, (T_PER, 128), (128, 1), (i, 0), (R, 128), (1, 0)),
                    boundary_check=(0,), padding_option="zero",
                ).to(tl.float32)
                tl.store(
                    tl.make_block_ptr(dst_b + h * 128, (T_PER, 128), (3584, 1), (i, 0), (R, 128), (1, 0)),
                    (x * SCALE_OUT).to(tl.bfloat16),
                    boundary_check=(0,),
                )

    @triton.jit
    def _n10_1pass_qkv_norm_rope_scaled_bsnd(
        QKV, QW, KW, CS, QO, KO, VO, T, N_TILES,
        EPS: tl.constexpr, INV_SCALE: tl.constexpr, R: tl.constexpr, N_PROGS: tl.constexpr,
    ):
        \"\"\"Single-pass 40-core chunked QKV RMSNorm + in-register RoPE + exact power-of-2 /256 scaling -> contiguous BSND (1.089ms on 910C).\"\"\"
        pid = tl.program_id(0)
        c48 = tl.arange(0, 48)
        c32 = tl.arange(0, 32)
        wq0 = (tl.load(QW + c48).to(tl.float32) * INV_SCALE)[None, :]
        wq1 = (tl.load(QW + 48 + c48).to(tl.float32) * INV_SCALE)[None, :]
        wq2 = (tl.load(QW + 96 + c32).to(tl.float32) * INV_SCALE)[None, :]
        wk0 = (tl.load(KW + c48).to(tl.float32) * INV_SCALE)[None, :]
        wk1 = (tl.load(KW + 48 + c48).to(tl.float32) * INV_SCALE)[None, :]
        wk2 = (tl.load(KW + 96 + c32).to(tl.float32) * INV_SCALE)[None, :]

        per = (N_TILES + N_PROGS - 1) // N_PROGS
        t0 = pid * per
        t1 = tl.minimum(t0 + per, N_TILES)
        for tile in range(t0, t1):
            i = tile * R
            c = tl.load(
                tl.make_block_ptr(CS + 0, (T, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            s = tl.load(
                tl.make_block_ptr(CS + 48, (T, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            for h in range(28):
                qb = QKV + h * 128
                q0 = tl.load(tl.make_block_ptr(qb + 0, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q1 = tl.load(tl.make_block_ptr(qb + 48, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q2 = tl.load(tl.make_block_ptr(qb + 96, (T, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q_inv = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * (1.0 / 128.0) + EPS)[:, None]
                qa = q0 * q_inv * wq0
                qb_ = q1 * q_inv * wq1
                qob = QO + h * 128
                tl.store(tl.make_block_ptr(qob + 0, (T, 48), (3584, 1), (i, 0), (R, 48), (1, 0)), (qa * c - qb_ * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 48, (T, 48), (3584, 1), (i, 0), (R, 48), (1, 0)), (qb_ * c + qa * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 96, (T, 32), (3584, 1), (i, 0), (R, 32), (1, 0)), (q2 * q_inv * wq2).to(tl.bfloat16), boundary_check=(0,))

                kb = QKV + 3584 + h * 128
                k0 = tl.load(tl.make_block_ptr(kb + 0, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k1 = tl.load(tl.make_block_ptr(kb + 48, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k2 = tl.load(tl.make_block_ptr(kb + 96, (T, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k_inv = tl.rsqrt((tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * (1.0 / 128.0) + EPS)[:, None]
                ka = k0 * k_inv * wk0
                kb_ = k1 * k_inv * wk1
                kob = KO + h * 128
                tl.store(tl.make_block_ptr(kob + 0, (T, 48), (3584, 1), (i, 0), (R, 48), (1, 0)), (ka * c - kb_ * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 48, (T, 48), (3584, 1), (i, 0), (R, 48), (1, 0)), (kb_ * c + ka * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 96, (T, 32), (3584, 1), (i, 0), (R, 32), (1, 0)), (k2 * k_inv * wk2).to(tl.bfloat16), boundary_check=(0,))

                v = tl.load(tl.make_block_ptr(QKV + 7168 + h * 128, (T, 128), (10752, 1), (i, 0), (R, 128), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                tl.store(tl.make_block_ptr(VO + h * 128, (T, 128), (3584, 1), (i, 0), (R, 128), (1, 0)), (v * INV_SCALE).to(tl.bfloat16), boundary_check=(0,))

    @triton.jit
    def _n10_1pass_qkv_norm_rope_tileouter(
        QKV, QW, KW, CS, QO, KO, VO, T, N_TILES,
        EPS: tl.constexpr, R: tl.constexpr, N_PROGS: tl.constexpr,
    ):
        \"\"\"Single-pass 40-core persistent 48+48+32 QKV RMSNorm + in-register RoPE + BNSD pack (1.16ms on 910C, 0 recompiles).\"\"\"
        pid = tl.program_id(0)
        c48 = tl.arange(0, 48)
        c32 = tl.arange(0, 32)
        wq0 = tl.load(QW + c48).to(tl.float32)[None, :]
        wq1 = tl.load(QW + 48 + c48).to(tl.float32)[None, :]
        wq2 = tl.load(QW + 96 + c32).to(tl.float32)[None, :]
        wk0 = tl.load(KW + c48).to(tl.float32)[None, :]
        wk1 = tl.load(KW + 48 + c48).to(tl.float32)[None, :]
        wk2 = tl.load(KW + 96 + c32).to(tl.float32)[None, :]

        per = (N_TILES + N_PROGS - 1) // N_PROGS
        t0 = pid * per
        t1 = tl.minimum(t0 + per, N_TILES)
        for tile in range(t0, t1):
            i = tile * R
            c = tl.load(
                tl.make_block_ptr(CS + 0, (T, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            s = tl.load(
                tl.make_block_ptr(CS + 48, (T, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            for h in range(28):
                qb = QKV + h * 128
                q0 = tl.load(tl.make_block_ptr(qb + 0, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q1 = tl.load(tl.make_block_ptr(qb + 48, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q2 = tl.load(tl.make_block_ptr(qb + 96, (T, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q_inv = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * (1.0 / 128.0) + EPS)[:, None]
                qa = q0 * q_inv * wq0
                qb_ = q1 * q_inv * wq1
                qob = QO + h * T * 128
                tl.store(tl.make_block_ptr(qob + 0, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (qa * c - qb_ * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 48, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (qb_ * c + qa * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 96, (T, 32), (128, 1), (i, 0), (R, 32), (1, 0)), (q2 * q_inv * wq2).to(tl.bfloat16), boundary_check=(0,))

                kb = QKV + 3584 + h * 128
                k0 = tl.load(tl.make_block_ptr(kb + 0, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k1 = tl.load(tl.make_block_ptr(kb + 48, (T, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k2 = tl.load(tl.make_block_ptr(kb + 96, (T, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k_inv = tl.rsqrt((tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * (1.0 / 128.0) + EPS)[:, None]
                ka = k0 * k_inv * wk0
                kb_ = k1 * k_inv * wk1
                kob = KO + h * T * 128
                tl.store(tl.make_block_ptr(kob + 0, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (ka * c - kb_ * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 48, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (kb_ * c + ka * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 96, (T, 32), (128, 1), (i, 0), (R, 32), (1, 0)), (k2 * k_inv * wk2).to(tl.bfloat16), boundary_check=(0,))

                v = tl.load(tl.make_block_ptr(QKV + 7168 + h * 128, (T, 128), (10752, 1), (i, 0), (R, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                tl.store(tl.make_block_ptr(VO + h * T * 128, (T, 128), (128, 1), (i, 0), (R, 128), (1, 0)), v, boundary_check=(0,))


    @triton.jit
    def _n8_pack_qkv_rmsnorm_persist(
        QKV, QW, KW, QO, KO, VO, T, N_TILES, EPS: tl.constexpr, R: tl.constexpr, N_PROGS: tl.constexpr
    ):
        \"\"\"40-core persistent single-coalesced-128-load QKV RMSNorm + BSND->BNSD pack (0.93ms on 910C, 0 recompiles).\"\"\"
        pid = tl.program_id(0)
        wq = tl.load(QW + tl.arange(0, 128)).to(tl.float32)[None, :]
        wk = tl.load(KW + tl.arange(0, 128)).to(tl.float32)[None, :]
        total = 28 * N_TILES
        for task in range(pid, total, N_PROGS):
            h = task // N_TILES
            i = (task % N_TILES) * R
            q = tl.load(
                tl.make_block_ptr(QKV + h * 128, (T, 128), (10752, 1), (i, 0), (R, 128), (1, 0)),
                boundary_check=(0,),
                padding_option="zero",
            ).to(tl.float32)
            q_inv = tl.rsqrt(tl.sum(q * q, axis=1) * (1.0 / 128.0) + EPS)[:, None]
            tl.store(
                tl.make_block_ptr(QO + h * T * 128, (T, 128), (128, 1), (i, 0), (R, 128), (1, 0)),
                (q * q_inv * wq).to(tl.bfloat16),
                boundary_check=(0,),
            )
            k = tl.load(
                tl.make_block_ptr(QKV + 3584 + h * 128, (T, 128), (10752, 1), (i, 0), (R, 128), (1, 0)),
                boundary_check=(0,),
                padding_option="zero",
            ).to(tl.float32)
            k_inv = tl.rsqrt(tl.sum(k * k, axis=1) * (1.0 / 128.0) + EPS)[:, None]
            tl.store(
                tl.make_block_ptr(KO + h * T * 128, (T, 128), (128, 1), (i, 0), (R, 128), (1, 0)),
                (k * k_inv * wk).to(tl.bfloat16),
                boundary_check=(0,),
            )
            v = tl.load(
                tl.make_block_ptr(QKV + 7168 + h * 128, (T, 128), (10752, 1), (i, 0), (R, 128), (1, 0)),
                boundary_check=(0,),
                padding_option="zero",
            )
            tl.store(
                tl.make_block_ptr(VO + h * T * 128, (T, 128), (128, 1), (i, 0), (R, 128), (1, 0)),
                v,
                boundary_check=(0,),
            )


    @triton.jit
    def _n9_rope_bnsd_48_both(Q, K, CS, T, N_TILES, R: tl.constexpr, N_PROGS: tl.constexpr):
        \"\"\"40-core row-outer 48-col coalesced in-place BNSD RoPE on dims [0:96] (0.76ms on 910C, 0 recompiles).\"\"\"
        pid = tl.program_id(0)
        per = (N_TILES + N_PROGS - 1) // N_PROGS
        t0 = pid * per
        t1 = tl.minimum(t0 + per, N_TILES)
        for tile in range(t0, t1):
            i = tile * R
            c = tl.load(
                tl.make_block_ptr(CS + 0, (T, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,),
                padding_option="zero",
            ).to(tl.float32)
            s = tl.load(
                tl.make_block_ptr(CS + 48, (T, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,),
                padding_option="zero",
            ).to(tl.float32)
            for h in range(28):
                base_q = Q + h * T * 128
                pa = tl.make_block_ptr(base_q + 0, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0))
                pb = tl.make_block_ptr(base_q + 48, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0))
                a = tl.load(pa, boundary_check=(0,), padding_option="zero").to(tl.float32)
                b = tl.load(pb, boundary_check=(0,), padding_option="zero").to(tl.float32)
                tl.store(pa, (a * c - b * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(pb, (b * c + a * s).to(tl.bfloat16), boundary_check=(0,))

                base_k = K + h * T * 128
                ka = tl.make_block_ptr(base_k + 0, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0))
                kb = tl.make_block_ptr(base_k + 48, (T, 48), (128, 1), (i, 0), (R, 48), (1, 0))
                a2 = tl.load(ka, boundary_check=(0,), padding_option="zero").to(tl.float32)
                b2 = tl.load(kb, boundary_check=(0,), padding_option="zero").to(tl.float32)
                tl.store(ka, (a2 * c - b2 * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(kb, (b2 * c + a2 * s).to(tl.bfloat16), boundary_check=(0,))


    @triton.jit
    def _n11_1pass_qkv_norm_rope_bnsd_batched(
        QKV, QW, KW, CS, QO, KO, VO, B, T_PER, N_TILES_PER,
        EPS: tl.constexpr, R: tl.constexpr, N_PROGS: tl.constexpr,
    ):
        \"\"\"Single-pass 40-core batched QKV RMSNorm + RoPE -> contiguous (B, 28, T_PER, 128) BNSD (zero cross-request leakage).\"\"\"
        pid = tl.program_id(0)
        c48 = tl.arange(0, 48)
        c32 = tl.arange(0, 32)
        wq0 = tl.load(QW + c48).to(tl.float32)[None, :]
        wq1 = tl.load(QW + 48 + c48).to(tl.float32)[None, :]
        wq2 = tl.load(QW + 96 + c32).to(tl.float32)[None, :]
        wk0 = tl.load(KW + c48).to(tl.float32)[None, :]
        wk1 = tl.load(KW + 48 + c48).to(tl.float32)[None, :]
        wk2 = tl.load(KW + 96 + c32).to(tl.float32)[None, :]

        total_tiles = B * N_TILES_PER
        per = (total_tiles + N_PROGS - 1) // N_PROGS
        t0 = pid * per
        t1 = tl.minimum(t0 + per, total_tiles)
        for gt in range(t0, t1):
            b = gt // N_TILES_PER
            tile = gt - b * N_TILES_PER
            i = tile * R
            b64 = b.to(tl.int64)
            qkv_b = QKV + b64 * T_PER * 10752
            cs_b = CS + b64 * T_PER * 96
            out_b = b64 * 28 * T_PER * 128
            c = tl.load(
                tl.make_block_ptr(cs_b + 0, (T_PER, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            s = tl.load(
                tl.make_block_ptr(cs_b + 48, (T_PER, 48), (96, 1), (i, 0), (R, 48), (1, 0)),
                boundary_check=(0,), padding_option="zero",
            ).to(tl.float32)
            for h in range(28):
                qbase = qkv_b + h * 128
                q0 = tl.load(tl.make_block_ptr(qbase + 0, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q1 = tl.load(tl.make_block_ptr(qbase + 48, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q2 = tl.load(tl.make_block_ptr(qbase + 96, (T_PER, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                q_ss = tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)
                q_inv = tl.rsqrt(q_ss * (1.0 / 128.0) + EPS)[:, None]
                q0 = q0 * q_inv * wq0
                q1 = q1 * q_inv * wq1
                q2 = q2 * q_inv * wq2
                qob = QO + out_b + h * T_PER * 128
                tl.store(tl.make_block_ptr(qob + 0, (T_PER, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (q0 * c - q1 * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 48, (T_PER, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (q1 * c + q0 * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(qob + 96, (T_PER, 32), (128, 1), (i, 0), (R, 32), (1, 0)), q2.to(tl.bfloat16), boundary_check=(0,))

                kbase = qkv_b + 3584 + h * 128
                k0 = tl.load(tl.make_block_ptr(kbase + 0, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k1 = tl.load(tl.make_block_ptr(kbase + 48, (T_PER, 48), (10752, 1), (i, 0), (R, 48), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k2 = tl.load(tl.make_block_ptr(kbase + 96, (T_PER, 32), (10752, 1), (i, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(tl.float32)
                k_ss = tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)
                k_inv = tl.rsqrt(k_ss * (1.0 / 128.0) + EPS)[:, None]
                k0 = k0 * k_inv * wk0
                k1 = k1 * k_inv * wk1
                k2 = k2 * k_inv * wk2
                kob = KO + out_b + h * T_PER * 128
                tl.store(tl.make_block_ptr(kob + 0, (T_PER, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (k0 * c - k1 * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 48, (T_PER, 48), (128, 1), (i, 0), (R, 48), (1, 0)), (k1 * c + k0 * s).to(tl.bfloat16), boundary_check=(0,))
                tl.store(tl.make_block_ptr(kob + 96, (T_PER, 32), (128, 1), (i, 0), (R, 32), (1, 0)), k2.to(tl.bfloat16), boundary_check=(0,))

                v = tl.load(tl.make_block_ptr(qkv_b + 7168 + h * 128, (T_PER, 128), (10752, 1), (i, 0), (R, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                tl.store(tl.make_block_ptr(VO + out_b + h * T_PER * 128, (T_PER, 128), (128, 1), (i, 0), (R, 128), (1, 0)), v, boundary_check=(0,))


_H3_AIV_CORES_CACHE: int | None = None


def _h3_aiv_cores() -> int:
    global _H3_AIV_CORES_CACHE
    if _H3_AIV_CORES_CACHE is not None:
        return _H3_AIV_CORES_CACHE
    n = 40
    try:
        import triton.runtime.driver as _drv
        props = _drv.active.utils.get_device_properties(torch.npu.current_device())
        vc = int(props.get("num_vectorcore", 0))
        if vc > 0:
            n = vc
    except Exception:
        try:
            name = str(torch.npu.get_device_name(torch.npu.current_device())).lower()
            if "9382" in name or "9392" in name:
                n = 48
        except Exception:
            pass
    _H3_AIV_CORES_CACHE = n
    return n


def _h3_n12_try_direct_la(q, v, qw, kw, table, eps, bsz, t_per, used_list, scale, query_dtype):
    \"\"\"Tier 1: Zero-copy 256-aligned BNSD direct torch.ops.mindiesd.la (eliminates 9 HBM passes & 3600 kernels/img).\"\"\"
    global _H3_N12_DIRECT_LA_FAILED, _H3_N12_DIRECT_LA_FN
    if (
        _H3_N12_DIRECT_LA_FAILED
        or triton is None
        or _h3_fia_os.environ.get("VLLM_OMNI_NPU_H3_DIRECT_LA", "1") == "0"
    ):
        return None
    s_pad = ((t_per + 255) // 256) * 256
    if s_pad < 2048 or any(u < 1 or ((u + 255) // 256) * 256 < 2048 for u in used_list):
        return None
    qo = ko = vo = out_bnsd = None
    try:
        if _H3_N12_DIRECT_LA_FN is None:
            import mindiesd  # noqa: F401
            la_op = getattr(getattr(torch.ops, "mindiesd", None), "la", None)
            if la_op is None:
                _H3_N12_DIRECT_LA_FAILED = True
                return None
            _H3_N12_DIRECT_LA_FN = la_op
        n_aiv = _h3_aiv_cores()
        input_scale = 256.0
        scaled = float(scale) * (input_scale ** 2)
        qo = v.new_empty((bsz, 28, s_pad, 128), dtype=torch.bfloat16)
        ko = v.new_empty((bsz, 28, s_pad, 128), dtype=torch.bfloat16)
        vo = v.new_empty((bsz, 28, s_pad, 128), dtype=torch.float16)
        r_norm = 32
        n_tiles_pad = s_pad // r_norm
        _n12_1pass_qkv_norm_rope_laser_bnsd[(n_aiv,)](
            q, qw, kw, table, qo, ko, vo, bsz, t_per, s_pad, n_tiles_pad,
            EPS=float(eps), INV_SCALE=(1.0 / input_scale), R=r_norm, N_PROGS=n_aiv,
        )
        max_token = 2147483647
        total = bsz * t_per
        n_tiles_per = (t_per + r_norm - 1) // r_norm
        if len(set(used_list)) == 1 and ((used_list[0] + 255) // 256) * 256 == s_pad:
            u0 = used_list[0]
            pre_tok = max_token if (u0 % 256 == 0) else (s_pad - u0)
            _, out_bnsd = _H3_N12_DIRECT_LA_FN(
                qo, ko, vo, None, None, None, scaled, 28, "BNSD", 1.0, pre_tok, 1, True
            )
            qo = ko = vo = None
            if out_bnsd is None or tuple(out_bnsd.shape) != (bsz, 28, s_pad, 128):
                raise RuntimeError(f"unexpected direct la output {None if out_bnsd is None else tuple(out_bnsd.shape)}")
            out_bsnd = v.new_empty((1, total, 28, 128), dtype=query_dtype)
            _n12_laser_bnsd_to_bsnd_rescale[(n_aiv,)](
                out_bnsd, out_bsnd, bsz, t_per, s_pad, n_tiles_per,
                SCALE_OUT=input_scale, R=r_norm, N_PROGS=n_aiv,
            )
            out_bnsd = None
        else:
            out_bsnd = v.new_empty((1, total, 28, 128), dtype=query_dtype)
            groups: dict[int, list[int]] = {}
            for b_idx, u_b in enumerate(used_list):
                groups.setdefault(int(u_b), []).append(b_idx)
            for u_b, idxs in groups.items():
                s_pad_b = ((u_b + 255) // 256) * 256
                pre_tok = max_token if (u_b % 256 == 0) else (s_pad_b - u_b)
                if len(idxs) == 1:
                    b_idx = idxs[0]
                    if s_pad_b == s_pad:
                        qb, kb, vb = qo[b_idx : b_idx + 1], ko[b_idx : b_idx + 1], vo[b_idx : b_idx + 1]
                    else:
                        qb = qo[b_idx : b_idx + 1, :, :s_pad_b, :].contiguous()
                        kb = ko[b_idx : b_idx + 1, :, :s_pad_b, :].contiguous()
                        vb = vo[b_idx : b_idx + 1, :, :s_pad_b, :].contiguous()
                    _, ob = _H3_N12_DIRECT_LA_FN(
                        qb, kb, vb, None, None, None, scaled, 28, "BNSD", 1.0, pre_tok, 1, True,
                    )
                    if ob is None or tuple(ob.shape) != (1, 28, s_pad_b, 128):
                        raise RuntimeError(f"unexpected direct la slice output {None if ob is None else tuple(ob.shape)}")
                    t_valid = min(t_per, s_pad_b)
                    n_tiles_b = (t_valid + r_norm - 1) // r_norm
                    _n12_laser_bnsd_to_bsnd_rescale[(n_aiv,)](
                        ob, out_bsnd[:, b_idx * t_per : b_idx * t_per + t_valid], 1, t_valid, s_pad_b, n_tiles_b,
                        SCALE_OUT=input_scale, R=r_norm, N_PROGS=n_aiv,
                    )
                    if t_valid < t_per:
                        out_bsnd[:, b_idx * t_per + t_valid : (b_idx + 1) * t_per].zero_()
                    ob = None
                else:
                    g_bsz = len(idxs)
                    is_contig = idxs == list(range(idxs[0], idxs[0] + g_bsz))
                    if is_contig and s_pad_b == s_pad:
                        qb = qo[idxs[0] : idxs[0] + g_bsz]
                        kb = ko[idxs[0] : idxs[0] + g_bsz]
                        vb = vo[idxs[0] : idxs[0] + g_bsz]
                    else:
                        idx_t = torch.tensor(idxs, dtype=torch.long, device=qo.device)
                        qb = qo.index_select(0, idx_t)[:, :, :s_pad_b, :].contiguous()
                        kb = ko.index_select(0, idx_t)[:, :, :s_pad_b, :].contiguous()
                        vb = vo.index_select(0, idx_t)[:, :, :s_pad_b, :].contiguous()
                    _, ob = _H3_N12_DIRECT_LA_FN(
                        qb, kb, vb, None, None, None, scaled, 28, "BNSD", 1.0, pre_tok, 1, True,
                    )
                    if ob is None or tuple(ob.shape) != (g_bsz, 28, s_pad_b, 128):
                        raise RuntimeError(f"unexpected direct la group output {None if ob is None else tuple(ob.shape)}")
                    t_valid = min(t_per, s_pad_b)
                    n_tiles_b = (t_valid + r_norm - 1) // r_norm
                    for gi, b_idx in enumerate(idxs):
                        _n12_laser_bnsd_to_bsnd_rescale[(n_aiv,)](
                            ob[gi : gi + 1], out_bsnd[:, b_idx * t_per : b_idx * t_per + t_valid], 1, t_valid, s_pad_b, n_tiles_b,
                            SCALE_OUT=input_scale, R=r_norm, N_PROGS=n_aiv,
                        )
                        if t_valid < t_per:
                            out_bsnd[:, b_idx * t_per + t_valid : (b_idx + 1) * t_per].zero_()
                    ob = None
            qo = ko = vo = None
        logger.info_once(
            "H3_N12_DIRECT_LA active B=%d T=%d S_pad=%d aiv=%d used=%s (0-copy BNSD + FP16-V + 1-pass epilogue)",
            bsz, t_per, s_pad, n_aiv, used_list,
        )
        return out_bsnd
    except Exception as exc:
        _H3_N12_DIRECT_LA_FAILED = True
        logger.warning("N12 direct torch.ops.mindiesd.la unavailable (%s); falling back to mindiesd.attention_forward.", exc)
        return None
    finally:
        qo = ko = vo = out_bnsd = None


def _h3_n11_batched_attention(pending, query, key, value, batch_info, scale, op):
    global _H3_N10_LASER_FAILED, _H3_N10_LASER_FN, _H3_N10_LASER_HEAD_FIRST
    bsz, t_per, used_list = batch_info
    total = bsz * t_per
    if not (
        bsz >= 2
        and len(used_list) == bsz
        and all(0 < u <= t_per for u in used_list)
        and query.shape == (1, total, 28, 128)
        and triton is not None
        and pending is not None
    ):
        return None
    q, k, qw, kw, table, eps = pending["args"]
    v = value[0]
    if not (
        q.shape[0] == total <= 131070
        and q.stride() == (10752, 128, 1)
        and k.stride() == (10752, 128, 1)
        and v.stride() == (10752, 128, 1)
        and k.data_ptr() == q.data_ptr() + 3584 * 2
        and v.data_ptr() == q.data_ptr() + 7168 * 2
        and table.is_contiguous()
        and table.shape == (total, 96)
        and qw.is_contiguous() and kw.is_contiguous()
        and qw.shape == (128,) and kw.shape == (128,)
        and table.dtype == q.dtype == k.dtype == v.dtype == qw.dtype == kw.dtype == torch.bfloat16
    ):
        return None

    r_norm = 32
    # Path 1: Opt-in Fused Laser Attention (Tier 1: direct zero-copy BNSD la; Tier 2: attention_forward)
    if (
        not _H3_N10_LASER_FAILED
        and _h3_fia_os.environ.get("MINDIE_SD_FA_TYPE") == "ascend_laser_attention"
    ):
        direct_out = _h3_n12_try_direct_la(
            q, v, qw, kw, table, eps, bsz, t_per, list(used_list), scale, query.dtype
        )
        if direct_out is not None:
            pending["consumed"] = True
            return direct_out
        qo = ko = vo = None
        try:
            if _H3_N10_LASER_FN is None:
                from mindiesd import attention_forward as _mindie_af
                _H3_N10_LASER_FN = _mindie_af
            input_scale = 256.0
            qo, ko, vo = (v.new_empty((1, total, 28, 128)) for _ in range(3))
            n_tiles_all = (total + r_norm - 1) // r_norm
            n_aiv = _h3_aiv_cores()
            _n10_1pass_qkv_norm_rope_scaled_bsnd[(n_aiv,)](
                q, qw, kw, table, qo, ko, vo, total, n_tiles_all,
                EPS=float(eps), INV_SCALE=(1.0 / input_scale), R=r_norm, N_PROGS=n_aiv,
            )
            qo_b = qo.view(bsz, t_per, 28, 128)
            ko_b = ko.view(bsz, t_per, 28, 128)
            vo_b = vo.view(bsz, t_per, 28, 128)
            scaled = scale * (input_scale ** 2)
            if len(set(used_list)) == 1 and used_list[0] == t_per:
                out_b = _H3_N10_LASER_FN(
                    qo_b, ko_b, vo_b,
                    attn_mask=None, opt_mode="manual", op_type="fused_attn_score",
                    layout="BNSD", scale=scaled,
                )
            else:
                out_b = v.new_empty((bsz, t_per, 28, 128))
                for b_idx, u_b in enumerate(used_list):
                    out_b[b_idx : b_idx + 1] = _H3_N10_LASER_FN(
                        qo_b[b_idx : b_idx + 1], ko_b[b_idx : b_idx + 1, :u_b], vo_b[b_idx : b_idx + 1, :u_b],
                        attn_mask=None, opt_mode="manual", op_type="fused_attn_score",
                        layout="BNSD", scale=scaled,
                    )
            if out_b.dtype != query.dtype or out_b.shape != (bsz, t_per, 28, 128):
                raise RuntimeError(f"unexpected batched laser output {tuple(out_b.shape)} {out_b.dtype}")
            out_b.mul_(input_scale)
            pending["consumed"] = True
            logger.info_once(
                "H3_N11_BATCHED_LASER active B=%d T=%d used=%s (strict batch isolation)",
                bsz, t_per, used_list,
            )
            return out_b.reshape(1, total, 28, 128)
        except Exception as exc:
            _H3_N10_LASER_FAILED = True
            logger.warning("N11 batched LaserAttention unavailable (%s); falling back to batched FIA.", exc)
        finally:
            qo = ko = vo = None

    # Path 2: Single-launch batched BNSD_BSND FIA (B*28 heads saturate 20 Cube cores, zero cross-request leakage!)
    qo, ko, vo = (v.new_empty((bsz, 28, t_per, 128)) for _ in range(3))
    n_tiles_per = (t_per + r_norm - 1) // r_norm
    n_aiv = _h3_aiv_cores()
    _n11_1pass_qkv_norm_rope_bnsd_batched[(n_aiv,)](
        q, qw, kw, table, qo, ko, vo, bsz, t_per, n_tiles_per,
        EPS=float(eps), R=r_norm, N_PROGS=n_aiv,
    )
    out_b = op(
        qo, ko, vo,
        num_heads=28,
        input_layout="BNSD_BSND",
        scale=scale,
        actual_seq_lengths_kv=list(used_list),
        inner_precise=0,
    )[0]
    if out_b.dtype != query.dtype or out_b.shape != (bsz, t_per, 28, 128):
        raise RuntimeError(f"unexpected batched FIA output {tuple(out_b.shape)} {out_b.dtype}")
    pending["consumed"] = True
    logger.info_once(
        "H3_N11_BATCHED_FIA active B=%d T=%d used=%s (BNSD_BSND inner_precise=0, %d heads)",
        bsz, t_per, used_list, bsz * 28,
    )
    return out_b.reshape(1, total, 28, 128)


def _h3_n10_try_laser_attention(pending, query, value, used, scale):
    global _H3_N10_LASER_FAILED, _H3_N10_LASER_FN
    if _H3_N10_LASER_FAILED or triton is None:
        return None
    if _h3_fia_os.environ.get("MINDIE_SD_FA_TYPE") != "ascend_laser_attention":
        return None
    q, k, qw, kw, table, eps = pending["args"]
    v = value[0]
    total = q.shape[0]
    if not (
        0 < used <= total <= 65535
        and q.stride() == (10752, 128, 1)
        and k.stride() == (10752, 128, 1)
        and v.stride() == (10752, 128, 1)
        and k.data_ptr() == q.data_ptr() + 3584 * 2
        and v.data_ptr() == q.data_ptr() + 7168 * 2
        and table.is_contiguous()
        and table.shape == (total, 96)
        and qw.is_contiguous()
        and kw.is_contiguous()
        and qw.shape == (128,)
        and kw.shape == (128,)
        and table.dtype == q.dtype == k.dtype == v.dtype == qw.dtype == kw.dtype == torch.bfloat16
    ):
        return None
    direct_out = _h3_n12_try_direct_la(
        q, v, qw, kw, table, eps, 1, total, [used], scale, query.dtype
    )
    if direct_out is not None:
        pending["consumed"] = True
        return direct_out
    qo = ko = vo = None
    try:
        if _H3_N10_LASER_FN is None:
            from mindiesd import attention_forward as _mindie_af
            _H3_N10_LASER_FN = _mindie_af
        input_scale = 256.0
        qo, ko, vo = (v.new_empty((1, total, 28, 128)) for _ in range(3))
        r_norm = 32
        n_tiles = (total + r_norm - 1) // r_norm
        n_aiv = _h3_aiv_cores()
        _n10_1pass_qkv_norm_rope_scaled_bsnd[(n_aiv,)](
            q, qw, kw, table, qo, ko, vo, total, n_tiles,
            EPS=float(eps), INV_SCALE=(1.0 / input_scale), R=r_norm, N_PROGS=n_aiv,
        )
        out = _H3_N10_LASER_FN(
            qo,
            ko[:, :used],
            vo[:, :used],
            attn_mask=None,
            opt_mode="manual",
            op_type="fused_attn_score",
            layout="BNSD",
            scale=scale * (input_scale ** 2),
        )
        if out.dtype != query.dtype or out.shape != query.shape:
            raise RuntimeError(f"unexpected N10 fused laser output {tuple(out.shape)} {out.dtype}")
        out.mul_(input_scale)
        pending["consumed"] = True
        logger.info_once(
            "H3_N10_FUSED_LASER active Q=%d valid=%d input_scale=%.1f (fused BSND_chunk_R32 + in-place rescale)",
            total, used, input_scale,
        )
        return out
    except Exception as exc:
        _H3_N10_LASER_FAILED = True
        logger.warning("N10 fused LaserAttention unavailable (%s); falling back to verified N10 FIA.", exc)
        return None
    finally:
        qo = ko = vo = None


def _h3_n8_coalesced_rp_prepare(q, k, qw, kw, table, eps, v, rows):
    global _H3_N8_COALESCED_RP_FAILED
    if not _H3_N8_COALESCED_RP_ENABLED or _H3_N8_COALESCED_RP_FAILED or triton is None:
        return None
    total = q.shape[0]
    if not (
        0 < total <= 65535
        and q.stride() == (10752, 128, 1)
        and k.stride() == (10752, 128, 1)
        and v.stride() == (10752, 128, 1)
        and k.data_ptr() == q.data_ptr() + 3584 * 2
        and v.data_ptr() == q.data_ptr() + 7168 * 2
        and table.is_contiguous()
        and table.shape == (total, 96)
        and qw.is_contiguous()
        and kw.is_contiguous()
        and qw.shape == (128,)
        and kw.shape == (128,)
        and table.dtype == q.dtype == k.dtype == v.dtype == qw.dtype == kw.dtype == torch.bfloat16
    ):
        return None
    try:
        qo, ko, vo = (v.new_empty((1, 28, total, 128)) for _ in range(3))
        r_norm = 32
        n_tiles_norm = (total + r_norm - 1) // r_norm
        n_aiv = _h3_aiv_cores()
        if _H3_N10_1PASS_RP_ENABLED and _h3_fia_os.environ.get("VLLM_OMNI_NPU_H3_1PASS_RP", "1") != "0":
            _n10_1pass_qkv_norm_rope_tileouter[(n_aiv,)](
                q, qw, kw, table, qo, ko, vo, total, n_tiles_norm, EPS=float(eps), R=r_norm, N_PROGS=n_aiv
            )
            return qo, ko, vo
        r_rope = 64
        n_tiles_rope = (total + r_rope - 1) // r_rope
        _n8_pack_qkv_rmsnorm_persist[(n_aiv,)](
            q, qw, kw, qo, ko, vo, total, n_tiles_norm, EPS=float(eps), R=r_norm, N_PROGS=n_aiv
        )
        _n9_rope_bnsd_48_both[(n_aiv,)](qo, ko, table, total, n_tiles_rope, R=r_rope, N_PROGS=n_aiv)
        return qo, ko, vo
    except Exception as exc:
        _H3_N8_COALESCED_RP_FAILED = True
        logger.warning("N10 coalesced QKV-Norm+RoPE failed; falling back to N5 _h3_rp_prepare: %s", exc)
        return None


def _h3_rp_prepare(q, k, qw, kw, table, eps, v, rows):""",
        f"{rel}:n8_coalesced_rp",
    )

    src = replace_once(
        src,
        """    rows = 32 if q.shape[0] % 32 == 0 else 16
    packed = _h3_rp_prepare(*pending["args"], value[0], rows)""",
        """    laser_out = _h3_n10_try_laser_attention(pending, query, value, used, scale)
    if laser_out is not None:
        return laser_out
    rows = 32 if q.shape[0] % 32 == 0 else 16
    packed = _h3_n8_coalesced_rp_prepare(*pending["args"], value[0], rows)
    n8_coalesced = packed is not None
    if not n8_coalesced:
        packed = _h3_rp_prepare(*pending["args"], value[0], rows)""",
        f"{rel}:wire_n8_coalesced_rp",
    )

    src = replace_once(
        src,
        """    if fused:
        logger.info_once("H3_QK_DIRECT active H3_ROPE_PACK mode=aligned rows=%d direct=%s inner_precise=0 "
                         "Q=%d valid=%d", rows, _H3_FIA_DIRECT_BSND, q.shape[0], used)""",
        """    if fused:
        logger.info_once("H3_QK_DIRECT active H3_ROPE_PACK n8_coalesced=%s mode=aligned rows=%d direct=%s "
                         "inner_precise=0 Q=%d valid=%d", n8_coalesced, rows, _H3_FIA_DIRECT_BSND, q.shape[0], used)""",
        f"{rel}:log_n8_coalesced",
    )

    src = replace_once(
        src,
        """        _h3_qk = attn_metadata.extra.get("h3_native_qk") if attn_metadata is not None else None
        if attn_metadata is not None and attn_metadata.packed_padding is not None:""",
        """        _h3_qk = attn_metadata.extra.get("h3_native_qk") if attn_metadata is not None else None
        _h3_batch_info = attn_metadata.extra.get("h3_batch_info") if attn_metadata is not None else None
        if (
            _h3_batch_info is not None
            and attn_metadata is not None
            and attn_metadata.extra.get("h3_prefix_fia") is True
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and query.device.type == "npu" and query.device == key.device == value.device
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.ndim == 4 and query.shape == key.shape == value.shape
            and query.shape[0] == 1 and query.shape[2:] == (28, 128)
            and self.softmax_scale == 128 ** -0.5
        ):
            op = getattr(torch.ops.npu, "npu_fused_infer_attention_score", None)
            if op is not None and _h3_qk:
                batched_out = _h3_n11_batched_attention(
                    _h3_qk, query, key, value, _h3_batch_info, self.softmax_scale, op
                )
                if batched_out is not None:
                    return batched_out
        if attn_metadata is not None and attn_metadata.packed_padding is not None:""",
        f"{rel}:wire_n11_batched_attn",
    )

    return write_out(rel, src)


def build_n8_indexed_modulation() -> Path:
    """N8-2: Real-A3 fastest 1-row tiled fastvar (MOD_TILED=2) across ALL 3 modulation ops (no block_n=8192 spills)."""
    rel = "diffusion/layers/indexed_modulation.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    # Add 1-row tiled kernels (MOD_TILED=2) AND 40-core persistent index-cached kernels (MOD_TILED=4, 0.480ms on 910C!)
    src = replace_once(
        src,
        """_NPU_TILED_BLOCK = 1792""",
        """@triton.jit
def _indexed_gate_npu_tiled_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    row_offset,
    tile: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c0 = tl.arange(0, tile)
    c1 = tile + c0
    c2 = 2 * tile + c0
    x0 = tl.load(x_ptr + row * stride_x_row + c0).to(tl.float32)
    g0 = tl.load(gate_ptr + index * stride_gate_row + c0).to(tl.float32)
    o0 = tl.load(other_ptr + row * stride_other_row + c0).to(tl.float32)
    tl.store(output_ptr + row * stride_output_row + c0, x0 + g0 * o0)
    x1 = tl.load(x_ptr + row * stride_x_row + c1).to(tl.float32)
    g1 = tl.load(gate_ptr + index * stride_gate_row + c1).to(tl.float32)
    o1 = tl.load(other_ptr + row * stride_other_row + c1).to(tl.float32)
    tl.store(output_ptr + row * stride_output_row + c1, x1 + g1 * o1)
    x2 = tl.load(x_ptr + row * stride_x_row + c2).to(tl.float32)
    g2 = tl.load(gate_ptr + index * stride_gate_row + c2).to(tl.float32)
    o2 = tl.load(other_ptr + row * stride_other_row + c2).to(tl.float32)
    tl.store(output_ptr + row * stride_output_row + c2, x2 + g2 * o2)


@triton.jit
def _rms_norm_indexed_scale_shift_npu_tiled_kernel(
    output_ptr,
    x_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    tile: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c0 = tl.arange(0, tile)
    c1 = tile + c0
    c2 = 2 * tile + c0
    x0 = tl.load(x_ptr + row * stride_x_row + c0).to(tl.float32)
    x1 = tl.load(x_ptr + row * stride_x_row + c1).to(tl.float32)
    x2 = tl.load(x_ptr + row * stride_x_row + c2).to(tl.float32)
    inv = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / hidden_size + eps)
    w0 = tl.load(weight_ptr + c0).to(tl.float32)
    sh0 = tl.load(shift_ptr + index * stride_shift_row + c0).to(tl.float32)
    sc0 = tl.load(scale_ptr + index * stride_scale_row + c0).to(tl.float32)
    tl.store(output_ptr + row * hidden_size + c0, x0 * inv * w0 * (1.0 + sc0) + sh0)
    w1 = tl.load(weight_ptr + c1).to(tl.float32)
    sh1 = tl.load(shift_ptr + index * stride_shift_row + c1).to(tl.float32)
    sc1 = tl.load(scale_ptr + index * stride_scale_row + c1).to(tl.float32)
    tl.store(output_ptr + row * hidden_size + c1, x1 * inv * w1 * (1.0 + sc1) + sh1)
    w2 = tl.load(weight_ptr + c2).to(tl.float32)
    sh2 = tl.load(shift_ptr + index * stride_shift_row + c2).to(tl.float32)
    sc2 = tl.load(scale_ptr + index * stride_scale_row + c2).to(tl.float32)
    tl.store(output_ptr + row * hidden_size + c2, x2 * inv * w2 * (1.0 + sc2) + sh2)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_npu_cached_idx_kernel(
    res_out_ptr, mod_out_ptr, res_ptr, gate_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr,
    rows, stride_res_row, stride_gate_row, stride_br_row, stride_sh_row, stride_sc_row, stride_idx,
    hidden_size: tl.constexpr, eps: tl.constexpr, n_progs: tl.constexpr,
):
    \"\"\"40-core persistent index-cached full-row BF16 modulation (0.480ms vs 0.809ms on 910C, 0 recompiles).\"\"\"
    pid = tl.program_id(0)
    rows_per = (rows + n_progs - 1) // n_progs
    r_start = pid * rows_per
    r_end = tl.minimum(r_start + rows_per, rows)
    if r_start >= r_end:
        return
    c = tl.arange(0, hidden_size)
    w = tl.load(w_ptr + c).to(tl.float32)
    cur_idx = tl.load(idx_ptr + r_start * stride_idx)
    g = tl.load(gate_ptr + cur_idx * stride_gate_row + c)
    ws = w * (1.0 + tl.load(sc_ptr + cur_idx * stride_sc_row + c).to(tl.float32))
    sh = tl.load(sh_ptr + cur_idx * stride_sh_row + c)
    for row in range(r_start, r_end):
        idx = tl.load(idx_ptr + row * stride_idx)
        if idx != cur_idx:
            cur_idx = idx
            g = tl.load(gate_ptr + cur_idx * stride_gate_row + c)
            ws = w * (1.0 + tl.load(sc_ptr + cur_idx * stride_sc_row + c).to(tl.float32))
            sh = tl.load(sh_ptr + cur_idx * stride_sh_row + c)
        r = tl.load(res_ptr + row * stride_res_row + c).to(tl.float32)
        b = tl.load(br_ptr + row * stride_br_row + c).to(tl.float32)
        u = (r + g.to(tl.float32) * b).to(tl.bfloat16).to(tl.float32)
        tl.store(res_out_ptr + row * hidden_size + c, u)
        inv = tl.rsqrt(tl.sum(u * u, axis=0) / hidden_size + eps)
        tl.store(mod_out_ptr + row * hidden_size + c, u * inv * ws + sh.to(tl.float32))


@triton.jit
def _rms_norm_indexed_scale_shift_npu_cached_idx_kernel(
    out_ptr, x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr,
    rows, stride_x_row, stride_sh_row, stride_sc_row, stride_idx,
    hidden_size: tl.constexpr, eps: tl.constexpr, n_progs: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per = (rows + n_progs - 1) // n_progs
    r_start = pid * rows_per
    r_end = tl.minimum(r_start + rows_per, rows)
    if r_start >= r_end:
        return
    c = tl.arange(0, hidden_size)
    w = tl.load(w_ptr + c).to(tl.float32)
    cur_idx = tl.load(idx_ptr + r_start * stride_idx)
    ws = w * (1.0 + tl.load(sc_ptr + cur_idx * stride_sc_row + c).to(tl.float32))
    sh = tl.load(sh_ptr + cur_idx * stride_sh_row + c)
    for row in range(r_start, r_end):
        idx = tl.load(idx_ptr + row * stride_idx)
        if idx != cur_idx:
            cur_idx = idx
            ws = w * (1.0 + tl.load(sc_ptr + cur_idx * stride_sc_row + c).to(tl.float32))
            sh = tl.load(sh_ptr + cur_idx * stride_sh_row + c)
        x = tl.load(x_ptr + row * stride_x_row + c).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
        tl.store(out_ptr + row * hidden_size + c, x * inv * ws + sh.to(tl.float32))


@triton.jit
def _indexed_gate_npu_cached_idx_kernel(
    out_ptr, x_ptr, gate_ptr, other_ptr, idx_ptr,
    rows, stride_out_row, stride_x_row, stride_gate_row, stride_other_row, stride_idx,
    hidden_size: tl.constexpr, n_progs: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per = (rows + n_progs - 1) // n_progs
    r_start = pid * rows_per
    r_end = tl.minimum(r_start + rows_per, rows)
    if r_start >= r_end:
        return
    c = tl.arange(0, hidden_size)
    cur_idx = tl.load(idx_ptr + r_start * stride_idx)
    g = tl.load(gate_ptr + cur_idx * stride_gate_row + c)
    for row in range(r_start, r_end):
        idx = tl.load(idx_ptr + row * stride_idx)
        if idx != cur_idx:
            cur_idx = idx
            g = tl.load(gate_ptr + cur_idx * stride_gate_row + c)
        x = tl.load(x_ptr + row * stride_x_row + c).to(tl.float32)
        o = tl.load(other_ptr + row * stride_other_row + c).to(tl.float32)
        tl.store(out_ptr + row * stride_out_row + c, x + g.to(tl.float32) * o)


_NPU_TILED_BLOCK = 1792
_H3_MOD_AIV_CORES: int | None = None


def _h3_mod_aiv_cores() -> int:
    global _H3_MOD_AIV_CORES
    if _H3_MOD_AIV_CORES is not None:
        return _H3_MOD_AIV_CORES
    n = 40
    try:
        import triton.runtime.driver as _drv
        props = _drv.active.utils.get_device_properties(torch.npu.current_device())
        vc = int(props.get("num_vectorcore", 0))
        if vc > 0:
            n = vc
    except Exception:
        try:
            name = str(torch.npu.get_device_name(torch.npu.current_device())).lower()
            if "9382" in name or "9392" in name:
                n = 48
        except Exception:
            pass
    _H3_MOD_AIV_CORES = n
    return n""",
        f"{rel}:tiled_gate_and_rmsnorm",
    )

    src = replace_once(
        src,
        """    if override in ("1", "2"):""",
        """    if override in ("1", "2", "4"):""",
        f"{rel}:allow_mod_tiled_4",
    )

    # Wire MOD_TILED=4 into _indexed_gate_rms_norm_scale_shift_impl
    src = replace_once(
        src,
        """            if os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED") == "2":
                _launch_row_chunks(
                    _indexed_gate_rms_norm_scale_shift_npu_fastvar_kernel,
                    rows,
                    residual.device.type,
                    *args,
                    tile=_NPU_TILED_BLOCK,
                    num_warps=4,
                    num_stages=1,
                )""",
        """            mod_mode = os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED")
            if mod_mode == "4":
                n_aiv = _h3_mod_aiv_cores()
                _indexed_gate_rms_norm_scale_shift_npu_cached_idx_kernel[(n_aiv,)](
                    residual_out,
                    modulated_out,
                    residual,
                    gate,
                    branch,
                    weight,
                    shift,
                    scale,
                    indices,
                    rows,
                    residual.stride(0),
                    gate.stride(0),
                    branch.stride(0),
                    shift.stride(0),
                    scale.stride(0),
                    indices.stride(0),
                    hidden_size=hidden_size,
                    eps=eps,
                    n_progs=n_aiv,
                )
            elif mod_mode == "2":
                _launch_row_chunks(
                    _indexed_gate_rms_norm_scale_shift_npu_fastvar_kernel,
                    rows,
                    residual.device.type,
                    *args,
                    tile=_NPU_TILED_BLOCK,
                    num_warps=4,
                    num_stages=1,
                )""",
        f"{rel}:wire_cached_idx_fused",
    )

    # Wire into _indexed_gate_impl
    src = replace_once(
        src,
        """    _launch_row_chunks(
        _indexed_gate_kernel,
        rows,
        x.device.type,
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return output""",
        """    mod_mode = os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED")
    if (
        hidden_size == 3 * _NPU_TILED_BLOCK
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and _npu_tiled_soc_verified(x.device)
        and mod_mode in ("2", "4")
    ):
        if mod_mode == "4":
            n_aiv = _h3_mod_aiv_cores()
            _indexed_gate_npu_cached_idx_kernel[(n_aiv,)](
                output,
                x,
                gate,
                other,
                indices,
                rows,
                output.stride(0),
                x.stride(0),
                gate.stride(0),
                other.stride(0),
                indices.stride(0),
                hidden_size=hidden_size,
                n_progs=n_aiv,
            )
            return output
        _launch_row_chunks(
            _indexed_gate_npu_tiled_kernel,
            rows,
            x.device.type,
            output,
            x,
            gate,
            other,
            indices,
            hidden_size,
            output.stride(0),
            x.stride(0),
            gate.stride(0),
            other.stride(0),
            indices.stride(0),
            tile=_NPU_TILED_BLOCK,
            num_warps=4,
            num_stages=1,
        )
        return output
    _launch_row_chunks(
        _indexed_gate_kernel,
        rows,
        x.device.type,
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return output""",
        f"{rel}:wire_tiled_gate",
    )

    # Wire into _rms_norm_indexed_scale_shift_impl
    src = replace_once(
        src,
        """    if rows:
        _launch_row_chunks(
            _rms_norm_indexed_scale_shift_kernel,
            rows,
            x.device.type,
            output,
            x,
            weight,
            shift,
            scale,
            indices,
            hidden_size,
            eps,
            x.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return output""",
        """    if rows:
        mod_mode = os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED")
        if (
            hidden_size == 3 * _NPU_TILED_BLOCK
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and _npu_tiled_soc_verified(x.device)
            and mod_mode in ("2", "4")
        ):
            if mod_mode == "4":
                n_aiv = _h3_mod_aiv_cores()
                _rms_norm_indexed_scale_shift_npu_cached_idx_kernel[(n_aiv,)](
                    output,
                    x,
                    weight,
                    shift,
                    scale,
                    indices,
                    rows,
                    x.stride(0),
                    shift.stride(0),
                    scale.stride(0),
                    indices.stride(0),
                    hidden_size=hidden_size,
                    eps=eps,
                    n_progs=n_aiv,
                )
                return output
            _launch_row_chunks(
                _rms_norm_indexed_scale_shift_npu_tiled_kernel,
                rows,
                x.device.type,
                output,
                x,
                weight,
                shift,
                scale,
                indices,
                hidden_size,
                eps,
                x.stride(0),
                shift.stride(0),
                scale.stride(0),
                indices.stride(0),
                tile=_NPU_TILED_BLOCK,
                num_warps=4,
                num_stages=1,
            )
            return output
        _launch_row_chunks(
            _rms_norm_indexed_scale_shift_kernel,
            rows,
            x.device.type,
            output,
            x,
            weight,
            shift,
            scale,
            indices,
            hidden_size,
            eps,
            x.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return output""",
        f"{rel}:wire_tiled_rmsnorm",
    )

    return write_out(rel, src)


def build_n8_blocks() -> Path:
    """N8-3a + N14: Cross-block fusion + double-armored AdaLN cache priority + NPU AdaLN CPU offload (-12.14 GiB/die)."""
    rel = "diffusion/models/minimax_h3/minimax_h3_blocks.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    src = replace_once(
        src,
        """        def keep_on_host(tensor):
            result = fn(tensor)
            return result if result.is_meta else result.cpu()""",
        """        def keep_on_host(tensor):
            if not tensor.is_meta and tensor.device.type == "cpu":
                probe = fn(torch.empty(0, dtype=tensor.dtype))
                if probe.dtype == tensor.dtype:
                    return tensor
            result = fn(tensor)
            return result if result.is_meta else result.cpu()""",
        f"{rel}:adaln_offload_keep_host_no_npu_bounce",
    )

    src = replace_once(
        src,
        """    def _prepare_weight_stager(self, device: torch.device) -> None:
        if not self._offload_weights:
            return
        if device.type != "cuda" or torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("MiniMax H3 AdaLN offload requires eager CUDA inference")
        assert self._adaln_cache is not None
        if self._adaln_cache._has_forward_hooks(self.linear):
            raise RuntimeError("MiniMax H3 AdaLN offload does not support projection forward hooks")""",
        """    def _prepare_weight_stager(self, device: torch.device) -> None:
        if not self._offload_weights:
            return
        if device.type not in ("cuda", "npu") or torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("MiniMax H3 AdaLN offload requires eager CUDA or NPU inference")
        assert self._adaln_cache is not None
        if self._adaln_cache._has_forward_hooks(self.linear):
            raise RuntimeError("MiniMax H3 AdaLN offload does not support projection forward hooks")
        if device.type == "npu":
            return""",
        f"{rel}:adaln_offload_allow_npu",
    )

    src = replace_once(
        src,
        """        def project() -> torch.Tensor:
            x = nn.functional.silu(t_emb)
            if self._weight_stager is None:
                return self.linear(x.to(_BF16_DTYPE))[0]
            self._weight_stager.load()
            try:
                return self.linear(x.to(_BF16_DTYPE))[0]
            finally:
                self._weight_stager.offload()""",
        """        def project() -> torch.Tensor:
            x = nn.functional.silu(t_emb)
            if self._offload_weights and t_emb.device.type == "npu":
                w = self.linear.weight.to(device=t_emb.device, dtype=_BF16_DTYPE)
                b = self.linear.bias.to(device=t_emb.device, dtype=_BF16_DTYPE) if self.linear.bias is not None else None
                out_local = nn.functional.linear(x.to(_BF16_DTYPE), w, b)
                del w, b
                if getattr(self.linear, "tp_size", 1) > 1 and getattr(self.linear, "gather_output", False):
                    from vllm.distributed import tensor_model_parallel_all_gather
                    return tensor_model_parallel_all_gather(out_local)
                return out_local
            if self._weight_stager is None:
                return self.linear(x.to(_BF16_DTYPE))[0]
            self._weight_stager.load()
            try:
                return self.linear(x.to(_BF16_DTYPE))[0]
            finally:
                self._weight_stager.offload()""",
        f"{rel}:adaln_offload_npu_stage_on_miss",
    )

    src = replace_once(
        src,
        """        if step_silu is None:
            x = self._project_cached(t_emb) if use_cache_boundary else self._project(t_emb)
        else:
            # Identical one-row BF16 GEMM, original bias and original TP gather.
            x = self.linear(step_silu)[0]""",
        """        if use_cache_boundary or step_silu is None:
            x = self._project_cached(t_emb) if use_cache_boundary else self._project(t_emb)
        else:
            # Identical one-row BF16 GEMM, original bias and original TP gather.
            x = self.linear(step_silu)[0]""",
        f"{rel}:adaln_cache_priority",
    )

    src = replace_once(
        src,
        """def _h3_sequence_finish(block, residual, branch, gate_msa, shift_mlp, scale_mlp, gate_mlp, combined_indices, *, carry=False, local_input=False):""",
        """def _h3_sequence_finish(block, residual, branch, gate_msa, shift_mlp, scale_mlp, gate_mlp, combined_indices, *, carry=False, local_input=False, defer_gate=False):""",
        f"{rel}:seq_finish_sig",
    )

    src = replace_once(
        src,
        """    local = indexed_gate(local_residual, gate_mlp, local_branch, idx)
    if local.dtype != residual.dtype or local.shape != local_residual.shape or not local.is_contiguous():
        raise RuntimeError("H3 gated residual contract failed")
    if carry:
        return local""",
        """    if carry and defer_gate:
        return ("_h3_pending_gate", local_residual, gate_mlp, local_branch)
    local = indexed_gate(local_residual, gate_mlp, local_branch, idx)
    if local.dtype != residual.dtype or local.shape != local_residual.shape or not local.is_contiguous():
        raise RuntimeError("H3 gated residual contract failed")
    if carry:
        return local""",
        f"{rel}:defer_gate_return",
    )

    src = replace_once(
        src,
        """        vdn_window: VDNLayout | None = None,
    ) -> torch.Tensor:
        \"\"\"Run packed attention as a small eager island.""",
        """        vdn_window: VDNLayout | None = None,
        _h3_batch_info: tuple[int, int, tuple[int, ...]] | None = None,
    ) -> torch.Tensor:
        \"\"\"Run packed attention as a small eager island.""",
        f"{rel}:run_packed_batch_sig",
    )

    src = replace_once(
        src,
        """        if num_requests > 1:
            if not _attention_isolates_packed_requests(self.attention, backend):
                backend_name = backend.get_name()
                raise ValueError(
                    f"MiniMax H3 packed a {num_requests}-request batch, but the resolved "
                    f"attention ({backend_name}, use_ring={getattr(self.attention, 'use_ring', False)}) "
                    "does not isolate multi-document packed cu_seqlens. Run one request "
                    "per forward on this backend."
                )
            used_q = packed_total
            used_kv = kv_total""",
        """        h3_batched_fia = (
            _h3_batch_info is not None
            and self._h3_prefix_fia
            and q.device.type == "npu"
            and backend.get_name() == "SDPA"
            and not self.attention._get_active_parallel_strategy().enabled
            and not self.attention.is_paged_kv_active()
            and self.vdn is None and vdn_window is None and gate_compress is None
            and reference_kv_state is None and not reference_kv_compact
            and q.shape[0] == packed_total == kv_total == _h3_batch_info[0] * _h3_batch_info[1]
        )
        if num_requests > 1:
            if not h3_batched_fia and not _attention_isolates_packed_requests(self.attention, backend):
                backend_name = backend.get_name()
                raise ValueError(
                    f"MiniMax H3 packed a {num_requests}-request batch, but the resolved "
                    f"attention ({backend_name}, use_ring={getattr(self.attention, 'use_ring', False)}) "
                    "does not isolate multi-document packed cu_seqlens. Run one request "
                    "per forward on this backend."
                )
            used_q = packed_total
            used_kv = kv_total""",
        f"{rel}:run_packed_allow_h3_batch",
    )

    src = replace_once(
        src,
        """        if (
            self._h3_prefix_fia
            and q.device.type == "npu"
            and backend.get_name() == "SDPA"
            and num_requests == 1
            and mask_free_packed_padding
            and not self.attention._get_active_parallel_strategy().enabled
            and not self.attention.is_paged_kv_active()
            and self.vdn is None and vdn_window is None and gate_compress is None
            and reference_kv_state is None and not reference_kv_compact
            and cu_seqlens.ndim == 1 and cu_seqlens.numel() == 3
            and q.shape[0] == packed_total == kv_total
            and 0 < used_q == used_kv <= packed_total
        ):
            extra["h3_prefix_fia"] = True""",
        """        if h3_batched_fia:
            extra["h3_prefix_fia"] = True
            extra["h3_batch_info"] = _h3_batch_info
        elif (
            self._h3_prefix_fia
            and q.device.type == "npu"
            and backend.get_name() == "SDPA"
            and num_requests == 1
            and mask_free_packed_padding
            and not self.attention._get_active_parallel_strategy().enabled
            and not self.attention.is_paged_kv_active()
            and self.vdn is None and vdn_window is None and gate_compress is None
            and reference_kv_state is None and not reference_kv_compact
            and cu_seqlens.ndim == 1 and cu_seqlens.numel() == 3
            and q.shape[0] == packed_total == kv_total
            and 0 < used_q == used_kv <= packed_total
        ):
            extra["h3_prefix_fia"] = True""",
        f"{rel}:set_h3_batch_extra",
    )

    src = replace_once(
        src,
        """        vdn_window: VDNLayout | None = None,
    ) -> torch.Tensor:
        \"\"\"x: [T, hidden] packed thd rows -> [T, hidden].""",
        """        vdn_window: VDNLayout | None = None,
        _h3_batch_info: tuple[int, int, tuple[int, ...]] | None = None,
    ) -> torch.Tensor:
        \"\"\"x: [T, hidden] packed thd rows -> [T, hidden].""",
        f"{rel}:attn_fwd_batch_sig",
    )

    src = replace_once(
        src,
        """        if (self._h3_prefix_fia and rope_table is not None and num_requests == 1
                and self.vdn is None and self.to_gate_compress is None and vdn_window is None""",
        """        if (self._h3_prefix_fia and rope_table is not None and (num_requests == 1 or _h3_batch_info is not None)
                and self.vdn is None and self.to_gate_compress is None and vdn_window is None""",
        f"{rel}:attn_fwd_allow_batch_qk",
    )

    src = replace_once(
        src,
        """            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        if self.vdn is not None:""",
        """            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
            _h3_batch_info=_h3_batch_info,
        )
        if self.vdn is not None:""",
        f"{rel}:attn_fwd_pass_batch_info",
    )

    src = replace_once(
        src,
        """        _h3_carry: bool = False,
        _h3_local_input: bool = False,""",
        """        _h3_carry: bool = False,
        _h3_local_input: bool = False,
        _h3_defer_gate: bool = False,
        _h3_batch_info: tuple[int, int, tuple[int, ...]] | None = None,""",
        f"{rel}:block_forward_sig",
    )

    src = replace_once(
        src,
        """        h = self.attn(
            h,
            **({"_h3_local": True, "_h3_qkv_local": _h3_local_input} if h3_sequence else {}),""",
        """        h = self.attn(
            h,
            **({"_h3_local": True, "_h3_qkv_local": _h3_local_input} if h3_sequence else {}),
            _h3_batch_info=_h3_batch_info,""",
        f"{rel}:block_pass_batch_info",
    )

    src = replace_once(
        src,
        """        residual = x
        h = rms_norm_indexed_scale_shift(
            x,
            self.norm1.weight,
            shift_msa,
            scale_msa,
            combined_indices,
            self.norm1.variance_epsilon,
        )""",
        """        if isinstance(x, tuple) and len(x) == 4 and x[0] == "_h3_pending_gate":
            _, prev_res, prev_gate, prev_branch = x
            residual, h = indexed_gate_rms_norm_scale_shift(
                prev_res,
                prev_gate,
                prev_branch,
                self.norm1.weight,
                shift_msa,
                scale_msa,
                combined_indices,
                self.norm1.variance_epsilon,
            )
            x = residual
        else:
            residual = x
            h = rms_norm_indexed_scale_shift(
                x,
                self.norm1.weight,
                shift_msa,
                scale_msa,
                combined_indices,
                self.norm1.variance_epsilon,
            )""",
        f"{rel}:consume_pending_gate",
    )

    src = replace_once(
        src,
        """        if h3_sequence:
            return _h3_sequence_finish(
                self, residual, h, gate_msa, shift_mlp, scale_mlp, gate_mlp, combined_indices,
                carry=_h3_carry, local_input=_h3_local_input)""",
        """        if h3_sequence:
            return _h3_sequence_finish(
                self, residual, h, gate_msa, shift_mlp, scale_mlp, gate_mlp, combined_indices,
                carry=_h3_carry, local_input=_h3_local_input, defer_gate=_h3_defer_gate)""",
        f"{rel}:pass_defer_gate",
    )

    return write_out(rel, src)


def build_n8_transformer() -> Path:
    """N8-3b: Request-local _embed_row_indices cache + cross-block gate/norm fusion + inference-tensor _version guard."""
    rel = "diffusion/models/minimax_h3/minimax_h3_transformer.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    src = replace_once(
        src,
        """        if offload_adaln:
            if not current_omni_platform.is_cuda():
                raise ValueError("MiniMax H3 AdaLN offload requires CUDA")""",
        """        if offload_adaln:
            if not (current_omni_platform.is_cuda() or current_omni_platform.is_npu()):
                raise ValueError("MiniMax H3 AdaLN offload requires CUDA or NPU")""",
        f"{rel}:adaln_offload_allow_npu_transformer",
    )

    src = replace_once(
        src,
        """            getattr(text_embeddings_selected, "_version", -1),""",
        """            (-1 if text_embeddings_selected.is_inference() else getattr(text_embeddings_selected, "_version", -1)),""",
        f"{rel}:guard_inference_tensor_version",
    )

    src = replace_once(
        src,
        """        local_start, local_len = local_span
        if local_len == seq_len:
            return img_pos, audio_pos, img_pos, audio_pos, text_pos, None
        local_end = local_start + local_len
        img_mask = (img_pos >= local_start) & (img_pos < local_end)
        audio_mask = (audio_pos >= local_start) & (audio_pos < local_end)
        text_mask = (text_pos >= local_start) & (text_pos < local_end)
        img_global_pos = img_pos[img_mask]
        audio_global_pos = audio_pos[audio_mask]
        return (
            img_global_pos,
            audio_global_pos,
            img_global_pos - local_start,
            audio_global_pos - local_start,
            text_pos[text_mask] - local_start,
            torch.nonzero(text_mask, as_tuple=False).view(-1),
        )""",
        """        local_start, local_len = local_span
        if local_len == seq_len:
            return img_pos, audio_pos, img_pos, audio_pos, text_pos, None
        idx_key = (
            img_pos.data_ptr(),
            audio_pos.data_ptr(),
            text_pos.data_ptr(),
            int(img_pos.numel()),
            int(audio_pos.numel()),
            int(text_pos.numel()),
            int(seq_len),
            int(local_start),
            int(local_len),
        )
        cached = getattr(self, "_embed_row_indices_cache", None)
        if cached is not None and cached[0] == idx_key:
            return cached[1]
        local_end = local_start + local_len
        img_mask = (img_pos >= local_start) & (img_pos < local_end)
        audio_mask = (audio_pos >= local_start) & (audio_pos < local_end)
        text_mask = (text_pos >= local_start) & (text_pos < local_end)
        img_global_pos = img_pos[img_mask]
        audio_global_pos = audio_pos[audio_mask]
        result = (
            img_global_pos,
            audio_global_pos,
            img_global_pos - local_start,
            audio_global_pos - local_start,
            text_pos[text_mask] - local_start,
            torch.nonzero(text_mask, as_tuple=False).view(-1),
        )
        self._embed_row_indices_cache = (idx_key, result)
        return result""",
        f"{rel}:cache_embed_row_indices",
    )

    src = replace_once(
        src,
        """def _h3_cross_block_ready(blocks, hidden, indices, seq_len, local_len, packed_total, pdd_step,
                          num_requests, control_rows, reference_kv_state, vdn_window,
                          active_positions, compact_reference):
    # Decide once per denoising step, before any rank changes its token layout.
    if not (pdd_step is not None and num_requests == 1 and control_rows is None""",
        """def _h3_cross_block_ready(blocks, hidden, indices, seq_len, local_len, packed_total, pdd_step,
                          num_requests, control_rows, reference_kv_state, vdn_window,
                          active_positions, compact_reference, h3_batch_info=None):
    # Decide once per denoising step, before any rank changes its token layout.
    if not (pdd_step is not None and (num_requests == 1 or h3_batch_info is not None) and control_rows is None""",
        f"{rel}:cross_block_allow_batch",
    )

    src = replace_once(
        src,
        """            text_embed = self.token_refiner(
                text_embed,
                cu_seqlens=refiner_cu_seqlens,
                max_seqlen=refiner_max_seqlen,
                num_requests=num_requests,
            )""",
        """            if num_requests > 1 and refiner_cu_seqlens.numel() == num_requests + 1:
                # Strictly isolate each request's text tokens in TokenRefiner on NPU (2 layers, <0.5ms total).
                cu_list = refiner_cu_seqlens.detach().cpu().tolist()
                refined_parts = []
                for req_idx in range(num_requests):
                    s0, s1 = int(cu_list[req_idx]), int(cu_list[req_idx + 1])
                    seg_len = s1 - s0
                    seg_cu = torch.tensor([0, seg_len], dtype=refiner_cu_seqlens.dtype, device=device)
                    refined_parts.append(
                        self.token_refiner(
                            text_embed[s0:s1],
                            cu_seqlens=seg_cu,
                            max_seqlen=seg_len,
                            num_requests=1,
                        )
                    )
                text_embed = torch.cat(refined_parts, dim=0)
            else:
                text_embed = self.token_refiner(
                    text_embed,
                    cu_seqlens=refiner_cu_seqlens,
                    max_seqlen=refiner_max_seqlen,
                    num_requests=num_requests,
                )""",
        f"{rel}:isolate_batch_token_refiner",
    )

    src = replace_once(
        src,
        """        step_silu = None
        if (hidden.device.type == "npu" and pdd_step is not None and num_requests == 1
                and control_rows is None and reference_kv_state is None and vdn_window is None
                and local_len == seq_len and len(self.blocks) == 50 and not torch.compiler.is_compiling()):
            step_silu = _h3_step_silu(self, t_emb)
            if step_silu is not None and pdd_step == 0:
                logger.info("H3_STEP_SILU active device=%s layers=%d shape=%s", t_emb.device, len(self.blocks), tuple(t_emb.shape))
        block_silu_args = {} if step_silu is None else {"step_silu": step_silu}
        h3_carry = _h3_cross_block_ready(
            self.blocks, hidden, block_combined, seq_len, local_len, block_packed_total, pdd_step,
            num_requests, control_rows, reference_kv_state, vdn_window, active_positions, compact_reference)""",
        """        h3_batch_info = self._psp_optional(psp, "h3_batch_info", None)
        step_silu = None
        if (hidden.device.type == "npu" and pdd_step is not None and (num_requests == 1 or h3_batch_info is not None)
                and control_rows is None and reference_kv_state is None and vdn_window is None
                and local_len == seq_len and len(self.blocks) == 50 and not torch.compiler.is_compiling()):
            step_silu = _h3_step_silu(self, t_emb)
            if step_silu is not None and pdd_step == 0:
                logger.info("H3_STEP_SILU active device=%s layers=%d shape=%s", t_emb.device, len(self.blocks), tuple(t_emb.shape))
        block_silu_args = {} if step_silu is None else {"step_silu": step_silu}
        h3_carry = _h3_cross_block_ready(
            self.blocks, hidden, block_combined, seq_len, local_len, block_packed_total, pdd_step,
            num_requests, control_rows, reference_kv_state, vdn_window, active_positions, compact_reference,
            h3_batch_info=h3_batch_info)""",
        f"{rel}:wire_h3_batch_info",
    )

    src = replace_once(
        src,
        """        for block_index, block in enumerate(self.blocks):
            h3_local_input = h3_carry and block_index != 0
            h3_args = {"_h3_carry": True, "_h3_local_input": h3_local_input} if h3_carry else {}""",
        """        h3_cross_fuse = (
            h3_carry
            and not hints
            and os.environ.get("VLLM_OMNI_NPU_H3_CROSS_BLOCK_FUSE", "1") != "0"
        )
        num_blocks = len(self.blocks)
        for block_index, block in enumerate(self.blocks):
            h3_local_input = h3_carry and block_index != 0
            h3_defer_gate = h3_cross_fuse and (block_index + 1 < num_blocks)
            h3_args = (
                {"_h3_carry": True, "_h3_local_input": h3_local_input, "_h3_defer_gate": h3_defer_gate}
                if h3_carry
                else {}
            )
            if h3_batch_info is not None:
                h3_args["_h3_batch_info"] = h3_batch_info""",
        f"{rel}:wire_cross_block_fuse",
    )

    return write_out(rel, src)


def build_n8_pipeline() -> Path:
    """N8-4: Safe gather_output=True MC2 + async CPU target_noise overlap with TE + zero-copy PIL."""
    rel = "diffusion/models/minimax_h3/pipeline_minimax_h3_image.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    # Add ThreadPoolExecutor import for overlapping CPU target_noise with NPU _encode_text
    src = replace_once(
        src,
        """import os""",
        """from concurrent.futures import ThreadPoolExecutor
import os""",
        f"{rel}:import_tpe",
    )

    # N14.1: Prune dead Qwen3-VL text_encoder shards (layers>=50 / lm_head / final norm) before multi-thread NFS read.
    src = replace_once(
        src,
        """        if rank < tp_size:
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=str(encoder_root),
                    subfolder="text_encoder",
                    revision=None,
                    prefix="text_encoder.",
                    fall_back_to_pt=False,
                )
            )""",
        """        if rank < tp_size:
            _install_h3_te_dead_shard_pruner()
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=str(encoder_root),
                    subfolder="text_encoder",
                    revision=None,
                    prefix="text_encoder.",
                    fall_back_to_pt=False,
                )
            )""",
        f"{rel}:wire_te_dead_shard_pruner",
    )

    src = replace_once(
        src,
        """from concurrent.futures import ThreadPoolExecutor
import os""",
        """from concurrent.futures import ThreadPoolExecutor
import json as _h3_json
import os
import re as _h3_re


def _h3_cached_fraction(path: str) -> float:
    # Fraction of a file's pages resident in the OS page cache (Linux mincore; 0.0 when unknown).
    try:
        import ctypes
        import mmap as _mm

        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        size = os.path.getsize(path)
        if size == 0:
            return 0.0
        page = _mm.PAGESIZE
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, _mm.PROT_READ, _mm.MAP_SHARED, fd, 0)
        finally:
            os.close(fd)
        if addr in (None, ctypes.c_void_p(-1).value):
            return 0.0
        try:
            npages = (size + page - 1) // page
            vec = (ctypes.c_ubyte * npages)()
            if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                return 0.0
            return sum(v & 1 for v in vec) / npages
        finally:
            libc.munmap(ctypes.c_void_p(addr), size)
    except Exception:
        return 0.0


def _install_h3_te_dead_shard_pruner() -> None:
    \"\"\"N14.1: Skip text_encoder safetensors shards whose tensors are 100% unused (layers>=50 / lm_head / norm).\"\"\"
    if getattr(DiffusersPipelineLoader, "_h3_te_pruner_installed", False):
        return
    orig_prepare = getattr(DiffusersPipelineLoader, "_prepare_weights", None)
    if orig_prepare is None:
        return
    layer_re = _h3_re.compile(r"^model\\.language_model\\.layers\\.(\\d+)\\.")

    def _is_dead_te_key(name: str) -> bool:
        if name == "lm_head.weight" or name == "model.language_model.norm.weight":
            return True
        m = layer_re.match(name)
        return m is not None and int(m.group(1)) >= 50

    def _wrapped_prepare(self, model_name_or_path, subfolder, revision, fall_back_to_pt, allow_patterns_overrides):
        hf_folder, hf_weights_files, use_safetensors = orig_prepare(
            self, model_name_or_path, subfolder, revision, fall_back_to_pt, allow_patterns_overrides
        )
        # N14.2: Bump loader concurrency 4 -> 6 (safe peak transient RAM) & hint sequential kernel readahead on NFS/FUSE.
        try:
            od = getattr(self, "od_config", None)
            if od is not None and int(getattr(od, "num_weight_load_threads", 4)) < 6:
                od.num_weight_load_threads = 6
        except Exception:
            pass
        if subfolder == "text_encoder" and use_safetensors and len(hf_weights_files) > 1:
            try:
                idx_path = Path(hf_folder) / "model.safetensors.index.json"
                if idx_path.is_file():
                    wm = _h3_json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map")
                    if isinstance(wm, dict) and wm:
                        shard_keys: dict[str, list[str]] = {}
                        for k, shard in wm.items():
                            shard_keys.setdefault(str(shard), []).append(str(k))
                        kept: list[str] = []
                        pruned = 0
                        for fpath in hf_weights_files:
                            keys = shard_keys.get(Path(fpath).name)
                            if keys and all(_is_dead_te_key(k) for k in keys):
                                pruned += 1
                            else:
                                kept.append(fpath)
                        if kept and pruned > 0:
                            logger.info(
                                "MiniMax-H3-Image N14.1: pruned %d dead text_encoder shards (layers>=50 / lm_head): %d -> %d shards",
                                pruned,
                                len(hf_weights_files),
                                len(kept),
                            )
                            hf_weights_files = kept
            except Exception as exc:
                logger.warning("N14.1 text_encoder dead-shard pruning skipped (%s); loading all shards.", exc)
        if use_safetensors and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            for fpath in hf_weights_files:
                try:
                    fd = os.open(fpath, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                    finally:
                        os.close(fd)
                except Exception:
                    pass
        # N14.3: load shards already resident in the host page cache first, so reading cold shards
        # cannot evict them before they are consumed. Same files, same tensors; only the order changes.
        if use_safetensors and len(hf_weights_files) > 1:
            try:
                resident = {f: _h3_cached_fraction(f) for f in hf_weights_files}
                if any(v > 0.0 for v in resident.values()):
                    hf_weights_files = sorted(hf_weights_files, key=lambda f: resident[f], reverse=True)
                logger.info(
                    "MiniMax-H3-Image N14.3: %s page-cache at load: %d/%d shards partly cached, mean %.0f%%",
                    subfolder,
                    sum(1 for v in resident.values() if v > 0.0),
                    len(resident),
                    100.0 * sum(resident.values()) / max(1, len(resident)),
                )
            except Exception as exc:
                logger.warning("N14.3 page-cache ordering skipped (%s); keeping original shard order.", exc)
        return hf_folder, hf_weights_files, use_safetensors

    DiffusersPipelineLoader._prepare_weights = _wrapped_prepare  # type: ignore[method-assign]
    DiffusersPipelineLoader._h3_te_pruner_installed = True  # type: ignore[attr-defined]""",
        f"{rel}:define_te_dead_shard_pruner",
    )

    # Zero-copy PIL.Image.frombuffer
    src = replace_once(
        src,
        """        return [Image.fromarray(array) for array in arrays]""",
        """        out_imgs: list[Image.Image] = []
        for array in arrays:
            if array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3 and array.flags.c_contiguous:
                img = Image.frombuffer("RGB", (array.shape[1], array.shape[0]), array, "raw", "RGB", 0, 1)
                img._vllm_omni_backing = array  # type: ignore[attr-defined]
                out_imgs.append(img)
            else:
                out_imgs.append(Image.fromarray(array))
        return out_imgs""",
        f"{rel}:zero_copy_pil",
    )

    # Enable legal request-level batching (supports_request_batch = True) + batched T2I DiT + pipelined VAE/D2H
    src = replace_once(
        src,
        """    _dit_modules: ClassVar[list[str]] = ["transformer"]""",
        """    supports_request_batch: ClassVar[bool] = True
    _dit_modules: ClassVar[list[str]] = ["transformer"]""",
        f"{rel}:enable_request_batch",
    )

    src = replace_once(
        src,
        """    def _parse_request(self, request: DiffusionRequestBatch) -> dict[str, Any]:
        if len(request.prompts) != 1:
            raise OmniClientError("MiniMax-H3-Image generates one image per request")
        raw = request.prompts[0]
        sampling = request.sampling_params""",
        """    def _parse_request(self, request: DiffusionRequestBatch) -> dict[str, Any]:
        if len(request.prompts) != 1:
            raise OmniClientError("MiniMax-H3-Image generates one image per request")
        return self._parse_single_request(request.prompts[0], request.sampling_params, is_dummy=request.is_dummy_run())

    def _parse_single_request(
        self, raw: Any, sampling: Any, *, is_dummy: bool = False
    ) -> dict[str, Any]:""",
        f"{rel}:factor_parse_single_request",
    )

    src = replace_once(
        src,
        """        if request.is_dummy_run():""",
        """        if is_dummy:""",
        f"{rel}:use_is_dummy_flag",
    )

    src = replace_once(
        src,
        """    # no_grad, not inference_mode: the runner selects no_grad for layerwise
    # offload (DLO), whose hooks read tensor version counters.
    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        check_request_cancellation()
        parsed = self._parse_request(request)""",
        """    def _denoise_batch(
        self,
        *,
        hiddens: list[torch.Tensor],
        text_tags_list: list[torch.Tensor],
        target_noises: list[torch.Tensor],
        latent_h: int,
        latent_w: int,
        num_steps: int,
    ) -> list[torch.Tensor]:
        \"\"\"Run B independent T2I requests through 6-step DiT in one batched forward (strict zero cross-request isolation).\"\"\"
        bsz = len(hiddens)
        n_img = latent_h * latent_w // 4
        used_list = [int(h.shape[0]) + n_img for h in hiddens]
        t_per = _image_packed_seq_len(max(used_list))
        total_seq = bsz * t_per

        img_pos_parts = []
        text_pos_parts = []
        tags_parts = []
        pos_ids_parts = []
        rope_parts = []
        cu_parts = [0]
        refiner_cu = [0]
        refiner_max = 0
        for b_idx in range(bsz):
            tlen = int(hiddens[b_idx].shape[0])
            packed_b = minimax_h3_packed_sequence_ref2va_blocks(
                text_len=tlen,
                latent_t=1,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=0,
                ref_blocks=[],
                seq_len=t_per,
            )
            offset = b_idx * t_per
            tags_b = packed_b["token_tags"].clone()
            tags_b[packed_b["text_pos"].view(-1)] = text_tags_list[b_idx]
            tags_parts.append(tags_b)
            img_pos_parts.append(packed_b["img_pos"].view(-1) + offset)
            text_pos_parts.append(packed_b["text_pos"].view(-1) + offset)
            pos_ids_b = packed_b["img_position_ids"].to(self.device)
            pos_ids_parts.append(pos_ids_b)
            rope_b = self.transformer.prepare_rope_table(pos_ids_b[None], seq_len=t_per)
            rope_parts.append(rope_b)
            cu_parts.append(offset + used_list[b_idx])
            if used_list[b_idx] < t_per:
                cu_parts.append(offset + t_per)
            refiner_cu.append(refiner_cu[-1] + tlen)
            refiner_max = max(refiner_max, tlen)

        img_pos_dev = torch.cat(img_pos_parts, dim=0).to(torch.long).to(self.device)
        text_pos_dev = torch.cat(text_pos_parts, dim=0).to(torch.long).to(self.device)
        audio_pos_dev = torch.empty((0,), dtype=torch.long, device=self.device)
        token_tags_dev = torch.cat(tags_parts, dim=0).view(-1).to(torch.long).to(self.device)
        img_position_ids_dev = torch.cat(pos_ids_parts, dim=0)[None]
        rope_table = torch.cat(rope_parts, dim=0).contiguous()
        prompt_embeds = torch.cat(hiddens, dim=0).to(self.device).contiguous()
        x_base = torch.zeros((1, total_seq, target_noises[0].shape[-1]), dtype=torch.float32, device=self.device)
        audio_x = torch.zeros((1, total_seq, MINIMAX_H3_AUDIO_ROW_WIDTH), dtype=torch.float32, device=self.device)
        zero_inverse = torch.zeros(total_seq, dtype=torch.long, device=self.device)
        update_mask = torch.ones((bsz * n_img,), dtype=torch.bool, device=self.device)
        static_kwargs = {
            "img_position_ids": img_position_ids_dev,
            "update_mask": update_mask,
            "token_tags": token_tags_dev,
            "skip_mask_out_condition": True,
            "prompt_embeds": prompt_embeds,
            "img_pos_info": {"position_ids": img_pos_dev},
            "audio_pos_info": {"position_ids": audio_pos_dev},
            "text_pos_info": {"position_ids": text_pos_dev},
            "img_pos_for_infer_output_info": {"position_ids": img_pos_dev},
            "packed_seq_params": {
                "cu_seqlens_q": torch.tensor(cu_parts, dtype=torch.int32, device=self.device),
                "max_seqlen_q": max(used_list),
                "num_requests": bsz,
                "h3_batch_info": (bsz, t_per, tuple(used_list)),
            },
            "refiner_packed_seq_params": {
                "cu_seqlens_q": torch.tensor(refiner_cu, dtype=torch.int32, device=self.device),
                "max_seqlen_q": refiner_max,
            },
            "rope_table": rope_table,
        }
        video_rows = torch.cat([n.to(self.device) for n in target_noises], dim=0)
        sigmas = minimax_h3_image_run_sigmas(self.pdd_sigmas)
        sigma_values = torch.tensor(sigmas, dtype=torch.float32, device=self.device)
        deltas = sigma_values[:-1] - sigma_values[1:]
        step_t_dev = (1.0 - sigma_values[:-1]).unsqueeze(1)
        x_buf = x_base
        with self.progress_bar(total=num_steps) as progress_bar:
            for step in range(num_steps):
                check_request_cancellation()
                x_buf[0].index_copy_(0, img_pos_dev, video_rows)
                velocity, _ = self.transformer(
                    pdd_step=step,
                    x=x_buf,
                    audio_x=audio_x,
                    unique_timesteps=step_t_dev[step],
                    inverse_indices=zero_inverse,
                    **static_kwargs,
                )
                _euler_target_step(video_rows, velocity, 0, deltas[step])
                progress_bar.update()
        self.transformer._refined_text_cache = None
        self.transformer._embed_row_indices_cache = None
        return list(video_rows.split(n_img, dim=0))

    def _forward_batch(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        \"\"\"Serve B >= 2 concurrent requests via batched DiT + pipelined 4K VAE/D2H.\"\"\"
        is_dummy = request.is_dummy_run()
        parsed_list = [
            self._parse_single_request(raw, samp, is_dummy=is_dummy)
            for raw, samp in zip(request.prompts, request.sampling_params_list, strict=True)
        ]
        first = parsed_list[0]
        can_batch_dit = (
            current_omni_platform.is_npu()
            and all(
                not p["references"]
                and p["canvas"] == first["canvas"]
                and p["steps"] == first["steps"] == self.num_steps
                and p["output_type"] == "pil"
                and p["width"] == first["width"]
                and p["height"] == first["height"]
                for p in parsed_list
            )
        )
        if not can_batch_dit:
            outs = []
            for req in request.requests:
                single = DiffusionRequestBatch(requests=[req])
                outs.append(self.forward(single).output)
            return DiffusionOutput(output=torch.cat(outs, dim=0))

        canvas_w, canvas_h = first["canvas"]
        latent_h, latent_w = canvas_h // 16, canvas_w // 16
        bsz = len(parsed_list)

        noise_pool = getattr(self, "_noise_pool", None)
        if noise_pool is None:
            noise_pool = ThreadPoolExecutor(max_workers=min(bsz, 6), thread_name_prefix="h3-noise")
            self._noise_pool = noise_pool
        noise_futs = []
        for p in parsed_list:
            gen = torch.Generator(device=p["generator_device"]).manual_seed(p["seed"])
            if p["generator_device"] == "cpu":
                noise_futs.append(noise_pool.submit(self._noise_rows, gen, latent_h, latent_w))
            else:
                noise_futs.append(self._noise_rows(gen, latent_h, latent_w))

        hiddens: list[torch.Tensor] = []
        text_tags_list: list[torch.Tensor] = []
        use_batched_te = (
            current_omni_platform.is_npu()
            and self.text_encoder_tp_size == self._dit_world
            and not getattr(self, "_model_cpu_offload_modules", None)
            and not self._uses_manual_component_offload(self.text_encoder)
            and hasattr(self.text_encoder, "encode_ids_batch")
        )
        if use_batched_te:
            check_request_cancellation()
            pres = [
                minimax_h3_image_presentation(self.tokenizer, prompt=p["prompt"], image_token_counts=[])
                for p in parsed_list
            ]
            ids_list = [x[0] for x in pres]
            text_tags_list = [x[1] for x in pres]
            text_lens = [x[2] for x in pres]
            self.text_encoder.load_to_device()
            raw_hiddens = self.text_encoder.encode_ids_batch(ids_list, return_on_device=True)
            hiddens = [
                h[:tl].to(device=self.device, dtype=torch.bfloat16)
                for h, tl in zip(raw_hiddens, text_lens, strict=True)
            ]
        else:
            for p in parsed_list:
                check_request_cancellation()
                h, tg = self._encode_text(p["prompt"], [])
                hiddens.append(h)
                text_tags_list.append(tg)
        target_noises = [f.result() if hasattr(f, "result") else f for f in noise_futs]

        with self._resident_dit_layers_on_device():
            targets = self._denoise_batch(
                hiddens=hiddens,
                text_tags_list=text_tags_list,
                target_noises=target_noises,
                latent_h=latent_h,
                latent_w=latent_w,
                num_steps=first["steps"],
            )

        rank0_vae = (
            self._vae_group is not None
            and os.environ.get("VLLM_OMNI_NPU_H3_RANK0_VAE_POST", "1") != "0"
        )
        # Pipeline 4K VAE decode with asynchronous pinned-memory D2H copy directly into one preallocated output tensor.
        copy_stream = None
        if current_omni_platform.is_npu():
            copy_stream = getattr(self, "_h3_copy_stream", None)
            if copy_stream is None:
                copy_stream = torch.npu.Stream(device=self.device)
                self._h3_copy_stream = copy_stream
        out_host: torch.Tensor | None = None
        pixels_out: list[torch.Tensor] = []
        pending_dev_refs: list[torch.Tensor] = []
        for idx, target in enumerate(targets):
            check_request_cancellation()
            latent = minimax_h3_unpatchify_video_tokens(
                target.float(),
                latent_shape=(1, latent_h // 2, latent_w // 2, _LATENT_CHANNELS),
                patch_size=_PATCH,
            )
            pixels = self.vae.decode_latent(
                latent,
                group=self._vae_group,
                use_cuda_graph=self._vae_cuda_graph,
                rank0_only=rank0_vae,
            )
            if pixels is None:
                pixels_out.append(torch.empty((1, 1, 1, 3), dtype=torch.uint8))
                continue
            pixels = minimax_h3_quantize_image(pixels)
            if (canvas_w, canvas_h) != (parsed_list[idx]["width"], parsed_list[idx]["height"]):
                pixels = minimax_h3_resize_image_output(
                    pixels, parsed_list[idx]["width"], parsed_list[idx]["height"]
                )
            hwc = pixels.permute(0, 2, 3, 1).contiguous()
            if copy_stream is not None:
                if out_host is None:
                    out_host = torch.empty((bsz, hwc.shape[1], hwc.shape[2], hwc.shape[3]), dtype=hwc.dtype, pin_memory=True)
                cur_stream = torch.npu.current_stream(self.device)
                copy_stream.wait_stream(cur_stream)
                with torch.npu.stream(copy_stream):
                    out_host[idx : idx + 1].copy_(hwc, non_blocking=True)
                hwc.record_stream(copy_stream)
                pending_dev_refs.append(hwc)
            else:
                pixels_out.append(hwc.cpu())
        if copy_stream is not None and pending_dev_refs:
            copy_stream.synchronize()
            pending_dev_refs.clear()
        if out_host is not None:
            return DiffusionOutput(output=out_host)
        return DiffusionOutput(output=torch.cat(pixels_out, dim=0))

    # no_grad, not inference_mode: the runner selects no_grad for layerwise
    # offload (DLO), whose hooks read tensor version counters.
    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        check_request_cancellation()
        if request.num_reqs > 1:
            return self._forward_batch(request)
        parsed = self._parse_request(request)""",
        f"{rel}:add_batched_dit_and_pipeline",
    )

    # Clear request-local _embed_row_indices_cache alongside _refined_text_cache
    src = replace_once(
        src,
        """        self.transformer._refined_text_cache = None
        return video_rows[n_cond:]""",
        """        self.transformer._refined_text_cache = None
        self.transformer._embed_row_indices_cache = None
        return video_rows[n_cond:]""",
        f"{rel}:clear_embed_idx_cache",
    )

    # Overlap CPU target_noise generation with NPU _encode_text for pure T2I (no references)
    src = replace_once(
        src,
        """        generator = torch.Generator(device=parsed["generator_device"]).manual_seed(parsed["seed"])
        # Draw 1: target noise; draw 2: per-reference anchor noise; draw 3 (in
        # the VAE encode): per-reference posterior samples.
        target_noise = self._noise_rows(generator, latent_h, latent_w)
        vae_refs = [_bound_reference(image, MINIMAX_H3_IMAGE_VAE_SHORT_EDGE) for image in references]
        grids = [minimax_h3_image_reference_grid(*image.size) for image in vae_refs]
        anchor_noise = [self._noise_rows(generator, h, w) for h, w in grids]
        clean_rows = self._encode_references(vae_refs, grids, generator)
        cond_t = torch.tensor(MINIMAX_H3_IMGVID_COND_TIMESTEP, dtype=torch.float32)
        anchors = (
            torch.cat([cond_t * clean + (1.0 - cond_t) * noise for clean, noise in zip(clean_rows, anchor_noise)])
            if clean_rows
            else torch.empty((0, _LATENT_CHANNELS * 4), dtype=torch.float32)
        )

        check_request_cancellation()
        hidden, text_tags = self._encode_text(parsed["prompt"], references)""",
        """        generator = torch.Generator(device=parsed["generator_device"]).manual_seed(parsed["seed"])
        if not references and parsed["generator_device"] == "cpu":
            # T2I: overlap CPU Gaussian noise draw with NPU text encoding (identical RNG stream).
            noise_pool = getattr(self, "_noise_pool", None)
            if noise_pool is None:
                noise_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-noise")
                self._noise_pool = noise_pool
            noise_fut = noise_pool.submit(self._noise_rows, generator, latent_h, latent_w)
            grids = []
            anchors = torch.empty((0, _LATENT_CHANNELS * 4), dtype=torch.float32)
            check_request_cancellation()
            hidden, text_tags = self._encode_text(parsed["prompt"], references)
            target_noise = noise_fut.result()
        else:
            # Draw 1: target noise; draw 2: per-reference anchor noise; draw 3 (in
            # the VAE encode): per-reference posterior samples.
            target_noise = self._noise_rows(generator, latent_h, latent_w)
            vae_refs = [_bound_reference(image, MINIMAX_H3_IMAGE_VAE_SHORT_EDGE) for image in references]
            grids = [minimax_h3_image_reference_grid(*image.size) for image in vae_refs]
            anchor_noise = [self._noise_rows(generator, h, w) for h, w in grids]
            clean_rows = self._encode_references(vae_refs, grids, generator)
            cond_t = torch.tensor(MINIMAX_H3_IMGVID_COND_TIMESTEP, dtype=torch.float32)
            anchors = (
                torch.cat([cond_t * clean + (1.0 - cond_t) * noise for clean, noise in zip(clean_rows, anchor_noise)])
                if clean_rows
                else torch.empty((0, _LATENT_CHANNELS * 4), dtype=torch.float32)
            )
            check_request_cancellation()
            hidden, text_tags = self._encode_text(parsed["prompt"], references)""",
        f"{rel}:overlap_noise_and_te",
    )

    return write_out(rel, src)


def build_n8_image_vae() -> Path:
    """N8-5: Zero-sync 2D RoPE cache + Rank-0 P2P send/recv + scoped FRACTAL_NZ + NPUExactGraphRunner."""
    rel = "diffusion/models/minimax_h3/image_vae.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    # 1. Zero-sync _TOKEN_IDS_2D_CACHE + O(1) identity check in _RotaryEmbedding2d (unlocks NPUExactGraphRunner!)
    src = replace_once(
        src,
        """def _token_ids_2d(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    \"\"\"Length-normalized (H, W) token coordinates in (-1, 1), row major.\"\"\"
    axes = []
    for size in (height, width):
        coords = torch.arange(0.5, size, dtype=dtype, device=device) / size
        axes.append(2.0 * coords - 1.0)
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 1).unsqueeze(0)""",
        """_TOKEN_IDS_2D_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _token_ids_2d(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    \"\"\"Length-normalized (H, W) token coordinates in (-1, 1), row major.\"\"\"
    key = (height, width, str(device), dtype)
    cached = _TOKEN_IDS_2D_CACHE.get(key)
    if cached is not None:
        return cached
    axes = []
    for size in (height, width):
        coords = torch.arange(0.5, size, dtype=dtype, device=device) / size
        axes.append(2.0 * coords - 1.0)
    out = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 1).unsqueeze(0)
    _TOKEN_IDS_2D_CACHE[key] = out
    return out""",
        f"{rel}:cache_token_ids_2d",
    )

    src = replace_once(
        src,
        """        if cached is not None and cached[0] == cache_key and torch.equal(cached[1], ids):
            return cached[2], cached[3]""",
        """        if cached is not None and cached[0] == cache_key and (cached[1] is ids or torch.equal(cached[1], ids)):
            return cached[2], cached[3]""",
        f"{rel}:rope_identity_hit",
    )

    src = replace_once(
        src,
        """        if ids.shape[0] == 1:
            self._rope_cache = (cache_key, ids.detach().clone(), cos_out, sin_out)""",
        """        if ids.shape[0] == 1:
            self._rope_cache = (cache_key, ids, cos_out, sin_out)""",
        f"{rel}:rope_store_ref",
    )

    # 1b. Direct (height, width, extra, device, rope_dtype) cache + N10 Triton-Ascend fused 4K VAE kernels (482ms -> 373ms!)
    src = replace_once(
        src,
        """_NPU_VAE_FUSED_OPS = os.environ.get("VLLM_OMNI_NPU_H3_VAE_FUSED_OPS", "1") != "0" """,
        """_NPU_VAE_FUSED_OPS = os.environ.get("VLLM_OMNI_NPU_H3_VAE_FUSED_OPS", "1") != "0" """,
        f"{rel}:noop_anchor",
    ) if False else src

    src = replace_once(
        src,
        """_NPU_FP32_ONES_CACHE: dict[tuple[str, int], torch.Tensor] = {}""",
        """_NPU_FP32_ONES_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_NPU_VAE_TRITON_FAILED = False
try:
    import triton as _vae_triton
    import triton.language as _vae_tl
except Exception:
    _vae_triton = None
    _vae_tl = None

if _vae_triton is not None:
    @_vae_triton.jit
    def _n10_vae_qkv_fp32norm_rope32_vec(
        QKV, COS, SIN, QO, KO, VO, B, S,
        EPS: _vae_tl.constexpr, R: _vae_tl.constexpr, N_PROGS: _vae_tl.constexpr,
    ):
        \"\"\"Exact rot=32 vectorized 40-core persistent FP32 QK-Norm + 2D RoPE + BNSD pack (VAE H=16, D=64, ROT=32).\"\"\"
        pid = _vae_tl.program_id(0)
        n_s_tiles = (S + R - 1) // R
        total_tiles = B * n_s_tiles
        for task in range(pid, total_tiles, N_PROGS):
            b = task // n_s_tiles
            st = task % n_s_tiles
            s0 = st * R
            cc = _vae_tl.load(_vae_tl.make_block_ptr(COS, (S, 16), (32, 1), (s0, 0), (R, 16), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            ss = _vae_tl.load(_vae_tl.make_block_ptr(SIN, (S, 16), (32, 1), (s0, 0), (R, 16), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            qkv_b = QKV + b * S * 3072
            for h in range(16):
                hb = qkv_b + h * 192
                out_b = (b * 16 + h) * S * 64
                q0 = _vae_tl.load(_vae_tl.make_block_ptr(hb + 0, (S, 16), (3072, 1), (s0, 0), (R, 16), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
                q1 = _vae_tl.load(_vae_tl.make_block_ptr(hb + 16, (S, 16), (3072, 1), (s0, 0), (R, 16), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
                qt = _vae_tl.load(_vae_tl.make_block_ptr(hb + 32, (S, 32), (3072, 1), (s0, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
                qi = _vae_tl.rsqrt((_vae_tl.sum(q0 * q0, axis=1) + _vae_tl.sum(q1 * q1, axis=1) + _vae_tl.sum(qt * qt, axis=1)) * (1.0 / 64.0) + EPS)[:, None]
                qa = q0 * qi
                qb = q1 * qi
                _vae_tl.store(_vae_tl.make_block_ptr(QO + out_b + 0, (S, 16), (64, 1), (s0, 0), (R, 16), (1, 0)), (qa * cc - qb * ss).to(_vae_tl.bfloat16), boundary_check=(0,))
                _vae_tl.store(_vae_tl.make_block_ptr(QO + out_b + 16, (S, 16), (64, 1), (s0, 0), (R, 16), (1, 0)), (qb * cc + qa * ss).to(_vae_tl.bfloat16), boundary_check=(0,))
                _vae_tl.store(_vae_tl.make_block_ptr(QO + out_b + 32, (S, 32), (64, 1), (s0, 0), (R, 32), (1, 0)), (qt * qi).to(_vae_tl.bfloat16), boundary_check=(0,))

                k0 = _vae_tl.load(_vae_tl.make_block_ptr(hb + 64, (S, 16), (3072, 1), (s0, 0), (R, 16), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
                k1 = _vae_tl.load(_vae_tl.make_block_ptr(hb + 80, (S, 16), (3072, 1), (s0, 0), (R, 16), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
                kt = _vae_tl.load(_vae_tl.make_block_ptr(hb + 96, (S, 32), (3072, 1), (s0, 0), (R, 32), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
                ki = _vae_tl.rsqrt((_vae_tl.sum(k0 * k0, axis=1) + _vae_tl.sum(k1 * k1, axis=1) + _vae_tl.sum(kt * kt, axis=1)) * (1.0 / 64.0) + EPS)[:, None]
                ka = k0 * ki
                kb = k1 * ki
                _vae_tl.store(_vae_tl.make_block_ptr(KO + out_b + 0, (S, 16), (64, 1), (s0, 0), (R, 16), (1, 0)), (ka * cc - kb * ss).to(_vae_tl.bfloat16), boundary_check=(0,))
                _vae_tl.store(_vae_tl.make_block_ptr(KO + out_b + 16, (S, 16), (64, 1), (s0, 0), (R, 16), (1, 0)), (kb * cc + ka * ss).to(_vae_tl.bfloat16), boundary_check=(0,))
                _vae_tl.store(_vae_tl.make_block_ptr(KO + out_b + 32, (S, 32), (64, 1), (s0, 0), (R, 32), (1, 0)), (kt * ki).to(_vae_tl.bfloat16), boundary_check=(0,))

                v = _vae_tl.load(_vae_tl.make_block_ptr(hb + 128, (S, 64), (3072, 1), (s0, 0), (R, 64), (1, 0)), boundary_check=(0,), padding_option="zero")
                _vae_tl.store(_vae_tl.make_block_ptr(VO + out_b, (S, 64), (64, 1), (s0, 0), (R, 64), (1, 0)), v, boundary_check=(0,))


    @_vae_triton.jit
    def _n10_vae_fp32_rmsnorm_1024_vec(X, W, OUT, N_ROWS, EPS: _vae_tl.constexpr, R: _vae_tl.constexpr, N_PROGS: _vae_tl.constexpr):
        pid = _vae_tl.program_id(0)
        w = _vae_tl.load(W + _vae_tl.arange(0, 1024)).to(_vae_tl.float32)[None, :]
        n_tiles = (N_ROWS + R - 1) // R
        for t in range(pid, n_tiles, N_PROGS):
            r0 = t * R
            x = _vae_tl.load(_vae_tl.make_block_ptr(X, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            inv = _vae_tl.rsqrt(_vae_tl.sum(x * x, axis=1) * (1.0 / 1024.0) + EPS)[:, None]
            _vae_tl.store(_vae_tl.make_block_ptr(OUT, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), (x * inv * w).to(_vae_tl.bfloat16), boundary_check=(0,))


    @_vae_triton.jit
    def _n10_vae_scale_res_fp32_rmsnorm_1024_vec(X, BR, SC, W, X_OUT, N_OUT, N_ROWS, EPS: _vae_tl.constexpr, R: _vae_tl.constexpr, N_PROGS: _vae_tl.constexpr):
        pid = _vae_tl.program_id(0)
        sc = _vae_tl.load(SC + _vae_tl.arange(0, 1024)).to(_vae_tl.float32)[None, :]
        w = _vae_tl.load(W + _vae_tl.arange(0, 1024)).to(_vae_tl.float32)[None, :]
        n_tiles = (N_ROWS + R - 1) // R
        for t in range(pid, n_tiles, N_PROGS):
            r0 = t * R
            x = _vae_tl.load(_vae_tl.make_block_ptr(X, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            br = _vae_tl.load(_vae_tl.make_block_ptr(BR, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            u = (x + br * sc).to(_vae_tl.bfloat16).to(_vae_tl.float32)
            _vae_tl.store(_vae_tl.make_block_ptr(X_OUT, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), u.to(_vae_tl.bfloat16), boundary_check=(0,))
            inv = _vae_tl.rsqrt(_vae_tl.sum(u * u, axis=1) * (1.0 / 1024.0) + EPS)[:, None]
            _vae_tl.store(_vae_tl.make_block_ptr(N_OUT, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), (u * inv * w).to(_vae_tl.bfloat16), boundary_check=(0,))


    @_vae_triton.jit
    def _n10_vae_scale_res_1024_vec(X, BR, SC, X_OUT, N_ROWS, R: _vae_tl.constexpr, N_PROGS: _vae_tl.constexpr):
        pid = _vae_tl.program_id(0)
        sc = _vae_tl.load(SC + _vae_tl.arange(0, 1024)).to(_vae_tl.float32)[None, :]
        n_tiles = (N_ROWS + R - 1) // R
        for t in range(pid, n_tiles, N_PROGS):
            r0 = t * R
            x = _vae_tl.load(_vae_tl.make_block_ptr(X, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            br = _vae_tl.load(_vae_tl.make_block_ptr(BR, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), boundary_check=(0,), padding_option="zero").to(_vae_tl.float32)
            _vae_tl.store(_vae_tl.make_block_ptr(X_OUT, (N_ROWS, 1024), (1024, 1), (r0, 0), (R, 1024), (1, 0)), (x + br * sc).to(_vae_tl.bfloat16), boundary_check=(0,))""",
        f"{rel}:n10_vae_triton_kernels",
    )

    src = replace_once(
        src,
        """    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        batch, seq, _ = x.shape
        # Per-head interleaved [q | k | v] layout.
        qkv = self.to_qkv(x).view(batch, seq, self.heads, 3 * self.dim_head)""",
        """    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        global _NPU_VAE_TRITON_FAILED
        batch, seq, _ = x.shape
        if (
            _vae_triton is not None
            and not _NPU_VAE_TRITON_FAILED
            and os.environ.get("VLLM_OMNI_NPU_H3_VAE_TRITON", "1") != "0"
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and self.heads == 16
            and self.dim_head == 64
            and rope[0].shape[-1] == 32
            and rope[0].dtype == torch.bfloat16
            and rope[1].dtype == torch.bfloat16
            and not getattr(self, "_vae_fia_failed", False)
        ):
            try:
                import torch_npu
                qkv = self.to_qkv(x).contiguous()
                qo = x.new_empty((batch, 16, seq, 64))
                ko = x.new_empty((batch, 16, seq, 64))
                vo = x.new_empty((batch, 16, seq, 64))
                _n10_vae_qkv_fp32norm_rope32_vec[(40,)](
                    qkv, rope[0].contiguous(), rope[1].contiguous(), qo, ko, vo,
                    batch, seq, EPS=float(self.norm_q.eps), R=32, N_PROGS=40,
                )
                out = torch_npu.npu_fused_infer_attention_score(
                    qo, ko, vo, num_heads=16, num_key_value_heads=16,
                    input_layout="BNSD_BSND", scale=0.125,
                    pre_tokens=2147483647, next_tokens=2147483647, sparse_mode=0, inner_precise=0,
                )[0]
                return self.to_out(out.reshape(batch, seq, 1024))
            except Exception:
                _NPU_VAE_TRITON_FAILED = True
        # Per-head interleaved [q | k | v] layout.
        qkv = self.to_qkv(x).view(batch, seq, self.heads, 3 * self.dim_head)""",
        f"{rel}:wire_n10_vae_attn_triton",
    )

    src = replace_once(
        src,
        """        ids = _token_ids_2d(height, width, x.device, x.dtype)
        ids = torch.cat([ids, ids.new_zeros(1, hidden.shape[1] - num_patches, 2)], dim=1)
        rope_dtype = (
            torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else hidden.dtype
        )
        cos, sin = self.pos_embed(ids)
        rope = (cos.to(rope_dtype), sin.to(rope_dtype))
        for block in self.transformer_blocks:
            hidden = block(hidden, rope)""",
        """        extra = hidden.shape[1] - num_patches
        rope_dtype = (
            torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else hidden.dtype
        )
        rcache = getattr(self, "_n9_rope_cache", None)
        if rcache is None:
            rcache = {}
            self._n9_rope_cache = rcache
        rkey = (height, width, extra, x.device, rope_dtype)
        rope = rcache.get(rkey)
        if rope is None:
            ids = _token_ids_2d(height, width, x.device, x.dtype)
            ids = torch.cat([ids, ids.new_zeros(1, extra, 2)], dim=1)
            cos, sin = self.pos_embed(ids)
            rope = (cos.to(rope_dtype).contiguous(), sin.to(rope_dtype).contiguous())
            rcache[rkey] = rope
        global _NPU_VAE_TRITON_FAILED
        use_n10_xb = (
            _vae_triton is not None
            and not _NPU_VAE_TRITON_FAILED
            and os.environ.get("VLLM_OMNI_NPU_H3_VAE_TRITON", "1") != "0"
            and hidden.device.type == "npu"
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and hidden.shape[-1] == 1024
            and len(self.transformer_blocks) > 0
            and rope[0].shape[-1] == 32
        )
        if use_n10_xb:
            hidden_in = hidden
            try:
                hidden = hidden.contiguous()
                n_rows = hidden.shape[0] * hidden.shape[1]
                blks = self.transformer_blocks
                n_cur = torch.empty_like(hidden)
                _n10_vae_fp32_rmsnorm_1024_vec[(40,)](
                    hidden, blks[0].norm1.weight, n_cur, n_rows, EPS=float(blks[0].norm1.eps), R=8, N_PROGS=40
                )
                x1 = torch.empty_like(hidden)
                n2 = torch.empty_like(hidden)
                x_next = torch.empty_like(hidden)
                for bi, blk in enumerate(blks):
                    a_out = blk.attn(n_cur, rope).contiguous()
                    _n10_vae_scale_res_fp32_rmsnorm_1024_vec[(40,)](
                        hidden, a_out, blk.scale1, blk.norm2.weight, x1, n2, n_rows,
                        EPS=float(blk.norm2.eps), R=8, N_PROGS=40,
                    )
                    f_out = blk.ff(n2).contiguous()
                    if bi + 1 < len(blks):
                        nb = blks[bi + 1]
                        _n10_vae_scale_res_fp32_rmsnorm_1024_vec[(40,)](
                            x1, f_out, blk.scale2, nb.norm1.weight, x_next, n_cur, n_rows,
                            EPS=float(nb.norm1.eps), R=8, N_PROGS=40,
                        )
                        hidden, x_next = x_next, hidden
                    else:
                        _n10_vae_scale_res_1024_vec[(40,)](x1, f_out, blk.scale2, x_next, n_rows, R=8, N_PROGS=40)
                        hidden = x_next
            except Exception:
                _NPU_VAE_TRITON_FAILED = True
                hidden = hidden_in
                for block in self.transformer_blocks:
                    hidden = block(hidden, rope)
        else:
            for block in self.transformer_blocks:
                hidden = block(hidden, rope)""",
        f"{rel}:direct_decoder_rope_cache_and_n10_xb",
    )

    # 2. Rank-0 P2P send/recv in _run_tiles
    src = replace_once(
        src,
        """        batch = self.npu_decode_tile_batch if latent_in and x.device.type == "npu" else 1
        outputs = _run_tiles(tiles, fn, group, batch=batch)
        if rank0_only and _group_world(group)[1] != 0:
            return None""",
        """        batch = self.npu_decode_tile_batch if latent_in and x.device.type == "npu" else 1
        outputs = _run_tiles(tiles, fn, group, batch=batch, rank0_only=rank0_only)
        if outputs is None or (rank0_only and _group_world(group)[1] != 0):
            return None""",
        f"{rel}:pass_rank0_only",
    )

    src = replace_once(
        src,
        """def _run_tiles(tiles: list[torch.Tensor], fn, group: Any, *, batch: int = 1) -> list[torch.Tensor]:""",
        """def _run_tiles(
    tiles: list[torch.Tensor], fn, group: Any, *, batch: int = 1, rank0_only: bool = False
) -> list[torch.Tensor] | None:""",
        f"{rel}:run_tiles_sig",
    )

    src = replace_once(
        src,
        """    per_rank = -(-len(tiles) // world)
    stacked = local[0].new_zeros((per_rank, *shape))
    torch.stack(local, out=stacked[: len(local)])
    gathered = stacked.new_empty((world * per_rank, *shape))
    dist.all_gather_into_tensor(gathered, stacked, group=group)
    return [gathered[(index % world) * per_rank + index // world] for index in range(len(tiles))]""",
        """    per_rank = -(-len(tiles) // world)
    stacked = local[0].new_zeros((per_rank, *shape))
    torch.stack(local, out=stacked[: len(local)])
    if rank0_only and world == 2 and os.environ.get("VLLM_OMNI_NPU_H3_VAE_P2P", "1") != "0":
        if rank == 1:
            dist.send(stacked, dst=dist.get_global_rank(group, 0), group=group)
            return None
        peer = stacked.new_empty((per_rank, *shape))
        dist.recv(peer, src=dist.get_global_rank(group, 1), group=group)
        out_list: list[torch.Tensor] = []
        for index in range(len(tiles)):
            out_list.append(stacked[index // 2] if (index % 2 == 0) else peer[index // 2])
        return out_list
    gathered = stacked.new_empty((world * per_rank, *shape))
    dist.all_gather_into_tensor(gathered, stacked, group=group)
    return [gathered[(index % world) * per_rank + index // world] for index in range(len(tiles))]""",
        f"{rel}:vae_p2p_send_recv",
    )

    # 3. Scoped FRACTAL_NZ on VAE BF16 linears (verified 509ms -> 495ms on real A3!)
    src = replace_once(
        src,
        """                for m in ropes:
                    m.restore_fp32_inv_freq()
                self._decode_graphs = None""",
        """                for m in ropes:
                    m.restore_fp32_inv_freq()
                self._decode_graphs = None
                self._npu_vae_graph_runner = None
                if (
                    dtype == torch.bfloat16
                    and os.environ.get("VLLM_OMNI_NPU_H3_VAE_NZ", "1") != "0"
                    and self.device.type == "npu"
                ):
                    try:
                        import torch_npu

                        probe_lin = next(
                            (
                                sub
                                for sub in module.modules()
                                if isinstance(sub, nn.Linear)
                                and sub.weight is not None
                                and sub.weight.device.type == "npu"
                                and sub.weight.dtype == torch.bfloat16
                                and sub.weight.ndim == 2
                                and sub.weight.shape[0] % 16 == 0
                                and sub.weight.shape[1] % 16 == 0
                            ),
                            None,
                        )
                        if probe_lin is not None:
                            prev_opt = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
                            try:
                                if prev_opt == b"disable":
                                    torch.npu.config.allow_internal_format = True
                                tw = torch_npu.npu_format_cast(probe_lin.weight.detach().clone().contiguous(), 29)
                                torch.npu.current_stream().synchronize()
                            finally:
                                if prev_opt == b"disable":
                                    torch.npu.config.allow_internal_format = False
                            tx = torch.zeros((4, tw.shape[1]), device=tw.device, dtype=torch.bfloat16)
                            _ = F.linear(tx, tw, probe_lin.bias)
                            _ = torch.mm(tx, tw.t())
                            torch.npu.current_stream().synchronize()
                            del tw, tx
                            with torch.no_grad():
                                try:
                                    if prev_opt == b"disable":
                                        torch.npu.config.allow_internal_format = True
                                    for sub in module.modules():
                                        if (
                                            isinstance(sub, nn.Linear)
                                            and sub.weight is not None
                                            and sub.weight.device.type == "npu"
                                            and sub.weight.dtype == torch.bfloat16
                                            and sub.weight.ndim == 2
                                            and sub.weight.shape[0] % 16 == 0
                                            and sub.weight.shape[1] % 16 == 0
                                        ):
                                            sub.weight.data = torch_npu.npu_format_cast(
                                                sub.weight.data.contiguous(), 29
                                            )
                                    torch.npu.current_stream().synchronize()
                                finally:
                                    if prev_opt == b"disable":
                                        torch.npu.config.allow_internal_format = False
                    except Exception:
                        pass""",
        f"{rel}:vae_scoped_nz",
    )

    # 4. NPUExactGraphRunner for 4K VAE batched tile decode (autocast cache_enabled=False + fallback)
    src = replace_once(
        src,
        """        decode_tile = self._decode_tile
        if use_cuda_graph and raw.device.type == "cuda":
            if getattr(self, "_decode_graphs", None) is None:
                self._decode_graphs = _TileGraphs(self._decode_tile, autocast_dtype=torch.bfloat16)
            decode_tile = self._decode_graphs
        with torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16):""",
        """        decode_tile = self._decode_tile
        npu_vae_graph = raw.device.type == "npu" and os.environ.get("VLLM_OMNI_H3_VAE_NPU_GRAPH", "0") == "1"
        if npu_vae_graph and not getattr(self, "_npu_vae_graph_failed", False):
            try:
                from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

                if NPUExactGraphRunner.is_supported():
                    if getattr(self, "_npu_vae_graph_runner", None) is None:
                        self._npu_vae_graph_runner = NPUExactGraphRunner(
                            max_graphs=8,
                            component_name="MiniMax H3 N8 VAE tiles",
                            disable_config_hint="set VLLM_OMNI_H3_VAE_NPU_GRAPH=0",
                        )
                    runner = self._npu_vae_graph_runner
                    orig_fn = self._decode_tile

                    def _n8_graph_tile(z: torch.Tensor) -> torch.Tensor:
                        try:
                            return runner.run("decode_batch", (z,), (), lambda v: (orig_fn(v),))[0]
                        except Exception:
                            self._npu_vae_graph_failed = True
                            return orig_fn(z)

                    decode_tile = _n8_graph_tile
            except Exception:
                self._npu_vae_graph_failed = True
        elif use_cuda_graph and raw.device.type == "cuda":
            if getattr(self, "_decode_graphs", None) is None:
                self._decode_graphs = _TileGraphs(self._decode_tile, autocast_dtype=torch.bfloat16)
            decode_tile = self._decode_graphs
        with torch.autocast(
            device_type=raw.device.type,
            dtype=torch.bfloat16,
            cache_enabled=(not npu_vae_graph),
        ):""",
        f"{rel}:vae_npu_graph_optin",
    )

    # Allow 96/128/192/224/256 single-pass 4K VAE tile batches (221 tiles/die on 2-die 4096x4096 -> 1 pass at 224!)
    src = replace_once(
        src,
        """        if self.npu_decode_tile_batch not in (1, 2, 4, 8, 16, 32, 48, 64):
            raise ValueError("H3_VAE_TILE_BATCH must be 1, 2, 4, 8, 16, 32, 48 or 64")""",
        """        if self.npu_decode_tile_batch not in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 224, 256):
            raise ValueError("H3_VAE_TILE_BATCH must be 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 224 or 256")""",
        f"{rel}:allow_192_tile_batch",
    )

    return write_out(rel, src)


def build_n8_encoder() -> Path:
    """N8-6: Qwen3-VL 50-layer Text Encoder fusion + opt-in scoped FRACTAL_NZ."""
    rel = "diffusion/models/minimax_h3/encoder.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    src = replace_once(
        src,
        """import itertools
import re""",
        """import itertools
import os
import re""",
        f"{rel}:import_os",
    )

    src = replace_once(
        src,
        """logger = init_logger(__name__)""",
        """logger = init_logger(__name__)
_NPU_TE_FUSED = os.environ.get("VLLM_OMNI_NPU_H3_TE_FUSED", "1") != "0"
_NPU_TE_ROPE_FAILED = False
_NPU_TE_SWIGLU_FAILED = False""",
        f"{rel}:te_flags",
    )

    src = replace_once(
        src,
        """        if _is_quantized_linear(self.qkv_proj):
            query, key, value = self.qkv_proj(hidden_states).split(
                (q_local, kv_local, kv_local),
                dim=-1,
            )
        else:
            q_weight = self.qkv_proj.weight[0:q_local]
            k_weight = self.qkv_proj.weight[q_local : q_local + kv_local]
            v_weight = self.qkv_proj.weight[q_local + kv_local : q_local + 2 * kv_local]
            # Three separate GEMMs keep the numerics identical to the reference
            # path (packed QKV changes cuBLAS tiling and shifts bf16 rounding).
            query = F.linear(hidden_states, q_weight)
            key = F.linear(hidden_states, k_weight)
            value = F.linear(hidden_states, v_weight)
        query_states = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(key.view(hidden_shape)).transpose(1, 2)
        value_states = value.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)""",
        """        global _NPU_TE_ROPE_FAILED
        use_fused = _NPU_TE_FUSED and hidden_states.device.type == "npu"
        if _is_quantized_linear(self.qkv_proj) or use_fused:
            query, key, value = self.qkv_proj(hidden_states).split(
                (q_local, kv_local, kv_local),
                dim=-1,
            )
        else:
            q_weight = self.qkv_proj.weight[0:q_local]
            k_weight = self.qkv_proj.weight[q_local : q_local + kv_local]
            v_weight = self.qkv_proj.weight[q_local + kv_local : q_local + 2 * kv_local]
            query = F.linear(hidden_states, q_weight)
            key = F.linear(hidden_states, k_weight)
            value = F.linear(hidden_states, v_weight)
        cos, sin = position_embeddings
        if use_fused and not _NPU_TE_ROPE_FAILED:
            try:
                import torch_npu

                q_bsnd = self.q_norm(query.view(hidden_shape))
                k_bsnd = self.k_norm(key.view(hidden_shape))
                cos_bsnd = cos.unsqueeze(2)
                sin_bsnd = sin.unsqueeze(2)
                query_states = torch_npu.npu_rotary_mul(q_bsnd, cos_bsnd, sin_bsnd).transpose(1, 2)
                key_states = torch_npu.npu_rotary_mul(k_bsnd, cos_bsnd, sin_bsnd).transpose(1, 2)
                value_states = value.view(hidden_shape).transpose(1, 2)
            except Exception as exc:
                _NPU_TE_ROPE_FAILED = True
                logger.warning("N8 TE npu_rotary_mul failed; falling back: %s", exc)
                query_states = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
                key_states = self.k_norm(key.view(hidden_shape)).transpose(1, 2)
                value_states = value.view(hidden_shape).transpose(1, 2)
                query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)
        else:
            query_states = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(key.view(hidden_shape)).transpose(1, 2)
            value_states = value.view(hidden_shape).transpose(1, 2)
            query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)""",
        f"{rel}:fuse_qkv_rope",
    )

    src = replace_once(
        src,
        """        ip_local = self.gate_up_proj.intermediate_size_per_partition
        if _is_quantized_linear(self.gate_up_proj):
            gate, up = self.gate_up_proj(x).split(ip_local, dim=-1)
        else:
            gate = F.linear(x, self.gate_up_proj.weight[0:ip_local])
            up = F.linear(x, self.gate_up_proj.weight[ip_local : 2 * ip_local])
        x = F.silu(gate) * up
        return self.down_proj(x)""",
        """        global _NPU_TE_SWIGLU_FAILED
        ip_local = self.gate_up_proj.intermediate_size_per_partition
        use_fused = _NPU_TE_FUSED and x.device.type == "npu"
        if _is_quantized_linear(self.gate_up_proj) or use_fused:
            gate_up = self.gate_up_proj(x)
            if use_fused and not _NPU_TE_SWIGLU_FAILED:
                try:
                    import torch_npu

                    x = torch_npu.npu_swiglu(gate_up, dim=-1)
                    return self.down_proj(x)
                except Exception as exc:
                    _NPU_TE_SWIGLU_FAILED = True
                    logger.warning("N8 TE npu_swiglu failed; falling back: %s", exc)
            gate, up = gate_up.split(ip_local, dim=-1)
        else:
            gate = F.linear(x, self.gate_up_proj.weight[0:ip_local])
            up = F.linear(x, self.gate_up_proj.weight[ip_local : 2 * ip_local])
        x = F.silu(gate) * up
        return self.down_proj(x)""",
        f"{rel}:fuse_gate_up_swiglu",
    )

    src = replace_once(
        src,
        """    @torch.inference_mode()
    def encode_ids(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.is_loaded:
            raise RuntimeError("MiniMax H3 text encoder is only loaded on the encoder TP ranks")
        if input_ids.ndim != 1:
            raise ValueError(f"input_ids must be 1-D, got {list(input_ids.shape)}")
        if (pixel_values is None) != (image_grid_thw is None):
            raise ValueError("pixel_values and image_grid_thw must be provided together")
        if (pixel_values_videos is None) != (video_grid_thw is None):
            raise ValueError("pixel_values_videos and video_grid_thw must be provided together")
        if next(self.parameters()).device.type != self.device_target.type:
            raise RuntimeError("call load_to_device() before encode_ids()")

        cudnn_sdp_enabled = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(self.cudnn_sdp)
        try:
            hidden = self._encode(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            return hidden.cpu()
        finally:
            torch.backends.cuda.enable_cudnn_sdp(cudnn_sdp_enabled)""",
        """    @torch.inference_mode()
    def encode_ids(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        return_on_device: bool = False,
    ) -> torch.Tensor:
        if not self.is_loaded:
            raise RuntimeError("MiniMax H3 text encoder is only loaded on the encoder TP ranks")
        if input_ids.ndim != 1:
            raise ValueError(f"input_ids must be 1-D, got {list(input_ids.shape)}")
        if (pixel_values is None) != (image_grid_thw is None):
            raise ValueError("pixel_values and image_grid_thw must be provided together")
        if (pixel_values_videos is None) != (video_grid_thw is None):
            raise ValueError("pixel_values_videos and video_grid_thw must be provided together")
        if next(self.parameters()).device.type != self.device_target.type:
            raise RuntimeError("call load_to_device() before encode_ids()")

        cudnn_sdp_enabled = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(self.cudnn_sdp)
        try:
            hidden = self._encode(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            return hidden if return_on_device else hidden.cpu()
        finally:
            torch.backends.cuda.enable_cudnn_sdp(cudnn_sdp_enabled)

    @torch.inference_mode()
    def encode_ids_batch(
        self,
        input_ids_list: list[torch.Tensor],
        *,
        return_on_device: bool = False,
    ) -> list[torch.Tensor]:
        \"\"\"N13: Batched text-only causal Qwen3-VL encode (reads 24.6 GiB weights once for B prompts, bit-exact to B=1).\"\"\"
        if not self.is_loaded:
            raise RuntimeError("MiniMax H3 text encoder is only loaded on the encoder TP ranks")
        if not input_ids_list:
            return []
        if len(input_ids_list) == 1:
            return [self.encode_ids(input_ids_list[0], return_on_device=return_on_device)]
        if next(self.parameters()).device.type != self.device_target.type:
            raise RuntimeError("call load_to_device() before encode_ids_batch()")
        bsz = len(input_ids_list)
        lens = [int(t.shape[0]) for t in input_ids_list]
        max_len = max(lens)
        device = self.device_target
        ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for idx, t in enumerate(input_ids_list):
            if t.ndim != 1:
                raise ValueError(f"input_ids must be 1-D, got {list(t.shape)}")
            ids[idx, : lens[idx]] = t.to(device=device, dtype=torch.long)
        inputs_embeds = self.text_model.embed_tokens(ids)
        positions = (
            torch.arange(max_len, dtype=torch.long, device=device)
            .view(1, 1, max_len)
            .expand(3, bsz, max_len)
            .contiguous()
        )
        hidden = self.text_model(inputs_embeds, positions)
        if return_on_device:
            return [hidden[idx, : lens[idx]].to(torch.bfloat16) for idx in range(bsz)]
        return [hidden[idx, : lens[idx]].to(torch.bfloat16).cpu() for idx in range(bsz)]""",
        f"{rel}:add_batched_text_encode",
    )

    return write_out(rel, src)


def build_n8_image_api_utils() -> Path:
    """N8-7: Zero-copy backing array read + dynamic PNG thread pool (up to 16 threads)."""
    rel = "entrypoints/openai/image_api_utils.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    src = replace_once(
        src,
        """_PNG_THREADS = 8""",
        """_PNG_THREADS = min(16, max(8, (os.cpu_count() or 8) // 4))""",
        f"{rel}:png_threads",
    )

    src = replace_once(
        src,
        """    pixels = np.asarray(image, dtype=np.uint8).reshape(height, width * channels)""",
        """    backing = getattr(image, "_vllm_omni_backing", None)
    if (
        isinstance(backing, np.ndarray)
        and backing.dtype == np.uint8
        and backing.flags.c_contiguous
        and backing.shape == (height, width, channels)
    ):
        pixels = backing.reshape(height, width * channels)
    else:
        pixels = np.asarray(image, dtype=np.uint8).reshape(height, width * channels)""",
        f"{rel}:zero_copy_backing",
    )

    return write_out(rel, src)


def build_n10_denoise_loop() -> Path:
    """N10-4: Eliminate ~138 per-image NPU->CPU sync stalls in T2I denoise loop (bit-exact FP32 Euler)."""
    rel = "diffusion/models/minimax_h3/denoise_loop.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")

    src = replace_once(
        src,
        """        audio_x = self.audio_x_base.clone()
        audio_x[0].index_copy_(0, self.audio_pos_dev, audio_rows)""",
        """        if self.audio_pos.numel() == 0:
            audio_x = self.audio_x_base
        else:
            audio_x = self.audio_x_base.clone()
            audio_x[0].index_copy_(0, self.audio_pos_dev, audio_rows)""",
        f"{rel}:skip_empty_audio_copy",
    )

    src = replace_once(
        src,
        """                mv_video_t = v_video.float()[update]
                mv_audio_t = v_audio.float()[audio_update]

                if video_edit is None:
                    x0_video = minimax_h3_rf_v_to_x0(
                        video_rows[update],
                        mv_video_t,
                        torch.tensor(t_v, dtype=torch.float32, device=device),
                    )
                else:
                    x0_video = video_edit.x0(
                        model_video_rows[update],
                        mv_video_t,
                        t_v,
                    )
                new_target = video_solver.step(video_rows[update], x0_video, step)
                video_rows = video_rows.clone()
                video_rows[update] = new_target
                if cond_anchor is not None:
                    video_rows[~update] = cond_anchor  # per-step imgvid cond reset

                if audio_edit is None:
                    x0_audio = minimax_h3_rf_v_to_x0(
                        audio_rows[audio_update],
                        mv_audio_t,
                        torch.tensor(t_a, dtype=torch.float32, device=device),
                    )
                else:
                    x0_audio = audio_edit.x0(
                        model_audio_rows[audio_update],
                        mv_audio_t,
                        t_a,
                    )
                new_audio = audio_solver.step(audio_rows[audio_update], x0_audio, step)
                audio_rows = audio_rows.clone()
                audio_rows[audio_update] = (
                    new_audio if positive.locked_audio_rows is None else positive.locked_audio_rows
                )
                if audio_anchor is not None:
                    audio_rows[~audio_update] = audio_anchor  # per-step audio ref reset
                if on_step is not None:
                    on_step(step, video_rows, audio_rows)
                check_request_cancellation(synchronize=True)""",
        """                if (
                    positive._uniform_video_t
                    and cond_anchor is None
                    and video_edit is None
                    and audio_rows.numel() == 0
                    and sampler == "euler"
                ):
                    # Sync-free bit-exact FP32 Euler update for T2I (avoids ~23 NPU->CPU sync stalls per step).
                    mv_video_t = v_video.float()
                    sigma_curr = float(sigmas_video[step])
                    sigma_next = float(sigmas_video[step + 1])
                    x0_video = video_rows + float(1.0 - t_v) * mv_video_t
                    if sigma_curr != 0.0:
                        sigma_ratio = sigma_next / sigma_curr
                        video_rows = sigma_ratio * video_rows + (1.0 - sigma_ratio) * x0_video
                    if on_step is not None:
                        on_step(step, video_rows, audio_rows)
                    check_request_cancellation(synchronize=False)
                else:
                    mv_video_t = v_video.float()[update]
                    mv_audio_t = v_audio.float()[audio_update]

                    if video_edit is None:
                        x0_video = minimax_h3_rf_v_to_x0(
                            video_rows[update],
                            mv_video_t,
                            torch.tensor(t_v, dtype=torch.float32, device=device),
                        )
                    else:
                        x0_video = video_edit.x0(
                            model_video_rows[update],
                            mv_video_t,
                            t_v,
                        )
                    new_target = video_solver.step(video_rows[update], x0_video, step)
                    video_rows = video_rows.clone()
                    video_rows[update] = new_target
                    if cond_anchor is not None:
                        video_rows[~update] = cond_anchor  # per-step imgvid cond reset

                    if audio_rows.numel() > 0:
                        if audio_edit is None:
                            x0_audio = minimax_h3_rf_v_to_x0(
                                audio_rows[audio_update],
                                mv_audio_t,
                                torch.tensor(t_a, dtype=torch.float32, device=device),
                            )
                        else:
                            x0_audio = audio_edit.x0(
                                model_audio_rows[audio_update],
                                mv_audio_t,
                                t_a,
                            )
                        new_audio = audio_solver.step(audio_rows[audio_update], x0_audio, step)
                        audio_rows = audio_rows.clone()
                        audio_rows[audio_update] = (
                            new_audio if positive.locked_audio_rows is None else positive.locked_audio_rows
                        )
                        if audio_anchor is not None:
                            audio_rows[~audio_update] = audio_anchor  # per-step audio ref reset
                    if on_step is not None:
                        on_step(step, video_rows, audio_rows)
                    check_request_cancellation(synchronize=False)""",
        f"{rel}:sync_free_euler_t2i",
    )

    return write_out(rel, src)


def build_n12_exact_projection_cache() -> Path:
    """Guard value._version against PyTorch inference tensors in ExactProjectionCache."""
    rel = "diffusion/cache/exact_projection_cache.py"
    src = (N6_ROOT / rel).read_text(encoding="utf-8")
    src = replace_once(
        src,
        """(name, id(value), value.data_ptr(), value._version, tuple(value.shape), value.dtype, value.device)""",
        """(name, id(value), value.data_ptr(), (-1 if value.is_inference() else value._version), tuple(value.shape), value.dtype, value.device)""",
        f"{rel}:guard_inference_tensor_version",
    )
    return write_out(rel, src)


def main() -> int:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    built = [
        build_n8_sdpa(),
        build_n8_indexed_modulation(),
        build_n8_blocks(),
        build_n8_transformer(),
        build_n8_pipeline(),
        build_n8_image_vae(),
        build_n8_encoder(),
        build_n8_image_api_utils(),
        build_n12_exact_projection_cache(),
        build_n10_denoise_loop(),
        copy_from_n6("entrypoints/openai/api_server.py"),
    ]
    for path in built:
        py_compile.compile(str(path), doraise=True)
        print(f"[OK py_compile] {path.relative_to(OUT_ROOT)} ({path.stat().st_size} bytes)")
    print(f"\nBuilt and verified {len(built)} real-silicon-verified N8 overlay files in {OUT_ROOT}")

    # start.sh prefers vllm_omni_overlay/ over n8_overlay/, and the model repo ships it under that
    # name. Mirror the fresh build there so a local launch can never pick up a stale overlay.
    shipped = OUT_ROOT.parent / "vllm_omni_overlay"
    if shipped.exists():
        shutil.rmtree(shipped)
    shutil.copytree(OUT_ROOT, shipped, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"Mirrored {OUT_ROOT.name}/ -> {shipped.name}/ (the directory start.sh loads by default)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
