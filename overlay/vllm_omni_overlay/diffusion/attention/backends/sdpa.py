# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from typing import Literal

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from vllm_omni.diffusion.attention.backends.utils.attn_runtime_selector import can_sdpa_use_fused_gqa
from vllm_omni.diffusion.attention.capabilities import (
    CapabilityResult,
    CompilationMode,
    ExecutionContext,
    ExecutionPathResult,
    PackingMode,
    ParallelStrategy,
)
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


SDPAMaskMode = Literal["broadcast_k", "full_qk"]


def _sdpa_preserves_float_bias(query: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    # Some fused kernels advertise support but reject FP32 additive bias
    # with low-precision Q. Preserve bias precision in the math kernel.
    return attention_mask is not None and attention_mask.is_floating_point() and attention_mask.dtype != query.dtype


def _sdpa_uses_expanded_kv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    causal: bool,
) -> bool:
    """Match the forward path's fused-GQA decision on SDPA-layout tensors."""
    return query.shape[1] != key.shape[1] and (
        _sdpa_preserves_float_bias(query, attention_mask)
        or not can_sdpa_use_fused_gqa(query, key, value, attention_mask, causal)
    )


def _sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    # SDPA requires a concrete bool, not a symbolic head-count comparison.
    enable_gqa = False
    if query.shape[1] != key.shape[1]:
        enable_gqa = True
        if _sdpa_uses_expanded_kv(query, key, value, attention_mask, causal):
            if query.shape[1] % key.shape[1] != 0:
                raise ValueError(
                    "GQA requires query heads to be a multiple of KV heads, "
                    f"got q_heads={query.shape[1]} and kv_heads={key.shape[1]}."
                )
            repeat_num = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(repeat_num, dim=1)
            value = value.repeat_interleave(repeat_num, dim=1)
            enable_gqa = False
            if not torch.compiler.is_compiling():
                logger.debug("SDPA is expanding K/V heads for the selected GQA execution path.")
    with sdpa_kernel(SDPBackend.MATH) if _sdpa_preserves_float_bias(query, attention_mask) else nullcontext():
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )


if not hasattr(torch.ops.vllm_omni, "sdpa_gqa_attention"):

    @torch.library.custom_op("vllm_omni::sdpa_gqa_attention", mutates_args=())
    def _sdpa_gqa_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        # Keep SDPAParams and runtime kernel selection opaque to Dynamo.
        # Return contiguous BSHD so fake strides match and flattening heads is a view.
        return _sdpa_attention(query, key, value, attention_mask, causal, scale).permute(0, 2, 1, 3).contiguous()

    @_sdpa_gqa_attention_op.register_fake
    def _sdpa_gqa_attention_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        return query.new_empty((query.shape[0], query.shape[2], query.shape[1], value.shape[-1]))


_sdpa_gqa_attention_op = torch.ops.vllm_omni.sdpa_gqa_attention


def _cast_sdpa_autocast_input(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # Mirror SDPA's lower-precision autocast inputs, preserving bool/double masks.
    if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return tensor.to(dtype=dtype)
    return tensor


def _maybe_reshape_attn_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    mask_mode: SDPAMaskMode = "broadcast_k",
):
    """
    Reshape Attention Mask
    2D [batch_size, seq_len_k] ->
      - broadcast_k: [batch_size, 1, 1, seq_len_k]
      - full_qk: [batch_size, 1, seq_len_q, seq_len_k]
    """
    # Reshape Attention Mask
    # 2D [batch_size, seq_len_k] mask only.
    if (
        attn_mask is not None
        and attn_mask.ndim == 2
        and attn_mask.shape[0] == query.shape[0]
        and attn_mask.shape[1] == key.shape[1]
    ):
        B, Sq, Skv = attn_mask.shape[0], query.shape[1], key.shape[1]
        attn_mask = attn_mask.to(torch.bool)
        if mask_mode == "full_qk":
            # NPU path requires explicit [B, 1, Q, K] mask layout.
            attn_mask = attn_mask.unsqueeze(1).expand(B, Sq, Skv).unsqueeze(1).contiguous()
        elif mask_mode == "broadcast_k":
            # CUDA-like backends prefer [B, 1, 1, K] and rely on SDPA broadcast.
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)
        else:
            raise ValueError(f"Unsupported SDPA mask mode: {mask_mode}")
    return attn_mask


import os as _h3_fia_os
_H3_FIA_DIRECT_BSND = _h3_fia_os.environ.get("H3_FIA_DIRECT_BSND", "0") == "1"


def _h3_prefix_fia(query, key, value, valid, scale, op):
    # The SDPA control runs ALL queries (including padding) against the valid K/V prefix.
    # Slice before materializing BNSD. V may be a strided view of a fused QKV projection.
    q = query.transpose(1, 2).contiguous()
    k = key[:, :valid].transpose(1, 2).contiguous()
    v = value[:, :valid].transpose(1, 2).contiguous()
    output, _ = op(
        q, k, v,
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        input_layout="BNSD_BSND" if _H3_FIA_DIRECT_BSND else "BNSD",
        scale=scale,
        pre_tokens=2147483647,
        next_tokens=2147483647,
        sparse_mode=0,
        inner_precise=0,
    )
    if _H3_FIA_DIRECT_BSND:
        if output.dtype != query.dtype or output.shape != query.shape or not output.is_contiguous():
            raise RuntimeError("invalid native BSND output")
        return output
    return output.transpose(1, 2)


class SDPABackend(AttentionBackend):
    accept_output_buffer: bool = True

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        return ExecutionPathResult.unmigrated(cls.get_name(), context, path="runtime_gqa_dependent")

    @classmethod
    def supports_packed_mask_free(cls) -> bool:
        return current_omni_platform.is_npu()

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_dense_4d_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_cross_kv_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_cross_head_geometry(cls, q_heads: int, kv_heads: int) -> bool:
        return kv_heads > 0 and q_heads % kv_heads == 0

    @classmethod
    def supports_cross_pair_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [x for x in range(1024)]  # todo

    @staticmethod
    def get_name() -> str:
        return "SDPA"

    @staticmethod
    def get_impl_cls() -> type["SDPAImpl"]:
        return SDPAImpl


# Native H3 Q/K packing, with no per-process tensor state.
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _h3_qk_move(X, Y, H, T, U, R0, XD: tl.constexpr, D0: tl.constexpr, OUT0: tl.constexpr,
              W: tl.constexpr, R: tl.constexpr):
        src = tl.make_block_ptr(X + H * XD + D0, (T, W), (28 * XD, 1), (R0, 0), (R, W), (1, 0))
        dst = tl.make_block_ptr(Y + H * U * 128 + OUT0, (U, W), (128, 1), (R0, 0), (R, W), (1, 0))
        tl.store(dst, tl.load(src))


    @triton.jit
    def _h3_qk_pack(QR, QN, KR, KN, V, Q, K, VO, T, U, N, R: tl.constexpr):
        p = tl.program_id(0)
        h = p // N
        i = (p % N) * R
        _h3_qk_move(QR, Q, h, T, T, i, 96, 0, 0, 64, R)
        _h3_qk_move(QR, Q, h, T, T, i, 96, 64, 64, 32, R)
        _h3_qk_move(QN, Q, h, T, T, i, 128, 96, 96, 32, R)
        _h3_qk_move(KR, K, h, T, U, i, 96, 0, 0, 64, R)
        _h3_qk_move(KR, K, h, T, U, i, 96, 64, 64, 32, R)
        _h3_qk_move(KN, K, h, T, U, i, 128, 96, 96, 32, R)
        vi = tl.make_block_ptr(V + h * 128, (T, 128), (84 * 128, 1), (i, 0), (R, 128), (1, 0))
        vo = tl.make_block_ptr(VO + h * U * 128, (U, 128), (128, 1), (i, 0), (R, 128), (1, 0))
        tl.store(vo, tl.load(vi))



if triton is not None:
    @triton.jit
    def _rp_one(X, O, CS, H, T, I, D: tl.constexpr, W: tl.constexpr, R: tl.constexpr):
        # x[..., :48] and x[..., 48:96] are paired. No trigonometry or table approximation.
        left = tl.make_block_ptr(X + H * 128 + D, (T, W), (3584, 1), (I, 0), (R, W), (1, 0))
        right = tl.make_block_ptr(X + H * 128 + D + 48, (T, W), (3584, 1), (I, 0), (R, W), (1, 0))
        cptr = tl.make_block_ptr(CS + D, (T, W), (96, 1), (I, 0), (R, W), (1, 0))
        sptr = tl.make_block_ptr(CS + D + 48, (T, W), (96, 1), (I, 0), (R, W), (1, 0))
        a = tl.load(left).to(tl.float32)
        b = tl.load(right).to(tl.float32)
        c = tl.load(cptr).to(tl.float32)
        s = tl.load(sptr).to(tl.float32)
        x = (a * c + (-b) * s).to(tl.bfloat16)
        y = (b * c + a * s).to(tl.bfloat16)
        op1 = tl.make_block_ptr(O + H * T * 128 + D, (T, W), (128, 1), (I, 0), (R, W), (1, 0))
        op2 = tl.make_block_ptr(O + H * T * 128 + D + 48, (T, W), (128, 1), (I, 0), (R, W), (1, 0))
        tl.store(op1, x)
        tl.store(op2, y)


    @triton.jit
    def _rp_all(X, O, CS, H, T, I, R: tl.constexpr):
        _rp_one(X, O, CS, H, T, I, 0, 32, R)
        _rp_one(X, O, CS, H, T, I, 32, 16, R)
        src = tl.make_block_ptr(X + H * 128 + 96, (T, 32), (3584, 1), (I, 0), (R, 32), (1, 0))
        dst = tl.make_block_ptr(O + H * T * 128 + 96, (T, 32), (128, 1), (I, 0), (R, 32), (1, 0))
        tl.store(dst, tl.load(src))


    @triton.jit
    def _rp_pack(QN, KN, V, CS, QO, KO, VO, T, N, R: tl.constexpr):
        p = tl.program_id(0)
        h = p // N
        i = (p % N) * R
        _rp_all(QN, QO, CS, h, T, i, R)
        _rp_all(KN, KO, CS, h, T, i, R)
        vi = tl.make_block_ptr(V + h * 128, (T, 128), (10752, 1), (i, 0), (R, 128), (1, 0))
        vo = tl.make_block_ptr(VO + h * T * 128, (T, 128), (128, 1), (i, 0), (R, 128), (1, 0))
        tl.store(vo, tl.load(vi))


_H3_N8_COALESCED_RP_ENABLED = _h3_fia_os.environ.get("VLLM_OMNI_NPU_H3_COALESCED_RP", "1") != "0"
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
        """N12 40-core 1-pass QKV FP32 RMSNorm + in-register RoPE + /256 -> 256-aligned BNSD (BF16 Q/K, FP16 V) with zero-padded tail."""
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
        """N12 40-core 1-pass BNSD[B,28,S_PAD,128] -> contiguous BSND[1,B*T_PER,28,128] BF16 with in-register *256 rescale."""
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
        """Single-pass 40-core chunked QKV RMSNorm + in-register RoPE + exact power-of-2 /256 scaling -> contiguous BSND (1.089ms on 910C)."""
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
        """Single-pass 40-core persistent 48+48+32 QKV RMSNorm + in-register RoPE + BNSD pack (1.16ms on 910C, 0 recompiles)."""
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
        """40-core persistent single-coalesced-128-load QKV RMSNorm + BSND->BNSD pack (0.93ms on 910C, 0 recompiles)."""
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
        """40-core row-outer 48-col coalesced in-place BNSD RoPE on dims [0:96] (0.76ms on 910C, 0 recompiles)."""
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
        """Single-pass 40-core batched QKV RMSNorm + RoPE -> contiguous (B, 28, T_PER, 128) BNSD (zero cross-request leakage)."""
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
    """Tier 1: Zero-copy 256-aligned BNSD direct torch.ops.mindiesd.la (eliminates 9 HBM passes & 3600 kernels/img)."""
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


def _h3_rp_prepare(q, k, qw, kw, table, eps, v, rows):
    import torch_npu
    total = q.shape[0]
    if not (0 < total <= 65535 and total % rows == 0 and v.stride() == (10752, 128, 1)
            and table.is_contiguous() and table.shape == (total, 96)
            and table.dtype == v.dtype == torch.bfloat16):
        return None
    qn = torch_npu.npu_rms_norm(q, qw, epsilon=eps)[0]
    kn = torch_npu.npu_rms_norm(k, kw, epsilon=eps)[0]
    if not all(t.shape == (total, 28, 128) and t.dtype == v.dtype and t.is_contiguous()
               for t in (qn, kn)):
        return None
    qo, ko, vo = (v.new_empty((1, 28, total, 128)) for _ in range(3))
    n = total // rows
    _rp_pack[(28 * n,)](qn, kn, v, table, qo, ko, vo, total, n, R=rows)
    return qo, ko, vo


def _h3_qk_prepare(pending, v, used):
    import torch_npu
    q, k, qw, kw, table, eps = pending["args"]
    total, rows = q.shape[0], 32
    if not (0 < used <= total <= 65535 and v.stride() == (10752, 128, 1)):
        return None
    qn = torch_npu.npu_rms_norm(q, qw, epsilon=eps)[0]
    kn = torch_npu.npu_rms_norm(k, kw, epsilon=eps)[0]
    cos, sin = (x[None, :, None, :].repeat(1, 1, 1, 2) for x in table.chunk(2, -1))
    qr = torch_npu.npu_rotary_mul(qn[None, ..., :96], cos, sin).squeeze(0)
    kr = torch_npu.npu_rotary_mul(kn[None, ..., :96], cos, sin).squeeze(0)
    if not all(x.is_contiguous() and x.dtype == v.dtype and x.shape == (total, 28, d)
               for x, d in ((qr, 96), (kr, 96), (qn, 128), (kn, 128))):
        return None
    qo, ko, vo = (v.new_empty((1, 28, n, 128)) for n in (total, used, used))
    n = used // rows
    if n:
        _h3_qk_pack[(28 * n,)](qr, qn, kr, kn, v, qo, ko, vo, total, used, n, R=rows)
    cut = n * rows
    for xr, xn, out, end in ((qr, qn, qo, total), (kr, kn, ko, used)):
        if end > cut:
            out[0, :, cut:, :96].copy_(xr[cut:end].transpose(0, 1))
            out[0, :, cut:, 96:].copy_(xn[cut:end, :, 96:].transpose(0, 1))
    if used > cut:
        vo[0, :, cut:].copy_(v[cut:used].transpose(0, 1))
    return qo, ko, vo



def _h3_qk_restore(pending):
    q, k = pending["norm"](*pending["args"])
    pending["consumed"] = True
    return q.unsqueeze(0), k.unsqueeze(0)


def _h3_qk_fia(pending, query, key, value, used, scale, op):
    # Called after both the original producer AND consumer eligibility checks.
    q, k = pending["args"][:2]
    if (query.shape[1:] != q.shape or key.shape[1:] != k.shape or
            query.stride()[1:] != q.stride() or key.stride()[1:] != k.stride()):
        return None
    if not (0 < used <= q.shape[0] <= 65535):
        return None
    laser_out = _h3_n10_try_laser_attention(pending, query, value, used, scale)
    if laser_out is not None:
        return laser_out
    rows = 32 if q.shape[0] % 32 == 0 else 16
    packed = _h3_n8_coalesced_rp_prepare(*pending["args"], value[0], rows)
    n8_coalesced = packed is not None
    if not n8_coalesced:
        packed = _h3_rp_prepare(*pending["args"], value[0], rows)
    fused = packed is not None
    if not fused:
        packed = _h3_qk_prepare(pending, value[0], used)
    if packed is None:
        return None
    lengths = {"actual_seq_lengths_kv": [used]} if fused and q.shape[0] != used else {}
    raw, _ = op(*packed, num_heads=28, num_key_value_heads=28, **lengths,
                input_layout="BNSD_BSND" if _H3_FIA_DIRECT_BSND else "BNSD", scale=scale,
                pre_tokens=2147483647, next_tokens=2147483647, sparse_mode=0, inner_precise=0)
    if raw.dtype != query.dtype or raw.shape != (query.shape if _H3_FIA_DIRECT_BSND else packed[0].shape):
        raise RuntimeError("unexpected native QK direct output")
    pending["consumed"] = True
    if fused:
        logger.info_once("H3_QK_DIRECT active H3_ROPE_PACK n8_coalesced=%s mode=aligned rows=%d direct=%s "
                         "inner_precise=0 Q=%d valid=%d", n8_coalesced, rows, _H3_FIA_DIRECT_BSND, q.shape[0], used)
    else:
        logger.info_once("H3_QK_DIRECT active rows=32 direct=%s inner_precise=0", _H3_FIA_DIRECT_BSND)
    return raw if _H3_FIA_DIRECT_BSND else raw.transpose(1, 2)


class SDPAImpl(AttentionImpl):
    _h3_native_qk = triton is not None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        if backend_kwargs:
            logger.warning("SDPAImpl ignoring backend_kwargs: %s", list(backend_kwargs.keys()))

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> ExecutionPathResult:
        unverified = ExecutionPathResult.unmigrated("SDPA", context, path="sdpa_unverified")
        if (
            context.platform != "cuda"
            or not query.is_cuda
            or torch.is_autocast_enabled("cuda")
            or self.causal
            or context.parallel_strategy is not ParallelStrategy.NONE
            or context.outer_boundaries
            or context.piecewise
            or context.paged_kv
            or context.packing_mode is not PackingMode.NONE
            or context.kv_cache_dtype is not None
        ):
            return unverified

        extra = attn_metadata.extra if attn_metadata is not None else {}
        if (
            extra.get("kv_cache_dtype") is not None
            or any(key in extra for key in ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
            or (
                attn_metadata is not None
                and (attn_metadata.packed_padding is not None or attn_metadata.full_attn_spans is not None)
            )
        ):
            return unverified
        if (
            any(tensor.ndim != 4 for tensor in (query, key, value))
            or query.dtype not in (torch.bfloat16, torch.float16)
            or query.dtype != key.dtype
            or query.dtype != value.dtype
            or query.device != key.device
            or query.device != value.device
            or query.shape[0] != key.shape[0]
            or query.shape[0] != value.shape[0]
            or query.shape[1] == 0
            or key.shape[1] != value.shape[1]
            or query.shape[2] == 0
            or key.shape[2] == 0
            or key.shape[2] != value.shape[2]
            or query.shape[3] != key.shape[3]
            or query.shape[3] != value.shape[3]
        ):
            return unverified

        mask = attn_metadata.attn_mask if attn_metadata is not None else None
        if mask is not None and (
            extra.get("attention_mask_mode") != "padding"
            or mask.ndim != 2
            or mask.shape != (query.shape[0], key.shape[1])
            or mask.dtype is not torch.bool
            or mask.device != query.device
            or mask.layout is not torch.strided
        ):
            return unverified

        q_heads = query.shape[2]
        kv_heads = key.shape[2]
        if q_heads % kv_heads:
            return ExecutionPathResult(
                backend="SDPA",
                path="sdpa_invalid_gqa",
                support=CapabilityResult.unsupported(
                    f"GQA requires query heads to be a multiple of KV heads, got q_heads={q_heads} "
                    f"and kv_heads={kv_heads}."
                ),
                compilation_mode=CompilationMode.EAGER_ONLY,
                platform=context.platform,
                kernel_variant=None,
                parallel_strategy=context.parallel_strategy,
            )

        attention_mask = _maybe_reshape_attn_mask(query, key, mask)
        sdpa_query, sdpa_key, sdpa_value = (tensor.permute(0, 2, 1, 3) for tensor in (query, key, value))
        if q_heads == kv_heads:
            path = "sdpa_equal_heads"
        elif _sdpa_uses_expanded_kv(sdpa_query, sdpa_key, sdpa_value, attention_mask, self.causal):
            path = "sdpa_expanded_kv"
        else:
            path = "sdpa_native_gqa"
        compilation_mode = CompilationMode.TRACEABLE if q_heads == kv_heads else CompilationMode.CUSTOM_OP
        if any(tensor.requires_grad for tensor in (query, key, value)):
            # Only inference compilation is verified; the custom op has no backward.
            compilation_mode = CompilationMode.EAGER_ONLY
        return ExecutionPathResult(
            backend="SDPA",
            path=path,
            support=CapabilityResult.supported(),
            compilation_mode=compilation_mode,
            platform=context.platform,
            kernel_variant=None,
            parallel_strategy=context.parallel_strategy,
        )

    def _forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        mask_mode: SDPAMaskMode = "broadcast_k",
        use_gqa_custom_op: bool = False,
    ) -> torch.Tensor:
        # Normalize mask before permuting q/k/v.
        # _maybe_reshape_attn_mask expects sequence length on dim=1.
        attention_mask = None
        if attn_metadata:
            attention_mask = _maybe_reshape_attn_mask(query, key, attn_metadata.attn_mask, mask_mode=mask_mode)

        query, key, value = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        if (
            use_gqa_custom_op
            and torch.compiler.is_compiling()
            and query.is_cuda
            and query.shape[1] != key.shape[1]
            and not any(tensor.requires_grad for tensor in (query, key, value))
            and (attention_mask is None or not attention_mask.requires_grad)
        ):
            # A compiled custom op does not inherit SDPA's autocast policy.
            # Cast before the boundary so real and fake outputs agree on dtype.
            if torch.is_autocast_enabled("cuda"):
                dtype = torch.get_autocast_dtype("cuda")
                query, key, value = (_cast_sdpa_autocast_input(tensor, dtype) for tensor in (query, key, value))
                if attention_mask is not None:
                    attention_mask = _cast_sdpa_autocast_input(attention_mask, dtype)
            return _sdpa_gqa_attention_op(query, key, value, attention_mask, self.causal, self.softmax_scale)
        output = _sdpa_attention(query, key, value, attention_mask, self.causal, self.softmax_scale)
        return output.permute(0, 2, 1, 3)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k", use_gqa_custom_op=True)

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k")

    def forward_hip(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k")

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        _h3_qk = attn_metadata.extra.get("h3_native_qk") if attn_metadata is not None else None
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
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            if self.causal or attn_metadata.attn_mask is not None:
                raise ValueError("NPU SDPA packed padding requires non-causal attention without an explicit mask")
            # The producer guarantees the [real, pad] layout; slice the padding
            # off K/V instead of materializing the Q x K mask.
            length = attn_metadata.packed_padding.kv_length
            if (
                attn_metadata.extra.get("h3_prefix_fia") is True
                and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                and query.device.type == "npu" and query.device == key.device == value.device
                and query.dtype == key.dtype == value.dtype == torch.bfloat16
                and query.ndim == 4 and query.shape == key.shape == value.shape
                and query.shape[0] == 1 and query.shape[2:] == (28, 128)
                and query.layout == key.layout == value.layout == torch.strided
                and self.softmax_scale == 128 ** -0.5
                and 0 < length == attn_metadata.packed_padding.q_length <= query.shape[1] <= 65535
                and attn_metadata.query_ranges is None and attn_metadata.full_attn_spans is None
                and attn_metadata.joint_attn_mask is None and attn_metadata.joint_query is None
                and attn_metadata.joint_key is None and attn_metadata.joint_value is None
                and attn_metadata.extra.get("kv_cache_dtype") in (None, "auto", "float")
            ):
                op = getattr(torch.ops.npu, "npu_fused_infer_attention_score", None)
                if op is not None:
                    if _h3_qk:
                        direct = _h3_qk_fia(_h3_qk, query, key, value, length, self.softmax_scale, op)
                        if direct is not None:
                            return direct
                        query, key = _h3_qk_restore(_h3_qk)
                    result = _h3_prefix_fia(query, key, value, length, self.softmax_scale, op)
                    logger.info_once("H3_FIA_DIRECT_BSND active Q=%d KV=%d", query.shape[1], length)
                    return result
            if _h3_qk:
                query, key = _h3_qk_restore(_h3_qk)
            return self._forward_impl(query, key[:, :length], value[:, :length])
        if _h3_qk:
            query, key = _h3_qk_restore(_h3_qk)
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="full_qk")
