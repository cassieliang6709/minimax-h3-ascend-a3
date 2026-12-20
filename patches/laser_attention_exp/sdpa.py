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
_H3_LASER_ATTN = _h3_fia_os.environ.get("H3_LASER_ATTN", "1") == "1"
# Relative RMS gap at which the first laser result is rejected in favour of FIA.
# Measured gap against a shared FP32 reference is 1.9e-3 for laser and 2.3e-3 for
# FIA, so anything past 1e-2 means the kernel is not computing this attention.
_H3_LASER_MAX_REL = float(_h3_fia_os.environ.get("H3_LASER_MAX_REL", "1e-2"))
# Laser only pays off once the square is large. Measured against the FIA call this
# backend makes today: 16504 keys 22.79 ms against 31.55, 16487 keys 22.51 against
# 29.84, but 6153 keys 5.11 against 4.48, a loss. The crossover was not located, so
# the gate sits between the two measured groups.
_H3_LASER_MIN_LEN = int(_h3_fia_os.environ.get("H3_LASER_MIN_LEN", "8192"))
# Query rows compared against FIA the first time a shape appears. See the note at
# the check itself: the full tensor does not fit in the free memory on this die.
_H3_LASER_PROBE_ROWS = int(_h3_fia_os.environ.get("H3_LASER_PROBE_ROWS", "2048"))

# state: None not tried, True usable, False disabled for the rest of the process.
_h3_laser = {"cls": None, "param_cls": None, "params": {}, "state": None, "checked": set()}


def _h3_laser_load():
    """Import MindIE-SD laser attention once.

    mindiesd registers its operators by setting ASCEND_CUSTOM_OPP_PATH when it is
    imported, and CANN only reads that path before the runtime comes up. start.sh
    exports it, so the kernel is already registered by the time this import runs.
    """
    if _h3_laser["state"] is None:
        _h3_laser["state"] = False
        if _H3_LASER_ATTN:
            try:
                from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
                from mindiesd.layers.flash_attn.common import AttentionParam
            except Exception as exc:  # noqa: BLE001 - any import failure means stay on FIA
                logger.warning("H3 laser attention unavailable (%s); staying on FIA", exc)
            else:
                _h3_laser["cls"] = AscendLaserAttention
                _h3_laser["param_cls"] = AttentionParam
                _h3_laser["state"] = True
    return _h3_laser["state"]


def _h3_laser_param(heads, head_dim, length, dtype):
    """One cached AttentionParam per shape; False when MindIE will not take it.

    AttentionParam is a plain dataclass whose field list moves between MindIE-SD
    releases: 3.3.4 declares has_mask, 3.2.0 (the one inside the competition image)
    does not, and passing the newer keyword to the older class raises TypeError.
    Build the keywords from the fields the installed class actually declares, and
    treat any failure here as "laser cannot serve this shape" rather than letting
    it escape into the attention backend and fail the request.
    """
    key = (heads, head_dim, length, dtype)
    if key not in _h3_laser["params"]:
        _h3_laser["params"][key] = False
        cls = _h3_laser["param_cls"]
        kwargs = dict(batch_size=1, head_num=heads, head_dim=head_dim,
                      q_seqlen=length, kv_seqlen=length, dtype=dtype, head_first=True)
        if "has_mask" in getattr(cls, "__dataclass_fields__", ()):
            kwargs["has_mask"] = False
        try:
            param = cls(**kwargs)
            if _h3_laser["cls"].is_supported_shape(param):
                _h3_laser["params"][key] = param
            else:
                logger.warning("H3 laser attention declines shape %s; staying on FIA", key)
        except Exception as exc:  # noqa: BLE001 - an unusable param class means stay on FIA
            logger.warning("H3 laser attention param rejected (%s); staying on FIA", exc)
            _h3_laser["state"] = False
    return _h3_laser["params"][key]


def _h3_fia_bnsd(q, k, v, scale, op, kv_len=None):
    """FIA over BNSD inputs, attending to the first kv_len keys.

    On the packed QK path K and V arrive with the padded row count, not the valid
    one, and the valid length is carried separately. Leaving it out silently feeds
    the padding keys into the softmax: measured on a dumped layer, that moves the
    result 5.9e-2 away from an fp32 reference instead of 1.7e-3.
    """
    lengths = {} if kv_len is None or kv_len == k.shape[2] else {"actual_seq_lengths_kv": [kv_len]}
    output, _ = op(
        q, k, v,
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        input_layout="BNSD",
        scale=scale,
        **lengths,
        pre_tokens=2147483647,
        next_tokens=2147483647,
        sparse_mode=0,
        inner_precise=0,
    )
    return output


def _h3_laser_dump(q, k, v, valid, scale):
    """Diagnostics only: save the inputs of a rejected call so the disagreement can
    be scored against a float64-free fp32 reference offline. Off unless H3_LASER_DUMP
    names a directory, and writes at most one file per process."""
    target = _h3_fia_os.environ.get("H3_LASER_DUMP")
    if not target or _h3_laser.get("dumped"):
        return
    _h3_laser["dumped"] = True
    try:
        path = _h3_fia_os.path.join(target, f"laser-{_h3_fia_os.getpid()}-{q.shape[2]}x{valid}.pt")
        torch.save({"q": q.cpu(), "k": k.cpu(), "v": v.cpu(),
                    "valid": valid, "rows": q.shape[2], "scale": scale}, path)
        logger.warning("H3 laser attention inputs saved to %s", path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break the run
        logger.warning("H3 laser attention dump failed (%s)", exc)


def _h3_laser_prefix(q, k, v, valid, scale, op):
    """Laser over the square [valid, valid], FIA over the padding rows above it.

    MindIE only claims laser for differing Q and K/V lengths past 118404 tokens, so
    running the square keeps the call inside the supported envelope; the leftover
    padding rows are tens out of about 16.5k and cost almost nothing on FIA. Returns
    None whenever laser cannot serve this call, leaving the caller on its own path.

    K and V may carry more rows than `valid`: the packed QK path hands over the
    padded tensors and declares the real length separately. Laser needs no slice,
    because it derives its own padding mask from kv_seqlen, but every FIA call here
    has to be told `valid` or it will attend to the padding keys.
    """
    if not _h3_laser_load() or valid < _H3_LASER_MIN_LEN:
        return None
    rows = q.shape[2]
    param = _h3_laser_param(q.shape[1], q.shape[3], valid, q.dtype)
    if param is False or valid > rows:
        return None
    try:
        # Laser masks the extra rows correctly when K/V arrive padded, but it drops
        # off its fast path doing so: 31.5 ms against 22.8 ms for the same call with
        # K/V cut to `valid` first. The two copies cost 0.40 ms together, so cut.
        if k.shape[2] != valid:
            k = k[:, :, :valid].contiguous()
            v = v[:, :, :valid].contiguous()
        head = _h3_laser["cls"].forward_attn_bnsd(
            param, q if valid == rows else q[:, :, :valid].contiguous(), k, v, None, scale)
        if head.shape[2] != valid or head.dtype != q.dtype:
            raise RuntimeError(f"unexpected laser output {tuple(head.shape)} {head.dtype}")
        if valid == rows:
            output = head
        else:
            output = torch.empty(q.shape[0], q.shape[1], rows, q.shape[3], dtype=q.dtype, device=q.device)
            output[:, :, :valid] = head
            output[:, :, valid:] = _h3_fia_bnsd(q[:, :, valid:].contiguous(), k, v, scale, op, valid)
        # Check once per shape, not once per process: the first call the DiT makes is
        # a short one, and a pass there would say nothing about the 16.5k square that
        # carries the run.
        if (rows, valid) not in _h3_laser["checked"]:
            _h3_laser["checked"].add((rows, valid))
            # The weights leave about 330 MiB free on a 61 GiB die, so the check runs
            # on a slice: a full-tensor comparison needs two fp32 copies of 237 MiB
            # each and fails with NPU out of memory. 2048 rows is 7.3M elements, which
            # is plenty for an RMS, and peaks around 73 MiB.
            probe = min(valid, _H3_LASER_PROBE_ROWS)
            reference = _h3_fia_bnsd(q[:, :, :probe].contiguous(), k, v, scale, op, valid).float()
            gap = ((output[:, :, :probe].float() - reference).pow(2).mean().sqrt()
                   / reference.pow(2).mean().sqrt()).item()
            del reference
            if not gap < _H3_LASER_MAX_REL:
                _h3_laser_dump(q, k, v, valid, scale)
                raise RuntimeError(f"laser and FIA differ by relative RMS {gap:.3e}")
            logger.info("H3 laser attention active: relative RMS against FIA %.3e", gap)
    except Exception as exc:  # noqa: BLE001 - one bad call sends the whole run back to FIA
        logger.warning("H3 laser attention rejected (%s); staying on FIA", exc)
        _h3_laser["state"] = False
        return None
    return output


def _h3_prefix_fia(query, key, value, valid, scale, op):
    # The SDPA control runs ALL queries (including padding) against the valid K/V prefix.
    # Slice before materializing BNSD. V may be a strided view of a fused QKV projection.
    q = query.transpose(1, 2).contiguous()
    k = key[:, :valid].transpose(1, 2).contiguous()
    v = value[:, :valid].transpose(1, 2).contiguous()
    laser = _h3_laser_prefix(q, k, v, valid, scale, op)
    if laser is not None:
        return laser.transpose(1, 2)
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
    rows = 32 if q.shape[0] % 32 == 0 else 16
    packed = _h3_rp_prepare(*pending["args"], value[0], rows)
    fused = packed is not None
    if not fused:
        packed = _h3_qk_prepare(pending, value[0], used)
    if packed is None:
        return None
    # This is the attention call the DiT actually makes: forward_npu returns here
    # before it ever reaches _h3_prefix_fia, because the packed QK path handles the
    # RoPE and the QK norm in the same call. packed is already (Q[1,28,total,128],
    # K[1,28,used,128], V[1,28,used,128]) in BNSD, which is what laser wants, so the
    # square-plus-tail split goes in right here rather than one layer further down.
    laser = _h3_laser_prefix(packed[0], packed[1], packed[2], used, scale, op)
    if laser is not None:
        pending["consumed"] = True
        logger.info_once("H3_QK_DIRECT active H3_LASER rows=%d direct=%s Q=%d valid=%d",
                         rows, _H3_FIA_DIRECT_BSND, q.shape[0], used)
        return laser.transpose(1, 2) if _H3_FIA_DIRECT_BSND else laser
    lengths = {"actual_seq_lengths_kv": [used]} if fused and q.shape[0] != used else {}
    raw, _ = op(*packed, num_heads=28, num_key_value_heads=28, **lengths,
                input_layout="BNSD_BSND" if _H3_FIA_DIRECT_BSND else "BNSD", scale=scale,
                pre_tokens=2147483647, next_tokens=2147483647, sparse_mode=0, inner_precise=0)
    if raw.dtype != query.dtype or raw.shape != (query.shape if _H3_FIA_DIRECT_BSND else packed[0].shape):
        raise RuntimeError("unexpected native QK direct output")
    pending["consumed"] = True
    if fused:
        logger.info_once("H3_QK_DIRECT active H3_ROPE_PACK mode=aligned rows=%d direct=%s inner_precise=0 "
                         "Q=%d valid=%d", rows, _H3_FIA_DIRECT_BSND, q.shape[0], used)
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
