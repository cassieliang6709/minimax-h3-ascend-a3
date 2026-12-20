# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused indexed modulation with FP32 accumulation."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch
from torch.library import Library
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# Ascend CANN limits the launch coreDim to uint16.
_MAX_1D_GRID_SIZE = 65535
_GATE_BLOCK_N = 2048


def _iter_row_chunks(rows: int):
    for row_offset in range(0, rows, _MAX_1D_GRID_SIZE):
        yield row_offset, min(rows - row_offset, _MAX_1D_GRID_SIZE)


def _launch_row_chunks(kernel, rows: int, device_type: str, *args, **kwargs) -> None:
    if device_type != "npu":
        kernel[(rows,)](*args, 0, **kwargs)
        return
    for row_offset, chunk_rows in _iter_row_chunks(rows):
        kernel[(chunk_rows,)](*args, row_offset, **kwargs)


@triton.jit
def _indexed_scale_shift_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_x_row + columns,
        x * (1.0 + scale) + shift,
        mask=mask,
    )


@triton.jit
def _indexed_gate_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gate * other,
        mask=mask,
    )


@triton.jit
def _indexed_gate_column_tiled_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    block_n: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block_n + tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gate * other,
        mask=mask,
    )


@triton.jit
def _rms_norm_indexed_scale_shift_kernel(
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
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    # Keep RMSNorm and AdaLN intermediates in FP32 on every architecture.
    # Rounding the normalized value to BF16 before the affine transform
    # changes the fused computation, including values at rounding boundaries.
    normalized = x * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        output_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    residual = tl.load(residual_ptr + row * stride_residual_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns, mask=mask, other=0.0).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)

    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(updated * updated, axis=0) / hidden_size
    normalized = updated * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        modulated_out_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _gated_residual_tile(
    residual_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    columns,
    row,
    index,
    hidden_size: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
):
    """Return the gated residual of ``columns``, rounded to BF16 as the unfused path consumes it."""
    residual = tl.load(residual_ptr + row * stride_residual_row + columns).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns).to(tl.float32)
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated)
    return updated


@triton.jit
def _indexed_affine_tile(
    modulated_out_ptr,
    updated,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    columns,
    row,
    index,
    inv,
    hidden_size: tl.constexpr,
    stride_shift_row,
    stride_scale_row,
):
    """Normalize ``updated`` of ``columns`` and apply the indexed affine."""
    weight = tl.load(weight_ptr + columns).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns).to(tl.float32)
    normalized = updated * inv * weight
    output = normalized * (1.0 + scale) + shift
    tl.store(modulated_out_ptr + row * hidden_size + columns, output)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_npu_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
    tile: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` three times ``tile``.

    The whole-row kernel keeps every operand of a row live as fp32 over
    ``next_power_of_2(hidden_size)`` lanes, which spills out of the vector registers on
    Ascend NPU. Here a program still owns one row, but computes the gated residual and
    the affine on ``tile`` columns at a time. The variance is taken over the whole stored
    row with the same reduction as the whole-row kernel, so both kernels return the same
    tensors. The three gated residual tiles stay live from the first pass, so the affine
    needs no second read of the row; the variance still re-reads the stored row. The op
    selects this kernel only on the Ascend parts whose parity was measured, see
    ``_NPU_TILED_VERIFIED_SOC_PREFIXES``.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated1 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated2 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        2 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    whole = tl.load(residual_out_ptr + row * hidden_size + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(whole * whole, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _indexed_affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _indexed_affine_tile(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _indexed_affine_tile(
        modulated_out_ptr,
        updated2,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        2 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_npu_fastvar_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    tile: tl.constexpr,
):
    """Single-pass NPU tiled kernel: computes variance from the three live UB tiles,
    eliminating the second GM read of ``residual_out_ptr`` and the ``block_n`` UB buffer."""
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated1 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated2 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        2 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    variance = (
        tl.sum(updated0 * updated0, axis=0)
        + tl.sum(updated1 * updated1, axis=0)
        + tl.sum(updated2 * updated2, axis=0)
    ) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _indexed_affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _indexed_affine_tile(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _indexed_affine_tile(
        modulated_out_ptr,
        updated2,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        2 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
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
    """40-core persistent index-cached full-row BF16 modulation (0.480ms vs 0.809ms on 910C, 0 recompiles)."""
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
    return n


_H3_ASCENDC_HIDDEN_SIZE = 5376
_H3_ASCENDC_MAX_M = 3
_H3_ASCENDC_DEFAULT_EVIDENCE_DIR = "/opt/atomgit/minimax-h3-ascend-a3/evidence_out/ac_family"
_H3_ASCENDC_LIBS_CACHE: dict[str, dict[str, object]] = {}
_H3_ASCENDC_CDLLS: list[ctypes.CDLL] = []
_H3_ASCENDC_CALL_COUNTS: dict[str, int] = {"mod_v2": 0, "gate_mod": 0, "gate": 0}


def _h3_ascendc_stream() -> int:
    """Return raw aclrtStream after draining torch_npu's host task queue (TASK_QUEUE_ENABLE=1)."""
    import torch_npu
    idx = torch.npu.current_device()
    get_raw = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
    if get_raw is not None:
        return int(get_raw(idx))
    return int(torch.npu.current_stream().npu_stream)


def _h3_ascendc_lib_dir() -> str:
    env_dir = os.environ.get("H3_ASCENDC_LIB_DIR")
    if env_dir:
        return env_dir
    if os.path.isdir(_H3_ASCENDC_DEFAULT_EVIDENCE_DIR):
        return _H3_ASCENDC_DEFAULT_EVIDENCE_DIR
    here = Path(__file__).resolve()
    if len(here.parents) > 4:
        return str(here.parents[4] / "ascendc" / "build")
    return str(here.parent / "ascendc" / "build")


def _h3_ascendc_libs() -> dict[str, object]:
    """Lazily load verified Ascend C modulation kernels from H3_ASCENDC_LIB_DIR."""
    lib_dir = _h3_ascendc_lib_dir()
    cached = _H3_ASCENDC_LIBS_CACHE.get(lib_dir)
    if cached is not None:
        return cached

    specs = (
        (
            "mod_v2",
            "libh3mod_v2.so",
            "rms_norm_indexed_v2_launch",
            [ctypes.c_uint32, ctypes.c_void_p]
            + [ctypes.c_void_p] * 6
            + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
            + [ctypes.c_uint32, ctypes.c_uint32],
        ),
        (
            "gate_mod",
            "libh3gatemod.so",
            "indexed_gate_rms_norm_launch",
            [ctypes.c_uint32, ctypes.c_void_p]
            + [ctypes.c_void_p] * 9
            + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
            + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ),
        (
            "gate",
            "libh3gate.so",
            "indexed_gate_launch",
            [ctypes.c_uint32, ctypes.c_void_p]
            + [ctypes.c_void_p] * 5
            + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ),
    )

    loaded: dict[str, object] = {}
    for key, so_name, sym_name, argtypes in specs:
        so_path = os.path.join(lib_dir, so_name)
        if not os.path.isfile(so_path):
            logger.warning("Ascend C modulation kernel not found: %s (falling back to Triton)", so_path)
            continue
        try:
            lib = ctypes.CDLL(so_path)
            fn = getattr(lib, sym_name)
            fn.argtypes = argtypes
            fn.restype = None
            _H3_ASCENDC_CDLLS.append(lib)
            loaded[key] = fn
        except (OSError, AttributeError) as exc:
            logger.warning(
                "Failed to load Ascend C modulation kernel %s (%s): %s (falling back to Triton)",
                so_path,
                sym_name,
                exc,
            )

    if loaded:
        logger.info("Loaded Ascend C modulation kernels %s from %s", sorted(loaded.keys()), lib_dir)
    _H3_ASCENDC_LIBS_CACHE[lib_dir] = loaded
    return loaded

_NPU_TILED_VERIFIED_SOC_PREFIXES = ("ascend910_9382",)
_NPU_TILED_SOC_VERIFIED: dict[int, bool] = {}


def _npu_tiled_soc_verified(device: torch.device) -> bool:
    """Whether the tiled kernel's parity with the whole-row kernel was measured on ``device``'s part.

    The part is read once per device and then cached. A read that fails keeps the whole-row
    kernel and is not cached, so a part that becomes readable later is still resolved.
    Set ``VLLM_OMNI_NPU_MODULATION_TILED=1`` (or ``2`` for single-pass UB variance, ``0`` to disable)
    to override the part gate explicitly.
    """
    override = os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED")
    if override in ("1", "2", "4"):
        return True
    if override == "0":
        return False
    index = device.index if device.index is not None else torch.npu.current_device()
    verified = _NPU_TILED_SOC_VERIFIED.get(index)
    if verified is not None:
        return verified
    try:
        name = str(torch.npu.get_device_name(index)).lower()
    except Exception:
        return False
    verified = name.startswith(_NPU_TILED_VERIFIED_SOC_PREFIXES)
    _NPU_TILED_SOC_VERIFIED[index] = verified
    logger.info(
        "NPU modulation kernel: part '%s' uses the %s kernel",
        name,
        "tiled" if verified else "whole-row",
    )
    return verified


def indexed_scale_shift_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Apply indexed scale/shift in-place to a disposable contiguous input."""
    if x.is_cpu:
        x.copy_((x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype))
        return x
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    _launch_row_chunks(
        _indexed_scale_shift_kernel,
        rows,
        x.device.type,
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return x


def _indexed_gate_impl(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Return ``x + gate[indices] * other`` without indexed temporaries."""
    if x.is_cpu:
        return (x + gate.index_select(0, indices) * other).to(x.dtype)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    # Measured and checked bit-identical on NVIDIA only; ROCm keeps the row kernel.
    if x.device.type == "cuda" and torch.version.hip is None:
        _indexed_gate_column_tiled_kernel[(rows, triton.cdiv(hidden_size, _GATE_BLOCK_N))](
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
            block_n=_GATE_BLOCK_N,
            num_warps=4,
        )
        return output
    if (
        os.environ.get("VLLM_OMNI_NPU_MODULATION_ASCENDC") == "1"
        and x.device.type == "npu"
        and hidden_size == _H3_ASCENDC_HIDDEN_SIZE
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and other.dtype == torch.bfloat16
        and indices.dtype == torch.int64
        and x.is_contiguous()
        and gate.stride(-1) == 1
        and other.is_contiguous()
        and indices.is_contiguous()
        and output.is_contiguous()
        and 0 < gate.shape[0] <= _H3_ASCENDC_MAX_M
    ):
        launch_fn = _h3_ascendc_libs().get("gate")
        if launch_fn is not None:
            n_aiv = _h3_mod_aiv_cores()
            stream = _h3_ascendc_stream()
            launch_fn(
                n_aiv,
                ctypes.c_void_p(stream),
                ctypes.c_void_p(output.data_ptr()),
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(gate.data_ptr()),
                ctypes.c_void_p(other.data_ptr()),
                ctypes.c_void_p(indices.data_ptr()),
                rows,
                hidden_size,
                gate.shape[0],
                gate.stride(0),
            )
            _H3_ASCENDC_CALL_COUNTS["gate"] += 1
            return output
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
    return output


def _rms_norm_indexed_scale_shift_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse RMSNorm with an indexed affine transform."""
    if x.is_cpu:
        input_dtype = x.dtype
        normalized = x.float()
        variance = normalized.pow(2).mean(-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + eps)
        normalized = (weight.float() * normalized).to(input_dtype)
        return (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(input_dtype)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if rows:
        if (
            os.environ.get("VLLM_OMNI_NPU_MODULATION_ASCENDC") == "1"
            and x.device.type == "npu"
            and hidden_size == _H3_ASCENDC_HIDDEN_SIZE
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and shift.dtype == torch.bfloat16
            and scale.dtype == torch.bfloat16
            and indices.dtype == torch.int64
            and x.is_contiguous()
            and weight.is_contiguous()
            and shift.stride(-1) == 1
            and scale.stride(-1) == 1
            and indices.is_contiguous()
            and output.is_contiguous()
            and 0 < shift.shape[0] <= _H3_ASCENDC_MAX_M
            and scale.shape[0] == shift.shape[0]
        ):
            launch_fn = _h3_ascendc_libs().get("mod_v2")
            if launch_fn is not None:
                n_aiv = _h3_mod_aiv_cores()
                stream = _h3_ascendc_stream()
                launch_fn(
                    n_aiv,
                    ctypes.c_void_p(stream),
                    ctypes.c_void_p(output.data_ptr()),
                    ctypes.c_void_p(x.data_ptr()),
                    ctypes.c_void_p(weight.data_ptr()),
                    ctypes.c_void_p(shift.data_ptr()),
                    ctypes.c_void_p(scale.data_ptr()),
                    ctypes.c_void_p(indices.data_ptr()),
                    rows,
                    hidden_size,
                    shift.shape[0],
                    ctypes.c_float(eps),
                    ctypes.c_float(1.0 / hidden_size),
                    shift.stride(0),
                    scale.stride(0),
                )
                _H3_ASCENDC_CALL_COUNTS["mod_v2"] += 1
                return output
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
    return output


def _indexed_gate_rms_norm_scale_shift_impl(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse gated residual, the following RMSNorm, and AdaLN affine."""
    if residual.is_cpu:
        input_dtype = residual.dtype
        residual_out = (residual + gate.index_select(0, indices) * branch).to(input_dtype)
        normalized = residual_out.float()
        variance = normalized.pow(2).mean(-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + eps)
        normalized = (weight.float() * normalized).to(input_dtype)
        modulated_out = (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(
            input_dtype
        )
        return residual_out, modulated_out
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    rows, hidden_size = residual.shape
    args = (
        residual_out,
        modulated_out,
        residual,
        gate,
        branch,
        weight,
        shift,
        scale,
        indices,
        hidden_size,
        eps,
        residual.stride(0),
        gate.stride(0),
        branch.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
    )
    if rows:
        if (
            os.environ.get("VLLM_OMNI_NPU_MODULATION_ASCENDC") == "1"
            and residual.device.type == "npu"
            and hidden_size == _H3_ASCENDC_HIDDEN_SIZE
            and residual.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and branch.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and shift.dtype == torch.bfloat16
            and scale.dtype == torch.bfloat16
            and indices.dtype == torch.int64
            and residual.is_contiguous()
            and gate.stride(-1) == 1
            and branch.is_contiguous()
            and weight.is_contiguous()
            and shift.stride(-1) == 1
            and scale.stride(-1) == 1
            and indices.is_contiguous()
            and residual_out.is_contiguous()
            and modulated_out.is_contiguous()
            and gate.shape[0] > 0
            and shift.shape[0] == gate.shape[0]
            and scale.shape[0] == gate.shape[0]
        ):
            launch_fn = _h3_ascendc_libs().get("gate_mod")
            if launch_fn is not None:
                n_aiv = _h3_mod_aiv_cores()
                stream = _h3_ascendc_stream()
                launch_fn(
                    n_aiv,
                    ctypes.c_void_p(stream),
                    ctypes.c_void_p(residual_out.data_ptr()),
                    ctypes.c_void_p(modulated_out.data_ptr()),
                    ctypes.c_void_p(residual.data_ptr()),
                    ctypes.c_void_p(gate.data_ptr()),
                    ctypes.c_void_p(branch.data_ptr()),
                    ctypes.c_void_p(weight.data_ptr()),
                    ctypes.c_void_p(shift.data_ptr()),
                    ctypes.c_void_p(scale.data_ptr()),
                    ctypes.c_void_p(indices.data_ptr()),
                    rows,
                    hidden_size,
                    gate.shape[0],
                    ctypes.c_float(eps),
                    ctypes.c_float(1.0 / hidden_size),
                    gate.stride(0),
                    shift.stride(0),
                    scale.stride(0),
                )
                _H3_ASCENDC_CALL_COUNTS["gate_mod"] += 1
                return residual_out, modulated_out
        if (
            hidden_size == 3 * _NPU_TILED_BLOCK
            and residual.device.type == "npu"
            and residual.dtype == torch.bfloat16
            and _npu_tiled_soc_verified(residual.device)
        ):
            mod_mode = os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED")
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
                )
            else:
                _launch_row_chunks(
                    _indexed_gate_rms_norm_scale_shift_npu_kernel,
                    rows,
                    residual.device.type,
                    *args,
                    block_n=triton.next_power_of_2(hidden_size),
                    tile=_NPU_TILED_BLOCK,
                    num_warps=4,
                    num_stages=1,
                )
        else:
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_kernel,
                rows,
                residual.device.type,
                *args,
                block_n=triton.next_power_of_2(hidden_size),
                num_warps=8,
            )
    return residual_out, modulated_out


def _indexed_gate_fake(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x)


def _rms_norm_indexed_scale_shift_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x)


def _indexed_gate_rms_norm_scale_shift_fake(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(residual)


_OP_LIB = Library("vllm_omni", "FRAGMENT")
for _name, _impl, _fake in (
    ("indexed_gate", _indexed_gate_impl, _indexed_gate_fake),
    ("rms_norm_indexed_scale_shift", _rms_norm_indexed_scale_shift_impl, _rms_norm_indexed_scale_shift_fake),
    (
        "indexed_gate_rms_norm_scale_shift",
        _indexed_gate_rms_norm_scale_shift_impl,
        _indexed_gate_rms_norm_scale_shift_fake,
    ),
):
    if not hasattr(torch.ops.vllm_omni, _name):
        direct_register_custom_op(
            op_name=_name,
            op_func=_impl,
            fake_impl=_fake,
            mutates_args=[],
            target_lib=_OP_LIB,
        )


def indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Return ``x + gate[indices] * other`` without indexed temporaries."""
    if x.is_cpu:
        return _indexed_gate_impl(x, gate, other, indices)
    return torch.ops.vllm_omni.indexed_gate(x, gate, other, indices)


def rms_norm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse RMSNorm with an indexed affine transform."""
    if x.is_cpu:
        return _rms_norm_indexed_scale_shift_impl(x, weight, shift, scale, indices, eps)
    return torch.ops.vllm_omni.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)


def indexed_gate_rms_norm_scale_shift(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse gated residual, the following RMSNorm, and AdaLN affine."""
    if residual.is_cpu:
        return _indexed_gate_rms_norm_scale_shift_impl(residual, gate, branch, weight, shift, scale, indices, eps)
    return torch.ops.vllm_omni.indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, eps
    )


__all__ = [
    "indexed_gate",
    "indexed_gate_rms_norm_scale_shift",
    "indexed_scale_shift_",
    "rms_norm_indexed_scale_shift",
]
