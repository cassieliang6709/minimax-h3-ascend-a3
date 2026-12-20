# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3-Image: text-to-image and image editing on the H3 DiT.

The image release reuses the H3 DiT (``audio_enabled: false``) and Qwen3-VL
text encoder (loaded from the base MiniMax-H3 repository named in
``model_index.json``) with a native 2D-decoder VAE (``image_vae.py``). It is a
PDD checkpoint: ``pdd_fused_heads.safetensors`` holds one fused output head per
denoise step and ``pdd_config.json`` lists the sigma grid they were distilled
on, so every request runs exactly that many single-branch (CFG-distilled)
Euler steps.

Per request:

1. A request smaller than ``min_generation_area`` pixels (2048x2048 by
   default) is generated on a larger 32px-aligned canvas with the same aspect
   ratio and resized back to the requested size with LANCZOS after decoding.
2. One ``torch.Generator`` seeded with the request seed draws, in order, the
   target noise, each reference's anchor noise, and each reference's VAE
   posterior sample.
3. Qwen3-VL encodes ``Picture i: <image>`` per edit reference, then the prompt.
4. The packed ref2va layout carries text, the reference rows (pinned at the
   conditioning timestep) and the target rows; each step forwards the positive
   branch once and applies ``x += (sigma_k - sigma_{k+1}) * v`` to the target.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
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
    """N14.1: Skip text_encoder safetensors shards whose tensors are 100% unused (layers>=50 / lm_head / norm)."""
    if getattr(DiffusersPipelineLoader, "_h3_te_pruner_installed", False):
        return
    orig_prepare = getattr(DiffusersPipelineLoader, "_prepare_weights", None)
    if orig_prepare is None:
        return
    layer_re = _h3_re.compile(r"^model\.language_model\.layers\.(\d+)\.")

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
    DiffusersPipelineLoader._h3_te_pruner_installed = True  # type: ignore[attr-defined]
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import groupby
from math import sqrt
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_torch_threads_for_runtime

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportImageInput, SupportsComponentDiscovery
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.offloader import OffloadPlan
from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_executor.models.minimax_h3.preprocessing import (
    IMAGE_PAD,
    VISION_END,
    VISION_START,
)
from vllm_omni.platforms import current_omni_platform

from .denoise_loop import (
    MINIMAX_H3_AUDIO_ROW_WIDTH,
    MINIMAX_H3_IMGVID_COND_TIMESTEP,
    MiniMaxH3DenoiseBranch,
)
from .encoder import MiniMaxH3Qwen3VLEncoder
from .image_resize import resize_lanczos_uint8
from .image_vae import MiniMaxH3ImageVAE
from .minimax_h3_transformer import MiniMaxH3DiTModel
from .packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from .packed_tokens import minimax_h3_patchify_video_latent, minimax_h3_unpatchify_video_tokens
from .pipeline_minimax_h3 import MiniMaxH3Pipeline, _broadcast_tensor, _dit_rank_world

logger = init_logger(__name__)


def _h3_pack_column(layer, name, rank):
    import torch
    import torch_npu
    method=type(layer.quant_method)
    if method.__name__ not in ("AscendUnquantizedLinearMethod","UnquantizedLinearMethod"):
        raise RuntimeError("H3 native columns require the unquantized vLLM method")
    w=layer.weight
    if (torch.is_grad_enabled() or w.dtype!=torch.bfloat16 or w.device.type!="npu"
            or w.ndim!=2 or w.shape[0]%16 or w.shape[1]%16 or w.storage_offset()!=0
            or layer.bias is not None or not w.is_contiguous()):
        raise RuntimeError(f"unexpected native column weight {name} {w.shape} {w.dtype}")
    fmt=int(torch_npu.get_npu_format(w))
    if fmt not in (2,29):
        raise RuntimeError(f"unexpected native weight format {fmt}")
    if fmt==2:
        # Each worker runs single-threaded eager model forward. Limit the option to the conversion.
        get_option=lambda: torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
        prev=get_option()
        if prev not in (b"disable",b"enable"):
            raise RuntimeError("unknown NPU format setting")
        try:
            if prev==b"disable":
                torch.npu.config.allow_internal_format=True
            packed=torch_npu.npu_format_cast(w.detach(),29)
            torch.npu.current_stream().synchronize()
        finally:
            if prev==b"disable":
                torch.npu.config.allow_internal_format=False
        if (prev!=get_option() or int(torch_npu.get_npu_format(packed))!=29
                or packed.shape!=w.shape or packed.dtype!=w.dtype or packed.device!=w.device):
            raise RuntimeError("native BF16 weight layout unsupported")
        # Keep the Parameter and the existing vLLM method. The old ND tensor can be freed immediately.
        w.data=packed
        if int(torch_npu.get_npu_format(w))!=29:
            raise RuntimeError("NZ format lost during Parameter update")
    return fmt


def _h3_install_columns(transformer,rank,roles):
    import threading
    lock=threading.Lock()
    def wrap_col(layer,name):
        original=layer.forward
        def init_and_forward(x,*args,**kwargs):
            with lock:
                if layer.forward is init_and_forward:
                    before=_h3_pack_column(layer,name,rank)
                    if name.startswith(("blocks.0.","blocks.49.")):
                        logger.info("H3_NATIVE_NZ rank=%d layer=%s previous=%d BF16 NZ=29",rank,name,before)
                    layer.forward=original
            return original(x,*args,**kwargs)
        layer.forward=init_and_forward
    for i,b in enumerate(transformer.blocks):
        if "qkv" in roles:
            wrap_col(b.attn.qkv_proj,f"blocks.{i}.attn.qkv_proj")
        if "fc1" in roles:
            wrap_col(b.mlp.fc1,f"blocks.{i}.mlp.fc1")


def _h3_pack_row(layer, name, rank):
    import torch
    import torch_npu
    method=type(layer.quant_method)
    if method.__name__ not in ("AscendUnquantizedLinearMethod","UnquantizedLinearMethod"):
        raise RuntimeError("H3 native rows require the unquantized vLLM method")
    w=layer.weight
    if (torch.is_grad_enabled() or w.dtype!=torch.bfloat16 or w.device.type!="npu"
            or w.ndim!=2 or w.shape[0]%16 or w.shape[1]%16 or w.storage_offset()!=0
            or layer.bias is not None or not w.is_contiguous()):
        raise RuntimeError(f"unexpected native row weight {name} {w.shape} {w.dtype}")
    fmt=int(torch_npu.get_npu_format(w))
    if fmt not in (2,29):
        raise RuntimeError(f"unexpected native weight format {fmt}")
    if fmt==2:
        # Each worker runs single-threaded eager model forward. Limit the option to the conversion.
        get_option=lambda: torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
        prev=get_option()
        if prev not in (b"disable",b"enable"):
            raise RuntimeError("unknown NPU format setting")
        try:
            if prev==b"disable":
                torch.npu.config.allow_internal_format=True
            packed=torch_npu.npu_format_cast(w.detach(),29)
            torch.npu.current_stream().synchronize()
        finally:
            if prev==b"disable":
                torch.npu.config.allow_internal_format=False
        if (prev!=get_option() or int(torch_npu.get_npu_format(packed))!=29
                or packed.shape!=w.shape or packed.dtype!=w.dtype or packed.device!=w.device):
            raise RuntimeError("native BF16 weight layout unsupported")
        # Keep the Parameter and the existing vLLM method. The old ND tensor can be freed immediately.
        w.data=packed
        if int(torch_npu.get_npu_format(w))!=29:
            raise RuntimeError("NZ format lost during Parameter update")
    return fmt


def _h3_sequence_fc1(layer, rank, index, get_hcom):
    import torch_npu
    original = layer.forward
    announced = False

    def forward(x, *, _h3_local=False):
        nonlocal announced
        if not _h3_local:
            return original(x)
        w = layer.weight
        if (torch.is_grad_enabled() or x.ndim != 2 or x.dtype != torch.bfloat16
                or x.device != w.device or w.dtype != x.dtype or w.shape != (14336, 5376)
                or x.shape[1] != 5376 or layer.bias is not None or layer.tp_size != 2
                or layer.tp_rank != rank or layer.gather_output or not layer.return_bias
                or type(layer.quant_method).__name__ not in ("AscendUnquantizedLinearMethod", "UnquantizedLinearMethod")
                or getattr(layer, "custom_op", None) is not None or getattr(layer, "out_dtype", None) is not None):
            raise RuntimeError("H3 sequence FC1 requires the unmodified local BF16 column shard")
        x = x.contiguous()
        wt = w.t()
        if (int(torch_npu.get_npu_format(x)) != 2 or int(torch_npu.get_npu_format(wt)) not in (2, 29)
                or not get_hcom()):
            raise RuntimeError("H3 sequence FC1: incompatible layout or missing TP communicator")
        y, merged = torch_npu.npu_all_gather_base_mm(
            x, wt, get_hcom(), 2, gather_index=0, gather_output=True, comm_mode="aiv")
        if (merged.shape != (2*x.shape[0], x.shape[1]) or merged.dtype != x.dtype
                or y.dtype != x.dtype or y.shape != (2*x.shape[0], w.shape[0])):
            raise RuntimeError("H3 sequence FC1 returned incompatible shape or precision")
        del merged
        if not announced and index in (0, 49):
            logger.info("H3_AGMM rank=%d layer=%d local_rows=%d cols=%d format=%d", rank, index,
                        x.shape[0], w.shape[0], int(torch_npu.get_npu_format(wt)))
            announced = True
        return y, None

    layer.forward = forward


def _h3_qkv_split(layer, index, rank, group, get_hcom, fused):
    import torch.distributed as dist
    import torch_npu
    original = layer.forward
    announced = False

    def forward(x, *, _h3_qkv_local=False):
        nonlocal announced
        if not _h3_qkv_local:
            return original(x)
        if (x.device.type != "npu" or torch.is_grad_enabled() or x.ndim != 2
                or x.dtype != torch.bfloat16 or x.shape[1] != 5376):
            raise RuntimeError("invalid sharded QKV input")
        x = x.contiguous()
        if not fused:
            merged = x.new_empty((2*x.shape[0], x.shape[1]))
            dist.all_gather_into_tensor(merged, x, group=group)
            result, bias = original(merged)
        else:
            weight = layer.weight
            if (weight.shape != (10752, 5376) or weight.device != x.device or weight.dtype != x.dtype
                    or layer.bias is not None or layer.tp_size != 2 or layer.tp_rank != rank
                    or layer.gather_output or not layer.return_bias
                    or type(layer.quant_method).__name__ not in ("AscendUnquantizedLinearMethod", "UnquantizedLinearMethod")
                    or getattr(layer, "custom_op", None) is not None or getattr(layer, "out_dtype", None) is not None):
                raise RuntimeError("unexpected TP2 QKV weight or projection implementation")
            wt = weight.t()
            hcom = get_hcom()
            if (not hcom or int(torch_npu.get_npu_format(x)) != 2
                    or int(torch_npu.get_npu_format(wt)) not in (2, 29)):
                raise RuntimeError("invalid QKV layout or communicator")
            result, merged = torch_npu.npu_all_gather_base_mm(
                x, wt, hcom, 2, gather_index=0, gather_output=True, comm_mode="aiv")
            bias = None
        if (merged.shape != (2*x.shape[0], x.shape[1]) or merged.dtype != x.dtype or bias is not None
                or result.shape != (2*x.shape[0], 10752) or result.dtype != x.dtype):
            raise RuntimeError("QKV gather violated the full-sequence BF16 contract")
        del merged
        if not announced and index in (1, 49):
            logger.info("H3_QKV_SEQUENCE rank=%d layer=%d aiv=%d local_rows=%d full_rows=%d",
                        rank, index, int(fused), x.shape[0], result.shape[0])
            announced = True
        return result, None

    layer.forward = forward


def _install_a3_tp2_row_projections(transformer, mode, device):
    """Experiment on the two bias-free row projections of the image DiT."""
    if mode not in ("inspect", "fused"):
        raise ValueError(f"Unsupported H3_IMAGE_TP2_ROW={mode!r}")
    import torch.distributed as dist
    import torch_npu
    from vllm.distributed.parallel_state import get_tp_group

    if device.type != "npu":
        raise ValueError("H3_IMAGE_TP2_ROW requires an Ascend NPU")
    chip = torch.npu.get_device_name(device.index)
    if not ("910_93" in chip or "910C" in chip.upper()):
        raise ValueError(f"H3_IMAGE_TP2_ROW requires A3, found {chip}")
    tp = get_tp_group()
    group = tp.device_group
    rank = dist.get_rank(group)
    if (tp.world_size != 2 or dist.get_world_size(group) != 2 or rank != tp.rank_in_group
            or dist.get_backend(group) != "hccl"):
        raise ValueError("H3_IMAGE_TP2_ROW requires the two-rank HCCL tensor-parallel group")

    hcom = None

    def wrap(layer, name):
        original = layer.forward
        logged = False
        report_first_fusion = name.startswith("blocks.0.")
        row_nz = mode == "fused" and name.rsplit(".", 1)[-1] in ('fc2', 'out_proj')
        row_packed = False
        if mode == "fused":
            method = type(layer.quant_method)
            supported_methods = {
                ("vllm.model_executor.layers.linear", "UnquantizedLinearMethod"),
                ("vllm_ascend.ops.linear", "AscendUnquantizedLinearMethod"),
            }
            if ((method.__module__, method.__name__) not in supported_methods
                    or layer.tp_size != 2 or layer.tp_rank != rank or not layer.input_is_parallel
                    or not layer.reduce_results or layer.bias is not None or not layer.return_bias
                    or getattr(layer, "custom_op", None) is not None or getattr(layer, "out_dtype", None) is not None):
                raise ValueError(f"{name} is incompatible with the unquantized bias-free TP2 row projection")

        def forward(x, *, _h3_local=False):
            nonlocal logged, hcom, report_first_fusion, row_packed
            w = layer.weight
            if not logged:
                fmt = int(torch_npu.get_npu_format(w))
                if mode == "inspect" or name.startswith("blocks.0."):
                    logger.info(
                        "H3_TP2_ROW mode=%s rank=%d layer=%s method=%s shape=%s dtype=%s "
                        "weight_format=%s transposed_format=%s input_shape=%s input_format=%s allow_internal_format=%s",
                        mode, rank, name, type(layer.quant_method).__name__, tuple(w.shape), w.dtype, fmt,
                        int(torch_npu.get_npu_format(w.t())), tuple(x.shape), int(torch_npu.get_npu_format(x)),
                        getattr(torch.npu.config, "allow_internal_format", None),
                    )
                logged = True
            if mode == "inspect":
                return original(x)
            # M is identical on both TP ranks, as required by the original all-reduce.
            if x.ndim != 2 or x.shape[0] == 0 or x.shape[0] % 2:
                return original(x)
            if (torch.is_grad_enabled() or x.device != w.device or x.device != device
                    or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or w.ndim != 2
                    or not 256 <= x.shape[1] < 65535 or x.shape[1] != w.shape[1] or not w.is_contiguous()):
                raise ValueError(f"{name} requires inference on a local unquantized BF16 row shard")
            x = x.contiguous()
            if row_nz and not row_packed:
                before = _h3_pack_row(layer, name, rank)
                w = layer.weight
                if int(torch_npu.get_npu_format(w)) != 29:
                    raise RuntimeError(f"{name}: expected BF16 NZ row weight after packing")
                row_packed = True
                if name.startswith(("blocks.0.", "blocks.49.")):
                    logger.info("H3_ROW_NZ rank=%d layer=%s previous=%d BF16 NZ=29", rank, name, before)
            wt = w.t()
            # Direct FIA emits a dense 4-D buffer, then flattens the last two dimensions.
            x_format = int(torch_npu.get_npu_format(x))
            direct_fia = (x_format == 0 and name.endswith(".attn.out_proj") and x.ndim == 2
                          and x.shape[1] == 3584 and x.stride() == (3584,1) and x.storage_offset() == 0)
            if (x_format != 2 and not direct_fia) or int(torch_npu.get_npu_format(wt)) != (29 if row_nz else 2):
                raise ValueError(f"{name} input or transposed weight layout mismatch; use H3_IMAGE_TP2_ROW=inspect")
            if hcom is None:
                hcom = group._get_backend(device).get_hccl_comm_name(rank)
                if not hcom:
                    raise RuntimeError("HCCL tensor-parallel communicator name unavailable")
            shard = torch_npu.npu_mm_reduce_scatter_base(x, wt, hcom, 2, reduce_op="sum", comm_mode="aiv")
            if shard.shape != (x.shape[0] // 2, w.shape[0]) or shard.dtype != x.dtype:
                raise RuntimeError(f"{name} returned an unexpected TP shard {tuple(shard.shape)}, {shard.dtype}")
            if _h3_local:
                result = shard
            else:
                result = x.new_empty((x.shape[0], w.shape[0]))
                dist.all_gather_into_tensor(result, shard, group=group)
            if report_first_fusion:
                logger.info("H3_TP2_ROW fused rank=%d layer=%s rows=%d", rank, name, x.shape[0])
                report_first_fusion = False
            return result, None

        layer.forward = forward

    for index, block in enumerate(transformer.blocks):
        wrap(block.attn.out_proj, f"blocks.{index}.attn.out_proj")
        wrap(block.mlp.fc2, f"blocks.{index}.mlp.fc2")
        if mode == "fused":
            block._h3_sequence_rank = rank
            block._h3_sequence_group = group
            block._h3_qkv_ready = True
            _h3_qkv_split(block.attn.qkv_proj, index, rank, group, lambda: hcom, True)
            _h3_sequence_fc1(block.mlp.fc1, rank, index, lambda: hcom)

    if mode == 'fused':
        _h3_install_columns(transformer,rank,('fc1', 'qkv'))


MINIMAX_H3_IMAGE_PIXEL_GRID = 32
MINIMAX_H3_IMAGE_DEFAULT_MIN_GENERATION_AREA = 2048 * 2048
# 32x32 never enlarges a request; 4096x4096 is the top tier.
MINIMAX_H3_IMAGE_MIN_GENERATION_AREA_RANGE = (32 * 32, 4096 * 4096)
MINIMAX_H3_IMAGE_DEFAULT_SIZE = 1024
# A reference is resized to a 1024px short edge, so its aspect ratio bounds the
# pixels the Qwen preprocessing and the VAE encoder receive (a 32x16384 upload
# would otherwise become a 1024x524288 input). The output size is bounded by the
# server's --max-generated-image-size.
MINIMAX_H3_IMAGE_MAX_REFERENCE_ASPECT = 8
# Edit accepts up to 16 ordered references ("Picture 1" .. "Picture 16"); keep
# model_metadata's max_multimodal_image_inputs in sync.
MINIMAX_H3_IMAGE_MAX_REFERENCES = 16
# Edit references are resized per consumer so that their short edge lies in
# [min, max] (a short edge already inside keeps the original pixels).
MINIMAX_H3_IMAGE_QWEN_SHORT_EDGE = (1024, 1024)
MINIMAX_H3_IMAGE_VAE_SHORT_EDGE = (1024, 2048)
_TEXT_SEGMENT_MAX_TOKENS = 4096
_TEXT_TAG = 1
_VISUAL_TAG = 0
_LATENT_CHANNELS = 24
_PATCH = (1, 2, 2)


# ---------------------------------------------------------------------------
# Request geometry
# ---------------------------------------------------------------------------


def _nearest_grid_multiple(value: float, grid: int = MINIMAX_H3_IMAGE_PIXEL_GRID) -> int:
    # Python round: ties to even.
    return max(grid, int(round(value / grid)) * grid)


def minimax_h3_validate_min_generation_area(value: object) -> int:
    low, high = MINIMAX_H3_IMAGE_MIN_GENERATION_AREA_RANGE
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise OmniClientError(
            f"min_generation_area must be an integer pixel area within [{low}, {high}], got {value!r}"
        )
    return value


def minimax_h3_image_generation_canvas(width: int, height: int, min_generation_area: int | None) -> tuple[int, int]:
    """The 32px-aligned ``(width, height)`` the DiT generates for a request."""
    if min_generation_area is None:
        return width, height
    scale = max(1.0, sqrt(min_generation_area / (width * height)))
    return _nearest_grid_multiple(width * scale), _nearest_grid_multiple(height * scale)


def minimax_h3_image_reference_size(
    width: int, height: int, *, min_short_edge: int, max_short_edge: int
) -> tuple[int, int] | None:
    """Size of an edit reference for one consumer; None keeps the original pixels."""
    short_edge = min(width, height)
    if min_short_edge <= short_edge <= max_short_edge:
        return None
    bound = min_short_edge if short_edge < min_short_edge else max_short_edge
    scale = bound / short_edge
    return _nearest_grid_multiple(width * scale), _nearest_grid_multiple(height * scale)


def _bound_reference(image: Image.Image, bounds: tuple[int, int]) -> Image.Image:
    size = minimax_h3_image_reference_size(*image.size, min_short_edge=bounds[0], max_short_edge=bounds[1])
    if size is None or size == image.size:
        return image
    return image.resize(size, Image.Resampling.LANCZOS)


def minimax_h3_image_reference_grid(width: int, height: int) -> tuple[int, int]:
    """``(latent_h, latent_w)`` of an edit reference: 16px cells, even count."""
    return height // 16 // 2 * 2, width // 16 // 2 * 2


def minimax_h3_quantize_image(pixels: torch.Tensor) -> torch.Tensor:
    """Decoded ``[B, 3, H, W]`` pixels in [0, 1] to uint8, as the released writer
    quantizes them (truncating ``(x * 255).clamp(0, 255)``)."""
    return (pixels * 255).clamp(0, 255).to(torch.uint8)


def minimax_h3_resize_image_output(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resize uint8 ``[B, 3, H, W]`` images to ``width x height`` with PIL LANCZOS.

    The reference resizes the writer-quantized 8-bit image and hands back
    ``uint8 / 255``; that value quantizes back to the same byte, so the uint8
    result is returned directly.
    """
    if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected uint8 [B, 3, H, W] images, got {images.dtype} {list(images.shape)}")
    if images.is_cuda:
        # Same fixed-point arithmetic as Pillow, on the device (image_resize.py).
        return resize_lanczos_uint8(images, width, height)
    resized = []
    for image in images.permute(0, 2, 3, 1).contiguous().cpu().numpy():
        output = Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS)
        resized.append(torch.from_numpy(np.array(output)).permute(2, 0, 1))
    return torch.stack(resized)


def minimax_h3_image_pdd_grid(config: dict[str, Any]) -> tuple[float, ...]:
    """The validated ``sigmas`` of an image release's pdd_config.json."""
    sigmas, steps = config.get("sigmas"), config.get("num_inference_steps")
    if not isinstance(sigmas, list) or any(isinstance(s, bool) or not isinstance(s, (int, float)) for s in sigmas):
        raise ValueError(f"image pdd_config.json sigmas must be a list of numbers, got {sigmas!r}")
    sigmas = tuple(float(s) for s in sigmas)
    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or steps < 1
        or len(sigmas) != steps + 1
        or sigmas[0] != 1.0
        or sigmas[-1] != 0.0
        or any(a <= b for a, b in zip(sigmas, sigmas[1:]))
    ):
        raise ValueError(
            "image pdd_config.json sigmas must decrease strictly from 1.0 to 0.0 in "
            f"num_inference_steps + 1 points; got num_inference_steps={steps!r}, sigmas={list(sigmas)!r}"
        )
    return sigmas


def minimax_h3_image_run_sigmas(pdd_sigmas: Sequence[float]) -> list[float]:
    """The PDD grid as the loop runs it: each sigma rounded through its FP32 timestep."""
    timesteps = torch.tensor([1.0 - sigma for sigma in pdd_sigmas[:-1]], dtype=torch.float32)
    return torch.cat((1.0 - timesteps, torch.zeros(1, dtype=torch.float32))).tolist()


def minimax_h3_image_presentation(
    tokenizer: Any, *, prompt: str, image_token_counts: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Qwen input: per reference ``Picture i: `` and its image block, then the prompt.

    Each text segment is right-truncated to 4096 tokens and the ids are
    right-padded with 0 to a multiple of 8. Returns ``(padded_ids, tags,
    text_len)``; Qwen is causal, so the padding never changes the first
    ``text_len`` hidden states.
    """

    def text(value: str) -> list[int]:
        return list(tokenizer(value, add_special_tokens=False)["input_ids"])[:_TEXT_SEGMENT_MAX_TOKENS]

    ids: list[int] = []
    tags: list[int] = []
    start, end, pad = (tokenizer.convert_tokens_to_ids(token) for token in (VISION_START, VISION_END, IMAGE_PAD))
    for index, count in enumerate(image_token_counts, start=1):
        label = text(f"Picture {index}: ")
        ids += label
        tags += [_TEXT_TAG] * len(label)
        block = [start] + [pad] * int(count) + [end]
        ids += block
        tags += [_VISUAL_TAG] * len(block)
    body = text(prompt)
    ids += body
    tags += [_TEXT_TAG] * len(body)
    text_len = len(ids)
    padded = ids + [0] * (-text_len % 8)
    return torch.tensor(padded, dtype=torch.long), torch.tensor(tags, dtype=torch.long), text_len


def _require_reference_prefix(update_mask: torch.Tensor, n_cond: int) -> None:
    """The step below slices ``rows[n_cond:]``; that equals the packed
    ``update_mask`` selection only while the reference rows are a prefix."""
    mask = update_mask.view(-1).to(torch.bool).cpu()
    if int(mask.numel()) <= n_cond or mask[:n_cond].any() or not mask[n_cond:].all():
        raise RuntimeError(
            f"MiniMax-H3-Image expects {n_cond} reference rows before the target rows, "
            f"got update_mask with {int((~mask).sum())} condition rows out of {mask.numel()}"
        )


def _euler_target_step(rows: torch.Tensor, velocity: torch.Tensor, n_cond: int, delta: torch.Tensor) -> None:
    """In-place eta-0 Euler update of the target rows: ``x + (sigma_k - sigma_{k+1}) * v``.

    Algebraically equal to ``minimax_h3_euler_eta0_step`` on ``x0 = x + sigma_k * v``;
    kept in this form because it is the released sampler's arithmetic.
    """
    target = rows[n_cond:]
    target.copy_(target + delta * velocity[n_cond:].float())


def _image_packed_seq_len(used_rows: int) -> int:
    """Used rows (text + target + references) rounded up to 16, plus 16 rows."""
    return ((used_rows + 15) // 16) * 16 + 16


def _upright_rgb(image: Image.Image) -> Image.Image:
    if getattr(image, "n_frames", 1) != 1:
        raise OmniClientError("image reference must not be animated")
    return ImageOps.exif_transpose(image).convert("RGB")


def _load_reference(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        image = _upright_rgb(value)
    elif isinstance(value, (str, os.PathLike)):
        with Image.open(value) as source:
            image = _upright_rgb(source)
    else:
        raise OmniClientError(f"unsupported image reference type {type(value).__name__}")
    if min(image.size) < 32:
        raise OmniClientError("image reference must retain at least 32 pixels on each axis")
    if max(image.size) > MINIMAX_H3_IMAGE_MAX_REFERENCE_ASPECT * min(image.size):
        raise OmniClientError(
            f"image reference aspect ratio must be at most {MINIMAX_H3_IMAGE_MAX_REFERENCE_ASPECT}:1, "
            f"got {image.size[0]}x{image.size[1]}"
        )
    return image


def get_minimax_h3_image_post_process_func(od_config: OmniDiffusionConfig):
    del od_config

    def post_process_func(images: torch.Tensor, output_type: str = "pil"):
        if output_type == "latent":
            return images
        if images.dtype == torch.uint8 and images.ndim == 4 and images.shape[-1] == 3:
            # The pipeline's uint8 [B, H, W, 3] output.
            arrays = images.cpu().contiguous().numpy()
        else:
            if images.ndim == 3:
                images = images[None]
            if images.dtype != torch.uint8:
                # Truncating quantization, as the released writer.
                images = minimax_h3_quantize_image(images.float())
            arrays = images.cpu().permute(0, 2, 3, 1).contiguous().numpy()
        if output_type == "np":
            return arrays
        out_imgs: list[Image.Image] = []
        for array in arrays:
            if array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3 and array.flags.c_contiguous:
                img = Image.frombuffer("RGB", (array.shape[1], array.shape[0]), array, "raw", "RGB", 0, 1)
                img._vllm_omni_backing = array  # type: ignore[attr-defined]
                out_imgs.append(img)
            else:
                out_imgs.append(Image.fromarray(array))
        return out_imgs

    return post_process_func


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class MiniMaxH3ImagePipeline(
    nn.Module, SupportImageInput, SupportsComponentDiscovery, ProgressBarMixin, DiffusionPipelineProfilerMixin
):
    """MiniMax-H3-Image t2i / edit (one image per request)."""

    supports_request_batch: ClassVar[bool] = True
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]
    # Layerwise offload streams the DiT blocks and the Qwen3-VL encoder (the
    # same encoder class as MiniMax-H3). The image VAE stays resident: its
    # decode tiles replay CUDA graphs that capture the weight addresses.
    _offload_plan: ClassVar[OffloadPlan] = OffloadPlan(
        offload_submodules={"token_refiner": "blocks"},
        resident_dit_paths=frozenset({"transformer"}),
        encoder_component_types={"text_encoder": TEXT_ENCODER_COMPONENT},
        encoder_block_attrs={"text_encoder": ("vision.blocks", "text_model.layers")},
        on_demand_component_paths=frozenset({"text_encoder"}),
    )
    _PROFILER_TARGETS: ClassVar[list[str]] = ["_encode_text", "_encode_references", "_denoise", "vae.decode_latent"]

    # The text-encoder TP group helpers are shared with the video pipeline.
    _build_text_encoder_group = MiniMaxH3Pipeline._build_text_encoder_group
    _resident_dit_layers_on_device = MiniMaxH3Pipeline._resident_dit_layers_on_device
    # An offloaded text encoder is staged for the encode and released after it.
    _uses_manual_component_offload = MiniMaxH3Pipeline._uses_manual_component_offload
    _component_on_device = MiniMaxH3Pipeline._component_on_device

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        parallel = od_config.parallel_config
        if int(parallel.cfg_parallel_size) != 1:
            raise ValueError("MiniMax-H3-Image is CFG-distilled (one positive branch); cfg_parallel_size must be 1")
        if getattr(parallel, "use_hsdp", False):
            raise ValueError("MiniMax-H3-Image does not support HSDP")

        root = self._resolve_model_root(str(od_config.model), od_config.revision)
        self.model_root = root
        model_index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
        if model_index.get("_class_name") != "MiniMaxH3ImagePipeline":
            raise ValueError(f"{root} is not a MiniMaxH3ImagePipeline release")
        release = model_index.get("_minimax_h3") or {}
        if str(release.get("partition", "")).lower() != "image":
            raise ValueError(f"{root} is not a MiniMax H3 image release partition")
        self.supported_tasks = frozenset(str(task).lower() for task in release.get("tasks", ()))
        if not self.supported_tasks or not self.supported_tasks <= {"t2i", "edit"}:
            raise ValueError(f"MiniMax H3 image tasks must be a subset of t2i/edit, got {sorted(self.supported_tasks)}")
        heads = release.get("pdd_fused_heads")
        if not isinstance(heads, str) or not heads:
            raise ValueError("MiniMax-H3-Image serves PDD releases only: _minimax_h3.pdd_fused_heads is required")
        self.pdd_heads_path = root / heads
        self.pdd_sigmas = minimax_h3_image_pdd_grid(
            json.loads((self.pdd_heads_path.parent / "pdd_config.json").read_text(encoding="utf-8"))
        )
        self.num_steps = len(self.pdd_sigmas) - 1
        additional = od_config.additional_config or {}
        self.min_generation_area: int | None = additional.get(
            "min_generation_area", MINIMAX_H3_IMAGE_DEFAULT_MIN_GENERATION_AREA
        )
        if self.min_generation_area is not None:
            minimax_h3_validate_min_generation_area(self.min_generation_area)

        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(od_config.model),
                subfolder="transformer",
                revision=od_config.revision,
                prefix="transformer.",
                fall_back_to_pt=False,
            )
        ]
        # Honor --quantization (e.g. online fp8) for the DiT linears, as the video
        # pipeline does; the fused PDD heads stay FP32.
        from vllm_omni.quantization import resolve_component_quant_config

        transformer_quant_config = resolve_component_quant_config(od_config.quantization_config, "transformer")
        self.transformer = MiniMaxH3DiTModel(od_config, quant_config=transformer_quant_config)
        if mode := os.environ.get("H3_IMAGE_TP2_ROW"):
            _install_a3_tp2_row_projections(self.transformer, mode, self.device)
        if self.transformer.arch.audio_enabled:
            raise ValueError("MiniMax-H3-Image requires an audio-free DiT (audio_enabled: false)")

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(root), subfolder="tokenizer", local_files_only=True)
        self.processor = Qwen3VLProcessor.from_pretrained(str(root), subfolder="processor", local_files_only=True)

        dit_group, rank, dit_world = _dit_rank_world()
        self._dit_rank = rank
        # VAE tiles are spread over every DiT rank; each tile keeps its
        # single-rank kernels, so outputs do not depend on the rank count.
        tile_parallel = (od_config.additional_config or {}).get("vae_tile_parallel", True)
        if type(tile_parallel) is not bool:
            raise ValueError(f"vae_tile_parallel must be a bool, got {tile_parallel!r}")
        self._vae_group = dit_group if dit_world > 1 and tile_parallel else None
        # decode_latent only captures graphs on CUDA devices (CUDA and ROCm);
        # elsewhere (e.g. XPU) the tiles decode eagerly.
        self._vae_cuda_graph = (
            self.device.type == "cuda"
            and bool(getattr(od_config, "enable_cuda_graph_decode", True))
            and not bool(getattr(od_config, "enforce_eager", False))
        )
        tp_size = int(getattr(parallel, "text_encoder_tp_size", 1))
        if not 1 <= tp_size <= dit_world or 64 % tp_size or 8 % tp_size:
            raise ValueError(
                "text_encoder_tp_size must divide Qwen3-VL's 64 query / 8 KV heads and not exceed "
                f"the DiT group size ({dit_world}), got {tp_size}"
            )
        self.text_encoder_tp_size = tp_size
        self.text_encoder_group = self._build_text_encoder_group(tp_size)
        encoder_root = self._resolve_text_encoder_root(model_index, root)
        self.text_encoder = MiniMaxH3Qwen3VLEncoder(
            os.path.join(encoder_root, "text_encoder"),
            device=self.device,
            load_model=rank < tp_size,
            encoder_group=self.text_encoder_group,
        )
        if rank >= tp_size:
            # Ranks outside the text-encoder TP group hold no encoder weights.
            self._encoder_modules = []
            self._offload_plan = replace(
                self._offload_plan,
                encoder_component_types={},
                encoder_block_attrs={},
                on_demand_component_paths=frozenset(),
            )
        if rank < tp_size:
            _install_h3_te_dead_shard_pruner()
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=str(encoder_root),
                    subfolder="text_encoder",
                    revision=None,
                    prefix="text_encoder.",
                    fall_back_to_pt=False,
                )
            )
        cudnn_sdp = additional.get("text_encoder_cudnn_sdp", True)
        if type(cudnn_sdp) is not bool:
            raise ValueError(f"text_encoder_cudnn_sdp must be a bool, got {cudnn_sdp!r}")
        # False: same seed, same image across restarts, at a small cost in
        # agreement with the reference (MiniMaxH3Qwen3VLEncoder.cudnn_sdp).
        self.text_encoder.cudnn_sdp = cudnn_sdp
        self.vae = MiniMaxH3ImageVAE.from_pretrained(root / "vae").to(self.device)
        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler
        )

    def setup_compile(self) -> None:
        """Keep the DiT eager; CUDA graphs still replay the VAE tile decode.

        Each request packs its own text/reference/target row counts, so
        regional compilation of the DiT blocks recompiles past dynamo's limit
        and falls back to eager without a measured speedup, while changing
        the DiT numerics. The VAE graphs (``enable_cuda_graph_decode``) keep
        the eager kernels and are therefore output-preserving.
        """
        logger.info("MiniMax-H3-Image: DiT stays eager; VAE tile decode uses CUDA graphs: %s", self._vae_cuda_graph)

    # -- checkpoint resolution ----------------------------------------------

    @staticmethod
    def _resolve_model_root(model: str, revision: str | None) -> Path:
        if os.path.isdir(model):
            return Path(model)
        return Path(
            download_weights_from_hf_specific(
                model,
                None,
                ["model_index.json", "pdd_*", "tokenizer/*", "processor/*", "vae/*"],
                revision=revision,
            )
        )

    @staticmethod
    def _resolve_text_encoder_root(model_index: dict[str, Any], root: Path) -> str:
        """Root holding ``text_encoder/``: this release, or the base repository it names."""
        spec = model_index.get("text_encoder")
        source = spec[2] if isinstance(spec, list) and len(spec) == 3 and isinstance(spec[2], dict) else None
        if source is None:
            return str(root)
        repo, subfolder = source.get("pretrained_model_name_or_path"), source.get("subfolder")
        if subfolder != "text_encoder" or not isinstance(repo, str) or not repo:
            raise ValueError(f"unsupported MiniMax H3 image text_encoder source {source!r}")
        if (root / "text_encoder").is_dir():
            # The release bundles a copy of the base repository's text encoder
            # (same shards) while model_index.json still names the base repo.
            # Prefer the local copy: it needs no second download.
            logger.info("MiniMax-H3-Image: using bundled text_encoder/ instead of %s", repo)
            return str(root)
        if os.path.isdir(repo):
            return repo
        return download_weights_from_hf_specific(
            repo, None, ["text_encoder/*"], revision=source.get("revision"), require_all=True
        )

    # -- weights --------------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def component_of(item: tuple[str, torch.Tensor]) -> str:
            component = item[0].partition(".")[0]
            if component not in ("transformer", "text_encoder"):
                raise ValueError(f"unexpected MiniMax-H3-Image weight {item[0]!r}")
            return component

        loaded: set[str] = set()
        seen: set[str] = set()
        for component, group in groupby(weights, key=component_of):
            if component in seen:
                raise ValueError(f"MiniMax-H3-Image weight source {component!r} is not contiguous")
            seen.add(component)
            names = getattr(self, component).load_weights(
                (name[len(component) + 1 :], tensor) for name, tensor in group
            )
            loaded.update(f"{component}.{name}" for name in names)
        self.transformer.post_load_weights()
        steps = self.transformer.final_layer.load_fused_pdd_heads(str(self.pdd_heads_path))
        if (
            os.environ.get("VLLM_OMNI_NPU_ADALN_PRECOMPUTE_FREE", "1") != "0"
            and current_omni_platform.is_npu()
            and self.transformer.adaln_cache is not None
        ):
            self._precompute_and_free_pdd_adaln()
        if steps != self.num_steps:
            raise ValueError(f"{self.pdd_heads_path} holds {steps} heads, but pdd_config.json lists {self.num_steps}")
        logger.info("MiniMax-H3-Image: %d fused PDD output heads loaded from %s", steps, self.pdd_heads_path)
        loaded.update(f"vae.{name}" for name, _ in self.vae.named_parameters())
        # Startup is done: serve with vLLM's runtime CPU-thread policy. Each
        # rank otherwise keeps one OpenMP thread per core, and the per-request
        # host work (noise, Qwen image preprocessing, VAE input) spends tens of
        # milliseconds in spin-wait contention across the ranks.
        set_torch_threads_for_runtime()
        return loaded

    @torch.no_grad()
    def _precompute_and_free_pdd_adaln(self) -> None:
        """Precompute request-independent 6-step PDD AdaLN constants at startup and free 12.14 GiB/die."""
        sigmas = minimax_h3_image_run_sigmas(self.pdd_sigmas)
        cache = self.transformer.adaln_cache
        if cache is None:
            return
        total_bytes = 0
        for step in range(self.num_steps):
            t_val = 1.0 - sigmas[step]
            unique_t = torch.tensor([t_val], device=self.device, dtype=torch.float32)
            t_emb = self.transformer.time_embedder(unique_t)
            x_in = torch.nn.functional.silu(t_emb).to(torch.bfloat16)
            step_table: dict[str, torch.Tensor] = {}
            for block in self.transformer.blocks:
                proj = block.adaln_proj
                val = proj.linear(x_in)[0].detach().clone()
                step_table[proj._cache_name] = val
                total_bytes += val.numel() * val.element_size()
            fproj = self.transformer.final_layer.adaln_proj
            fval = fproj.linear(x_in)[0].detach().clone()
            step_table[fproj._cache_name] = fval
            total_bytes += fval.numel() * fval.element_size()
            cache.register_precomputed_step(step, step_table)
        freed_bytes = 0
        for block in self.transformer.blocks:
            lin = block.adaln_proj.linear
            if getattr(lin, "weight", None) is not None and lin.weight.numel() > 0:
                freed_bytes += lin.weight.numel() * lin.weight.element_size()
                lin.weight.data = lin.weight.new_empty((0,))
        flin = self.transformer.final_layer.adaln_proj.linear
        if getattr(flin, "weight", None) is not None and flin.weight.numel() > 0:
            freed_bytes += flin.weight.numel() * flin.weight.element_size()
            flin.weight.data = flin.weight.new_empty((0,))
        torch.npu.empty_cache()
        logger.info(
            "MiniMax-H3-Image N6 NPU: precomputed %d-step PDD AdaLN constants (%.1f MiB), freed %.2f GiB/die weights",
            self.num_steps,
            total_bytes / (1024**2),
            freed_bytes / (1024**3),
        )

    # -- request parsing -------------------------------------------------------

    def _parse_request(self, request: DiffusionRequestBatch) -> dict[str, Any]:
        if len(request.prompts) != 1:
            raise OmniClientError("MiniMax-H3-Image generates one image per request")
        return self._parse_single_request(request.prompts[0], request.sampling_params, is_dummy=request.is_dummy_run())

    def _parse_single_request(
        self, raw: Any, sampling: Any, *, is_dummy: bool = False
    ) -> dict[str, Any]:
        if isinstance(raw, str):
            prompt, media, negative = raw, {}, None
        else:
            prompt = raw.get("prompt")
            media = raw.get("multi_modal_data") or {}
            negative = raw.get("negative_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise OmniClientError("prompt must be a non-empty string")
        if negative:
            raise OmniClientError("negative_prompt is not supported: MiniMax-H3-Image runs one positive branch")
        if int(getattr(sampling, "num_outputs_per_prompt", 1) or 1) != 1:
            raise OmniClientError("MiniMax-H3-Image produces exactly one image per request")
        steps = sampling.num_inference_steps
        if is_dummy:
            # Startup warmup runs a prefix of the PDD grid and carries generic
            # CFG settings that a real request may not set.
            run_steps = min(max(1, int(steps or 1)), self.num_steps)
        else:
            if getattr(sampling, "guidance_scale_provided", False) and sampling.guidance_scale not in (None, 1, 1.0):
                raise OmniClientError("MiniMax-H3-Image is CFG-distilled: guidance_scale must be 1 or omitted")
            if steps is not None and steps != self.num_steps:
                raise OmniClientError(
                    f"this MiniMax-H3-Image PDD release has {self.num_steps} fused output heads, "
                    f"so num_inference_steps must be {self.num_steps} or omitted, got {steps!r}"
                )
            run_steps = self.num_steps
        images = media.get("image")
        images = [] if images is None else list(images) if isinstance(images, (list, tuple)) else [images]
        task = "edit" if images else "t2i"
        if task not in self.supported_tasks:
            raise OmniClientError(
                f"task {task!r} is not served by this release; declared {sorted(self.supported_tasks)}"
            )
        if len(images) > MINIMAX_H3_IMAGE_MAX_REFERENCES:
            raise OmniClientError(
                f"MiniMax-H3-Image accepts at most {MINIMAX_H3_IMAGE_MAX_REFERENCES} reference images, "
                f"got {len(images)}"
            )
        references = [_load_reference(image) for image in images]
        width = sampling.width if not getattr(sampling, "width_not_provided", False) else None
        height = sampling.height if not getattr(sampling, "height_not_provided", False) else None
        width = int(width or MINIMAX_H3_IMAGE_DEFAULT_SIZE)
        height = int(height or MINIMAX_H3_IMAGE_DEFAULT_SIZE)
        extra = getattr(sampling, "extra_args", None) or {}
        min_area = self.min_generation_area
        if "min_generation_area" in extra:
            if min_area is None:
                raise OmniClientError("min_generation_area is disabled on this server")
            min_area = minimax_h3_validate_min_generation_area(extra["min_generation_area"])
        if width < 1 or height < 1:
            raise OmniClientError("width and height must be positive")
        if min_area is None and (width % 32 or height % 32 or width < 32 or height < 32):
            raise OmniClientError("width and height must be multiples of 32 when min_generation_area is disabled")
        canvas_w, canvas_h = minimax_h3_image_generation_canvas(width, height, min_area)
        device = sampling.generator_device or current_omni_platform.device_type
        return {
            "prompt": prompt,
            "references": references,
            "width": width,
            "height": height,
            "canvas": (canvas_w, canvas_h),
            "seed": int(sampling.seed if sampling.seed is not None else 0),
            "steps": run_steps,
            "generator_device": "cpu" if device == "cpu" else current_omni_platform.device_type,
            "output_type": sampling.output_type or "pil",
        }

    # -- stages ----------------------------------------------------------------

    @staticmethod
    def _noise_rows(generator: torch.Generator, latent_h: int, latent_w: int) -> torch.Tensor:
        noise = torch.randn(
            1,
            _LATENT_CHANNELS,
            1,
            latent_h,
            latent_w,
            generator=generator,
            device=generator.device,
            dtype=torch.float32,
        )
        return minimax_h3_patchify_video_latent(noise.cpu(), patch_size=list(_PATCH))

    def _encode_text(self, prompt: str, references: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer-50 Qwen states of the positive presentation, on every DiT rank."""
        vision: dict[str, torch.Tensor] = {}
        counts: list[int] = []
        if references:
            images = [_bound_reference(image, MINIMAX_H3_IMAGE_QWEN_SHORT_EDGE) for image in references]
            processed = self.processor.image_processor(images=images, return_tensors="pt")
            vision = {key: processed[key] for key in ("pixel_values", "image_grid_thw")}
            merge = int(self.processor.image_processor.merge_size) ** 2
            counts = [int(row.prod()) // merge for row in vision["image_grid_thw"]]
        ids, tags, text_len = minimax_h3_image_presentation(self.tokenizer, prompt=prompt, image_token_counts=counts)
        hidden = None
        if self._dit_rank < self.text_encoder_tp_size:
            if getattr(self, "_model_cpu_offload_modules", None):
                hidden = self.text_encoder(ids, **vision)
            elif self._uses_manual_component_offload(self.text_encoder):
                with self._component_on_device(self.text_encoder):
                    hidden = self.text_encoder.encode_ids(ids, **vision)
            else:
                self.text_encoder.load_to_device()
                hidden = self.text_encoder.encode_ids(ids, **vision)
            hidden = hidden[:text_len]
        _, _, dit_world = _dit_rank_world()
        if self.text_encoder_tp_size < dit_world:
            hidden = _broadcast_tensor(hidden, dtype=torch.bfloat16, device=self.device)
        else:
            hidden = hidden.to(device=self.device, dtype=torch.bfloat16)
        if current_omni_platform.is_npu() and not self._uses_manual_component_offload(self.text_encoder):
            return hidden, tags
        return hidden.cpu(), tags

    def _encode_references(
        self, references: list[Image.Image], grids: list[tuple[int, int]], generator: torch.Generator
    ) -> list[torch.Tensor]:
        """Clean normalized rows of VAE-bounded edit references on their latent grids (draw 3)."""
        rows = []
        for image, (latent_h, latent_w) in zip(references, grids):
            latent = self.vae.encode_image_latent(image, generator=generator, group=self._vae_group).cpu()
            latent = self.vae.normalize_latent(latent[..., :latent_h, :latent_w])
            rows.append(minimax_h3_patchify_video_latent(latent, patch_size=list(_PATCH)).to(torch.float32))
        return rows

    def _denoise(
        self,
        *,
        hidden: torch.Tensor,
        text_tags: torch.Tensor,
        grids: list[tuple[int, int]],
        anchors: torch.Tensor,
        target_noise: torch.Tensor,
        latent_h: int,
        latent_w: int,
        num_steps: int,
    ) -> torch.Tensor:
        text_len = int(hidden.shape[0])
        blocks = [{"kind": "image", "latent_h": h, "latent_w": w} for h, w in grids]
        used = text_len + latent_h * latent_w // 4 + sum(h * w // 4 for h, w in grids)
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            text_len=text_len,
            latent_t=1,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=0,
            ref_blocks=blocks,
            seq_len=_image_packed_seq_len(used),
        )
        tags = packed["token_tags"].clone()
        tags[packed["text_pos"].view(-1)] = text_tags
        branch = MiniMaxH3DenoiseBranch(packed=packed, text_embeddings=hidden, token_tags=tags, device=self.device)
        branch.prepare_rope_table(self.transformer)
        n_cond = int(anchors.shape[0])
        _require_reference_prefix(packed["update_mask"], n_cond)
        anchors = anchors.to(self.device)
        video_rows = torch.cat((anchors, target_noise.to(self.device)), dim=0)
        audio_rows = torch.empty((0, MINIMAX_H3_AUDIO_ROW_WIDTH), device=self.device, dtype=torch.float32)
        sigmas = minimax_h3_image_run_sigmas(self.pdd_sigmas)
        sigma_values = torch.tensor(sigmas, dtype=torch.float32, device=self.device)
        deltas = sigma_values[:-1] - sigma_values[1:]
        with self.progress_bar(total=num_steps) as progress_bar:
            for step in range(num_steps):
                check_request_cancellation()
                t = 1.0 - sigmas[step]
                kwargs = branch.forward_kwargs(
                    video_rows=video_rows,
                    audio_rows=audio_rows,
                    t_video=t,
                    t_audio=t,
                    imgvid_cond_timestep=MINIMAX_H3_IMGVID_COND_TIMESTEP,
                    audio_ref_cond_timestep=1.0,
                )
                # Only the target rows are read back below, and the update
                # writes only them, so the anchor rows need neither re-copying
                # nor a zeroed velocity.
                kwargs["skip_mask_out_condition"] = True
                velocity, _ = self.transformer(pdd_step=step, **kwargs)
                _euler_target_step(video_rows, velocity, n_cond, deltas[step])
                progress_bar.update()
        self.transformer._refined_text_cache = None
        self.transformer._embed_row_indices_cache = None
        return video_rows[n_cond:]

    def _denoise_batch(
        self,
        *,
        hiddens: list[torch.Tensor],
        text_tags_list: list[torch.Tensor],
        target_noises: list[torch.Tensor],
        latent_h: int,
        latent_w: int,
        num_steps: int,
    ) -> list[torch.Tensor]:
        """Run B independent T2I requests through 6-step DiT in one batched forward (strict zero cross-request isolation)."""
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
        """Serve B >= 2 concurrent requests via batched DiT + pipelined 4K VAE/D2H."""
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
        parsed = self._parse_request(request)
        canvas_w, canvas_h = parsed["canvas"]
        latent_h, latent_w = canvas_h // 16, canvas_w // 16
        references = parsed["references"]

        generator = torch.Generator(device=parsed["generator_device"]).manual_seed(parsed["seed"])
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
            hidden, text_tags = self._encode_text(parsed["prompt"], references)
        # DLO keeps resident DiT layers on the host outside the denoise loop.
        with self._resident_dit_layers_on_device():
            target = self._denoise(
                hidden=hidden,
                text_tags=text_tags,
                grids=grids,
                anchors=anchors,
                target_noise=target_noise,
                latent_h=latent_h,
                latent_w=latent_w,
                num_steps=parsed["steps"],
            )
        latent = minimax_h3_unpatchify_video_tokens(
            target.float(), latent_shape=(1, latent_h // 2, latent_w // 2, _LATENT_CHANNELS), patch_size=_PATCH
        )
        if parsed["output_type"] == "latent":
            return DiffusionOutput(output=latent)
        check_request_cancellation()
        rank0_vae = (
            self._vae_group is not None
            and os.environ.get("VLLM_OMNI_NPU_H3_RANK0_VAE_POST", "1") != "0"
        )
        pixels = self.vae.decode_latent(
            latent,
            group=self._vae_group,
            use_cuda_graph=self._vae_cuda_graph,
            rank0_only=rank0_vae,
        )
        if pixels is None:
            return DiffusionOutput(output=torch.empty((1, 1, 1, 3), dtype=torch.uint8))
        # Quantize on the device (the same FP32 arithmetic as on the host) so
        # only uint8 bytes cross to the host.
        pixels = minimax_h3_quantize_image(pixels)
        if (canvas_w, canvas_h) != (parsed["width"], parsed["height"]):
            pixels = minimax_h3_resize_image_output(pixels, parsed["width"], parsed["height"])
        # Hand the host uint8 HWC images: the writer needs no layout copy.
        pixels = pixels.permute(0, 2, 3, 1).contiguous().cpu()
        return DiffusionOutput(output=pixels)


__all__ = [
    "MiniMaxH3ImagePipeline",
    "get_minimax_h3_image_post_process_func",
    "minimax_h3_image_generation_canvas",
    "minimax_h3_image_pdd_grid",
    "minimax_h3_image_presentation",
]
