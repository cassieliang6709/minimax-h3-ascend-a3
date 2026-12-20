#!/usr/bin/env python3
"""2-die TP2 E2E A/B benchmark: Triton MODE=4 vs Ascend C 3-kernel modulation family.

Runs inside `torchrun --nproc_per_node=2` against MiniMax-H3-Image (pure BF16):
  1) Loads the 2-die TP2 pipeline once with VLLM_OMNI_NPU_ADALN_PRECOMPUTE_FREE=1
     and ENABLE_LASER_ATTN=0 (4096x4096, 6 steps, guidance_scale=1.0).
  2) Runs warmup on both arms, then alternating AB/BA pairs on zh4k-001 & zh4k-002,
     toggling VLLM_OMNI_NPU_MODULATION_ASCENDC between "0" (Triton M4) and "1"
     (Ascend C) on the exact same loaded model and CPU generator seeds.
  3) Reports per-image infer_s, median/mean & paired deltas (ms and %), 4K PNG
     PSNR / SSIM / corr256 parity, optional ChineseCLIPScore, and saves raw JSON.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import importlib.util
import io
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from PIL import Image, ImageDraw

PROMPTS: dict[str, tuple[int, str]] = {
    "zh4k-001": (
        20269031,
        "傍晚的江城老街刚停暴雨，从石阶上方斜向下取景。近处屋檐还滴着水，潮湿青石缝里夹着落叶，一辆旧单车靠在带水珠的砖墙边。半坡有一间开着暖灯的面铺，竹蒸笼冒汽，穿透明雨衣的人收起红伞。远端高架和江面被冷蓝色雾气隔开。水洼同时倒映橙窗和云隙，保留漆皮剥落、伞骨、砖缝与电线交错的细节。",
    ),
    "zh4k-002": (
        20276950,
        "仿水下纪录片的广角画面，潜水员从画面右下侧用两束灯照亮陡峭的珊瑚礁。近处玫红海扇的网状骨骼、蓝紫色软珊瑚与白色沙粒清楚可辨，几条银鱼从断崖裂缝成群转向。中部一只海龟掠过橙色海绵，远处的礁壁随深度变成墨蓝。表现灯柱里的浮游颗粒、水面折射形成的光纹，以及不同深度的颜色衰减。",
    ),
}

ARMS = ("triton_m4", "ascendc")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2-die TP2 E2E A/B: Triton MODE=4 vs Ascend C modulation")
    p.add_argument(
        "--out",
        default="/opt/atomgit/minimax-h3-ascend-a3/evidence_out/p2_e2e_ascendc_ab/p2_e2e_ascendc_ab.json",
        help="Output path for raw JSON results",
    )
    p.add_argument("--png-dir", default="", help="Directory for 4K PNGs & compare sheets (default: <out parent>)")
    p.add_argument("--model", default="/home/model_weights/MiniMax-H3-Image", help="MiniMax-H3-Image weights path")
    p.add_argument("--vllm-omni-root", default="/opt/atomgit/h3_lab/vllm-omni", help="vllm-omni source root")
    p.add_argument("--pairs", type=int, default=3, help="Number of alternating AB/BA pairs per prompt")
    p.add_argument("--warmup", type=int, default=1, help="Number of warmup pairs before timed runs")
    p.add_argument("--prompts", default="zh4k-001,zh4k-002", help="Comma-separated prompt IDs")
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--height", type=int, default=4096)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--guidance-scale", type=float, default=1.0)
    p.add_argument("--vae-tile-batch", type=int, default=224)
    p.add_argument("--clip-dir", default="/opt/atomgit/chinese_clip_model", help="Local ChineseCLIP model directory")
    p.add_argument("--skip-clip", action="store_true", help="Skip ChineseCLIPScore evaluation")
    p.add_argument("--no-save-png", action="store_true", help="Do not write 4K PNGs or compare sheets to disk")
    p.add_argument("--no-fast-png", action="store_true", help="Use Pillow PNG encoder instead of vllm-omni fast encoder")
    return p.parse_args()


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    ya = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    yb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    h, w = ya.shape
    bh, bw = h // 8, w // 8
    ya = ya[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb = yb[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a, mu_b = ya.mean(axis=1), yb.mean(axis=1)
    var_a, var_b = ya.var(axis=1), yb.var(axis=1)
    cov_ab = ((ya - mu_a[:, None]) * (yb - mu_b[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float((num / den).mean())


def make_compare_sheet(img_a: Image.Image, img_b: Image.Image, out_path: Path, title: str) -> int:
    tw = 640
    at = img_a.resize((tw, tw), Image.Resampling.LANCZOS)
    bt = img_b.resize((tw, tw), Image.Resampling.LANCZOS)
    w, h = img_a.size
    box = (w // 2 - 256, h // 2 - 256, w // 2 + 256, h // 2 + 256)
    ac = img_a.crop(box).resize((tw, tw), Image.Resampling.NEAREST)
    bc = img_b.crop(box).resize((tw, tw), Image.Resampling.NEAREST)
    pad, hdr = 16, 36
    canvas = Image.new("RGB", (tw * 2 + pad * 3, tw * 2 + hdr + pad * 3), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 10),
        f"{title} | Left: Triton M4  Right: Ascend C | Top: 4K Full  Bottom: 1:1 Center Crop",
        fill=(235, 235, 235),
    )
    canvas.paste(at, (pad, hdr))
    canvas.paste(bt, (tw + pad * 2, hdr))
    canvas.paste(ac, (pad, hdr + tw + pad))
    canvas.paste(bc, (tw + pad * 2, hdr + tw + pad))
    for q in (82, 72, 62, 50):
        canvas.save(out_path, format="JPEG", quality=q, optimize=True)
        sz = out_path.stat().st_size
        if sz <= 480 * 1024:
            return sz
    return out_path.stat().st_size


def summarize_timing(tri_vals: list[float], asc_vals: list[float], paired_diffs_s: list[float]) -> dict:
    tri_med = statistics.median(tri_vals)
    asc_med = statistics.median(asc_vals)
    tri_mean = statistics.mean(tri_vals)
    asc_mean = statistics.mean(asc_vals)
    med_delta_ms = (asc_med - tri_med) * 1000.0
    mean_delta_ms = (asc_mean - tri_mean) * 1000.0
    paired_ms = [d * 1000.0 for d in paired_diffs_s]
    paired_pct = [(a - t) / t * 100.0 for t, a in zip(tri_vals, asc_vals)]
    return {
        "n_runs_per_arm": len(tri_vals),
        "triton_m4_s": {
            "median": round(tri_med, 4),
            "mean": round(tri_mean, 4),
            "min": round(min(tri_vals), 4),
            "max": round(max(tri_vals), 4),
            "stdev": round(statistics.stdev(tri_vals), 4) if len(tri_vals) > 1 else 0.0,
            "values": [round(v, 4) for v in tri_vals],
        },
        "ascendc_s": {
            "median": round(asc_med, 4),
            "mean": round(asc_mean, 4),
            "min": round(min(asc_vals), 4),
            "max": round(max(asc_vals), 4),
            "stdev": round(statistics.stdev(asc_vals), 4) if len(asc_vals) > 1 else 0.0,
            "values": [round(v, 4) for v in asc_vals],
        },
        "delta_ascendc_minus_triton_m4": {
            "median_ms": round(med_delta_ms, 2),
            "median_pct": round((asc_med - tri_med) / tri_med * 100.0, 3),
            "mean_ms": round(mean_delta_ms, 2),
            "mean_pct": round((asc_mean - tri_mean) / tri_mean * 100.0, 3),
            "paired_median_ms": round(statistics.median(paired_ms), 2),
            "paired_mean_ms": round(statistics.mean(paired_ms), 2),
            "paired_median_pct": round(statistics.median(paired_pct), 3),
            "paired_mean_pct": round(statistics.mean(paired_pct), 3),
            "paired_values_ms": [round(v, 2) for v in paired_ms],
            "speedup_median": round(tri_med / asc_med, 4),
            "speedup_mean": round(tri_mean / asc_mean, 4),
        },
    }


def eval_chinese_clip(clip_dir: Path, samples: list[tuple[str, str, Image.Image, Image.Image]]) -> dict:
    try:
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        has_local = (clip_dir / "config.json").is_file() and (
            (clip_dir / "model.safetensors").is_file() or (clip_dir / "pytorch_model.bin").is_file()
        )
        model_ref = str(clip_dir) if has_local else "OFA-Sys/chinese-clip-vit-base-patch16"
        proc = ChineseCLIPProcessor.from_pretrained(model_ref)
        model = ChineseCLIPModel.from_pretrained(model_ref)
        model.eval()
        scores: dict[str, dict] = {}
        with torch.no_grad():
            for sid, prompt, img_tri, img_asc in samples:
                row: dict[str, float] = {}
                for tag, img in (("triton_m4", img_tri), ("ascendc", img_asc)):
                    inp = proc(text=[prompt], images=img.convert("RGB"), return_tensors="pt", padding=True)
                    res = model(**inp)
                    imf = res.image_embeds / res.image_embeds.norm(dim=-1, keepdim=True)
                    txf = res.text_embeds / res.text_embeds.norm(dim=-1, keepdim=True)
                    row[tag] = round(float((imf * txf).sum().item()), 6)
                row["delta"] = round(row["ascendc"] - row["triton_m4"], 6)
                scores[sid] = row
        mean_tri = statistics.mean(r["triton_m4"] for r in scores.values())
        mean_asc = statistics.mean(r["ascendc"] for r in scores.values())
        return {
            "model_ref": model_ref,
            "device": "cpu",
            "scores": scores,
            "mean_triton_m4": round(mean_tri, 6),
            "mean_ascendc": round(mean_asc, 6),
            "mean_delta": round(mean_asc - mean_tri, 6),
        }
    except Exception as exc:
        return {"error": str(exc)}


def load_fast_png_encoder(vllm_omni_root: str):
    img_utils_path = Path(vllm_omni_root) / "vllm_omni/entrypoints/openai/image_api_utils.py"
    if not img_utils_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("h3_img_utils", str(img_utils_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_fixed_env() -> None:
    os.environ["VLLM_OMNI_NPU_ADALN_PRECOMPUTE_FREE"] = "1"
    os.environ["ENABLE_LASER_ATTN"] = "0"
    os.environ["VLLM_OMNI_NPU_H3_1PASS_RP"] = "1"
    os.environ["VLLM_OMNI_NPU_H3_COALESCED_RP"] = "1"
    os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = "4"
    os.environ["VLLM_OMNI_NPU_H3_CROSS_BLOCK_FUSE"] = "1"
    os.environ["VLLM_OMNI_NPU_H3_VAE_TRITON"] = "1"
    os.environ["VLLM_OMNI_NPU_H3_VAE_P2P"] = "1"
    os.environ["VLLM_OMNI_NPU_MODULATION_ASCENDC"] = "0"


def main() -> None:
    args = parse_args()
    if args.pairs < 1:
        raise ValueError("--pairs must be >= 1")
    selected_ids = [s.strip() for s in args.prompts.split(",") if s.strip()]
    for sid in selected_ids:
        if sid not in PROMPTS:
            raise ValueError(f"Unknown prompt ID {sid!r}; valid: {sorted(PROMPTS)}")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)

    apply_fixed_env()
    if args.vllm_omni_root not in sys.path:
        sys.path.insert(0, args.vllm_omni_root)
    img_utils = None if args.no_fast_png else load_fast_png_encoder(args.vllm_omni_root)

    from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        init_distributed_environment as omni_init_dist,
        initialize_model_parallel as omni_init_mp,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import (
        get_minimax_h3_image_post_process_func,
    )
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    out_path = Path(args.out)
    png_dir = Path(args.png_dir) if args.png_dir else out_path.parent
    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not args.no_save_png:
            png_dir.mkdir(parents=True, exist_ok=True)

    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    init_method = f"tcp://{master_addr}:{os.environ['MASTER_PORT']}"
    od_config = OmniDiffusionConfig.from_kwargs(
        model=args.model,
        num_gpus=world,
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=world, ulysses_degree=1, text_encoder_tp_size=world
        ),
        enforce_eager=True,
        cache_config={"minimax_h3_adaln_cache": True},
        diffusion_attention_config={
            "per_role": {
                "self": {"backend": "TORCH_SDPA"},
                "minimax_h3.token_refiner": {"backend": "TORCH_SDPA"},
            }
        },
        additional_config={"npu_deterministic": False, "minimax_h3_reuse_refined_text": True},
    )
    od_config.enrich_config()
    vllm_config = VllmConfig()

    runs: list[dict] = []
    captured_imgs: dict[str, dict[str, Image.Image]] = {sid: {} for sid in selected_ids}
    captured_paths: dict[str, dict[str, str | None]] = {sid: {} for sid in selected_ids}
    captured_hashes: dict[str, dict[str, dict[str, str]]] = {sid: {} for sid in selected_ids}
    peak_hbm: dict[str, dict[str, float]] = {arm: {} for arm in ARMS}

    t_load0 = time.perf_counter()
    with (
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config),
        set_current_vllm_config(vllm_config),
    ):
        omni_init_dist(world_size=world, rank=rank, distributed_init_method=init_method, local_rank=local_rank)
        omni_init_mp(tensor_parallel_size=world, ulysses_degree=1)
        loader = DiffusersPipelineLoader(LoadConfig(), od_config=od_config)
        pipeline = loader.load_model(load_device="npu", device=device)
        torch.npu.synchronize()
        dist.barrier()
        load_time_s = time.perf_counter() - t_load0
        post_fn = get_minimax_h3_image_post_process_func(od_config)

        import vllm_omni.diffusion.attention.backends.sdpa as sdpa_mod
        import vllm_omni.diffusion.layers.indexed_modulation as im_mod
        import vllm_omni.diffusion.models.minimax_h3.encoder as enc_mod

        sdpa_mod._H3_N8_COALESCED_RP_ENABLED = True
        sdpa_mod._H3_N10_1PASS_RP_ENABLED = True
        pipeline.vae.npu_decode_tile_batch = int(args.vae_tile_batch)
        enc_mod._NPU_TE_FUSED = True

        device_name = str(torch.npu.get_device_name(0))
        device_count = int(torch.npu.device_count())
        if rank == 0:
            print(
                f"PIPELINE_LOADED in {load_time_s:.2f}s | device={device_name} x{world} | "
                f"{args.width}x{args.height} steps={args.steps} pairs={args.pairs}",
                flush=True,
            )

        def gather_peak_hbm() -> dict[str, float]:
            local_gib = round(torch.npu.max_memory_allocated(device) / (1024 ** 3), 3)
            gathered: list[float | None] = [None] * world
            dist.all_gather_object(gathered, local_gib)
            return {f"die_{i}": float(v) for i, v in enumerate(gathered) if v is not None}

        def set_arm(arm: str) -> None:
            os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = "4"
            os.environ["VLLM_OMNI_NPU_MODULATION_ASCENDC"] = "1" if arm == "ascendc" else "0"

        def run_one(arm: str, phase: str, pair_idx: int, sid: str, capture: bool) -> dict | None:
            seed, prompt = PROMPTS[sid]
            set_arm(arm)
            req = DiffusionRequestBatch(
                requests=[
                    OmniDiffusionRequest(
                        prompt=prompt,
                        sampling_params=OmniDiffusionSamplingParams(
                            width=args.width,
                            height=args.height,
                            num_inference_steps=args.steps,
                            guidance_scale=args.guidance_scale,
                            num_outputs_per_prompt=1,
                            seed=seed,
                            generator_device="cpu",
                        ),
                        request_id=f"{phase}-p{pair_idx}-{arm}-{sid}",
                    )
                ]
            )
            counts_before = dict(getattr(im_mod, "_H3_ASCENDC_CALL_COUNTS", {}))
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            out = pipeline.forward(req)
            torch.npu.synchronize()
            dist.barrier()
            t1 = time.perf_counter()
            counts_after = dict(getattr(im_mod, "_H3_ASCENDC_CALL_COUNTS", {}))
            ascendc_calls = {k: counts_after.get(k, 0) - counts_before.get(k, 0) for k in counts_after}

            rec = None
            if rank == 0:
                imgs = post_fn(out.output, output_type="pil")
                pil_img = imgs[0].convert("RGB")
                if img_utils is not None:
                    b64 = img_utils.encode_image_base64_bytes_with_compression(pil_img, "png", 100)
                    png_bytes = base64.b64decode(b64)
                else:
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    png_bytes = buf.getvalue()
                t2 = time.perf_counter()
                decoded = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                assert decoded.size == (args.width, args.height), f"Unexpected size {decoded.size}"
                arr = np.asarray(decoded, dtype=np.uint8)
                png_sha = hashlib.sha256(png_bytes).hexdigest()
                rgb_sha = hashlib.sha256(arr.tobytes()).hexdigest()

                saved_path: Path | None = None
                if capture:
                    captured_imgs[sid][arm] = decoded
                    captured_hashes[sid][arm] = {"png_sha256": png_sha, "rgb_sha256": rgb_sha}
                    if not args.no_save_png:
                        saved_path = png_dir / f"{sid}_{arm}.png"
                        saved_path.write_bytes(png_bytes)
                    captured_paths[sid][arm] = str(saved_path) if saved_path else None

                rec = {
                    "phase": phase,
                    "pair_idx": pair_idx,
                    "arm": arm,
                    "ascendc_env": os.environ["VLLM_OMNI_NPU_MODULATION_ASCENDC"],
                    "ascendc_calls": ascendc_calls,
                    "session_id": sid,
                    "seed": seed,
                    "infer_s": round(t1 - t0, 4),
                    "png_encode_s": round(t2 - t1, 4),
                    "total_s": round(t2 - t0, 4),
                    "png_bytes": len(png_bytes),
                    "png_sha256": png_sha,
                    "rgb_sha256": rgb_sha,
                    "saved_png": str(saved_path) if saved_path else None,
                }
                print(
                    f"[{phase:6s} p={pair_idx} {arm:9s} {sid}] infer={rec['infer_s']:.4f}s "
                    f"png={rec['png_encode_s']:.3f}s ac={ascendc_calls} rgb_sha={rgb_sha[:12]}",
                    flush=True,
                )
            return rec

        # 1) Warmup both arms so Triton JIT and Ascend C .so/NPU caches are hot.
        warm_sid = selected_ids[0]
        for w in range(args.warmup):
            order = ARMS if w % 2 == 0 else (ARMS[1], ARMS[0])
            for arm in order:
                run_one(arm, "warmup", w, warm_sid, capture=False)

        # 2) Timed alternating AB/BA pairs on all selected prompts.
        for p_idx in range(args.pairs):
            order = ARMS if p_idx % 2 == 0 else (ARMS[1], ARMS[0])
            for sid in selected_ids:
                for arm in order:
                    if p_idx == 0 and sid == selected_ids[0]:
                        torch.npu.reset_peak_memory_stats(device)
                    rec = run_one(arm, "timed", p_idx, sid, capture=(p_idx == 0))
                    if p_idx == 0 and sid == selected_ids[0]:
                        peak_hbm[arm] = gather_peak_hbm()
                    if rank == 0 and rec is not None:
                        runs.append(rec)

        # Release pipeline before optional ChineseCLIP evaluation.
        del pipeline
        gc.collect()
        torch.npu.empty_cache()
        dist.barrier()

    if rank == 0:
        by_prompt: dict[str, dict] = {}
        all_tri: list[float] = []
        all_asc: list[float] = []
        all_paired_diffs: list[float] = []
        image_quality: dict[str, dict] = {}
        clip_inputs: list[tuple[str, str, Image.Image, Image.Image]] = []

        for sid in selected_ids:
            tri_by_pair = {r["pair_idx"]: r["infer_s"] for r in runs if r["session_id"] == sid and r["arm"] == "triton_m4"}
            asc_by_pair = {r["pair_idx"]: r["infer_s"] for r in runs if r["session_id"] == sid and r["arm"] == "ascendc"}
            pair_keys = sorted(set(tri_by_pair) & set(asc_by_pair))
            tri_vals = [tri_by_pair[k] for k in pair_keys]
            asc_vals = [asc_by_pair[k] for k in pair_keys]
            paired_diffs = [asc_by_pair[k] - tri_by_pair[k] for k in pair_keys]
            by_prompt[sid] = summarize_timing(tri_vals, asc_vals, paired_diffs)
            by_prompt[sid]["unique_rgb_sha256"] = {
                arm: sorted({r["rgb_sha256"] for r in runs if r["session_id"] == sid and r["arm"] == arm})
                for arm in ARMS
            }
            all_tri.extend(tri_vals)
            all_asc.extend(asc_vals)
            all_paired_diffs.extend(paired_diffs)

            img_tri = captured_imgs[sid]["triton_m4"]
            img_asc = captured_imgs[sid]["ascendc"]
            arr_tri = np.asarray(img_tri, dtype=np.uint8)
            arr_asc = np.asarray(img_asc, dtype=np.uint8)
            diff = np.abs(arr_tri.astype(np.float32) - arr_asc.astype(np.float32))
            psnr = compute_psnr(arr_tri, arr_asc)
            ssim = compute_ssim_luma(arr_tri, arr_asc)
            ds_tri = np.asarray(img_tri.resize((256, 256)), dtype=np.float32).ravel()
            ds_asc = np.asarray(img_asc.resize((256, 256)), dtype=np.float32).ravel()
            corr256 = float(np.corrcoef(ds_tri, ds_asc)[0, 1])

            sheet_path = None
            sheet_bytes = None
            if not args.no_save_png:
                sheet = png_dir / f"{sid}_triton_m4_vs_ascendc_compare.jpg"
                sheet_bytes = make_compare_sheet(img_tri, img_asc, sheet, sid)
                sheet_path = str(sheet)

            image_quality[sid] = {
                "triton_m4_png": captured_paths[sid].get("triton_m4"),
                "ascendc_png": captured_paths[sid].get("ascendc"),
                "rgb_byte_identical": captured_hashes[sid]["triton_m4"]["rgb_sha256"]
                == captured_hashes[sid]["ascendc"]["rgb_sha256"],
                "png_byte_identical": captured_hashes[sid]["triton_m4"]["png_sha256"]
                == captured_hashes[sid]["ascendc"]["png_sha256"],
                "psnr_db": "inf" if math.isinf(psnr) else round(psnr, 4),
                "ssim_luma": round(ssim, 6),
                "struct_corr256": round(corr256, 6),
                "mean_abs_px_diff": round(float(diff.mean()), 4),
                "max_abs_px_diff": float(diff.max()),
                "compare_sheet": sheet_path,
                "compare_sheet_bytes": sheet_bytes,
            }
            clip_inputs.append((sid, PROMPTS[sid][1], img_tri, img_asc))

        clip_res = {"skipped": True} if args.skip_clip else eval_chinese_clip(Path(args.clip_dir), clip_inputs)
        overall = summarize_timing(all_tri, all_asc, all_paired_diffs)
        env_snapshot = {
            k: os.environ.get(k)
            for k in sorted(os.environ)
            if k.startswith(("VLLM_OMNI_NPU_", "ENABLE_LASER_ATTN", "HCCL_"))
        }
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device_name": device_name,
            "device_count": device_count,
            "world_size": world,
            "model": args.model,
            "config": {
                "width": args.width,
                "height": args.height,
                "steps": args.steps,
                "guidance_scale": args.guidance_scale,
                "vae_tile_batch": args.vae_tile_batch,
                "warmup_pairs": args.warmup,
                "timed_pairs": args.pairs,
                "prompts": selected_ids,
                "schedule": "alternating AB/BA per pair (even=triton_m4->ascendc, odd=ascendc->triton_m4)",
            },
            "env_snapshot": env_snapshot,
            "model_load_s": round(load_time_s, 3),
            "peak_hbm_gib": peak_hbm,
            "overall": overall,
            "by_prompt": by_prompt,
            "image_quality_triton_m4_vs_ascendc": image_quality,
            "clip_evaluation": clip_res,
            "runs": runs,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        d = overall["delta_ascendc_minus_triton_m4"]
        print(
            f"P2_E2E_AB_DONE | TritonM4 med={overall['triton_m4_s']['median']:.4f}s "
            f"AscendC med={overall['ascendc_s']['median']:.4f}s "
            f"delta={d['median_ms']:+.2f}ms ({d['median_pct']:+.3f}%) "
            f"paired_med={d['paired_median_ms']:+.2f}ms | out={out_path}",
            flush=True,
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
