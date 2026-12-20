#!/usr/bin/env python3
"""P0-2 + P1 real-hardware collector on 2x Ascend 910C (TP2, pure BF16 lossless).

Runs inside `torchrun --nproc_per_node=2` against `/home/model_weights/MiniMax-H3-Image`:
  1) Loads full 2-die TP2 MiniMax-H3-Image pipeline once (recording cold-load seconds).
  2) P0-2 Baseline (all custom overlay fusions OFF, VAE tile batch=32):
     warmup + zh4k-001 & zh4k-002 lossless 4096x4096 PNG capture.
  3) P0-2 Optimized (compliant BF16 overlay stack ON: 1PASS_RP, MOD=4, XB_FUSE,
     VAE_TRITON, VAE_B=224, VAE_P2P, TE_FUSED, HCCL=AIV; Laser OFF):
     warmup + zh4k-001 & zh4k-002 lossless 4096x4096 PNG capture.
  4) P0-2 Analysis on Rank 0: PSNR, SSIM, struct_corr256, <500KB visual comparison
     sheets (full + 1:1 center crop), and ChineseCLIPScore on all 4 PNGs.
  5) P1 Regression on Optimized config: 15 alternating 4K images (exact serialized
     H3_MAX_NUM_SEQS=1 workload), recording total time, mean/P50/P95/P99, errors,
     deterministic hashes, per-die peak HBM, and live npu-smi snapshot.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from PIL import Image, ImageDraw

PROMPTS = [
    (
        "zh4k-001",
        20269031,
        "傍晚的江城老街刚停暴雨，从石阶上方斜向下取景。近处屋檐还滴着水，潮湿青石缝里夹着落叶，一辆旧单车靠在带水珠的砖墙边。半坡有一间开着暖灯的面铺，竹蒸笼冒汽，穿透明雨衣的人收起红伞。远端高架和江面被冷蓝色雾气隔开。水洼同时倒映橙窗和云隙，保留漆皮剥落、伞骨、砖缝与电线交错的细节。",
    ),
    (
        "zh4k-002",
        20276950,
        "仿水下纪录片的广角画面，潜水员从画面右下侧用两束灯照亮陡峭的珊瑚礁。近处玫红海扇的网状骨骼、蓝紫色软珊瑚与白色沙粒清楚可辨，几条银鱼从断崖裂缝成群转向。中部一只海龟掠过橙色海绵，远处的礁壁随深度变成墨蓝。表现灯柱里的浮游颗粒、水面折射形成的光纹，以及不同深度的颜色衰减。",
    ),
]


def percentile(vals: list[float], p: float) -> float:
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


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
    return float((((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))).mean())


def make_compare_sheet(base_img: Image.Image, opt_img: Image.Image, out_path: Path, title: str) -> int:
    tw = 640
    bt = base_img.resize((tw, tw), Image.Resampling.LANCZOS)
    ot = opt_img.resize((tw, tw), Image.Resampling.LANCZOS)
    w, h = base_img.size
    box = (w // 2 - 256, h // 2 - 256, w // 2 + 256, h // 2 + 256)
    bc = base_img.crop(box).resize((tw, tw), Image.Resampling.NEAREST)
    oc = opt_img.crop(box).resize((tw, tw), Image.Resampling.NEAREST)
    pad, hdr = 16, 36
    canvas = Image.new("RGB", (tw * 2 + pad * 3, tw * 2 + hdr + pad * 3), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"{title} | Left: Baseline  Right: Optimized | Top: 4K Full  Bottom: 1:1 Center Crop", fill=(235, 235, 235))
    canvas.paste(bt, (pad, hdr))
    canvas.paste(ot, (tw + pad * 2, hdr))
    canvas.paste(bc, (pad, hdr + tw + pad))
    canvas.paste(oc, (tw + pad * 2, hdr + tw + pad))
    for q in (82, 72, 62, 50):
        canvas.save(out_path, format="JPEG", quality=q, optimize=True)
        sz = out_path.stat().st_size
        if sz <= 480 * 1024:
            return sz
    return out_path.stat().st_size


def eval_chinese_clip(clip_dir: Path, samples: dict) -> dict:
    # Wait up to 60s if background download is finishing
    for _ in range(30):
        if (clip_dir / "config.json").is_file() and (
            (clip_dir / "model.safetensors").is_file() or (clip_dir / "pytorch_model.bin").is_file()
        ):
            break
        time.sleep(2)
    try:
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        model_ref = str(clip_dir) if (clip_dir / "config.json").is_file() else "OFA-Sys/chinese-clip-vit-base-patch16"
        proc = ChineseCLIPProcessor.from_pretrained(model_ref)
        model = ChineseCLIPModel.from_pretrained(model_ref)
        model.eval()
        out_scores = {}
        with torch.no_grad():
            for sid, prompt, bp, op in samples:
                row = {}
                for tag, p in (("baseline", bp), ("optimized", op)):
                    img = Image.open(p).convert("RGB")
                    inp = proc(text=[prompt], images=img, return_tensors="pt", padding=True)
                    res = model(**inp)
                    imf = res.image_embeds / res.image_embeds.norm(dim=-1, keepdim=True)
                    txf = res.text_embeds / res.text_embeds.norm(dim=-1, keepdim=True)
                    row[tag] = round(float((imf * txf).sum().item()), 6)
                row["delta"] = round(row["optimized"] - row["baseline"], 6)
                out_scores[sid] = row
        return {"model": "OFA-Sys/chinese-clip-vit-base-patch16", "scores": out_scores}
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)

    sys.path.insert(0, "/opt/atomgit/h3_lab/vllm-omni")
    img_utils_path = "/opt/atomgit/h3_lab/vllm-omni/vllm_omni/entrypoints/openai/image_api_utils.py"
    spec = importlib.util.spec_from_file_location("h3_img_utils", img_utils_path)
    img_utils = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(img_utils)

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

    out_dir = Path(os.environ.get("OUT_DIR", "/opt/atomgit/minimax-h3-ascend-a3/evidence_out/p0_2_p1"))
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    init_method = f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}"
    od_config = OmniDiffusionConfig.from_kwargs(
        model="/home/model_weights/MiniMax-H3-Image",
        num_gpus=2,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=2, ulysses_degree=1, text_encoder_tp_size=2),
        enforce_eager=True,
        cache_config={"minimax_h3_adaln_cache": True},
        diffusion_attention_config={
            "per_role": {"self": {"backend": "TORCH_SDPA"}, "minimax_h3.token_refiner": {"backend": "TORCH_SDPA"}}
        },
        additional_config={"npu_deterministic": False, "minimax_h3_reuse_refined_text": True},
    )
    od_config.enrich_config()
    vllm_config = VllmConfig()

    t_load0 = time.perf_counter()
    with (
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config),
        set_current_vllm_config(vllm_config),
    ):
        omni_init_dist(world_size=world, rank=rank, distributed_init_method=init_method, local_rank=local_rank)
        omni_init_mp(tensor_parallel_size=2, ulysses_degree=1)
        loader = DiffusersPipelineLoader(LoadConfig(), od_config=od_config)
        pipeline = loader.load_model(load_device="npu", device=device)
        torch.npu.synchronize()
        dist.barrier()
        load_time_s = time.perf_counter() - t_load0
        post_fn = get_minimax_h3_image_post_process_func(od_config)

        import vllm_omni.diffusion.attention.backends.sdpa as sdpa_mod
        import vllm_omni.diffusion.models.minimax_h3.encoder as enc_mod

        if rank == 0:
            print(f"PIPELINE_LOADED in {load_time_s:.2f}s | device={torch.npu.get_device_name(0)}", flush=True)

        def gather_peak_hbm() -> dict[str, float]:
            local_gib = round(torch.npu.max_memory_allocated(device) / (1024 ** 3), 3)
            gathered = [None] * world
            dist.all_gather_object(gathered, local_gib)
            return {f"die_{i}": v for i, v in enumerate(gathered)}

        def set_mode(*, one_pass_rp, coalesced_rp, mod_tiled, xb_fuse, vae_triton, vae_b, vae_p2p, te_fused):
            sdpa_mod._H3_N8_COALESCED_RP_ENABLED = bool(coalesced_rp)
            sdpa_mod._H3_N10_1PASS_RP_ENABLED = bool(one_pass_rp)
            os.environ["VLLM_OMNI_NPU_H3_1PASS_RP"] = "1" if one_pass_rp else "0"
            os.environ["VLLM_OMNI_NPU_H3_COALESCED_RP"] = "1" if coalesced_rp else "0"
            os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = str(mod_tiled)
            os.environ["VLLM_OMNI_NPU_H3_CROSS_BLOCK_FUSE"] = "1" if xb_fuse else "0"
            os.environ["VLLM_OMNI_NPU_H3_VAE_TRITON"] = "1" if vae_triton else "0"
            pipeline.vae.npu_decode_tile_batch = int(vae_b)
            os.environ["VLLM_OMNI_NPU_H3_VAE_P2P"] = "1" if vae_p2p else "0"
            enc_mod._NPU_TE_FUSED = bool(te_fused)

        def run_one(tag: str, sid: str, seed: int, prompt: str, save_png: Path | None = None, fast_png: bool = True):
            req = DiffusionRequestBatch(
                requests=[
                    OmniDiffusionRequest(
                        prompt=prompt,
                        sampling_params=OmniDiffusionSamplingParams(
                            width=4096,
                            height=4096,
                            num_inference_steps=6,
                            guidance_scale=1.0,
                            num_outputs_per_prompt=1,
                            seed=seed,
                            generator_device="cpu",
                        ),
                        request_id=f"{tag}-{sid}",
                    )
                ]
            )
            torch.npu.synchronize()
            dist.barrier()
            s0 = time.perf_counter()
            out = pipeline.forward(req)
            torch.npu.synchronize()
            dist.barrier()
            s1 = time.perf_counter()
            rec = None
            if rank == 0:
                imgs = post_fn(out.output, output_type="pil")
                if fast_png:
                    b64 = img_utils.encode_image_base64_bytes_with_compression(imgs[0], "png", 100)
                    png_bytes = base64.b64decode(b64)
                else:
                    buf = io.BytesIO()
                    imgs[0].save(buf, format="PNG")
                    png_bytes = buf.getvalue()
                s2 = time.perf_counter()
                im = Image.open(io.BytesIO(png_bytes))
                assert im.format == "PNG" and im.size == (4096, 4096)
                arr = np.asarray(im, dtype=np.uint8)
                png_sha = hashlib.sha256(png_bytes).hexdigest()
                rgb_sha = hashlib.sha256(arr.tobytes()).hexdigest()
                if save_png is not None:
                    save_png.write_bytes(png_bytes)
                rec = {
                    "tag": tag,
                    "session_id": sid,
                    "seed": seed,
                    "infer_s": round(s1 - s0, 4),
                    "png_encode_s": round(s2 - s1, 4),
                    "total_s": round(s2 - s0, 4),
                    "png_bytes": len(png_bytes),
                    "png_sha256": png_sha,
                    "rgb_sha256": rgb_sha,
                    "path": str(save_png) if save_png else None,
                }
                print(
                    f"[{tag:9s} {sid}] infer={rec['infer_s']:.3f}s png={rec['png_encode_s']:.3f}s "
                    f"tot={rec['total_s']:.3f}s bytes={rec['png_bytes']} sha256={png_sha[:16]}",
                    flush=True,
                )
            return rec

        # === P0-2A: BASELINE ===
        set_mode(
            one_pass_rp=False, coalesced_rp=False, mod_tiled=0, xb_fuse=False,
            vae_triton=False, vae_b=32, vae_p2p=False, te_fused=False,
        )
        torch.npu.reset_peak_memory_stats(device)
        run_one("base_warm", PROMPTS[0][0], PROMPTS[0][1], PROMPTS[0][2], save_png=None, fast_png=False)
        base_recs = {}
        for sid, seed, prompt in PROMPTS:
            rec = run_one("baseline", sid, seed, prompt, save_png=(out_dir / f"{sid}_baseline.png"), fast_png=False)
            if rank == 0:
                base_recs[sid] = rec
        base_peak = gather_peak_hbm()

        # === P0-2B: OPTIMIZED (Pure BF16 compliant stack) ===
        set_mode(
            one_pass_rp=True, coalesced_rp=True, mod_tiled=4, xb_fuse=True,
            vae_triton=True, vae_b=224, vae_p2p=True, te_fused=True,
        )
        torch.npu.reset_peak_memory_stats(device)
        run_one("opt_warm", PROMPTS[0][0], PROMPTS[0][1], PROMPTS[0][2], save_png=None, fast_png=True)
        opt_recs = {}
        for sid, seed, prompt in PROMPTS:
            rec = run_one("optimized", sid, seed, prompt, save_png=(out_dir / f"{sid}_optimized.png"), fast_png=True)
            if rank == 0:
                opt_recs[sid] = rec
        opt_peak = gather_peak_hbm()

        # Capture live npu-smi snapshot while model is resident on both dies
        if rank == 0:
            try:
                smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
                (out_dir / "npu_smi_live.txt").write_text(smi, encoding="utf-8")
            except Exception as exc:
                (out_dir / "npu_smi_live.txt").write_text(f"err: {exc}", encoding="utf-8")

        # === P1: 15-IMAGE ALTERNATING REPLAY ON OPTIMIZED ===
        torch.npu.reset_peak_memory_stats(device)
        dist.barrier()
        t_p1_0 = time.perf_counter()
        p1_runs = []
        p1_errors = 0
        for i in range(15):
            sid, seed, prompt = PROMPTS[i % len(PROMPTS)]
            try:
                rec = run_one(f"p1_{i:02d}", sid, seed, prompt, save_png=None, fast_png=True)
                if rank == 0:
                    rec["req_idx"] = i
                    p1_runs.append(rec)
            except Exception as exc:
                p1_errors += 1
                if rank == 0:
                    p1_runs.append({"req_idx": i, "session_id": sid, "error": str(exc)})
        torch.npu.synchronize()
        dist.barrier()
        p1_wall_s = time.perf_counter() - t_p1_0
        p1_peak = gather_peak_hbm()

        if rank == 0:
            # P0-2 comparison metrics + visual sheets + ChineseCLIP
            samples_cmp = {}
            clip_inputs = []
            for sid, seed, prompt in PROMPTS:
                bp = Path(base_recs[sid]["path"])
                op = Path(opt_recs[sid]["path"])
                bi = Image.open(bp).convert("RGB")
                oi = Image.open(op).convert("RGB")
                ba = np.asarray(bi)
                oa = np.asarray(oi)
                diff = np.abs(ba.astype(np.float32) - oa.astype(np.float32))
                psnr = compute_psnr(ba, oa)
                ssim = compute_ssim_luma(ba, oa)
                a_ds = np.asarray(bi.resize((256, 256)), dtype=np.float32).ravel()
                b_ds = np.asarray(oi.resize((256, 256)), dtype=np.float32).ravel()
                corr256 = float(np.corrcoef(a_ds, b_ds)[0, 1])
                sheet = out_dir / f"{sid}_compare.jpg"
                sheet_bytes = make_compare_sheet(bi, oi, sheet, sid)
                samples_cmp[sid] = {
                    "baseline": base_recs[sid],
                    "optimized": opt_recs[sid],
                    "infer_speedup": round(base_recs[sid]["infer_s"] / opt_recs[sid]["infer_s"], 4),
                    "total_speedup": round(base_recs[sid]["total_s"] / opt_recs[sid]["total_s"], 4),
                    "png_byte_identical": base_recs[sid]["png_sha256"] == opt_recs[sid]["png_sha256"],
                    "psnr_db": "inf" if math.isinf(psnr) else round(psnr, 4),
                    "ssim_luma": round(ssim, 6),
                    "struct_corr256": round(corr256, 6),
                    "mean_abs_px_diff": round(float(diff.mean()), 4),
                    "max_abs_px_diff": float(diff.max()),
                    "compare_sheet": str(sheet),
                    "compare_sheet_bytes": sheet_bytes,
                }
                clip_inputs.append((sid, prompt, bp, op))

            clip_res = eval_chinese_clip(Path("/opt/atomgit/chinese_clip_model"), clip_inputs)
            p0_2_json = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "device_name": torch.npu.get_device_name(0),
                "device_count": torch.npu.device_count(),
                "model_load_s": round(load_time_s, 3),
                "baseline_peak_hbm_gib": base_peak,
                "optimized_peak_hbm_gib": opt_peak,
                "clip_evaluation": clip_res,
                "samples": samples_cmp,
            }
            (out_dir / "p0_2_image_compare.json").write_text(
                json.dumps(p0_2_json, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            tots = [r["total_s"] for r in p1_runs if "total_s" in r]
            infs = [r["infer_s"] for r in p1_runs if "infer_s" in r]
            p1_json = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "device_name": torch.npu.get_device_name(0),
                "device_count": torch.npu.device_count(),
                "mode": "2-die TP2 direct torchrun serialized replay (equivalent to H3_MAX_NUM_SEQS=1, pure BF16, Laser OFF)",
                "model_load_s": round(load_time_s, 3),
                "requests": 15,
                "errors": p1_errors,
                "wall_s": round(p1_wall_s, 4),
                "avg_wall_per_img_s": round(p1_wall_s / 15.0, 4),
                "estimated_competition_score": round(15000.0 / p1_wall_s, 3),
                "total_latency_s": {
                    "mean": round(statistics.mean(tots), 4),
                    "p50": round(percentile(tots, 50), 4),
                    "p95": round(percentile(tots, 95), 4),
                    "p99": round(percentile(tots, 99), 4),
                },
                "infer_latency_s": {
                    "mean": round(statistics.mean(infs), 4),
                    "p50": round(percentile(infs, 50), 4),
                    "p95": round(percentile(infs, 95), 4),
                    "p99": round(percentile(infs, 99), 4),
                },
                "peak_hbm_gib_per_die": p1_peak,
                "unique_rgb_sha256_by_session": {
                    sid: sorted({r["rgb_sha256"] for r in p1_runs if r.get("session_id") == sid and "rgb_sha256" in r})
                    for sid, _, _ in PROMPTS
                },
                "runs": p1_runs,
            }
            (out_dir / "p1_15img_regression.json").write_text(
                json.dumps(p1_json, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print("P0_2_AND_P1_ALL_DONE", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
