#!/usr/bin/env python3
"""P0-2: Same-prompt 4K PNG capture (zh4k-001, zh4k-002), PSNR/SSIM, CLIPScore, and visual diff sheet.

Usage:
  1) Capture baseline server outputs:
     python3 p0_2_image_compare.py capture --tag baseline --url http://127.0.0.1:18089 --out-dir evidence_out/p0_2
  2) Capture optimized server outputs:
     python3 p0_2_image_compare.py capture --tag optimized --url http://127.0.0.1:18089 --out-dir evidence_out/p0_2
  3) Compute PSNR, SSIM, CLIPScore, and side-by-side + 1:1 crop comparison (<500KB):
     python3 p0_2_image_compare.py compare --out-dir evidence_out/p0_2 [--clip-model OFA-Sys/chinese-clip-vit-base-patch16]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_PROMPTS = Path(__file__).resolve().parents[2] / "baselines/n5-probe/evidence/aiperf/public-inputs.jsonl"


def load_prompts(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def generate_one(url: str, model: str, item: dict) -> tuple[bytes, float]:
    extra = item.get("extra", {})
    payload = {
        "model": model,
        "prompt": item["text"],
        "size": extra.get("size", "4096x4096"),
        "num_inference_steps": extra.get("num_inference_steps", 6),
        "guidance_scale": extra.get("guidance_scale", 1),
        "n": extra.get("n", 1),
        "seed": extra.get("seed"),
        "generator_device": extra.get("generator_device", "cpu"),
        "response_format": "b64_json",
        "output_format": "png",
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/images/generations",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    png_bytes = base64.b64decode(body["data"][0]["b64_json"])
    return png_bytes, elapsed_s


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim_global(a: np.ndarray, b: np.ndarray) -> float:
    """Fast block-averaged luminance SSIM (8x8 blocks) without requiring scikit-image."""
    # Convert RGB -> luma Y
    ya = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    yb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    h, w = ya.shape
    bh, bw = h // 8, w // 8
    ya = ya[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb = yb[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = ya.mean(axis=1)
    mu_b = yb.mean(axis=1)
    var_a = ya.var(axis=1)
    var_b = yb.var(axis=1)
    cov_ab = ((ya - mu_a[:, None]) * (yb - mu_b[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    )
    return float(ssim_map.mean())


def make_comparison_sheet(base_img: Image.Image, opt_img: Image.Image, out_path: Path, title: str) -> int:
    """Create side-by-side full view + 1:1 center 512x512 detail crop under 500 KB."""
    thumb_w = 640
    base_thumb = base_img.resize((thumb_w, thumb_w), Image.Resampling.LANCZOS)
    opt_thumb = opt_img.resize((thumb_w, thumb_w), Image.Resampling.LANCZOS)

    w, h = base_img.size
    cx, cy = w // 2, h // 2
    crop_box = (cx - 256, cy - 256, cx + 256, cy + 256)
    base_crop = base_img.crop(crop_box).resize((thumb_w, thumb_w), Image.Resampling.NEAREST)
    opt_crop = opt_img.crop(crop_box).resize((thumb_w, thumb_w), Image.Resampling.NEAREST)

    pad = 16
    header = 36
    canvas = Image.new("RGB", (thumb_w * 2 + pad * 3, thumb_w * 2 + header + pad * 3), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"{title} | Left: Baseline  Right: Optimized | Top: Full 4K  Bottom: 1:1 Center Crop", fill=(235, 235, 235))
    canvas.paste(base_thumb, (pad, header))
    canvas.paste(opt_thumb, (thumb_w + pad * 2, header))
    canvas.paste(base_crop, (pad, header + thumb_w + pad))
    canvas.paste(opt_crop, (thumb_w + pad * 2, header + thumb_w + pad))

    for quality in (82, 72, 62, 50):
        canvas.save(out_path, format="JPEG", quality=quality, optimize=True)
        size = out_path.stat().st_size
        if size <= 480 * 1024:
            return size
    return out_path.stat().st_size


def try_clip_scores(pairs: list[tuple[str, Path, Path]], clip_model: str) -> dict[str, dict]:
    """Compute ChineseCLIP cosine similarity if transformers + model weights are available locally."""
    try:
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
    except Exception as exc:
        return {"error": f"transformers/ChineseCLIP unavailable: {exc}"}

    try:
        processor = ChineseCLIPProcessor.from_pretrained(clip_model)
        model = ChineseCLIPModel.from_pretrained(clip_model)
        model.eval()
        scores = {}
        with torch.no_grad():
            for sid, prompt, base_p, opt_p in pairs:
                res = {}
                for tag, img_p in (("baseline", base_p), ("optimized", opt_p)):
                    img = Image.open(img_p).convert("RGB")
                    inputs = processor(text=[prompt], images=img, return_tensors="pt", padding=True)
                    out = model(**inputs)
                    img_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
                    txt_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
                    res[tag] = round(float((img_f * txt_f).sum().item()), 6)
                res["delta"] = round(res["optimized"] - res["baseline"], 6)
                scores[sid] = res
        return scores
    except Exception as exc:
        return {"error": f"CLIPScore evaluation failed: {exc}"}


def cmd_capture(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(Path(args.prompts))

    records = {}
    for item in prompts:
        sid = item["session_id"]
        png_bytes, elapsed_s = generate_one(args.url, args.model, item)
        png_path = out_dir / f"{sid}_{args.tag}.png"
        png_path.write_bytes(png_bytes)
        sha256 = hashlib.sha256(png_bytes).hexdigest()
        records[sid] = {
            "session_id": sid,
            "tag": args.tag,
            "prompt": item["text"],
            "seed": item.get("extra", {}).get("seed"),
            "elapsed_s": round(elapsed_s, 4),
            "png_bytes": len(png_bytes),
            "sha256": sha256,
            "path": str(png_path),
        }
        print(f"[{args.tag} {sid}] {elapsed_s:.3f}s bytes={len(png_bytes)} sha256={sha256[:16]}...", flush=True)

    meta_path = out_dir / f"capture_{args.tag}.json"
    meta_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {meta_path}", flush=True)


def cmd_compare(args) -> None:
    out_dir = Path(args.out_dir)
    base_meta = json.loads((out_dir / "capture_baseline.json").read_text(encoding="utf-8"))
    opt_meta = json.loads((out_dir / "capture_optimized.json").read_text(encoding="utf-8"))

    clip_inputs = []
    comparisons = {}
    for sid in sorted(base_meta.keys()):
        bp = Path(base_meta[sid]["path"])
        op = Path(opt_meta[sid]["path"])
        bi = Image.open(bp).convert("RGB")
        oi = Image.open(op).convert("RGB")
        ba = np.asarray(bi)
        oa = np.asarray(oi)

        psnr = compute_psnr(ba, oa)
        ssim = compute_ssim_global(ba, oa)
        sheet_path = out_dir / f"{sid}_compare.jpg"
        sheet_bytes = make_comparison_sheet(bi, oi, sheet_path, sid)

        comparisons[sid] = {
            "baseline": base_meta[sid],
            "optimized": opt_meta[sid],
            "speedup": round(base_meta[sid]["elapsed_s"] / opt_meta[sid]["elapsed_s"], 4),
            "byte_identical": base_meta[sid]["sha256"] == opt_meta[sid]["sha256"],
            "psnr_db": "inf" if math.isinf(psnr) else round(psnr, 4),
            "ssim": round(ssim, 6),
            "compare_sheet": str(sheet_path),
            "compare_sheet_bytes": sheet_bytes,
        }
        clip_inputs.append((sid, base_meta[sid]["prompt"], bp, op))

    clip_scores = try_clip_scores(clip_inputs, args.clip_model) if args.clip_model else {"skipped": True}
    report = {
        "clip_model": args.clip_model,
        "clip_scores": clip_scores,
        "samples": comparisons,
    }
    report_path = out_dir / "p0_2_image_compare.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"SAVED: {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-2 4K image compare + CLIPScore collector")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture")
    p_cap.add_argument("--tag", required=True, choices=["baseline", "optimized"])
    p_cap.add_argument("--url", default="http://127.0.0.1:18089")
    p_cap.add_argument("--model", default="MiniMaxAI/MiniMax-H3-Image")
    p_cap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    p_cap.add_argument("--out-dir", default="evidence_out/p0_2")
    p_cap.set_defaults(func=cmd_capture)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--out-dir", default="evidence_out/p0_2")
    p_cmp.add_argument("--clip-model", default="OFA-Sys/chinese-clip-vit-base-patch16")
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
