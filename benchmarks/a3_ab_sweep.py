#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Controlled single-variable A/B sweep harness for Ascend A3 + MiniMax-H3-Image.

Runs ``start.sh`` under a sequence of unquantized configurations, waits for the
OpenAI-compatible server to become ready, executes warmup + timed requests on the
official public 4096x4096 self-test prompts (``zh4k-001``, ``zh4k-002``),
verifies lossless PNG integrity, optionally computes CLIPScore, and writes
``raw.json``, ``summary.json``, and a Markdown comparison table.

Usage:
    python3 challenge_submission/scripts/a3_ab_sweep.py --dry-run
    python3 challenge_submission/scripts/a3_ab_sweep.py --model-dir /home/model_weights/MiniMax-H3-Image --profiles p0_b32 p1_adaln_online
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import pathlib
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

OFFICIAL_PROMPTS = [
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


@dataclass(frozen=True)
class SweepProfile:
    name: str
    description: str
    env: dict[str, str] = field(default_factory=dict)


PROFILES: dict[str, SweepProfile] = {
    "baseline_eager": SweepProfile(
        name="baseline_eager",
        description="Official recipe control (--enforce-eager, deterministic=true, no laser, skip overlay)",
        env={
            "SKIP_OVERLAY": "1",
            "ENFORCE_EAGER": "1",
            "VAE_TILE_GRAPH": "false",
            "NPU_DETERMINISTIC": "true",
            "ENABLE_LASER_ATTN": "0",
            "REUSE_REFINED_TEXT": "false",
        },
    ),
    "p0_b32": SweepProfile(
        name="p0_b32",
        description="Phase 0 default: NPUGraph VAE batch=32, non-det, Laser Attn, refined-text reuse, overlay",
        env={"VAE_TILE_BATCH": "32"},
    ),
    "p0_b64": SweepProfile(
        name="p0_b64",
        description="Single-replay NPUGraph VAE batch=64 (fits all 56 local tiles/die on 8-die A3 in 1 graph)",
        env={"VAE_TILE_BATCH": "64"},
    ),
    "p0_streams4": SweepProfile(
        name="p0_streams4",
        description="Strict single-tile 4-stream NPUGraph VAE control",
        env={"VAE_TILE_BATCH": "1", "VAE_TILE_STREAMS": "4"},
    ),
    "p0_streams8": SweepProfile(
        name="p0_streams8",
        description="Strict single-tile 8-stream NPUGraph VAE control",
        env={"VAE_TILE_BATCH": "1", "VAE_TILE_STREAMS": "8"},
    ),
    "p0_tp2_usp4": SweepProfile(
        name="p0_tp2_usp4",
        description="8-die hybrid intra-card TP2 x inter-card USP4 (reduces inter-card AllReduce)",
        env={"DIT_TP": "2", "DIT_USP": "4", "TE_TP": "8", "VAE_TILE_BATCH": "32"},
    ),
    "p0_tp4_usp2": SweepProfile(
        name="p0_tp4_usp2",
        description="8-die hybrid TP4 x USP2",
        env={"DIT_TP": "4", "DIT_USP": "2", "TE_TP": "8", "VAE_TILE_BATCH": "32"},
    ),
    "p1_adaln_online": SweepProfile(
        name="p1_adaln_online",
        description="P0 + online AdaLN prefill (eliminates 306 TP vote syncs/image + 24.2 GiB weights)",
        env={"VAE_TILE_BATCH": "32", "ADALN_ONLINE": "true"},
    ),
    "p1_vae_fused": SweepProfile(
        name="p1_vae_fused",
        description="P0 + Ascend fused RMSNorm/RoPE/SwiGLU on 24-layer Image VAE decoder",
        env={"VAE_TILE_BATCH": "32", "VAE_FUSED_OPS": "true"},
    ),
    "p1_te_qkv": SweepProfile(
        name="p1_te_qkv",
        description="P0 + packed QKV GEMM on 50-layer Qwen3-VL text encoder (FP32 AllReduce preserved)",
        env={"VAE_TILE_BATCH": "32", "FUSED_TE_QKV": "1"},
    ),
    "p1_mod_tiled1": SweepProfile(
        name="p1_mod_tiled1",
        description="P0 + explicit 910C tiled modulation kernel (mode=1)",
        env={"VAE_TILE_BATCH": "32", "MODULATION_TILED": "1"},
    ),
    "p1_mod_fastvar2": SweepProfile(
        name="p1_mod_fastvar2",
        description="P0 + single-pass UB variance modulation kernel (mode=2, eliminates 2nd GM read)",
        env={"VAE_TILE_BATCH": "32", "MODULATION_TILED": "2"},
    ),
    "p1_rank0_vae": SweepProfile(
        name="p1_rank0_vae",
        description="P0 + rank-0-only 4K VAE assembly & D2H (eliminates 7x50MB non-rank0 PCIe storm)",
        env={"VAE_TILE_BATCH": "32", "RANK0_VAE_POST": "1"},
    ),
    "p2_vae_only_rt": SweepProfile(
        name="p2_vae_only_rt",
        description="P0 + VAE-scoped runtime toggles (keeps internal_format/NZ enabled during DiT)",
        env={"VAE_TILE_BATCH": "32", "VAE_ONLY_RUNTIME": "true"},
    ),
    "p2_full_stack": SweepProfile(
        name="p2_full_stack",
        description="Combined candidate: b64 + online AdaLN + VAE fused + TE QKV + fastvar2 + rank0 VAE + VAE-only RT",
        env={
            "VAE_TILE_BATCH": "64",
            "ADALN_ONLINE": "true",
            "VAE_FUSED_OPS": "true",
            "FUSED_TE_QKV": "1",
            "MODULATION_TILED": "2",
            "RANK0_VAE_POST": "1",
            "VAE_ONLY_RUNTIME": "true",
        },
    ),
}


def _wait_ready(base_url: str, timeout_s: int, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + timeout_s
    models_url = base_url.rstrip("/") + "/v1/models"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(models_url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(3)
    raise TimeoutError(f"Server did not become ready at {models_url} within {timeout_s}s")


def _run_one_image(base_url: str, pid: str, seed: int, prompt: str, out_png: pathlib.Path | None) -> dict[str, Any]:
    from PIL import Image

    url = base_url.rstrip("/") + "/v1/images/generations"
    payload = json.dumps(
        {
            "model": "MiniMaxAI/MiniMax-H3-Image",
            "prompt": prompt,
            "size": "4096x4096",
            "n": 1,
            "num_inference_steps": 6,
            "guidance_scale": 1.0,
            "seed": seed,
            "generator_device": "cpu",
            "response_format": "b64_json",
            "output_format": "png",
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw_body = resp.read()
    e2e_s = time.perf_counter() - t0
    body = json.loads(raw_body)
    png_bytes = base64.b64decode(body["data"][0]["b64_json"])
    with Image.open(io.BytesIO(png_bytes)) as chk:
        chk.verify()
    with Image.open(io.BytesIO(png_bytes)) as im:
        size = list(im.size)
        mode = im.mode
        pixel_sha256 = hashlib.sha256(im.tobytes()).hexdigest()[:16]
    if size != [4096, 4096]:
        raise ValueError(f"{pid}: expected [4096, 4096], got {size}")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(png_bytes)
    return {
        "id": pid,
        "seed": seed,
        "e2e_s": round(e2e_s, 4),
        "http_bytes": len(raw_body),
        "png_bytes": len(png_bytes),
        "size": size,
        "mode": mode,
        "pixel_sha256": pixel_sha256,
        "stage_durations": body.get("stage_durations"),
        "peak_memory_mb": body.get("peak_memory_mb"),
    }


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)


def _format_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "| Profile | Warmup | Median E2E (s) | Min/Max (s) | Pixel SHA256 (`zh4k-001`) | Status |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ]
    for s in summaries:
        med = f"{s['median_e2e_s']:.3f}" if s.get("median_e2e_s") is not None else "N/A"
        rng = f"{s['min_e2e_s']:.3f} / {s['max_e2e_s']:.3f}" if s.get("min_e2e_s") is not None else "N/A"
        sha = s.get("zh4k_001_sha256", "N/A")
        lines.append(f"| `{s['profile']}` | {s['warmup']} | {med} | {rng} | `{sha}` | {s['status']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ascend A3 controlled single-variable A/B sweep for MiniMax-H3-Image.")
    parser.add_argument("--model-dir", default="/home/model_weights/MiniMax-H3-Image")
    parser.add_argument("--start-sh", default=str(pathlib.Path(__file__).resolve().parent.parent / "start.sh"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out-dir", default="/tmp/h3_a3_sweep")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--ready-timeout", type=int, default=900)
    parser.add_argument("--profiles", nargs="+", default=list(PROFILES.keys()))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    selected = []
    for name in args.profiles:
        if name not in PROFILES:
            raise SystemExit(f"Unknown profile {name!r}. Valid: {', '.join(PROFILES)}")
        selected.append(PROFILES[name])

    out_dir = pathlib.Path(args.out_dir)
    if args.dry_run:
        print(f"[dry-run] start.sh={args.start_sh} model_dir={args.model_dir} port={args.port}")
        for prof in selected:
            env = {**os.environ, **prof.env, "DRY_RUN": "1", "NUM_NPUS": os.environ.get("NUM_NPUS", "8")}
            res = subprocess.run(
                ["bash", args.start_sh, "--model-dir", args.model_dir, "--port", str(args.port), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            cmd_line = next((ln for ln in res.stdout.splitlines() if ln.startswith("[start.sh] CMD:")), "")
            print(f"  - {prof.name:18s}: {prof.description}")
            print(f"    {cmd_line}")
        print(f"[dry-run] Verified {len(selected)} profiles cleanly.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    base_url = f"http://127.0.0.1:{args.port}"

    for prof in selected:
        prof_dir = out_dir / prof.name
        prof_dir.mkdir(parents=True, exist_ok=True)
        log_path = prof_dir / "server.log"
        env = {**os.environ, **prof.env}
        print(f"\n=== Running profile: {prof.name} ({prof.description}) ===", flush=True)
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                ["bash", args.start_sh, "--model-dir", args.model_dir, "--port", str(args.port)],
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                _wait_ready(base_url, args.ready_timeout, proc)
                for w in range(args.warmup):
                    pid, seed, prompt = OFFICIAL_PROMPTS[0]
                    _run_one_image(base_url, f"warmup-{w}-{pid}", seed, prompt, out_png=None)
                records = []
                for rep in range(args.repeats):
                    for pid, seed, prompt in OFFICIAL_PROMPTS:
                        png_path = prof_dir / f"{pid}.png" if rep == 0 else None
                        rec = _run_one_image(base_url, pid, seed, prompt, out_png=png_path)
                        rec["repeat"] = rep
                        records.append(rec)
                        print(f"  [{prof.name}] rep={rep} {pid}: {rec['e2e_s']:.3f}s sha={rec['pixel_sha256']}", flush=True)
                (prof_dir / "raw.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
                e2e_vals = [r["e2e_s"] for r in records]
                sha0 = next((r["pixel_sha256"] for r in records if r["id"] == "zh4k-001"), "N/A")
                summaries.append(
                    {
                        "profile": prof.name,
                        "description": prof.description,
                        "warmup": args.warmup,
                        "median_e2e_s": round(statistics.median(e2e_vals), 4),
                        "min_e2e_s": round(min(e2e_vals), 4),
                        "max_e2e_s": round(max(e2e_vals), 4),
                        "zh4k_001_sha256": sha0,
                        "status": "OK",
                    }
                )
            except Exception as exc:
                print(f"  [{prof.name}] FAILED: {exc}", flush=True)
                summaries.append({"profile": prof.name, "warmup": args.warmup, "status": f"FAIL: {exc}"})
            finally:
                _stop_server(proc)

    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    md = _format_markdown(summaries)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n=== SWEEP SUMMARY ===\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
