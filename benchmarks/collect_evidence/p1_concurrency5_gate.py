#!/usr/bin/env python3
"""P1: 15-request, concurrency-5 replay gate + background npu-smi HBM peak sampler."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_PROMPTS = Path(__file__).resolve().parents[2] / "baselines/n5-probe/evidence/aiperf/public-inputs.jsonl"


def sample_npu_hbm(stop_event: threading.Event, peaks_mb: dict[str, int], snapshots: list[str]) -> None:
    pat = re.compile(r"(\d+)\s*/\s*(\d+)")
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=5)
            if not snapshots:
                snapshots.append(out)
            die_idx = 0
            for line in out.splitlines():
                if "910" in line and "/" in line:
                    matches = pat.findall(line)
                    if matches:
                        used = int(matches[-1][0])
                        key = f"die_{die_idx}"
                        peaks_mb[key] = max(peaks_mb.get(key, 0), used)
                        die_idx += 1
        except Exception:
            pass
        stop_event.wait(2.0)


def send_one(idx: int, url: str, model: str, item: dict) -> dict:
    extra = item.get("extra", {})
    payload = {
        "model": model,
        "prompt": item["text"],
        "size": extra.get("size", "4096x4096"),
        "num_inference_steps": extra.get("num_inference_steps", 6),
        "guidance_scale": extra.get("guidance_scale", 1),
        "n": 1,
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
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
        elapsed_s = time.perf_counter() - t0
        png_bytes = base64.b64decode(body["data"][0]["b64_json"])
        return {
            "req_idx": idx,
            "session_id": item["session_id"],
            "status": status,
            "ok": True,
            "elapsed_s": round(elapsed_s, 4),
            "png_bytes": len(png_bytes),
            "sha256": hashlib.sha256(png_bytes).hexdigest(),
        }
    except Exception as exc:
        elapsed_s = time.perf_counter() - t0
        return {
            "req_idx": idx,
            "session_id": item["session_id"],
            "ok": False,
            "elapsed_s": round(elapsed_s, 4),
            "error": str(exc),
        }


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 15-request concurrency-5 replay gate")
    parser.add_argument("--url", default="http://127.0.0.1:18089")
    parser.add_argument("--model", default="MiniMaxAI/MiniMax-H3-Image")
    parser.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    parser.add_argument("--requests", type=int, default=15)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--cold-start-s", type=float, default=None, help="Optional measured cold start seconds")
    parser.add_argument("--out-dir", default="evidence_out/p1")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]

    peaks_mb: dict[str, int] = {}
    snapshots: list[str] = []
    stop_evt = threading.Event()
    sampler = threading.Thread(target=sample_npu_hbm, args=(stop_evt, peaks_mb, snapshots), daemon=True)
    sampler.start()

    t_wall0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(send_one, i, args.url, args.model, prompts[i % len(prompts)])
            for i in range(args.requests)
        ]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    wall_s = time.perf_counter() - t_wall0

    stop_evt.set()
    sampler.join(timeout=3.0)

    results.sort(key=lambda r: r["req_idx"])
    ok_lats = [r["elapsed_s"] for r in results if r["ok"]]
    errors = sum(1 for r in results if not r["ok"])
    summary = {
        "cold_start_s": args.cold_start_s,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "wall_s": round(wall_s, 4),
        "avg_wall_per_img_s": round(wall_s / args.requests, 4),
        "errors": errors,
        "latency_s": {
            "mean": round(statistics.mean(ok_lats), 4) if ok_lats else None,
            "p50": round(percentile(ok_lats, 50), 4) if ok_lats else None,
            "p95": round(percentile(ok_lats, 95), 4) if ok_lats else None,
            "p99": round(percentile(ok_lats, 99), 4) if ok_lats else None,
        },
        "peak_hbm_mb_per_die": peaks_mb,
        "unique_sha256_by_session": {
            sid: sorted({r["sha256"] for r in results if r["ok"] and r["session_id"] == sid})
            for sid in sorted({p["session_id"] for p in prompts})
        },
        "details": results,
    }

    (out_dir / "p1_concurrency5_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if snapshots:
        (out_dir / "npu_smi_snapshot.txt").write_text(snapshots[0], encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
