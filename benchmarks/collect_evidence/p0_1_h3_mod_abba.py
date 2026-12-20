#!/usr/bin/env python3
"""P0-1: Strict AB/BA benchmark + dual-reference FP64 accuracy verification for Ascend C h3_mod.cpp.

Compares:
  - triton_mode0: upstream Triton default whole-row kernel (VLLM_OMNI_NPU_MODULATION_TILED=0)
  - triton_mode4: overlay Triton 40-core UB-cached kernel (VLLM_OMNI_NPU_MODULATION_TILED=4)
  - ascendc:      hand-written Ascend C kernel (ascendc/src/h3_mod.cpp -> libh3mod.so)

Records both:
  1) Device-side NPU event timing (torch.npu.Event, pre-allocated output for ascendc, pure kernel time)
  2) Host wall-clock timing (time.perf_counter with synchronize, matching full Python call overhead)
And both FP64 accuracy references:
  1) fp64_spec:       PyTorch/vLLM-Omni spec with mandated intermediate bf16 round (indexed_modulation.py:871)
  2) fp64_continuous: Continuous FP64 reference without intermediate bf16 round
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers NPU backend

SEEDS = (8395, 11391)
ROW_SHAPES = (1, 41, 144, 4096, 16431, 16480, 16512, 16528, 16544, 16576, 16640)
HIDDEN_SIZE = 5376
NUM_MOD_ROWS = 3
EPS = 1e-6


def load_indexed_modulation(overlay_file: str):
    if overlay_file and Path(overlay_file).is_file():
        spec = importlib.util.spec_from_file_location("h3_overlay_indexed_modulation", overlay_file)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod, str(Path(overlay_file).resolve())
    from vllm_omni.diffusion.layers import indexed_modulation as mod
    return mod, str(Path(mod.__file__).resolve())


def detect_environment(lib_path: str, im_file: str) -> dict:
    dev_idx = torch.npu.current_device()
    props = torch.npu.get_device_properties(dev_idx)
    prop_dict = {}
    for attr in dir(props):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(props, attr)
            if isinstance(val, (int, float, str, bool)):
                prop_dict[attr] = val
        except Exception:
            pass

    toolkit_home = os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit/latest")
    cann_versions = {}
    for cfg in glob.glob(os.path.join(toolkit_home, "*version*.info")) + glob.glob(
        os.path.join(toolkit_home, "aarch64-linux", "*version*.info")
    ):
        try:
            cann_versions[cfg] = Path(cfg).read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            pass

    npu_smi = ""
    try:
        npu_smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    except Exception as exc:
        npu_smi = f"unavailable: {exc}"

    nm_symbols = ""
    try:
        nm_symbols = subprocess.check_output(["nm", "-D", lib_path], text=True, timeout=10)
        nm_symbols = "\n".join(line for line in nm_symbols.splitlines() if "launch" in line or " T " in line)
    except Exception as exc:
        nm_symbols = f"unavailable: {exc}"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", "unknown"),
        "device_count": torch.npu.device_count(),
        "device_name": torch.npu.get_device_name(dev_idx),
        "device_properties": prop_dict,
        "ascend_toolkit_home": toolkit_home,
        "cann_version_files": cann_versions,
        "indexed_modulation_source": im_file,
        "lib_path": lib_path,
        "nm_D_exported": nm_symbols,
        "npu_smi_info": npu_smi,
    }


def load_ascendc_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.rms_norm_indexed_launch.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_void_p] * 6
        + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
    )
    return lib


def get_vector_core_count() -> int:
    env_cores = os.environ.get("H3_AIV_CORES")
    if env_cores:
        return int(env_cores)
    props = torch.npu.get_device_properties(torch.npu.current_device())
    vec_cores = getattr(props, "vector_core_num", None)
    if isinstance(vec_cores, int) and vec_cores > 0:
        return vec_cores
    return 40


def run_ascendc(lib, cores: int, x, w, sh, sc, idx, out=None):
    y = out if out is not None else torch.empty_like(x)
    stream = torch_npu.npu.current_stream().npu_stream
    lib.rms_norm_indexed_launch(
        cores,
        ctypes.c_void_p(stream),
        ctypes.c_void_p(y.data_ptr()),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(sh.data_ptr()),
        ctypes.c_void_p(sc.data_ptr()),
        ctypes.c_void_p(idx.data_ptr()),
        x.shape[0],
        HIDDEN_SIZE,
        NUM_MOD_ROWS,
        ctypes.c_float(EPS),
        ctypes.c_float(1.0 / HIDDEN_SIZE),
    )
    return y


def fp64_references(x, w, sh, sc, idx) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.double().cpu()
    wf = w.double().cpu()
    shf = sh.double().cpu()
    scf = sc.double().cpu()
    idxf = idx.cpu()
    norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    norm_w = wf * norm
    ref_cont = norm_w * (1.0 + scf[idxf]) + shf[idxf]
    ref_spec = norm_w.to(torch.bfloat16).double() * (1.0 + scf[idxf]) + shf[idxf]
    return ref_spec, ref_cont


def accuracy_against_fp64(got_bf16: torch.Tensor, ref_fp64: torch.Tensor) -> dict:
    got_fp64 = got_bf16.double().cpu()
    diff = (got_fp64 - ref_fp64).abs()
    rel_rms = (diff.pow(2).mean().sqrt() / ref_fp64.pow(2).mean().sqrt()).item()
    return {
        "rel_rms": round(rel_rms, 10),
        "max_abs": round(diff.max().item(), 8),
        "mean_abs": round(diff.mean().item(), 10),
    }


def head_to_head_closer(mine_bf16: torch.Tensor, other_bf16: torch.Tensor, ref_fp64: torch.Tensor) -> dict:
    m_cpu = mine_bf16.cpu()
    o_cpu = other_bf16.cpu()
    diff_mask = m_cpu != o_cpu
    differing = int(diff_mask.sum().item())
    if differing == 0:
        return {"differing": 0, "mine_closer": 0, "triton_closer": 0, "tie": 0}
    dm = (m_cpu.double()[diff_mask] - ref_fp64[diff_mask]).abs()
    do = (o_cpu.double()[diff_mask] - ref_fp64[diff_mask]).abs()
    mine_closer = int((dm < do).sum().item())
    triton_closer = int((do < dm).sum().item())
    tie = differing - mine_closer - triton_closer
    return {
        "differing": differing,
        "mine_closer": mine_closer,
        "triton_closer": triton_closer,
        "tie": tie,
    }


def time_block_event_and_wall(fn, iters: int) -> tuple[float, float]:
    """Return (npu_event_ms, host_wall_ms) averaged over `iters` calls."""
    start_ev = torch.npu.Event(enable_timing=True)
    end_ev = torch.npu.Event(enable_timing=True)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    start_ev.record()
    for _ in range(iters):
        fn()
    end_ev.record()
    torch.npu.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / iters
    dev_ms = float(start_ev.elapsed_time(end_ev)) / iters
    return dev_ms, wall_ms


def make_inputs(rows: int, seed: int):
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    kw = {"dtype": torch.bfloat16, "device": "npu"}
    x = torch.randn(rows, HIDDEN_SIZE, **kw)
    w = torch.randn(HIDDEN_SIZE, **kw)
    sh = torch.randn(NUM_MOD_ROWS, HIDDEN_SIZE, **kw)
    sc = torch.randn(NUM_MOD_ROWS, HIDDEN_SIZE, **kw)
    idx = torch.randint(0, NUM_MOD_ROWS, (rows,), dtype=torch.int64, device="npu")
    return x, w, sh, sc, idx


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-1 Ascend C h3_mod.cpp AB/BA benchmark")
    parser.add_argument("--lib", required=True, help="Path to compiled libh3mod.so")
    parser.add_argument("--out", default="h3_mod_abba_results.json", help="Output JSON path")
    parser.add_argument(
        "--overlay-indexed-mod",
        default=str(Path(__file__).resolve().parents[2] / "overlay/vllm_omni_overlay/diffusion/layers/indexed_modulation.py"),
        help="Path to overlay indexed_modulation.py (provides MODE=0 and MODE=4)",
    )
    parser.add_argument("--rounds", type=int, default=10, help="AB/BA alternating rounds (default: 10)")
    parser.add_argument("--warmup-rounds", type=int, default=2, help="Warmup rounds per shape (default: 2)")
    parser.add_argument("--iters-per-round", type=int, default=5, help="Kernel calls per round (default: 5)")
    parser.add_argument("--msprof-target", action="store_true", help="Run only ascendc T=16528 for msprof op")
    parser.add_argument("--msprof-rows", type=int, default=16528, help="Rows for --msprof-target")
    parser.add_argument("--msprof-iters", type=int, default=5, help="Iterations for --msprof-target")
    args = parser.parse_args()

    torch.npu.set_device(torch.device("npu:0"))
    lib = load_ascendc_lib(args.lib)
    cores = get_vector_core_count()

    if args.msprof_target:
        x, w, sh, sc, idx = make_inputs(args.msprof_rows, SEEDS[0])
        out = torch.empty_like(x)
        for _ in range(2):
            run_ascendc(lib, cores, x, w, sh, sc, idx, out=out)
        torch.npu.synchronize()
        for _ in range(args.msprof_iters):
            run_ascendc(lib, cores, x, w, sh, sc, idx, out=out)
        torch.npu.synchronize()
        print(f"MSPROF_TARGET_DONE rows={args.msprof_rows} cores={cores} iters={args.msprof_iters}", flush=True)
        return

    im_mod, im_file = load_indexed_modulation(args.overlay_indexed_mod)
    rms_norm_indexed_scale_shift = im_mod.rms_norm_indexed_scale_shift

    def call_triton(mode: str, x, w, sh, sc, idx):
        os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = mode
        return rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS)

    env_info = detect_environment(args.lib, im_file)
    results = {
        "environment": env_info,
        "config": {
            "seeds": list(SEEDS),
            "row_shapes": list(ROW_SHAPES),
            "hidden_size": HIDDEN_SIZE,
            "num_mod_rows": NUM_MOD_ROWS,
            "dtype": "bfloat16",
            "eps": EPS,
            "vector_cores_launched": cores,
            "rounds": args.rounds,
            "warmup_rounds": args.warmup_rounds,
            "iters_per_round": args.iters_per_round,
            "build_defs": os.environ.get("H3_DEFS", "-DH3_SCALAR_MEAN"),
            "build_cmd": os.environ.get("H3_BUILD_CMD", ""),
            "timing_note": "device_event_ms uses torch.npu.Event (pure NPU execution; ascendc reuses preallocated output); host_wall_ms uses time.perf_counter around synchronize()",
        },
        "runs": [],
    }

    for seed in SEEDS:
        for rows in ROW_SHAPES:
            x, w, sh, sc, idx = make_inputs(rows, seed)
            out_buf = torch.empty_like(x)

            fns = {
                "triton_mode0": lambda: call_triton("0", x, w, sh, sc, idx),
                "triton_mode4": lambda: call_triton("4", x, w, sh, sc, idx),
                "ascendc": lambda: run_ascendc(lib, cores, x, w, sh, sc, idx, out=out_buf),
            }
            forward_order = ("triton_mode0", "triton_mode4", "ascendc")
            reverse_order = ("ascendc", "triton_mode4", "triton_mode0")

            # Warmup rounds (triggers Triton JIT compilation before measurement)
            for wr in range(args.warmup_rounds):
                order = forward_order if wr % 2 == 0 else reverse_order
                for key in order:
                    for _ in range(args.iters_per_round):
                        fns[key]()
            torch.npu.synchronize()

            per_round_dev: dict[str, list[float]] = {k: [] for k in forward_order}
            per_round_wall: dict[str, list[float]] = {k: [] for k in forward_order}
            for r in range(args.rounds):
                order = forward_order if r % 2 == 0 else reverse_order
                for key in order:
                    dev_ms, wall_ms = time_block_event_and_wall(fns[key], args.iters_per_round)
                    per_round_dev[key].append(round(dev_ms, 6))
                    per_round_wall[key].append(round(wall_ms, 6))

            out_m0 = fns["triton_mode0"]()
            out_m4 = fns["triton_mode4"]()
            out_ac = run_ascendc(lib, cores, x, w, sh, sc, idx)
            torch.npu.synchronize()
            ref_spec, ref_cont = fp64_references(x, w, sh, sc, idx)

            med_m0 = round(statistics.median(per_round_dev["triton_mode0"]), 6)
            med_m4 = round(statistics.median(per_round_dev["triton_mode4"]), 6)
            med_ac = round(statistics.median(per_round_dev["ascendc"]), 6)
            wall_m0 = round(statistics.median(per_round_wall["triton_mode0"]), 6)
            wall_m4 = round(statistics.median(per_round_wall["triton_mode4"]), 6)
            wall_ac = round(statistics.median(per_round_wall["ascendc"]), 6)

            entry = {
                "seed": seed,
                "T": rows,
                "device_event_ms": {
                    "triton_mode0_median": med_m0,
                    "triton_mode4_median": med_m4,
                    "ascendc_median": med_ac,
                    "speedup_vs_mode0": round(med_m0 / med_ac, 4) if med_ac > 0 else None,
                    "speedup_vs_mode4": round(med_m4 / med_ac, 4) if med_ac > 0 else None,
                    "per_round_ms": per_round_dev,
                },
                "host_wall_ms": {
                    "triton_mode0_median": wall_m0,
                    "triton_mode4_median": wall_m4,
                    "ascendc_median": wall_ac,
                    "speedup_vs_mode0": round(wall_m0 / wall_ac, 4) if wall_ac > 0 else None,
                    "speedup_vs_mode4": round(wall_m4 / wall_ac, 4) if wall_ac > 0 else None,
                    "per_round_ms": per_round_wall,
                },
                "accuracy_vs_fp64_spec": {
                    "triton_mode0": accuracy_against_fp64(out_m0, ref_spec),
                    "triton_mode4": accuracy_against_fp64(out_m4, ref_spec),
                    "ascendc": accuracy_against_fp64(out_ac, ref_spec),
                    "ascendc_vs_triton_mode0": head_to_head_closer(out_ac, out_m0, ref_spec),
                    "ascendc_vs_triton_mode4": head_to_head_closer(out_ac, out_m4, ref_spec),
                },
                "accuracy_vs_fp64_continuous": {
                    "triton_mode0": accuracy_against_fp64(out_m0, ref_cont),
                    "triton_mode4": accuracy_against_fp64(out_m4, ref_cont),
                    "ascendc": accuracy_against_fp64(out_ac, ref_cont),
                    "ascendc_vs_triton_mode0": head_to_head_closer(out_ac, out_m0, ref_cont),
                    "ascendc_vs_triton_mode4": head_to_head_closer(out_ac, out_m4, ref_cont),
                },
            }
            results["runs"].append(entry)
            print(
                f"[seed={seed} T={rows:5d}] dev: m0={med_m0:.4f}ms m4={med_m4:.4f}ms ac={med_ac:.4f}ms "
                f"({entry['device_event_ms']['speedup_vs_mode0']:.2f}x m0, {entry['device_event_ms']['speedup_vs_mode4']:.2f}x m4) | "
                f"spec_rms(m0/m4/ac)={entry['accuracy_vs_fp64_spec']['triton_mode0']['rel_rms']:.6f}/"
                f"{entry['accuracy_vs_fp64_spec']['triton_mode4']['rel_rms']:.6f}/"
                f"{entry['accuracy_vs_fp64_spec']['ascendc']['rel_rms']:.6f}",
                flush=True,
            )

            del x, w, sh, sc, idx, out_buf, out_m0, out_m4, out_ac, ref_spec, ref_cont
            torch.npu.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
