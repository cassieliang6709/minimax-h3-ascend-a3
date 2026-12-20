#!/usr/bin/env python3
"""AB/BA benchmark + FP64 spec accuracy verification for all 3 MiniMax-H3 Ascend C kernels:
  1) rms_norm_indexed_scale_shift:      h3_mod.cpp (v1) vs h3_mod_v2.cpp (v2) vs Triton M0 / M4
  2) indexed_gate_rms_norm_scale_shift: h3_gate_mod.cpp vs Triton M0 / M4
  3) indexed_gate:                      h3_gate.cpp vs Triton M0 / M4
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch_npu  # noqa: F401

SEEDS = (8395, 11391)
SHAPES = (1, 41, 4096, 16431, 16528, 16640)
H, M, EPS = 5376, 3, 1e-6


def load_im(path: str):
    spec = importlib.util.spec_from_file_location("h3_ov_im", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def time_event_ms(fn, iters: int = 5) -> float:
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    torch.npu.synchronize()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.npu.synchronize()
    return float(s.elapsed_time(e)) / iters


def acc_vs_fp64(got: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (got.double().cpu() - ref).abs()
    rel = (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    return {"rel_rms": round(rel, 10), "max_abs": round(d.max().item(), 8)}


def abba_run(fns: dict, rounds: int = 10, warmup: int = 2, iters: int = 5) -> dict:
    keys = list(fns.keys())
    rev = list(reversed(keys))
    for w in range(warmup):
        for k in (keys if w % 2 == 0 else rev):
            for _ in range(iters):
                fns[k]()
    torch.npu.synchronize()
    per_round = {k: [] for k in keys}
    for r in range(rounds):
        for k in (keys if r % 2 == 0 else rev):
            per_round[k].append(round(time_event_ms(fns[k], iters), 6))
    return {k: round(statistics.median(v), 6) for k, v in per_round.items()}


def make_h3_indices(T: int, M: int) -> torch.Tensor:
    """Realistic MiniMax-H3-Image token-index layout: contiguous image tokens (0) + text segments (1, 2)."""
    idx = torch.zeros(T, dtype=torch.int64, device="npu")
    if T >= 16384 + 2:
        txt = T - 16384
        mid = 16384 + txt // 2
        idx[16384:mid] = 1
        idx[mid:] = min(2, M - 1)
    elif T >= 3:
        t1 = max(1, T * 3 // 4)
        t2 = min(T - 1, t1 + max(1, (T - t1) // 2))
        idx[t1:t2] = 1
        idx[t2:] = min(2, M - 1)
    return idx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lib-mod-v1", required=True)
    p.add_argument("--lib-mod-v2", required=True)
    p.add_argument("--lib-gate-mod", required=True)
    p.add_argument("--lib-gate", required=True)
    p.add_argument("--overlay-im", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quick", action="store_true", help="Run only T=1,41,16528 seed=8395 for fast smoke verify")
    p.add_argument("--msprof-op", default="", choices=["", "mod_v2", "gate_mod", "gate"])
    args = p.parse_args()

    torch.npu.set_device(torch.device("npu:0"))
    cores = getattr(torch.npu.get_device_properties(0), "vector_core_num", 40) or 40

    lib_m1 = ctypes.CDLL(args.lib_mod_v1)
    lib_m1.rms_norm_indexed_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 6 + [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float
    ]

    lib_m2 = ctypes.CDLL(args.lib_mod_v2)
    lib_m2.rms_norm_indexed_v2_launch.argtypes = lib_m1.rms_norm_indexed_launch.argtypes + [
        ctypes.c_uint32, ctypes.c_uint32
    ]

    lib_gm = ctypes.CDLL(args.lib_gate_mod)
    lib_gm.indexed_gate_rms_norm_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 9 + [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
    ]

    lib_g = ctypes.CDLL(args.lib_gate)
    lib_g.indexed_gate_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 5 + [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
    ]

    def call_m1(out, x, w, sh, sc, idx):
        st = torch_npu.npu.current_stream().npu_stream
        lib_m1.rms_norm_indexed_launch(
            cores, ctypes.c_void_p(st), *[ctypes.c_void_p(t.data_ptr()) for t in (out, x, w, sh, sc, idx)],
            x.shape[0], H, M, ctypes.c_float(EPS), ctypes.c_float(1.0 / H),
        )
        return out

    def call_m2(out, x, w, sh, sc, idx):
        st = torch_npu.npu.current_stream().npu_stream
        lib_m2.rms_norm_indexed_v2_launch(
            cores, ctypes.c_void_p(st), *[ctypes.c_void_p(t.data_ptr()) for t in (out, x, w, sh, sc, idx)],
            x.shape[0], H, M, ctypes.c_float(EPS), ctypes.c_float(1.0 / H), sh.stride(0), sc.stride(0),
        )
        return out

    def call_gm(res_out, mod_out, res, gate, br, w, sh, sc, idx):
        st = torch_npu.npu.current_stream().npu_stream
        lib_gm.indexed_gate_rms_norm_launch(
            cores, ctypes.c_void_p(st),
            *[ctypes.c_void_p(t.data_ptr()) for t in (res_out, mod_out, res, gate, br, w, sh, sc, idx)],
            res.shape[0], H, M, ctypes.c_float(EPS), ctypes.c_float(1.0 / H),
            gate.stride(0), sh.stride(0), sc.stride(0),
        )
        return res_out, mod_out

    def call_g(out, x, gate, other, idx):
        st = torch_npu.npu.current_stream().npu_stream
        lib_g.indexed_gate_launch(
            cores, ctypes.c_void_p(st), *[ctypes.c_void_p(t.data_ptr()) for t in (out, x, gate, other, idx)],
            x.shape[0], H, M, gate.stride(0),
        )
        return out

    if args.msprof_op:
        T = 16528
        torch.manual_seed(8395)
        kw = {"dtype": torch.bfloat16, "device": "npu"}
        x = torch.randn(T, H, **kw)
        br = torch.randn(T, H, **kw)
        w = torch.randn(H, **kw)
        gate = torch.randn(M, H, **kw)
        sh = torch.randn(M, H, **kw)
        sc = torch.randn(M, H, **kw)
        idx = make_h3_indices(T, M)
        o1, o2 = torch.empty_like(x), torch.empty_like(x)
        for _ in range(7):
            if args.msprof_op == "mod_v2":
                call_m2(o1, x, w, sh, sc, idx)
            elif args.msprof_op == "gate_mod":
                call_gm(o1, o2, x, gate, br, w, sh, sc, idx)
            else:
                call_g(o1, x, gate, br, idx)
        torch.npu.synchronize()
        print(f"MSPROF_OP_DONE {args.msprof_op}", flush=True)
        return

    im = load_im(args.overlay_im)
    seeds = (8395,) if args.quick else SEEDS
    shapes = (1, 41, 16528) if args.quick else SHAPES
    rounds = 4 if args.quick else 10

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.npu.get_device_name(0),
        "vector_cores": cores,
        "rounds": rounds,
        "idx_pattern": "h3_contiguous (image=0, text_seg1=1, text_seg2=2)",
        "rms_norm_indexed_scale_shift": [],
        "indexed_gate_rms_norm_scale_shift": [],
        "indexed_gate": [],
    }

    for seed in seeds:
        for T in shapes:
            torch.manual_seed(seed)
            torch.npu.manual_seed(seed)
            kw = {"dtype": torch.bfloat16, "device": "npu"}
            x = torch.randn(T, H, **kw)
            br = torch.randn(T, H, **kw)
            w = torch.randn(H, **kw)
            gate = torch.randn(M, H, **kw)
            sh = torch.randn(M, H, **kw)
            sc = torch.randn(M, H, **kw)
            idx = make_h3_indices(T, M)
            o1, o2 = torch.empty_like(x), torch.empty_like(x)

            # 1) rms_norm_indexed_scale_shift (v1 vs v2 vs Triton M0/M4)
            def t_mod(mode):
                os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = mode
                return im.rms_norm_indexed_scale_shift(x, w, sh, sc, idx, EPS)

            lat1 = abba_run(
                {
                    "triton_m0": lambda: t_mod("0"),
                    "triton_m4": lambda: t_mod("4"),
                    "ascendc_v1": lambda: call_m1(o1, x, w, sh, sc, idx),
                    "ascendc_v2": lambda: call_m2(o2, x, w, sh, sc, idx),
                },
                rounds=rounds,
            )
            r_m0, r_m4 = t_mod("0"), t_mod("4")
            r_v1 = call_m1(torch.empty_like(x), x, w, sh, sc, idx)
            r_v2 = call_m2(torch.empty_like(x), x, w, sh, sc, idx)
            torch.npu.synchronize()
            xf, wf, shf, scf, idxf = x.double().cpu(), w.double().cpu(), sh.double().cpu(), sc.double().cpu(), idx.cpu()
            n_ref = (wf * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS))).to(torch.bfloat16).double()
            ref_mod = n_ref * (1.0 + scf[idxf]) + shf[idxf]
            row1 = {
                "seed": seed, "T": T, "latency_ms": lat1,
                "speedup_v2_vs_m0": round(lat1["triton_m0"] / lat1["ascendc_v2"], 4),
                "speedup_v2_vs_m4": round(lat1["triton_m4"] / lat1["ascendc_v2"], 4),
                "speedup_v2_vs_v1": round(lat1["ascendc_v1"] / lat1["ascendc_v2"], 4),
                "acc_spec": {
                    "triton_m0": acc_vs_fp64(r_m0, ref_mod),
                    "triton_m4": acc_vs_fp64(r_m4, ref_mod),
                    "ascendc_v1": acc_vs_fp64(r_v1, ref_mod),
                    "ascendc_v2": acc_vs_fp64(r_v2, ref_mod),
                },
            }
            report["rms_norm_indexed_scale_shift"].append(row1)
            print(f"[MOD  s={seed} T={T:5d}] m0={lat1['triton_m0']:.4f} m4={lat1['triton_m4']:.4f} v1={lat1['ascendc_v1']:.4f} v2={lat1['ascendc_v2']:.4f}ms | rms(v1/v2)={row1['acc_spec']['ascendc_v1']['rel_rms']:.6f}/{row1['acc_spec']['ascendc_v2']['rel_rms']:.6f}", flush=True)

            # 2) indexed_gate_rms_norm_scale_shift
            def t_gmod(mode):
                os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = mode
                return im.indexed_gate_rms_norm_scale_shift(x, gate, br, w, sh, sc, idx, EPS)

            lat2 = abba_run(
                {
                    "triton_m0": lambda: t_gmod("0"),
                    "triton_m4": lambda: t_gmod("4"),
                    "ascendc_gate_mod": lambda: call_gm(o1, o2, x, gate, br, w, sh, sc, idx),
                },
                rounds=rounds,
            )
            gm_m0 = t_gmod("0")
            gm_m4 = t_gmod("4")
            gm_ac = call_gm(torch.empty_like(x), torch.empty_like(x), x, gate, br, w, sh, sc, idx)
            torch.npu.synchronize()
            gf, brf = gate.double().cpu(), br.double().cpu()
            res_ref_bf16 = (xf + gf[idxf] * brf).to(torch.bfloat16)
            res_ref = res_ref_bf16.double()
            nm_ref = (wf * (res_ref * torch.rsqrt(res_ref.pow(2).mean(-1, keepdim=True) + EPS))).to(torch.bfloat16).double()
            mod_ref = nm_ref * (1.0 + scf[idxf]) + shf[idxf]
            row2 = {
                "seed": seed, "T": T, "latency_ms": lat2,
                "speedup_vs_m0": round(lat2["triton_m0"] / lat2["ascendc_gate_mod"], 4),
                "speedup_vs_m4": round(lat2["triton_m4"] / lat2["ascendc_gate_mod"], 4),
                "res_acc_spec": {
                    "triton_m0": acc_vs_fp64(gm_m0[0], res_ref),
                    "triton_m4": acc_vs_fp64(gm_m4[0], res_ref),
                    "ascendc": acc_vs_fp64(gm_ac[0], res_ref),
                },
                "mod_acc_spec": {
                    "triton_m0": acc_vs_fp64(gm_m0[1], mod_ref),
                    "triton_m4": acc_vs_fp64(gm_m4[1], mod_ref),
                    "ascendc": acc_vs_fp64(gm_ac[1], mod_ref),
                },
            }
            report["indexed_gate_rms_norm_scale_shift"].append(row2)
            print(f"[GMOD s={seed} T={T:5d}] m0={lat2['triton_m0']:.4f} m4={lat2['triton_m4']:.4f} ac={lat2['ascendc_gate_mod']:.4f}ms ({row2['speedup_vs_m0']:.2f}x m0, {row2['speedup_vs_m4']:.2f}x m4) | res_rms={row2['res_acc_spec']['ascendc']['rel_rms']:.6f} mod_rms={row2['mod_acc_spec']['ascendc']['rel_rms']:.6f}", flush=True)

            # 3) indexed_gate
            def t_gate(mode):
                os.environ["VLLM_OMNI_NPU_MODULATION_TILED"] = mode
                return im.indexed_gate(x, gate, br, idx)

            lat3 = abba_run(
                {
                    "triton_m0": lambda: t_gate("0"),
                    "triton_m4": lambda: t_gate("4"),
                    "ascendc_gate": lambda: call_g(o1, x, gate, br, idx),
                },
                rounds=rounds,
            )
            g_m0 = t_gate("0")
            g_m4 = t_gate("4")
            g_ac = call_g(torch.empty_like(x), x, gate, br, idx)
            torch.npu.synchronize()
            row3 = {
                "seed": seed, "T": T, "latency_ms": lat3,
                "speedup_vs_m0": round(lat3["triton_m0"] / lat3["ascendc_gate"], 4),
                "speedup_vs_m4": round(lat3["triton_m4"] / lat3["ascendc_gate"], 4),
                "bit_identical_vs_m4": bool(torch.equal(g_ac, g_m4)),
                "acc_spec": {
                    "triton_m0": acc_vs_fp64(g_m0, res_ref),
                    "triton_m4": acc_vs_fp64(g_m4, res_ref),
                    "ascendc": acc_vs_fp64(g_ac, res_ref),
                },
            }
            report["indexed_gate"].append(row3)
            print(f"[GATE s={seed} T={T:5d}] m0={lat3['triton_m0']:.4f} m4={lat3['triton_m4']:.4f} ac={lat3['ascendc_gate']:.4f}ms ({row3['speedup_vs_m0']:.2f}x m0, {row3['speedup_vs_m4']:.2f}x m4) | bit_eq_m4={row3['bit_identical_vs_m4']} rms={row3['acc_spec']['ascendc']['rel_rms']:.6f}", flush=True)

            del x, br, w, gate, sh, sc, idx, o1, o2, r_m0, r_m4, r_v1, r_v2, gm_m0, gm_m4, gm_ac, g_m0, g_m4, g_ac
            torch.npu.empty_cache()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
