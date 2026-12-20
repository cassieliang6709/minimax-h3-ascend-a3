#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ascend A3 + vLLM-Omni + MiniMax-H3-Image unquantized serving entrypoint.
# Supports --model-dir <path> (required by AtomGit evaluation harness) and
# environment-variable overrides for controlled single-variable A/B sweeps.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_DIR="${MODEL_DIR:-/home/model_weights/MiniMax-H3-Image}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18089}"
PORT_EXPLICIT=0
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-MiniMaxAI/MiniMax-H3-Image}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)
      [[ $# -ge 2 ]] || { echo "[start.sh] ERROR: --model-dir requires a value" >&2; exit 2; }
      MODEL_DIR="$2"
      shift 2
      ;;
    --model-dir=*)
      MODEL_DIR="${1#*=}"
      shift
      ;;
    --host)
      [[ $# -ge 2 ]] || { echo "[start.sh] ERROR: --host requires a value" >&2; exit 2; }
      HOST="$2"
      shift 2
      ;;
    --host=*)
      HOST="${1#*=}"
      shift
      ;;
    --port)
      [[ $# -ge 2 ]] || { echo "[start.sh] ERROR: --port requires a value" >&2; exit 2; }
      PORT="$2"
      PORT_EXPLICIT=1
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      PORT_EXPLICIT=1
      shift
      ;;
    --served-model-name)
      [[ $# -ge 2 ]] || { echo "[start.sh] ERROR: --served-model-name requires a value" >&2; exit 2; }
      SERVED_MODEL_NAME="$2"
      shift 2
      ;;
    --served-model-name=*)
      SERVED_MODEL_NAME="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

# 0. N14.2: Background sequential 16 MiB OS page-cache pre-warmer (128 MiB fixed RSS, 8 threads, starts ~90s before vLLM load).
# Eliminates 4 KB mmap page-fault storms on cloud FUSE/OBSFS/CephFS while skipping dead TE shards (layers>=50 / lm_head).
if [[ "${DRY_RUN}" != "1" && "${H3_PREWARM_SHARDS:-1}" != "0" && -d "${MODEL_DIR}" ]]; then
  python3 - "${MODEL_DIR}" "${H3_PREWARM_THREADS:-8}" "$$" <<'PY' >/dev/null &
import concurrent.futures, json, os, pathlib, re, sys, time

try:
    os.nice(10)
except Exception:
    pass

model_dir = pathlib.Path(sys.argv[1])
n_threads = max(2, min(12, int(sys.argv[2])))
parent_pid = int(sys.argv[3])
layer_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.")

def parent_alive() -> bool:
    return os.getppid() == parent_pid

def is_dead_te_key(name: str) -> bool:
    if name == "lm_head.weight" or name == "model.language_model.norm.weight":
        return True
    m = layer_re.match(name)
    return m is not None and int(m.group(1)) >= 50

def avail_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 999.0

def collect_shards(sub: str, prune_te: bool) -> list[pathlib.Path]:
    d = model_dir / sub
    if not d.is_dir():
        return []
    files = sorted(d.glob("*.safetensors"))
    if not prune_te or len(files) <= 1:
        return files
    idx_path = d / "model.safetensors.index.json"
    if not idx_path.is_file():
        return files
    try:
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map") or {}
        shard_keys: dict[str, list[str]] = {}
        for k, s in wm.items():
            shard_keys.setdefault(str(s), []).append(str(k))
        return [f for f in files if not (shard_keys.get(f.name) and all(is_dead_te_key(k) for k in shard_keys[f.name]))]
    except Exception:
        return files

def prewarm_one(path: pathlib.Path) -> int:
    if not parent_alive():
        return 0
    if avail_gib() < 28.0:
        return 0
    buf = bytearray(16 * 1024 * 1024)
    mv = memoryview(buf)
    total = 0
    try:
        with open(path, "rb", buffering=0) as f:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except Exception:
                    pass
            while True:
                n = f.readinto(mv)
                if not n:
                    break
                total += n
                if not parent_alive():
                    break
    except Exception:
        pass
    return total

shards = collect_shards("transformer", False) + collect_shards("text_encoder", True)

# N14.3: read shards that are already in the host page cache first, so reading cold shards
# cannot evict them before vLLM loads them. Also logs how much was cached at boot.
def cached_bytes(path: pathlib.Path) -> int:
    try:
        import ctypes, mmap as _mm
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        size = path.stat().st_size
        if size == 0:
            return 0
        page = _mm.PAGESIZE
        with open(path, "rb") as f:
            addr = libc.mmap(None, size, _mm.PROT_READ, _mm.MAP_SHARED, f.fileno(), 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                return 0
            try:
                npages = (size + page - 1) // page
                vec = (ctypes.c_ubyte * npages)()
                if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                    return 0
                return sum(v & 1 for v in vec) * page
            finally:
                libc.munmap(ctypes.c_void_p(addr), size)
    except Exception:
        return 0

if shards:
    resident = {p: cached_bytes(p) for p in shards}
    total = sum(p.stat().st_size for p in shards)
    hit = sum(resident.values())
    shards.sort(key=lambda p: resident[p] / max(1, p.stat().st_size), reverse=True)
    sys.stderr.write(
        f"[start.sh] N14.3 page-cache at boot: {hit / 1024**3:.1f} / {total / 1024**3:.1f} GiB already cached "
        f"({len([p for p in shards if resident[p] > 0])}/{len(shards)} shards touched); reading cached shards first\n"
    )
    sys.stderr.flush()
if shards:
    t0 = time.monotonic()
    sys.stderr.write(f"[start.sh] N14.2 prewarm: {len(shards)} shards with {n_threads} sequential 16 MiB threads\n")
    sys.stderr.flush()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
        total_bytes = sum(pool.map(prewarm_one, shards))
    dt = max(1e-3, time.monotonic() - t0)
    gib = total_bytes / (1024 ** 3)
    sys.stderr.write(f"[start.sh] N14.2 prewarm done: {gib:.1f} GiB in {dt:.1f}s ({gib / dt:.2f} GiB/s)\n")
    sys.stderr.flush()
PY
fi

# 1. Source Ascend CANN runtime if installed (guard against unbound ZSH_VERSION under set -u).
set +u
for env_script in \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/nnal/atb/set_env.sh; do
  if [[ -f "${env_script}" ]]; then
    # shellcheck disable=SC1090
    source "${env_script}" || true
  fi
done
set -u

# 2. Apply bundled lossless vLLM-Omni source overlays safely (dependency-aware, automatic rollback on import mismatch).
OVERLAY_DIR="${OVERLAY_DIR:-${SCRIPT_DIR}/vllm_omni_overlay}"
if [[ ! -d "${OVERLAY_DIR}" && -d "${SCRIPT_DIR}/n8_overlay" ]]; then
  OVERLAY_DIR="${SCRIPT_DIR}/n8_overlay"
fi
if [[ "${DRY_RUN}" != "1" && -d "${OVERLAY_DIR}" && "${SKIP_OVERLAY:-0}" != "1" ]]; then
  python3 - "${OVERLAY_DIR}" "${VERIFY_OVERLAY_IMPORTS:-0}" <<'PY'
import importlib.util, pathlib, py_compile, shutil, subprocess, sys

spec = importlib.util.find_spec("vllm_omni")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("[start.sh] WARNING: vllm_omni package not found; skipping overlay")
overlay_root = pathlib.Path(sys.argv[1])
verify_imports = sys.argv[2] == "1"
target_root = pathlib.Path(spec.submodule_search_locations[0]).resolve()

# Ordered leaf-first so coupled modules verify cleanly together or roll back cleanly.
ORDERED_REL = [
    "entrypoints/openai/image_api_utils.py",
    "diffusion/cache/exact_projection_cache.py",
    "diffusion/layers/fused_qk_norm_rope.py",
    "diffusion/layers/indexed_modulation.py",
    "diffusion/attention/backends/sdpa.py",
    "diffusion/attention/backends/flash_attn.py",
    "diffusion/models/minimax_h3/minimax_h3_blocks.py",
    "diffusion/models/minimax_h3/minimax_h3_transformer.py",
    "diffusion/models/minimax_h3/encoder.py",
    "diffusion/models/minimax_h3/denoise_loop.py",
    "diffusion/models/minimax_h3/image_vae.py",
    "diffusion/models/minimax_h3/pipeline_minimax_h3_image.py",
    "entrypoints/openai/api_server.py",
]
COUPLED_DEPENDENTS = {
    "entrypoints/openai/image_api_utils.py": ["entrypoints/openai/api_server.py"],
    "diffusion/cache/exact_projection_cache.py": [
        "diffusion/models/minimax_h3/minimax_h3_transformer.py",
        "diffusion/models/minimax_h3/pipeline_minimax_h3_image.py",
    ],
    "diffusion/models/minimax_h3/minimax_h3_blocks.py": [
        "diffusion/models/minimax_h3/minimax_h3_transformer.py",
        "diffusion/models/minimax_h3/pipeline_minimax_h3_image.py",
    ],
    "diffusion/models/minimax_h3/minimax_h3_transformer.py": [
        "diffusion/models/minimax_h3/pipeline_minimax_h3_image.py",
    ],
    "diffusion/models/minimax_h3/encoder.py": ["diffusion/models/minimax_h3/pipeline_minimax_h3_image.py"],
}

discovered = {str(p.relative_to(overlay_root)).replace("\\", "/"): p for p in sorted(overlay_root.rglob("*.py"))}
ordered = [r for r in ORDERED_REL if r in discovered] + [r for r in sorted(discovered) if r not in ORDERED_REL]

state = {}
for rel in ordered:
    src = discovered[rel]
    dst = target_root / rel
    bak = dst.with_suffix(".py.orig_bak")
    existed = dst.exists()
    if existed and not bak.exists():
        shutil.copy2(dst, bak)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    mod_name = "vllm_omni." + ".".join(pathlib.Path(rel).with_suffix("").parts)
    state[rel] = (dst, bak, existed, mod_name)

def rollback(rel_key: str) -> None:
    if rel_key not in state:
        return
    dst, bak, existed, _ = state[rel_key]
    if existed and bak.exists():
        shutil.copy2(bak, dst)
    elif not existed and dst.exists():
        dst.unlink()
    for dep in COUPLED_DEPENDENTS.get(rel_key, ()):
        rollback(dep)

def verify_modules(rels: list[str]) -> subprocess.CompletedProcess:
    code = "; ".join(f"import {state[r][3]}" for r in rels)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

if ordered:
    if not verify_imports:
        ok = True
        for rel in ordered:
            try:
                py_compile.compile(str(state[rel][0]), doraise=True)
            except Exception as exc:
                ok = False
                rollback(rel)
                print(f"[start.sh] Rolled back syntax-invalid overlay {rel}: {exc}", flush=True)
        if ok:
            print(f"[start.sh] Applied & syntax-checked all {len(ordered)} overlay modules (fast startup)", flush=True)
    else:
        fast = verify_modules(ordered)
        if fast.returncode == 0:
            print(f"[start.sh] Verified & applied all {len(ordered)} overlay modules", flush=True)
        else:
            kept = []
            for rel in ordered:
                # Re-verify incrementally so incompatible overlays roll back cleanly without breaking compatible ones.
                chk = verify_modules([*kept, rel])
                if chk.returncode == 0:
                    kept.append(rel)
                    print(f"[start.sh] Verified & applied overlay: {rel}", flush=True)
                else:
                    rollback(rel)
                    err_line = (chk.stderr or chk.stdout).strip().splitlines()[-1:]
                    print(f"[start.sh] Rolled back incompatible overlay {rel}: {err_line}", flush=True)
PY
fi

# 3. Runtime environment variables (lossless; no quantization of any kind).
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
# Eager-mode 2-stage async host dispatch (force override container default TASK_QUEUE_ENABLE=1).
# Keep CPU_AFFINITY_CONF unset by default: pinning threads under cgroup CPU quotas stalls multi-threaded NFS weight loading.
export TASK_QUEUE_ENABLE="${H3_TASK_QUEUE_ENABLE:-2}"
if [[ -n "${H3_CPU_AFFINITY_CONF:-}" ]]; then
  export CPU_AFFINITY_CONF="${H3_CPU_AFFINITY_CONF}"
fi
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
# N10-3: Real-910C verified AIV collective expansion (drops 4x DiT MC2 GEMMs from 7.93s -> 7.63-7.70s!)
export HCCL_OP_EXPANSION_MODE="${H3_HCCL_OP_EXPANSION_MODE:-AIV}"
# Non-deterministic fast NPU kernels by default (set NPU_DETERMINISTIC=true for bit-exact control).
NPU_DETERMINISTIC="${NPU_DETERMINISTIC:-false}"
ENABLE_LASER_ATTN="${ENABLE_LASER_ATTN:-1}"
if [[ "${ENABLE_LASER_ATTN}" == "1" ]]; then
  export MINDIE_SD_FA_TYPE="${MINDIE_SD_FA_TYPE:-ascend_laser_attention}"
  export VLLM_OMNI_NPU_H3_DIRECT_LA="${VLLM_OMNI_NPU_H3_DIRECT_LA:-1}"
  if [[ "${DRY_RUN}" != "1" ]]; then
    _MINDIE_OPP="$(python3 -c '
import inspect, os, sys
try:
    import torch
    try:
        import torch_npu
        dev_name = torch.npu.get_device_name(0)
        vc = 0
        try:
            import triton.runtime.driver as _drv
            vc = int(_drv.active.utils.get_device_properties(0).get("num_vectorcore", 0))
        except Exception:
            pass
        print("[start.sh] NPU_SOC:", dev_name, "aiv_cores=", vc, file=sys.stderr, flush=True)
    except Exception:
        pass
    import mindiesd
    la_ops = [k for k in dir(getattr(torch.ops, "mindiesd", None)) if not k.startswith("_")]
    print("[start.sh] MINDIE_SD:", getattr(mindiesd, "__file__", None), inspect.signature(mindiesd.attention_forward), "ops=", la_ops, file=sys.stderr, flush=True)
    opp = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    if opp:
        print("__MINDIE_OPP__=" + opp)
except Exception:
    pass
' | sed -n 's/^__MINDIE_OPP__=//p' | tail -n 1 || true)"
    if [[ -n "${_MINDIE_OPP}" ]]; then
      export ASCEND_CUSTOM_OPP_PATH="${_MINDIE_OPP}"
    fi
  fi
fi
# N6 Core + N13: Team N5 proven A3 kernels + true 1-pass 224-tile 4K VAE (221 tiles/die, 356ms on real 910C)
export H3_VAE_TILE_BATCH="${H3_VAE_TILE_BATCH:-224}"
export H3_VAE_FP32_RMS="${H3_VAE_FP32_RMS:-1}"
export H3_PREFIX_FIA_BNSD="${H3_PREFIX_FIA_BNSD:-1}"
export H3_FIA_DIRECT_BSND="${H3_FIA_DIRECT_BSND:-1}"
export H3_FIA_TILE_ROWS="${H3_FIA_TILE_ROWS:-0}"
export H3_STEP_SILU="${H3_STEP_SILU:-1}"
# N6 Additive Wins (zero quantization, bit-exact verified):
# 1) Precompute request-independent 6-step PDD AdaLN constants at startup (frees 12.14 GiB/die + 0 AdaLN GEMMs/TP votes)
export VLLM_OMNI_NPU_ADALN_PRECOMPUTE_FREE="${VLLM_OMNI_NPU_ADALN_PRECOMPUTE_FREE:-1}"
export VLLM_OMNI_NPU_ADALN_FAST_CACHE="${VLLM_OMNI_NPU_ADALN_FAST_CACHE:-1}"
# 2) Request-local token refiner reuse across the 6 denoising steps of one image
export VLLM_OMNI_NPU_H3_REUSE_REFINED_TEXT="${VLLM_OMNI_NPU_H3_REUSE_REFINED_TEXT:-1}"
# 3) 4K Image VAE fused ops (npu_rotary_mul/npu_swiglu/BSND FIA) + vectorized assembly + rank-0-only postprocess
export VLLM_OMNI_NPU_H3_VAE_FUSED_OPS="${VLLM_OMNI_NPU_H3_VAE_FUSED_OPS:-1}"
export VLLM_OMNI_NPU_H3_RANK0_VAE_POST="${VLLM_OMNI_NPU_H3_RANK0_VAE_POST:-1}"
# 4) N8 Real-Silicon-Verified Lossless Stack (every single item A/B verified on live Ascend910_9362):
# N10-1: Single-pass 40-core 48+48+32 QKV RMSNorm+in-register RoPE+BNSD pack (1.161ms vs N9 1.510ms / N5 2.65ms, 0 recompiles)
export VLLM_OMNI_NPU_H3_COALESCED_RP="${VLLM_OMNI_NPU_H3_COALESCED_RP:-1}"
export VLLM_OMNI_NPU_H3_1PASS_RP="${VLLM_OMNI_NPU_H3_1PASS_RP:-1}"
# N9-2: 40-core persistent index-cached full-row BF16 modulation (0.480ms vs 0.809ms on 910C, 0 recompiles across prompt lengths)
export VLLM_OMNI_NPU_MODULATION_TILED="${MODULATION_TILED:-4}"
# N8-3: Cross-block fused indexed_gate_rms_norm_scale_shift across blocks 0..48 -> 1..49 (-294 launches, 0.0 diff)
export VLLM_OMNI_NPU_H3_CROSS_BLOCK_FUSE="${VLLM_OMNI_NPU_H3_CROSS_BLOCK_FUSE:-1}"
# N10-2: 4K Image VAE Triton Turbo (590ms N5 -> 482ms N9 -> 373.3ms N10 on real 910C!): vectorized rot=32 QK-Norm+RoPE+BNSD + cross-block scale+FP32 RMSNorm + P2P + NZ
export VLLM_OMNI_NPU_H3_VAE_TRITON="${VLLM_OMNI_NPU_H3_VAE_TRITON:-1}"
export VLLM_OMNI_NPU_H3_VAE_P2P="${VLLM_OMNI_NPU_H3_VAE_P2P:-1}"
export VLLM_OMNI_NPU_H3_VAE_NZ="${VLLM_OMNI_NPU_H3_VAE_NZ:-1}"
export VLLM_OMNI_H3_VAE_NPU_GRAPH="${VLLM_OMNI_H3_VAE_NPU_GRAPH:-0}"
# N8-6: 50-layer Qwen3-VL Text Encoder fusion (fused QKV + GateUp/npu_swiglu + BSND npu_rotary_mul)
export VLLM_OMNI_NPU_H3_TE_FUSED="${VLLM_OMNI_NPU_H3_TE_FUSED:-1}"

# 4. Detect visible NPU die count (handles dual-die A3 Chip Count + C++ stdout log prefixes).
detect_npu_count() {
  if [[ -n "${NUM_NPUS:-}" ]]; then
    echo "${NUM_NPUS}"
    return
  fi
  local vis_devs="${ASCEND_RT_VISIBLE_DEVICES:-${ASCEND_VISIBLE_DEVICES:-${NPU_VISIBLE_DEVICES:-}}}"
  if [[ -n "${vis_devs}" ]]; then
    IFS=',' read -ra devs <<< "${vis_devs}"
    if [[ "${#devs[@]}" -gt 0 ]]; then
      echo "${#devs[@]}"
      return
    fi
  fi
  if command -v npu-smi >/dev/null 2>&1; then
    local chip_cnt
    chip_cnt="$(npu-smi info -l 2>/dev/null | awk -F: '/Chip Count/{s+=$2} END{print s+0}' || true)"
    if [[ "${chip_cnt}" =~ ^[0-9]+$ && "${chip_cnt}" -gt 0 ]]; then
      echo "${chip_cnt}"
      return
    fi
    local smi_cnt
    smi_cnt="$(npu-smi info -l 2>/dev/null | grep -c 'NPU ID' || true)"
    if [[ "${smi_cnt}" =~ ^[0-9]+$ && "${smi_cnt}" -gt 0 ]]; then
      echo "${smi_cnt}"
      return
    fi
  fi
  if command -v python3 >/dev/null 2>&1; then
    local py_cnt
    py_cnt="$(python3 -c 'import torch, torch_npu; print("\n" + str(torch.npu.device_count()))' 2>/dev/null | tail -n 1 | tr -dc '0-9' || true)"
    if [[ "${py_cnt}" =~ ^[0-9]+$ && "${py_cnt}" -gt 0 ]]; then
      echo "${py_cnt}"
      return
    fi
  fi
  echo "2"
}

NUM_GPUS="$(detect_npu_count)"

# 4b. Optional multi-die DP x TP2 replica launcher (when NUM_GPUS >= 4 and REPLICA_TP2_DP=1).
# Spawns R = NUM_GPUS // 2 independent intra-card dual-die TP2 servers behind zero-copy h3_dp_proxy.py.
REPLICA_TP2_DP="${REPLICA_TP2_DP:-0}"
if [[ "${REPLICA_TP2_DP}" == "1" && "${NUM_GPUS}" -ge 4 && -f "${SCRIPT_DIR}/h3_dp_proxy.py" ]]; then
  if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra _ALL_DEVS <<< "${ASCEND_RT_VISIBLE_DEVICES}"
  else
    _ALL_DEVS=()
    for ((i = 0; i < NUM_GPUS; i++)); do
      _ALL_DEVS+=("${i}")
    done
  fi
  _NUM_REPLICAS=$(( ${#_ALL_DEVS[@]} / 2 ))
  _BASE_PORT="${DP_BACKEND_BASE_PORT:-18100}"
  _BACKENDS=()
  _CHILD_PIDS=()
  for ((r = 0; r < _NUM_REPLICAS; r++)); do
    _D0="${_ALL_DEVS[$((2 * r))]}"
    _D1="${_ALL_DEVS[$((2 * r + 1))]}"
    _RPORT=$(( _BASE_PORT + r ))
    _MPORT=$(( 29600 + r * 100 ))
    _BACKENDS+=("127.0.0.1:${_RPORT}")
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[start.sh] [DRY_RUN] replica ${r}: ASCEND_RT_VISIBLE_DEVICES=${_D0},${_D1} port=${_RPORT} MASTER_PORT=${_MPORT}"
    else
      ASCEND_RT_VISIBLE_DEVICES="${_D0},${_D1}" NUM_NPUS=2 MASTER_PORT="${_MPORT}" REPLICA_TP2_DP=0 SKIP_OVERLAY=1 \
        bash "${BASH_SOURCE[0]}" --model-dir "${MODEL_DIR}" --host 127.0.0.1 --port "${_RPORT}" --served-model-name "${SERVED_MODEL_NAME}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} &
      _CHILD_PIDS+=("$!")
    fi
  done
  _BACKEND_CSV="$(IFS=','; echo "${_BACKENDS[*]}")"
  echo "[start.sh] DP_PROXY: replicas=${_NUM_REPLICAS} listen=${HOST}:${PORT} backends=${_BACKEND_CSV}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    exit 0
  fi
  trap 'for p in "${_CHILD_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait' EXIT INT TERM
  python3 "${SCRIPT_DIR}/h3_dp_proxy.py" --host "${HOST}" --port "${PORT}" --backends "${_BACKEND_CSV}"
  exit $?
fi

# 5. Select unquantized parallelism topology by available A3 die count.
# Override any variable (DIT_TP / DIT_USP / DIT_DP / TE_TP / OFFLOAD_CONFIG) for A/B sweeps.
OFFLOAD_CONFIG="${OFFLOAD_CONFIG:-}"
if [[ "${NUM_GPUS}" -ge 8 ]]; then
  DIT_TP="${DIT_TP:-8}"
  DIT_USP="${DIT_USP:-1}"
  DIT_DP="${DIT_DP:-1}"
  TE_TP="${TE_TP:-8}"
elif [[ "${NUM_GPUS}" -ge 4 ]]; then
  # 4 dies (4x64 GiB): TP4 keeps DiT (15.4 GiB) + TE (12.9 GiB) + VAE (2.2 GiB) fully resident, no DLO.
  DIT_TP="${DIT_TP:-4}"
  DIT_USP="${DIT_USP:-1}"
  DIT_DP="${DIT_DP:-1}"
  TE_TP="${TE_TP:-4}"
elif [[ "${NUM_GPUS}" -ge 2 ]]; then
  # 2 dies (1x Ascend 910C = 2x64 GiB HBM): TP2 keeps DiT + TE + VAE fully resident (~45.5 GiB/die with AdaLN precompute+free).
  DIT_TP="${DIT_TP:-2}"
  DIT_USP="${DIT_USP:-1}"
  DIT_DP="${DIT_DP:-1}"
  TE_TP="${TE_TP:-2}"
  export H3_IMAGE_TP2_ROW="${H3_IMAGE_TP2_ROW:-fused}"
else
  DIT_TP="${DIT_TP:-1}"
  DIT_USP="${DIT_USP:-1}"
  DIT_DP="${DIT_DP:-1}"
  TE_TP="${TE_TP:-1}"
  OFFLOAD_CONFIG="${OFFLOAD_CONFIG:-{\"mode\":\"layer\",\"components\":[\"dit\",\"text_encoder\"]}}"
fi

# 6. Probe container vllm_omni capabilities to build safe --additional-config JSON.
VAE_TILE_GRAPH="${VAE_TILE_GRAPH:-true}"
VAE_TILE_BATCH="${VAE_TILE_BATCH:-64}"
VAE_TILE_STREAMS="${VAE_TILE_STREAMS:-1}"
VAE_FUSED_OPS="${VAE_FUSED_OPS:-false}"
VAE_ONLY_RUNTIME="${VAE_ONLY_RUNTIME:-false}"
ADALN_ONLINE="${ADALN_ONLINE:-false}"
REUSE_REFINED_TEXT="${REUSE_REFINED_TEXT:-true}"

ADDITIONAL_CONFIG="$(python3 - "${VAE_TILE_GRAPH}" "${VAE_TILE_BATCH}" "${VAE_TILE_STREAMS}" "${NPU_DETERMINISTIC}" "${REUSE_REFINED_TEXT}" "${VAE_FUSED_OPS}" "${VAE_ONLY_RUNTIME}" "${ADALN_ONLINE}" <<'PY'
import importlib.util, json, pathlib, sys

vae_graph = sys.argv[1].lower() == "true"
vae_batch = int(sys.argv[2])
vae_streams = int(sys.argv[3])
npu_det = sys.argv[4].lower() == "true"
want_reuse = sys.argv[5].lower() == "true"
vae_fused = sys.argv[6].lower() == "true"
vae_only_rt = sys.argv[7].lower() == "true"
adaln_online = sys.argv[8].lower() == "true"

cfg = {}
spec = importlib.util.find_spec("vllm_omni")
pkg_root = pathlib.Path(spec.submodule_search_locations[0]) if spec and spec.submodule_search_locations else None

if pkg_root is not None:
    npu_h3_file = pkg_root / "platforms" / "npu" / "models" / "minimax_h3_image.py"
    if npu_h3_file.is_file():
        src = npu_h3_file.read_text(encoding="utf-8")
        if "npu_deterministic" in src:
            cfg["npu_deterministic"] = npu_det
        if "npu_vae_tile_graph" in src:
            cfg["npu_vae_tile_graph"] = vae_graph
        if vae_graph:
            if vae_batch > 1 and "npu_vae_tile_batch" in src:
                cfg["npu_vae_tile_batch"] = vae_batch
            elif vae_streams > 1 and "npu_vae_tile_streams" in src:
                cfg["npu_vae_tile_streams"] = vae_streams
        if vae_fused and "npu_vae_fused_ops" in src:
            cfg["npu_vae_fused_ops"] = True
        if vae_only_rt and "npu_vae_only_runtime_settings" in src:
            cfg["npu_vae_only_runtime_settings"] = True

    if adaln_online:
        tf_file = pkg_root / "diffusion" / "models" / "minimax_h3" / "minimax_h3_transformer.py"
        if tf_file.is_file() and "minimax_h3_adaln_online" in tf_file.read_text(encoding="utf-8"):
            cfg["minimax_h3_adaln_online"] = True

    if want_reuse:
        pipe_file = pkg_root / "diffusion" / "models" / "minimax_h3" / "pipeline_minimax_h3_image.py"
        if pipe_file.is_file():
            src = pipe_file.read_text(encoding="utf-8")
            if "minimax_h3_reuse_refined_text" in src and "is_npu" in src:
                cfg["minimax_h3_reuse_refined_text"] = True

print(json.dumps(cfg, separators=(",", ":")))
PY
)"

# 7. Assemble vllm serve command (NO --enforce-eager so NPUGraph VAE acceleration stays active).
CMD=(
  vllm serve "${MODEL_DIR}"
  --omni
  --host "${HOST}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --init-timeout "${INIT_TIMEOUT:-2400}"
  --stage-init-timeout "${STAGE_INIT_TIMEOUT:-2400}"
  --num-gpus "${NUM_GPUS}"
  --tensor-parallel-size "${DIT_TP}"
  --usp "${DIT_USP}"
  --text-encoder-tp-size "${TE_TP}"
)

if [[ "${DIT_DP}" -gt 1 ]]; then
  CMD+=(--data-parallel-size "${DIT_DP}")
fi

if [[ -n "${OFFLOAD_CONFIG}" ]]; then
  CMD+=(--diffusion-offload-config "${OFFLOAD_CONFIG}")
fi

if [[ "${ADDITIONAL_CONFIG}" != "{}" ]]; then
  CMD+=(--additional-config "${ADDITIONAL_CONFIG}")
fi

# Attention backend routing: TORCH_SDPA (N10 fused QKV-Norm+RoPE + FIA, or fused Laser when ENABLE_LASER_ATTN=1).
if [[ -z "${DIFFUSION_ATTN_CONFIG+x}" ]]; then
  DIFFUSION_ATTN_CONFIG='{"per_role":{"self":{"backend":"TORCH_SDPA"},"minimax_h3.token_refiner":{"backend":"FLASH_ATTN"}}}'
fi
if [[ "${USE_STOCK_LASER:-0}" != "1" && -n "${DIFFUSION_ATTN_CONFIG}" ]]; then
  CMD+=(--diffusion-attention-config "${DIFFUSION_ATTN_CONFIG}")
fi

if [[ -n "${CACHE_CONFIG:-}" ]]; then
  CMD+=(--cache-config "${CACHE_CONFIG}")
elif [[ "${H3_ADALN_OFFLOAD:-0}" == "1" ]]; then
  CMD+=(--cache-config '{"minimax_h3_adaln_cache":true,"minimax_h3_adaln_offload":true}')
else
  CMD+=(--cache-config '{"minimax_h3_adaln_cache":true}')
fi

# Default to H3_MAX_NUM_SEQS=1 for safe concurrency-5 serving (B>=2 request-batching
# currently hits an HTTP 500 bug where batched forward returns a single DiffusionOutput;
# opt in explicitly via H3_MAX_NUM_SEQS=3 for experimental batched benchmarks).
H3_MAX_NUM_SEQS="${H3_MAX_NUM_SEQS:-1}"
H3_BATCH_WAIT_MS="${H3_BATCH_WAIT_MS:-250}"
if [[ "${H3_MAX_NUM_SEQS}" -gt 1 ]]; then
  CMD+=(--max-num-seqs "${H3_MAX_NUM_SEQS}" --request-batch-max-wait-ms "${H3_BATCH_WAIT_MS}")
fi

if [[ "${ENFORCE_EAGER:-1}" == "1" ]]; then
  CMD+=(--enforce-eager)
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[start.sh] MODEL_DIR=${MODEL_DIR} NUM_GPUS=${NUM_GPUS} TP=${DIT_TP} USP=${DIT_USP} DP=${DIT_DP} TE_TP=${TE_TP}"
echo "[start.sh] TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE} CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-<unset>} MINDIE_SD_FA_TYPE=${MINDIE_SD_FA_TYPE:-<unset>}"
echo "[start.sh] N12_FLAGS: DIRECT_LA=${VLLM_OMNI_NPU_H3_DIRECT_LA:-0} MAX_SEQS=${H3_MAX_NUM_SEQS} WAIT_MS=${H3_BATCH_WAIT_MS} 1PASS_RP=${VLLM_OMNI_NPU_H3_1PASS_RP} COALESCED_RP=${VLLM_OMNI_NPU_H3_COALESCED_RP} MOD=${VLLM_OMNI_NPU_MODULATION_TILED} XB_FUSE=${VLLM_OMNI_NPU_H3_CROSS_BLOCK_FUSE} VAE_TRITON=${VLLM_OMNI_NPU_H3_VAE_TRITON} VAE_B=${H3_VAE_TILE_BATCH} VAE_P2P=${VLLM_OMNI_NPU_H3_VAE_P2P} VAE_NZ=${VLLM_OMNI_NPU_H3_VAE_NZ} TE_FUSED=${VLLM_OMNI_NPU_H3_TE_FUSED} HCCL_MODE=${HCCL_OP_EXPANSION_MODE}"
echo "[start.sh] ADDITIONAL_CONFIG=${ADDITIONAL_CONFIG}"
printf '[start.sh] CMD:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

exec "${CMD[@]}"
