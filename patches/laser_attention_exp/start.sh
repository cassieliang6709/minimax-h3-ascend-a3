#!/usr/bin/env bash
set -euo pipefail

# MiniMax-H3-Image, 2 A3 dies. Stock weight files and full sampling schedule.
model_dir=/home/model_weights/MiniMax-H3-Image
if [[ $# == 2 && $1 == --model-dir ]]; then
    model_dir=$2
elif [[ $# != 0 ]]; then
    echo 'Usage: bash start.sh [--model-dir PATH]' >&2
    exit 2
fi
if [[ ! -r "$model_dir/model_index.json" ]]; then
    echo "Missing model_index.json under $model_dir" >&2
    exit 1
fi

export H3_VAE_TILE_BATCH=32
export H3_VAE_FP32_RMS=1
export H3_PREFIX_FIA_BNSD=1
export H3_IMAGE_TP2_ROW=fused
export H3_FIA_DIRECT_BSND=1
export H3_FIA_TILE_ROWS=0
export H3_STEP_SILU=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# vLLM-Omni ships four kernels for the AdaLN modulation layer and picks a conservative
# one by default. Mode 4 keeps the modulation tables resident per core instead of
# re-reading shift[idx] and scale[idx] from global memory for every token row, which
# takes the three modulation kernels from 3.65 ms to 1.83 ms per layer on this chip.
# Accumulation stays in fp32 and nothing is quantised or skipped; only the order of the
# sum of squares changes. Measured against a float64 reference on the real 16528x5376
# shape: 899 of 88.8M output elements differ from the default kernel, aggregate relative
# error is identical to ten digits, and on the elements that do differ mode 4 is closer
# to the exact value more often than the default (535 to 364). Set 0, 1 or 2 to compare.
export VLLM_OMNI_NPU_MODULATION_TILED=${VLLM_OMNI_NPU_MODULATION_TILED:-4}

# MindIE-SD ships its laser attention kernel as a custom operator vendor package and
# registers it by setting ASCEND_CUSTOM_OPP_PATH when mindiesd is imported. CANN reads
# that path once, before its runtime comes up, so importing inside the server is too
# late and the operator loads without tiling. Export it here instead. H3_LASER_ATTN=0
# skips all of this and leaves the attention backend on its stock FIA path.
export H3_LASER_ATTN=${H3_LASER_ATTN:-1}
if [[ "$H3_LASER_ATTN" == 1 && -z "${ASCEND_CUSTOM_OPP_PATH:-}" ]]; then
    mindiesd_vendors=$(python - <<'MINDIESD_VENDORS_PY' 2>/dev/null || true
import importlib.util
import os

spec = importlib.util.find_spec("mindiesd")
locations = list(spec.submodule_search_locations) if spec is not None else []
if locations:
    root = os.path.join(locations[0], "ops", "vendors")
    found = [os.path.join(root, name) for name in ("customize_transformer", "aie_ascendc", "customize")]
    print(os.pathsep.join(path for path in found if os.path.isdir(path)))
MINDIESD_VENDORS_PY
    )
    if [[ -n "$mindiesd_vendors" ]]; then
        export ASCEND_CUSTOM_OPP_PATH="$mindiesd_vendors"
        echo "H3_LASER_ATTN=1 ASCEND_CUSTOM_OPP_PATH=$mindiesd_vendors"
    else
        echo "H3_LASER_ATTN=1 but mindiesd was not found; the server stays on FIA"
    fi
fi

# Record the evaluation machine's real model and core counts on stdout, before
# the server starts. Platform eval logs keep stdout but drop the probe stderr,
# so without this we cannot tell Ascend910_9362 (20 cube / 40 vector) from
# Ascend910_9382 (24 / 48) and every MFU figure stays a guess. Logging only.
python - <<'H3_PROBE_PY' || echo "H3_PROBE failed (non-fatal)"
import torch, torch_npu
p = torch_npu.npu.get_device_properties(0)
fields = {a: getattr(p, a) for a in dir(p) if not a.startswith("_")}
import os
# Device count first: N5 hard-codes --num-gpus 2, so if the evaluation container
# exposes more dies we have been leaving them idle in every run so far.
print("H3_PROBE device_count", torch_npu.npu.device_count(), flush=True)
for var in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES",
            "NPU_VISIBLE_DEVICES", "NPU-VISIBLE-DEVICES"):
    print(f"H3_PROBE env {var}={os.environ.get(var)!r}", flush=True)
for i in range(torch_npu.npu.device_count()):
    free, total = torch_npu.npu.mem_get_info(i)
    print(f"H3_PROBE die{i} {torch_npu.npu.get_device_name(i)} "
          f"free={free >> 30}GiB total={total >> 30}GiB", flush=True)
print("H3_PROBE device", torch_npu.npu.get_device_name(0), flush=True)
print("H3_PROBE properties", fields, flush=True)
try:
    from triton.runtime import driver
    print("H3_PROBE triton", driver.active.utils.get_device_properties(0), flush=True)
except Exception as exc:
    print("H3_PROBE triton unavailable:", exc, flush=True)
H3_PROBE_PY
# Card ids are not 0-based on every host, so list all cards instead of asking for one.
npu-smi info -m 2>&1 | sed 's/^/H3_PROBE map /' || true
for card in $(npu-smi info -m 2>/dev/null | awk 'NR>1 && $1 ~ /^[0-9]+$/ {print $1}' | sort -u); do
    npu-smi info -t board -i "$card" 2>&1 | sed "s/^/H3_PROBE board$card /"
done || true
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/dev/null/minimax-h3-pyc
minimax_pythonpath=$(python - "$(dirname -- "${BASH_SOURCE[0]}")" <<'MINIMAX_SOURCE_PY'
"""Runtime embedded in the generated start.sh. Uses the active Python standard library."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def regular(root, target):
    path = root / target
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"expected a regular source file under {root}: {target}")
    return path


def read_package(repo, expected, bundle_sha):
    import io

    raw = (repo / "candidate-source.zip").read_bytes()
    if digest(raw) != bundle_sha:
        raise ValueError("candidate-source.zip SHA256 mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("candidate-source.zip member list mismatch")
        files = {target: archive.read(target) for target in expected}
    if any(digest(data) != expected[target][1] for target, data in files.items()):
        raise ValueError("candidate source SHA256 mismatch")
    return files


def working_copy(base, files, bundle_sha):
    # A per-user temporary copy can be reused by concurrent launchers and spawn workers.
    uid = os.getuid() if hasattr(os, "getuid") else "local"
    cache = Path(tempfile.gettempdir()).resolve() / f"minimax-h3-source-{uid}"
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if (cache.is_symlink() or not cache.is_dir()
            or (hasattr(os, "getuid") and (info.st_uid != uid or info.st_mode & 0o077))):
        raise ValueError(f"unsafe working-copy directory: {cache}")
    dest = cache / digest(("source-copy-v1\0" + str(base) + "\0" + bundle_sha).encode())
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / "source"
            # Copy the package (including resources and extension modules), never site-packages or weights.
            shutil.copytree(base / "vllm_omni", stage / "vllm_omni", symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
            for target, data in files.items():
                path = regular(stage, target)
                path.unlink()
                path.write_bytes(data)
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
                # Another complete copy may have won the rename. Check its files below.
    if dest.is_symlink() or any(digest(regular(dest, k).read_bytes()) != digest(v) for k, v in files.items()):
        raise ValueError(f"invalid existing source copy: {dest}")
    return dest


CHECK_IMPORTS = """
import hashlib, importlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for target, checksums in json.loads(sys.argv[2]).items():
    parts = list(pathlib.PurePosixPath(target).with_suffix('').parts)
    if parts[-1] == '__init__':
        parts.pop()
    name = '.'.join(parts)
    module = importlib.import_module(name)
    path = pathlib.Path(module.__file__).resolve()
    if path != root / target or hashlib.sha256(path.read_bytes()).hexdigest() != checksums[1]:
        raise RuntimeError(f'{name} resolved to the wrong candidate source: {path}')
    print(f'candidate import OK {name} {checksums[1]} {path}', file=sys.stderr, flush=True)
"""


def activate(repo, expected, bundle_sha):
    spec = importlib.util.find_spec("vllm_omni")
    if spec is None or not spec.origin or Path(spec.origin).name != "__init__.py":
        raise RuntimeError("activate the pinned vLLM-Omni Python environment before launching")
    base = Path(spec.origin).resolve().parents[1]
    observed = {k: digest(regular(base, k).read_bytes()) for k in expected}
    if all(observed[k] == v[1] for k, v in expected.items()):
        root = base
    elif all(observed[k] == v[0] for k, v in expected.items()):
        root = working_copy(base, read_package(repo, expected, bundle_sha), bundle_sha)
    else:
        raise ValueError(f"source is neither the pinned baseline nor the complete candidate: {observed}")
    paths = [str(root)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    # The shell uses stdout as the final PYTHONPATH. All imported library logs go to stderr.
    subprocess.run([sys.executable, "-c", CHECK_IMPORTS, str(root), json.dumps(expected)],
                   env=env, check=True, stdout=sys.stderr)
    print(env["PYTHONPATH"])

activate(Path(sys.argv[1]), {'vllm_omni/diffusion/attention/backends/sdpa.py': ['e21722cb668d58c5f17d5790a0915c62b01d55e8456b86dd79cf6cf2ba2f0f36', '6c7ec8429b43a075df22fb9076c92a2237b637f6f88e51b1f6c598693a853963'], 'vllm_omni/diffusion/models/minimax_h3/image_vae.py': ['9bf8e1ac4e978cdb484e29d8ea22d22c5aafb281db4ab72a9fba214360368bce', 'ebce4bed5e38b61f52b65bf463dbc6d6a0a583787d231852218f3f3338834a59'], 'vllm_omni/diffusion/models/minimax_h3/minimax_h3_blocks.py': ['4a38abcabbc16174474eeac772148957ddf3c4dec298d90b7a317577e0d8a0d1', '7bbcaee0a9091796d79f2fb0e40b6aa436179ea89059188c860b5732bc4cd4ea'], 'vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py': ['4d0e1c76fe4b04bb2179ef18146a55733cb255d1d396676a5378228272b47d5f', 'c4f06eb2e793a343e6a29983a767db62e6aa3a63dba4e1d20cfaa49bf43c5fab'], 'vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_image.py': ['acb66dcb01104823276fc62695bee85d37c56fd51f1787d810c2fb8aa4285223', '6518695bc464c865950a4b1b5117dc36618f1a10f2d7ce328be030831ea8ff4c']}, '3b0d3eb305eb64984844bd6b7ab4c92e7c6546ea3052764be87d2bd43bee004a')
MINIMAX_SOURCE_PY
)
export PYTHONPATH="$minimax_pythonpath"

exec vllm serve "$model_dir" --omni \
    --host 127.0.0.1 --port 18089 \
    --served-model-name MiniMaxAI/MiniMax-H3-Image \
    --init-timeout 2400 --stage-init-timeout 2400 \
    --cache-config '{"minimax_h3_adaln_cache":false}' \
    --diffusion-attention-config '{"per_role":{"self":{"backend":"TORCH_SDPA"},"minimax_h3.token_refiner":{"backend":"FLASH_ATTN"}}}' \
    --enforce-eager --num-gpus 2 \
    --tensor-parallel-size 2 --usp 1 --text-encoder-tp-size 2
