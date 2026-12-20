#!/usr/bin/env bash
# P0-1 one-shot runner on Ascend A3:
#   1) Compile ascendc/src/h3_mod.cpp with default -DH3_SCALAR_MEAN
#   2) Record build command + nm -D exported symbols
#   3) Run strict AB/BA 10-round benchmark across 2 seeds x 11 T shapes -> h3_mod_abba_results.json
#   4) Run msprof op targeted specifically at --kernel-name=rms_norm_indexed + msprof app_prof
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/evidence_out/p0_1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$OUT_DIR"

LIB_OUT="$OUT_DIR/libh3mod.so"
BUILD_LOG="$OUT_DIR/build_and_nm.log"

echo "=== [1/3] Compiling ascendc/src/h3_mod.cpp (-DH3_SCALAR_MEAN) ==="
export H3_DEFS="-DH3_SCALAR_MEAN"
export H3_BUILD_CMD="bash $REPO_ROOT/ascendc/src/build.sh $REPO_ROOT/ascendc/src/h3_mod.cpp $LIB_OUT"
{
  echo "CMD: $H3_BUILD_CMD"
  bash "$REPO_ROOT/ascendc/src/build.sh" "$REPO_ROOT/ascendc/src/h3_mod.cpp" "$LIB_OUT"
  echo "--- nm -D $LIB_OUT ---"
  nm -D "$LIB_OUT"
} | tee "$BUILD_LOG"

echo "=== [2/3] Running P0-1 AB/BA 10 rounds x 2 seeds x 11 shapes (overlay MODE=0/4 vs Ascend C) ==="
"$PYTHON_BIN" "$SCRIPT_DIR/p0_1_h3_mod_abba.py" \
  --lib "$LIB_OUT" \
  --overlay-indexed-mod "$REPO_ROOT/overlay/vllm_omni_overlay/diffusion/layers/indexed_modulation.py" \
  --out "$OUT_DIR/h3_mod_abba_results.json"

echo "=== [3/3] Profiling T=16528 rms_norm_indexed with msprof op + msprof ==="
MSPROF_DIR="$OUT_DIR/msprof_T16528"
rm -rf "$MSPROF_DIR"
mkdir -p "$MSPROF_DIR"
TARGET_CMD="$PYTHON_BIN $SCRIPT_DIR/p0_1_h3_mod_abba.py --lib $LIB_OUT --msprof-target --msprof-rows 16528 --msprof-iters 5"

if command -v msprof >/dev/null 2>&1; then
  msprof op \
    --kernel-name="rms_norm_indexed" \
    --launch-count=5 \
    --output="$MSPROF_DIR/op_prof" \
    --application="$TARGET_CMD" \
    2>&1 | tee "$OUT_DIR/msprof_op.log" || true

  msprof \
    --output="$MSPROF_DIR/app_prof" \
    --application="$TARGET_CMD" \
    --aic-metrics=MemoryUB \
    --task-time=on \
    2>&1 | tee "$OUT_DIR/msprof_app.log" || true
else
  echo "WARN: msprof not found in PATH" | tee "$OUT_DIR/msprof_op.log"
fi

echo "=== P0-1 COMPLETE: $OUT_DIR ==="
ls -la "$OUT_DIR"
