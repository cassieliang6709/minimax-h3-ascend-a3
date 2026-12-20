#!/bin/bash
# Build all four MiniMax-H3 Ascend C modulation kernels into individual shared libraries.
# One .so per translation unit (kernel_operator.h defines g_tilingKey in every TU).
set -euo pipefail

SCRIPT_DIR="$(realpath "$(dirname "$0")")"
OUT_DIR_RAW="${1:-$SCRIPT_DIR/../build}"
mkdir -p "$OUT_DIR_RAW"
OUT_DIR="$(realpath "$OUT_DIR_RAW")"

KERNELS=(
  "h3_mod.cpp:libh3mod.so"
  "h3_mod_v2.cpp:libh3mod_v2.so"
  "h3_gate_mod.cpp:libh3gatemod.so"
  "h3_gate.cpp:libh3gate.so"
)

for entry in "${KERNELS[@]}"; do
  src_name="${entry%%:*}"
  so_name="${entry##*:}"
  src_path="$SCRIPT_DIR/$src_name"
  out_path="$OUT_DIR/$so_name"
  echo "=== Building $src_name -> $out_path ==="
  bash "$SCRIPT_DIR/build.sh" "$src_path" "$out_path"
done

echo "=== Built all Ascend C modulation libraries in $OUT_DIR ==="
ls -lh "$OUT_DIR"/libh3*.so
