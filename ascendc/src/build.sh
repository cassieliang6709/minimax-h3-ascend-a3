#!/bin/bash
# One shared library per translation unit: kernel_operator.h defines g_tilingKey in
# every TU, so linking two kernel sources together fails with a duplicate symbol.
set -e
# CANNLab runs the competition image's userland out of an unpacked rootfs, so the
# toolkit is not at the usual absolute path. Honour ASCEND_TOOLKIT_HOME when the
# environment already defines it and only source set_env.sh when it does not.
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
fi
T=${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}
BISHENG=${BISHENG:-$(command -v bisheng || echo "$T/../../cann-9.2.1/bin/bisheng")}
[ -x "$BISHENG" ] || { echo "BUILD_FAIL no bisheng at $BISHENG"; exit 1; }
SRC_RAW=${1:-/opt/atomgit/ac/h3_mod.cpp}
OUT_RAW=${2:-/opt/atomgit/ac/libh3mod.so}
SRC=$(realpath "$SRC_RAW")
mkdir -p "$(dirname "$OUT_RAW")"
OUT="$(realpath "$(dirname "$OUT_RAW")")/$(basename "$OUT_RAW")"
cd "$(dirname "$SRC")"
DEFS=${H3_DEFS:--DH3_SCALAR_MEAN}
"$BISHENG" -xcce -O2 -std=c++17 --cce-aicore-arch=dav-c220-vec -fPIC -shared $DEFS \
  -I"$T/compiler/tikcpp/tikcfw" -I"$T/compiler/tikcpp/tikcfw/impl" \
  -I"$T/compiler/tikcpp/tikcfw/interface" -I"$T/include" \
  "$SRC" -o "$OUT" -L"$T/lib64" -lruntime -lascendcl 2> build.err \
  && echo BUILD_OK || { echo BUILD_FAIL; grep -m6 -E "error:" build.err; exit 1; }
nm -D "$OUT" | grep " T .*_launch"
