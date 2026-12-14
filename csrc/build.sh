#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${WARPVEC_LIB_DIR:-$SCRIPT_DIR/../warpvec/lib}"
mkdir -p "$OUT_DIR"

if [ -n "${CUDA_ARCH:-}" ]; then
  ARCH="$CUDA_ARCH"
else
  ARCH="$(python3 -c 'import torch; cc=torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8,6); print(f"sm_{cc[0]}{cc[1]}")' 2>/dev/null || echo sm_86)"
fi

NVCC_BIN="${NVCC:-$(command -v nvcc || true)}"
if [ -z "$NVCC_BIN" ]; then
  NVCC_BIN="$(python3 -c 'import pathlib, site; p=[x for d in site.getsitepackages() for x in pathlib.Path(d).glob("nvidia/cu*/bin/nvcc")]; print(p[0] if p else "")' 2>/dev/null || true)"
fi
if [ -z "$NVCC_BIN" ]; then
  echo "ERROR: nvcc not found. Install CUDA Toolkit or set NVCC=/path/to/nvcc" >&2
  exit 1
fi

echo "[WarpVec build] arch=${ARCH} | nvcc=${NVCC_BIN} | out=${OUT_DIR}"
"$NVCC_BIN" -O3 --use_fast_math -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/warpvec_f2_bitplane.cu" -o "$OUT_DIR/libwarpvec_f2.so"

ls -lh "$OUT_DIR/libwarpvec_f2.so"
echo "[WarpVec build] SUCCESS"
