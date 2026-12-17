#!/usr/bin/env bash
set -euo pipefail

# Universal AMD ROCm / Hygon DCU HIP Kernel Builder for WarpVec v2.1
# Supports:
#   - AMD RDNA 3 (RX 7900 XTX / W7900D: gfx1100)
#   - AMD RDNA 4 (RX 9070 XT: gfx1201)
#   - AMD CDNA (MI250X / MI300X: gfx90a / gfx942)
#   - Hygon DCU (gfx936 / gfx928)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${WARPVEC_LIB_DIR:-$SCRIPT_DIR/../warpvec/lib}"
mkdir -p "$OUT_DIR"

HIPCC="${HIPCC:-$(command -v hipcc || echo /opt/rocm/bin/hipcc)}"
if [[ ! -x "${HIPCC}" ]]; then
  echo "[WarpVec HIP build] ERROR: hipcc not found. Install ROCm / DTK or set HIPCC=/path/to/hipcc" >&2
  exit 1
fi

ARCH="${ROCM_ARCH:-${HIP_ARCH:-}}"
if [[ -z "${ARCH}" ]]; then
  ARCH="$(python3 - <<'PY' 2>/dev/null || true
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gcn = getattr(props, "gcnArchName", "") or ""
    print(gcn.split(":")[0])
PY
)"
fi
if [[ -z "${ARCH}" ]] && command -v rocminfo >/dev/null 2>&1; then
  ARCH="$(rocminfo | grep -oE 'gfx[0-9a-f]+' | head -n1 || true)"
fi
ARCH="${ARCH:-gfx1100}"

echo "[WarpVec HIP build] hipcc=${HIPCC} | arch=${ARCH} | out=${OUT_DIR}"
"${HIPCC}" -O3 -x hip -D__HIP_PLATFORM_AMD__ --offload-arch="${ARCH}" -fPIC -shared \
  "${SCRIPT_DIR}/warpvec_f2_bitplane.cu" -o "${OUT_DIR}/libwarpvec_f2.so"

ls -lh "${OUT_DIR}/libwarpvec_f2.so"
echo "[WarpVec HIP build] SUCCESS (${ARCH})"
