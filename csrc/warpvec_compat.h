#pragma once
// =============================================================================
// WarpVec v2.1 — Single-Source NVIDIA CUDA & AMD ROCm / Hygon DCU HIP Header
//   Supports NVIDIA (sm_80..sm_120), AMD RDNA 3/4 (Wave32), AMD CDNA & Hygon DCU (Wave64)
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__) || defined(__HIPCC__)
  #define WARPVEC_HIP 1
  #include <hip/hip_runtime.h>
  #include <hip/hip_fp16.h>
  using wvStream_t = hipStream_t;
  #define WV_MEMCPY_TO_SYMBOL(sym, src, sz) hipMemcpyToSymbol(HIP_SYMBOL(sym), (src), (sz))
  #define WV_SYNCWARP() __syncthreads()

  __device__ __forceinline__ float wv_shfl_xor_32(float v, int mask) {
      return __shfl_xor(v, mask, 32);
  }
  __device__ __forceinline__ unsigned int wv_shfl_xor_u32_32(unsigned int v, int mask) {
      return __shfl_xor(v, mask, 32);
  }
  __device__ __forceinline__ unsigned int wv_ballot_32(int pred) {
      unsigned long long full = __ballot(pred);
      // Extract the 32-lane sub-warp slice (works identically on Wave32 and Wave64)
      int sub = (threadIdx.x >> 5) & 1;
      return (unsigned int)((full >> (sub * 32)) & 0xffffffffull);
  }
#else
  #define WARPVEC_HIP 0
  #include <cuda_runtime.h>
  #include <cuda_fp16.h>
  using wvStream_t = cudaStream_t;
  #define WV_MEMCPY_TO_SYMBOL(sym, src, sz) cudaMemcpyToSymbol((sym), (src), (sz))
  #define WV_SYNCWARP() __syncwarp()

  __device__ __forceinline__ float wv_shfl_xor_32(float v, int mask) {
      return __shfl_xor_sync(0xffffffffu, v, mask);
  }
  __device__ __forceinline__ unsigned int wv_shfl_xor_u32_32(unsigned int v, int mask) {
      return __shfl_xor_sync(0xffffffffu, v, mask);
  }
  __device__ __forceinline__ unsigned int wv_ballot_32(int pred) {
      return __ballot_sync(0xffffffffu, pred);
  }
#endif
