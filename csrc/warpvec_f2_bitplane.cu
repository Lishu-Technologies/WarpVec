// =============================================================================
// WarpVec v2.1 — Zero-Training, Zero-Codebook, 0-LUT Hardware Bit-Op Vector Engine
//   - Single-Source Portable NVIDIA CUDA + AMD ROCm/HIP + Hygon DCU
//   - v2.1 Default: Single-Pass Keyed Rand-Sign H_128 (128/128 full-support orthogonal
//     dispersion in 1x FWHT per stage — 3x fewer FWHT passes than v2.0 F2-Chirp!)
//   - v2.0 Legacy:  Keyed F2-Chirp retained for full backward compatibility
//   - GPU-Native RaBitQ-Style 0-LUT Asymmetric 4-Bit Query x 1-Bit DB Scan (__popc)
//     + Streaming Cone-Centering + Progressive 2-Bit/4-Bit Max-Lloyd Top-K Rerank
// =============================================================================
#include "warpvec_compat.h"
#include <stdint.h>
#include <math.h>

typedef unsigned short u16;
typedef unsigned int   u32;
typedef unsigned char  u8;

__constant__ u32 d_wv_k0;
__constant__ u32 d_wv_k1;
__constant__ u32 d_wv_k2;
__constant__ u32 d_wv_k3;

__device__ __forceinline__ float wv_f2_chirp_sign128(int idx) {
    int q = (((idx >> 0) & 1) & ((idx >> 1) & 1))
          ^ (((idx >> 2) & 1) & ((idx >> 3) & 1))
          ^ (((idx >> 4) & 1) & ((idx >> 5) & 1))
          ^ ((idx >> 6) & 1);
    return q ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wv_fwht128_inreg(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
        float o0 = wv_shfl_xor_32(v0, mask);
        float o1 = wv_shfl_xor_32(v1, mask);
        float o2 = wv_shfl_xor_32(v2, mask);
        float o3 = wv_shfl_xor_32(v3, mask);
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }
}

__device__ __forceinline__ void wv_f2_chirp128_inreg(float& v0, float& v1, float& v2, float& v3, int lane) {
    const int i0 = lane << 2;
    wv_fwht128_inreg(v0, v1, v2, v3, lane);
    v0 *= wv_f2_chirp_sign128(i0 + 0);
    v1 *= wv_f2_chirp_sign128(i0 + 1);
    v2 *= wv_f2_chirp_sign128(i0 + 2);
    v3 *= wv_f2_chirp_sign128(i0 + 3);
    wv_fwht128_inreg(v0, v1, v2, v3, lane);
    constexpr float INV_128 = 0.0078125f;
    v0 *= INV_128; v1 *= INV_128; v2 *= INV_128; v3 *= INV_128;
}

__device__ __forceinline__ float wv_key_sign(u32 idx, u32 salt) {
    u32 h = (((idx ^ salt) ^ d_wv_k2) * d_wv_k0 + d_wv_k1) ^ d_wv_k3;
    h ^= (h >> 16);
    h *= (d_wv_k0 | 1u);
    return (h & 0x80000000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wv_randh128_inreg(float& v0, float& v1, float& v2, float& v3, int off, int lane, u32 salt) {
    v0 *= wv_key_sign((u32)(off + 0), salt);
    v1 *= wv_key_sign((u32)(off + 1), salt);
    v2 *= wv_key_sign((u32)(off + 2), salt);
    v3 *= wv_key_sign((u32)(off + 3), salt);
    wv_fwht128_inreg(v0, v1, v2, v3, lane);
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;
}

__device__ __forceinline__ float wv_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += wv_shfl_xor_32(v, off);
    return v;
}
__device__ __forceinline__ float wv_warp_min(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, wv_shfl_xor_32(v, off));
    return v;
}
__device__ __forceinline__ float wv_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, wv_shfl_xor_32(v, off));
    return v;
}

// =============================================================================
// KERNEL 1A (v2.1 Default): Keyed Single-Pass Rand-Sign H_128 Orthogonal Rotation
//   - 128/128 full-support per block (max entry 1/sqrt(128) = 0.0884 vs 0.125 in F2-Chirp)
//   - Only 2 FWHT-128 passes per block for D > 128 (1 pass for D = 128) vs 6 in v2.0!
//   - Strictly orthogonal: <R_k a, R_k b> == <a, b> to ~1e-7 FP32!
// =============================================================================
__global__ void warpvec_keyed_rotate_randh128_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    int n_vecs,
    int dim
) {
    const int n_blk = dim >> 7;
    const int vec_id = blockIdx.x;
    if (vec_id >= n_vecs) return;
    const int lane = threadIdx.x & 31;

    extern __shared__ float smem[];
    const size_t base = (size_t)vec_id * dim;

    if (n_blk == 1) {
        const int off = lane << 2;
        float v0 = x_in[base + off + 0];
        float v1 = x_in[base + off + 1];
        float v2 = x_in[base + off + 2];
        float v3 = x_in[base + off + 3];
        wv_randh128_inreg(v0, v1, v2, v3, off, lane, 0x11111111u);
        y_out[base + off + 0] = v0;
        y_out[base + off + 1] = v1;
        y_out[base + off + 2] = v2;
        y_out[base + off + 3] = v3;
        return;
    }

    for (int b = 0; b < n_blk; ++b) {
        const int off = b * 128 + (lane << 2);
        float v0 = x_in[base + off + 0];
        float v1 = x_in[base + off + 1];
        float v2 = x_in[base + off + 2];
        float v3 = x_in[base + off + 3];
        wv_randh128_inreg(v0, v1, v2, v3, off, lane, 0x11111111u);
        smem[off + 0] = v0; smem[off + 1] = v1; smem[off + 2] = v2; smem[off + 3] = v3;
    }
    WV_SYNCWARP();

    for (int stride = 1; stride < n_blk; stride <<= 1) {
        for (int b0 = 0; b0 < n_blk; b0 += (stride << 1)) {
            if (b0 + stride < n_blk) {
                for (int j = 0; j < stride && (b0 + j + stride) < n_blk; ++j) {
                    const int oA = (b0 + j) * 128 + (lane << 2);
                    const int oB = (b0 + j + stride) * 128 + (lane << 2);
                    constexpr float INV_SQRT2 = 0.7071067811865475f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a = smem[oA + k];
                        float c = smem[oB + k];
                        smem[oA + k] = (a + c) * INV_SQRT2;
                        smem[oB + k] = (a - c) * INV_SQRT2;
                    }
                }
            }
        }
        WV_SYNCWARP();
    }

    for (int b = 0; b < n_blk; ++b) {
        const int off = b * 128 + (lane << 2);
        float v0 = smem[off + 0];
        float v1 = smem[off + 1];
        float v2 = smem[off + 2];
        float v3 = smem[off + 3];
        wv_randh128_inreg(v0, v1, v2, v3, off, lane, 0x33333333u);
        y_out[base + off + 0] = v0;
        y_out[base + off + 1] = v1;
        y_out[base + off + 2] = v2;
        y_out[base + off + 3] = v3;
    }
}

// =============================================================================
// KERNEL 1B (v2.0 Legacy): Keyed F2-Chirp(VaultKey) Rotation (Backward Compatible)
// =============================================================================
__global__ void warpvec_keyed_rotate_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    int n_vecs,
    int dim
) {
    const int n_blk = dim >> 7;
    const int vec_id = blockIdx.x;
    if (vec_id >= n_vecs) return;
    const int lane = threadIdx.x & 31;

    extern __shared__ float smem[];
    const size_t base = (size_t)vec_id * dim;

    for (int b = 0; b < n_blk; ++b) {
        const int off = b * 128 + (lane << 2);
        float v0 = x_in[base + off + 0] * wv_key_sign((u32)(off + 0), 0x11111111u);
        float v1 = x_in[base + off + 1] * wv_key_sign((u32)(off + 1), 0x11111111u);
        float v2 = x_in[base + off + 2] * wv_key_sign((u32)(off + 2), 0x11111111u);
        float v3 = x_in[base + off + 3] * wv_key_sign((u32)(off + 3), 0x11111111u);
        wv_f2_chirp128_inreg(v0, v1, v2, v3, lane);
        v0 *= wv_key_sign((u32)(off + 0), 0x22222222u);
        v1 *= wv_key_sign((u32)(off + 1), 0x22222222u);
        v2 *= wv_key_sign((u32)(off + 2), 0x22222222u);
        v3 *= wv_key_sign((u32)(off + 3), 0x22222222u);
        wv_f2_chirp128_inreg(v0, v1, v2, v3, lane);
        smem[off + 0] = v0; smem[off + 1] = v1; smem[off + 2] = v2; smem[off + 3] = v3;
    }
    WV_SYNCWARP();

    if (n_blk > 1) {
        for (int stride = 1; stride < n_blk; stride <<= 1) {
            for (int b0 = 0; b0 < n_blk; b0 += (stride << 1)) {
                if (b0 + stride < n_blk) {
                    for (int j = 0; j < stride && (b0 + j + stride) < n_blk; ++j) {
                        const int oA = (b0 + j) * 128 + (lane << 2);
                        const int oB = (b0 + j + stride) * 128 + (lane << 2);
                        constexpr float INV_SQRT2 = 0.7071067811865475f;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float a = smem[oA + k];
                            float c = smem[oB + k];
                            smem[oA + k] = (a + c) * INV_SQRT2;
                            smem[oB + k] = (a - c) * INV_SQRT2;
                        }
                    }
                }
            }
            WV_SYNCWARP();
        }
        for (int b = 0; b < n_blk; ++b) {
            const int off = b * 128 + (lane << 2);
            float v0 = smem[off + 0] * wv_key_sign((u32)(off + 0), 0x33333333u);
            float v1 = smem[off + 1] * wv_key_sign((u32)(off + 1), 0x33333333u);
            float v2 = smem[off + 2] * wv_key_sign((u32)(off + 2), 0x33333333u);
            float v3 = smem[off + 3] * wv_key_sign((u32)(off + 3), 0x33333333u);
            wv_f2_chirp128_inreg(v0, v1, v2, v3, lane);
            y_out[base + off + 0] = v0;
            y_out[base + off + 1] = v1;
            y_out[base + off + 2] = v2;
            y_out[base + off + 3] = v3;
        }
    } else {
        const int off = lane << 2;
        y_out[base + off + 0] = smem[off + 0];
        y_out[base + off + 1] = smem[off + 1];
        y_out[base + off + 2] = smem[off + 2];
        y_out[base + off + 3] = smem[off + 3];
    }
}

// =============================================================================
// KERNEL 2: Unified Encoder ->
//   - Layer 1 (1-bit/dim = 64B for D=512): bp1 [N, W] (u32) + scale_r_over_c1
//   - Layer 2 (2-bit Max-Lloyd = 128B for D=512): q2 [N, 2*W] (u32, 16 coords/u32)
//   - Layer 4 (4-bit Gaussian-Clip = 256B for D=512): q4 [N, 4*W] (u32, 8 coords/u32)
//   - meta [N, 4] FP32: [r_norm, inv_c1, r_norm / c1, sigma]
// =============================================================================
__global__ void warpvec_encode_all_kernel(
    const float* __restrict__ r_rot,
    const float* __restrict__ r_norm,
    u32* __restrict__ bp1_out,
    u32* __restrict__ q2_out,
    u32* __restrict__ q4_out,
    float* __restrict__ meta_out,
    int n_vecs,
    int dim
) {
    const int vec_id = blockIdx.x;
    if (vec_id >= n_vecs) return;
    const int lane = threadIdx.x & 31;
    const int n_words = dim >> 5;
    const float inv_sd = rsqrtf((float)dim);
    const size_t base = (size_t)vec_id * dim;

    const float rn = r_norm[vec_id];
    const float inv_rn = (rn > 1e-8f) ? (1.0f / rn) : 0.0f;

    float l1_sum = 0.0f;
    float mean_acc = 0.0f;
    for (int w = 0; w < n_words; ++w) {
        float u = r_rot[base + w * 32 + lane] * inv_rn;
        l1_sum += fabsf(u);
        mean_acc += u;
        u32 bit = (u >= 0.0f) ? 1u : 0u;
        u32 mask = wv_ballot_32((int)bit);
        if (lane == 0) bp1_out[(size_t)vec_id * n_words + w] = mask;
    }
    const float c1 = fmaxf(wv_warp_sum(l1_sum) * inv_sd, 1e-6f);
    const float mu_u = wv_warp_sum(mean_acc) / (float)dim;

    float var_acc = 0.0f;
    for (int w = 0; w < n_words; ++w) {
        float d = r_rot[base + w * 32 + lane] * inv_rn - mu_u;
        var_acc += d * d;
    }
    const float sigma = sqrtf(fmaxf(wv_warp_sum(var_acc) / (float)dim, 1e-12f));
    const float inv_sig = 1.0f / sigma;

    const float q4_lim = 2.95f * sigma;
    const float inv_q4s = 15.0f / (2.0f * q4_lim);

    for (int w = 0; w < n_words; ++w) {
        const float u = r_rot[base + w * 32 + lane] * inv_rn;
        const float z = u * inv_sig;
        u32 code2 = (z < 0.0f) ? ((z < -0.9816f) ? 0u : 1u) : ((z < 0.9816f) ? 2u : 3u);
        const int sub2 = lane & 15;
        u32 p2 = code2 << (sub2 << 1);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) p2 |= wv_shfl_xor_u32_32(p2, off);
        if (sub2 == 0) {
            q2_out[(size_t)vec_id * (2 * n_words) + w * 2 + (lane >> 4)] = p2;
        }

        u32 code4 = (u32)max(0, min(15, __float2int_rn((u + q4_lim) * inv_q4s)));
        const int sub4 = lane & 7;
        u32 p4 = code4 << (sub4 << 2);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) p4 |= wv_shfl_xor_u32_32(p4, off);
        if (sub4 == 0) {
            q4_out[(size_t)vec_id * (4 * n_words) + w * 4 + (lane >> 3)] = p4;
        }
    }

    if (lane == 0) {
        meta_out[(size_t)vec_id * 4 + 0] = rn;
        meta_out[(size_t)vec_id * 4 + 1] = 1.0f / c1;
        meta_out[(size_t)vec_id * 4 + 2] = rn / c1;
        meta_out[(size_t)vec_id * 4 + 3] = sigma;
    }
}

// =============================================================================
// KERNEL 3: In-Kernel 4-Bit Query Bit-Slicer (1 sub-warp per query)
// =============================================================================
__global__ void warpvec_quantize_query_4bit_kernel(
    const float* __restrict__ q_rot,
    u32* __restrict__ q_bp4,
    float* __restrict__ q_meta,
    int n_q,
    int dim
) {
    const int qid = blockIdx.x;
    if (qid >= n_q) return;
    const int lane = threadIdx.x & 31;
    const int n_words = dim >> 5;
    const size_t base = (size_t)qid * dim;

    float qmin = 1e30f, qmax = -1e30f;
    for (int w = 0; w < n_words; ++w) {
        float v = q_rot[base + w * 32 + lane];
        qmin = fminf(qmin, v);
        qmax = fmaxf(qmax, v);
    }
    qmin = wv_warp_min(qmin);
    qmax = wv_warp_max(qmax);
    float qstep = fmaxf((qmax - qmin) / 15.0f, 1e-7f);
    float inv_step = 1.0f / qstep;

    int bsum = 0;
    for (int w = 0; w < n_words; ++w) {
        float v = q_rot[base + w * 32 + lane];
        int qi = max(0, min(15, __float2int_rn((v - qmin) * inv_step)));
        u32 m0 = wv_ballot_32((qi >> 0) & 1);
        u32 m1 = wv_ballot_32((qi >> 1) & 1);
        u32 m2 = wv_ballot_32((qi >> 2) & 1);
        u32 m3 = wv_ballot_32((qi >> 3) & 1);
        if (lane == 0) {
            const size_t qb = (size_t)qid * 4 * n_words;
            q_bp4[qb + 0 * n_words + w] = m0;
            q_bp4[qb + 1 * n_words + w] = m1;
            q_bp4[qb + 2 * n_words + w] = m2;
            q_bp4[qb + 3 * n_words + w] = m3;
            bsum += __popc(m0) + (__popc(m1) << 1) + (__popc(m2) << 2) + (__popc(m3) << 3);
        }
    }
    if (lane == 0) {
        q_meta[qid * 4 + 0] = qstep;
        q_meta[qid * 4 + 1] = qmin;
        q_meta[qid * 4 + 2] = (float)bsum;
        q_meta[qid * 4 + 3] = rsqrtf((float)dim);
    }
}

// =============================================================================
// KERNEL 4: Zero-LUT Hardware Bit-Op Asymmetric 4-Bit Query x 1-Bit DB Scan (__popc)
// =============================================================================
__global__ void warpvec_scan_0lut_popc_kernel(
    const u32* __restrict__ db_bp1,
    const float* __restrict__ db_meta,
    const u32* __restrict__ q_bp4,
    const float* __restrict__ q_meta,
    const float* __restrict__ q_mu_dot,
    float* __restrict__ scores_out,
    int n_db,
    int n_words,
    int dim
) {
    const int qid = blockIdx.y;
    const int vid = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ u32 smem_q[];
    const int tot_qw = 4 * n_words;
    for (int i = threadIdx.x; i < tot_qw; i += blockDim.x) {
        smem_q[i] = q_bp4[(size_t)qid * tot_qw + i];
    }
    __syncthreads();
    if (vid >= n_db) return;

    const float q_step = q_meta[qid * 4 + 0];
    const float q_min  = q_meta[qid * 4 + 1];
    const float q_bsum = q_meta[qid * 4 + 2];
    const float inv_sd = q_meta[qid * 4 + 3];
    const float mu_bias = q_mu_dot[qid];

    const u32* vptr = db_bp1 + (size_t)vid * n_words;
    int p0 = 0, p1 = 0, p2 = 0, p3 = 0, pb = 0;

    for (int w = 0; w < n_words; ++w) {
        const u32 bv = vptr[w];
        pb += __popc(bv);
        p0 += __popc(smem_q[0 * n_words + w] & bv);
        p1 += __popc(smem_q[1 * n_words + w] & bv);
        p2 += __popc(smem_q[2 * n_words + w] & bv);
        p3 += __popc(smem_q[3 * n_words + w] & bv);
    }

    const float dot_pos = (float)(p0 + (p1 << 1) + (p2 << 2) + (p3 << 3));
    const float dot_q_s = q_step * (2.0f * dot_pos - q_bsum) + q_min * (float)(2 * pb - dim);
    const float rn_over_c1 = db_meta[(size_t)vid * 4 + 2];
    scores_out[(size_t)qid * n_db + vid] = mu_bias + (dot_q_s * inv_sd) * rn_over_c1;
}

// =============================================================================
// KERNEL 5: Progressive Top-K Candidate Rerank (Max-Lloyd 2-Bit OR Gaussian-Clip 4-Bit)
// =============================================================================
__global__ void warpvec_rerank_maxlloyd_kernel(
    const u32* __restrict__ q2_db,
    const u32* __restrict__ q4_db,
    const float* __restrict__ db_meta,
    const float* __restrict__ q_rot,
    const float* __restrict__ q_mu_dot,
    const int* __restrict__ cand_ids,
    float* __restrict__ out_scores,
    int n_words,
    int dim,
    int k_cand,
    int bits_mode
) {
    const int qid = blockIdx.x;
    const int cid = blockIdx.y * blockDim.x + threadIdx.x;
    if (cid >= k_cand) return;

    const int vid = cand_ids[(size_t)qid * k_cand + cid];
    const float rn = db_meta[(size_t)vid * 4 + 0];
    const float sigma = db_meta[(size_t)vid * 4 + 3];
    const float mu_bias = q_mu_dot[qid];
    const float* qp = q_rot + (size_t)qid * dim;

    float acc = 0.0f;
    if (bits_mode == 2) {
        static constexpr float LLOYD2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
        const u32* p2 = q2_db + (size_t)vid * (2 * n_words);
        for (int w = 0; w < 2 * n_words; ++w) {
            u32 word = p2[w];
            const int base = w << 4;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc += qp[base + j] * LLOYD2[(word >> (j << 1)) & 3u];
            }
        }
        acc *= sigma;
    } else {
        const float q4_lim = 2.95f * sigma;
        const float q4_s = (2.0f * q4_lim) / 15.0f;
        const u32* p4 = q4_db + (size_t)vid * (4 * n_words);
        for (int w = 0; w < 4 * n_words; ++w) {
            u32 word = p4[w];
            const int base = w << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = (float)((word >> (j << 2)) & 15u) * q4_s - q4_lim;
                acc += qp[base + j] * val;
            }
        }
    }
    out_scores[(size_t)qid * k_cand + cid] = mu_bias + rn * acc;
}

extern "C" {

void warpvec_set_vault_keys(u32 k0, u32 k1, u32 k2, u32 k3) {
    WV_MEMCPY_TO_SYMBOL(d_wv_k0, &k0, sizeof(u32));
    WV_MEMCPY_TO_SYMBOL(d_wv_k1, &k1, sizeof(u32));
    WV_MEMCPY_TO_SYMBOL(d_wv_k2, &k2, sizeof(u32));
    WV_MEMCPY_TO_SYMBOL(d_wv_k3, &k3, sizeof(u32));
}

void launch_warpvec_keyed_rotate_randh128(const float* x_in, float* y_out, int n_vecs, int dim, void* stream_ptr) {
    if (n_vecs <= 0) return;
    warpvec_keyed_rotate_randh128_kernel<<<n_vecs, 32, (size_t)dim * sizeof(float), (wvStream_t)stream_ptr>>>(
        x_in, y_out, n_vecs, dim
    );
}

void launch_warpvec_keyed_rotate(const float* x_in, float* y_out, int n_vecs, int dim, void* stream_ptr) {
    if (n_vecs <= 0) return;
    warpvec_keyed_rotate_kernel<<<n_vecs, 32, (size_t)dim * sizeof(float), (wvStream_t)stream_ptr>>>(
        x_in, y_out, n_vecs, dim
    );
}

void launch_warpvec_encode_all(
    const float* r_rot, const float* r_norm, u32* bp1, u32* q2, u32* q4, float* meta,
    int n_vecs, int dim, void* stream_ptr
) {
    if (n_vecs <= 0) return;
    warpvec_encode_all_kernel<<<n_vecs, 32, 0, (wvStream_t)stream_ptr>>>(
        r_rot, r_norm, bp1, q2, q4, meta, n_vecs, dim
    );
}

void launch_warpvec_quantize_query_4bit(
    const float* q_rot, u32* q_bp4, float* q_meta, int n_q, int dim, void* stream_ptr
) {
    if (n_q <= 0) return;
    warpvec_quantize_query_4bit_kernel<<<n_q, 32, 0, (wvStream_t)stream_ptr>>>(
        q_rot, q_bp4, q_meta, n_q, dim
    );
}

void launch_warpvec_scan_0lut_popc(
    const u32* db_bp1, const float* db_meta, const u32* q_bp4, const float* q_meta, const float* q_mu_dot,
    float* scores_out, int n_db, int n_q, int dim, void* stream_ptr
) {
    if (n_db <= 0 || n_q <= 0) return;
    const int n_words = dim >> 5;
    dim3 grid((n_db + 255) / 256, n_q);
    warpvec_scan_0lut_popc_kernel<<<grid, 256, (size_t)(4 * n_words) * sizeof(u32), (wvStream_t)stream_ptr>>>(
        db_bp1, db_meta, q_bp4, q_meta, q_mu_dot, scores_out, n_db, n_words, dim
    );
}

void launch_warpvec_rerank_maxlloyd(
    const u32* q2_db, const u32* q4_db, const float* db_meta, const float* q_rot, const float* q_mu_dot,
    const int* cand_ids, float* out_scores, int n_q, int dim, int k_cand, int bits_mode, void* stream_ptr
) {
    if (n_q <= 0 || k_cand <= 0) return;
    const int n_words = dim >> 5;
    dim3 grid(n_q, (k_cand + 127) / 128);
    warpvec_rerank_maxlloyd_kernel<<<grid, 128, 0, (wvStream_t)stream_ptr>>>(
        q2_db, q4_db, db_meta, q_rot, q_mu_dot, cand_ids, out_scores, n_words, dim, k_cand, bits_mode
    );
}

} // extern "C"
