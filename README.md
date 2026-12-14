<div align="center">

# ⚡ WarpVec 2.0

**Zero-Training · Zero-Codebook · 0-LUT Hardware Bit-Op & 384B-Vault Encrypted Progressive Vector Compression Engine**

*Drop `100K–1B` Embedding Memory by **`32×`** (`64 B/vec` L1 GPU scan) · **`92.89%`** Float-NN5@10 Recall (`+25.6%` over 64B OPQ/PQ, `+17.5%` over 128B OPQ/PQ) · **`0.288 ms`** on **1,000,000 Vectors** (RTX 3060 12 GB) · **Zero-Latency Encrypted Cloud RAG** (`0.00%` Wrong-Key Leak)*

[![License](https://img.shields.io/badge/License-AGPL_3.0_%2F_Commercial-blue.svg)](COMMERCIAL_LICENSE.md)
[![Enterprise Demo](https://img.shields.io/badge/Enterprise_Demo-Encrypted_RAG_Showcase-00C896.svg)](https://github.lishudijun.com/demo/#warpvec)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173750.svg)](https://doi.org/10.5281/zenodo.25173750)
[![CUDA](https://img.shields.io/badge/CUDA-0--LUT_POPCNT-76B900.svg)](#quick-start)
[![Codebook](https://img.shields.io/badge/Codebook-0_Bytes_%2F_0s_Train-brightgreen.svg)](#why-warpvec-20)
[![1M Latency](https://img.shields.io/badge/1M_Vectors-0.288_ms-orange.svg)](#verified-benchmarks-single-rtx-3060-12-gb)
[![Encrypted RAG](https://img.shields.io/badge/Encrypted_RAG-0.00%25_Wrong--Key-red.svg)](#zero-latency-encrypted-cloud-rag)
[![WarpBit](https://img.shields.io/badge/Ecosystem-WarpBit_v0.6-624AFF.svg)](https://github.com/Lishu-Technologies/WarpBit)

[**Architecture & Commercial Plan**](docs/ARCHITECTURE_AND_COMMERCIAL_PLAN.md) | [**Verified 100K & 1M Benchmarks**](#verified-benchmarks-single-rtx-3060-12-gb) | [**Encrypted Cloud RAG**](#zero-latency-encrypted-cloud-rag) | [**Quick Start**](#quick-start) | [**Commercial License**](COMMERCIAL_LICENSE.md)

</div>

---

## Why WarpVec 2.0?

Legacy vector quantizers (Faiss OPQ/PQ) require slow per-domain K-Means codebook training (`7–11 s+`), carry megabytes of static codebooks, collapse by **`-26.4%`** on cross-domain transfer, rely on memory-bound random LUT gathers, and store plaintext embeddings vulnerable to inversion attacks.

**WarpVec 2.0** — built on the [**WarpBit v0.6**](https://github.com/Lishu-Technologies/WarpBit) mathematical stack — replaces the entire pipeline:

1. **Zero-Training `F2-Chirp(VaultKey)` Orthogonal Whitening + `2 KB` Streaming Cone-Centering (`mu`)**
   - Deterministic `$O(D \log D)$` orthogonal butterfly (`2.98e-8` orthogonality error, `0 B` codebook, `0.00 s` training).
   - Eliminates both heavy-tailed channel outliers and the universal embedding cone bias (`||mu|| ≈ 0.72` on CLIP/LLM embeddings), giving **zero cross-domain degradation** on any new industry, language, or embedding model.
2. **Pure CUDA 0-LUT Hardware Bit-Op Scan (`__popc`)**
   - Compresses Layer-1 to **`1-bit/dim` (`64 B/vec` for 512-dim → `64.0 MiB` per 1,000,000 vectors!)** with exact geometric unbiased correction.
   - In-CUDA 4-bit query bit-slicing + asymmetric `AND + __popc` executes with **zero LUT gathers**, scanning **1,000,000 vectors in `0.288 ms`** on a single consumer **RTX 3060 12 GB**.
3. **Risk-Triggered Progressive Post-`F2-Chirp` Max-Lloyd Rerank (`~1.01–1.02 bit/dim` Effective)**
   - Layer-1 `64 B` scan captures **`96.84%`** of true FP32 Top-5 neighbors inside Top-512; fetching Post-`F2-Chirp` Max-Lloyd `4-bit` codes ONLY for Top-K candidates costs just **`+0.01–0.02 bit/dim`** average bandwidth while jumping recall to **`92.89%`**!
4. **Zero-Latency Encrypted Cloud RAG**
   - Because `F2-Chirp(VaultKey)` strictly preserves inner products (`<R_k q, R_k x> == <q, x>`), authorized clients search encrypted cloud indexes at **0.00 ms extra latency**, while an attacker stealing the entire cloud database without the **384-byte Vault key** gets **`0.00%` recall (`cos ≈ 0.000`)**.

---

## Verified Benchmarks (Single RTX 3060 12 GB)

### 1. Real 100,000-Vector 512-Dim CLIP Blind Image-to-Text Retrieval

Evaluated head-to-head on two non-overlapping blind panels (`1,024` queries & `512` blind holdout queries × `100,000` real CLIP text vectors):

| Method | Codebook / Train Time | GPU Scan Size (100K) | Effective Bandwidth | Panel 1 Top-1 / Top-10 | Panel 1 Float-NN5@10 | Panel 2 Blind Top-1 | Panel 2 Float-NN5@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Exact FP32 Oracle* | *—* | *204.8 MB* | *32.00 b/d* | *358 / 687* | *100.00%* | *184* | *100.00%* |
| Faiss OPQ/PQ 64B (Baseline) | `1.84 MB` / `7.6 s` | `8.24 MB` | `1.00 b/d` | `301 / 683` | `67.27%` | `131` | `66.52%` |
| Faiss OPQ/PQ 64B + 2-Round Refine | `1.84 MB` / `7.6 s` | `8.24 MB` | `1.00 b/d` | `321 / 694` | `73.55%` | `137` | `73.48%` |
| Faiss OPQ/PQ **128B** | `1.84 MB` / `10.7 s` | `14.64 MB` | `2.00 b/d` | `318 / 671` | `75.35%` | `149` | `73.67%` |
| **WarpVec 2.0 (`64B L1 → Top256 4b`)** | **`0 B` / `0.00 s`** | **`6.80 MB`** | **`1.010 b/d`** | **`341 / 693`** | **`88.24%`** | **`183`** *(-1 vs FP32!)* | **`87.58%`** |
| **WarpVec 2.0 (`64B L1 → Top512 4b`)** | **`0 B` / `0.00 s`** | **`6.80 MB`** | **`1.021 b/d`** | **`341 / 693`** | **`92.89%`** (**`+25.6%`**) | **`182`** | **`92.66%`** (**`+26.1%`**) |
| **WarpVec 2.0 (Wrong-Key Attack)** | — | — | — | **`0 / 256`** | **`0.00%`** | **`0 / 256`** | **`0.00%`** (`cos = -0.020`) |

### 2. 1,000,000-Vector Scale Stress Test (`examples/bench_1m_rtx3060.py`, RTX 3060 12 GB)

| Metric (`1,000,000 × 512-dim` Anisotropic Cone) | Measured Result |
| :--- | :---: |
| **Zero-Training Index Build (`1M` vectors)** | **`0.13 s`** (**`7.7M vectors/sec`**, `0 B` codebook) |
| **Layer-1 GPU Scan Footprint (`1M` vectors)** | **`64.0 MiB`** (`1.00102 bit/dim` effective read) |
| **16 Buried Needles Top-1 Recall** | **`16 / 16` (`100.0%`)** |
| **1,000,000-Vector Single-Query Latency** | **`0.288 ms` median** (`3,472 QPS` on 1M vectors!) |

---

## Quick Start

Requirements: Linux / WSL2, NVIDIA GPU (`sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_120`), CUDA Toolkit (`nvcc`), PyTorch ≥ 2.3.

```bash
git clone https://github.com/Lishu-Technologies/WarpVec.git
cd WarpVec

pip install --no-build-isolation -e .
bash csrc/build.sh  # Compiles warpvec/lib/libwarpvec_f2.so

# 1. Run 1,000,000-vector 0.288 ms GPU benchmark
python examples/bench_1m_rtx3060.py

# 2. Run Zero-Latency Encrypted Cloud RAG security proof
python examples/encrypted_rag_demo.py
```

```python
import torch
from warpvec import WarpVecIndex, WarpVecVaultKey

vault = WarpVecVaultKey.from_passphrase("enterprise-tenant-384b-secret")
index = WarpVecIndex(dim=1536, vault=vault)  # Auto-pads any dim to multiple of 128

index.build(embeddings)  # 0s training, 0B codebook, encrypted on the fly!
ids, scores, meta = index.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256)
```

---

## Zero-Latency Encrypted Cloud RAG & Commercial Enterprise Edition

**WarpVec** uses a clean **Open-Core (`AGPL-3.0`) + Enterprise Commercial** architecture ([full decoupling plan](docs/ARCHITECTURE_AND_COMMERCIAL_PLAN.md)):

- **Open Core (`AGPL-3.0`, this repo)**: Single-GPU 0-LUT `__popc` CUDA engine, `F2-Chirp(VaultKey)` whitening, progressive Max-Lloyd rerank, and reproducible 1M & encrypted RAG benchmarks.
- **WarpVec Enterprise (Closed-Source Commercial SDK, AGPL-Free)**:
  - **AGPL-Free SaaS / On-Prem Commercial Rights**
  - **Boundary Bit-Flip Optimizer** (`20×–27×` faster L1 refinement, `+15%` L1 recall at `0` extra bytes)
  - **KMS / HSM 384B Vault Key Lifecycle & Anti-Collusion Forensic Vector Watermarking**
  - **Billion-Scale (`1B–10B`) Sharded Engine + NVMe `io_uring` Tier-2 Store**
  - **Multi-Platform Native Kernels** (**CPU AVX-512 `VPOPCNTDQ`**, **AMD ROCm**, **Hygon DCU**, **Huawei Ascend**) & **Milvus / Qdrant / pgvector Connectors**

Commercial & Enterprise inquiries:
- **Email**: [founder@lishudijun.com](mailto:founder@lishudijun.com)
- **WeChat**: `MG31t96`
- **Sister Project**: [Lishu-Technologies/WarpBit](https://github.com/Lishu-Technologies/WarpBit) (LLM / MoE / DiT Weight & Infinite-Context Compression)

---

## License

Dual-licensed under [**GNU AGPL-3.0**](LICENSE) and [**Commercial License**](COMMERCIAL_LICENSE.md).
