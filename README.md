<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
  <img src="docs/assets/logo_light.svg" width="340" alt="WarpVec">
</picture>

### Zero-codebook, 0-LUT hardware bit-op RaBitQ-style GPU vector engine
### with single-pass Rand-Sign H_128 rotation for CUDA & AMD ROCm/HIP

[![CI](https://github.com/Lishu-Technologies/WarpVec/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishu-Technologies/WarpVec/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v2.2.0-10b981.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-AGPL_3.0_%2F_Commercial-2563eb.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173750.svg)](https://doi.org/10.5281/zenodo.25173750)
[![Sister Project](https://img.shields.io/badge/ecosystem-WarpBit_v0.7-0ea5e9.svg)](https://github.com/Lishu-Technologies/WarpBit)

[Quick Start](#quick-start) · [REST API & Integrations](docs/INTEGRATIONS.md) · [v2.1 Benchmarks](#verified-benchmarks-rtx-3060-12-gb) · [Keyed-Projection RAG](#keyed-projection-cloud-rag-scope--boundaries) · [Raw JSON](results/README.md) · [中文](README_zh.md)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_v21_dark.png">
  <img src="docs/assets/hero_v21_light.png" width="100%" alt="WarpVec v2.1 Verified RTX 3060 Benchmark Overview">
</picture>

| 0.269 ms 1M L1 Scan | 99.18% Heavy-Tail Recall | 1.67x Faster Rotation | 0 B Codebook / 0.0 s Train |
| :--- | :--- | :--- | :--- |
| 3,721 QPS kernel (1.18 ms E2E) | 100K NN5@10 (1.020 b/d eff.) | 71.8M vec/s (`Rand-Sign H_128`) | 61.04 MiB (64.0 MB) per 1M vecs |

*Built in the randomized orthogonal binary quantization lineage of **RaBitQ** (Gao & Long, SIGMOD 2024), replacing dense O(D^2) rotation matrices with single-pass O(D log D) keyed `Rand-Sign H_128` butterflies and single-source CUDA / AMD ROCm HIP `__popc` kernels. Figures above are generated directly from [`results/v2.1/bench_v21_rtx3060.json`](results/v2.1/bench_v21_rtx3060.json) via [`docs/assets/make_figures.py`](docs/assets/make_figures.py).*

---

## Quick Start

**Requirements**: Linux / WSL2, Python >= 3.10, PyTorch >= 2.5, NVIDIA CUDA (`sm_80`–`sm_120`, `nvcc`) or AMD ROCm / Hygon DCU (`gfx1100`, `gfx1201`, `gfx936`, `hipcc`). Pure-CPU/PyTorch fallback is built in for development and CI without a GPU.

```bash
git clone https://github.com/Lishu-Technologies/WarpVec.git && cd WarpVec
pip install --no-build-isolation -e .

# Build native GPU shared library (choose CUDA or AMD ROCm / Hygon HIP)
bash csrc/build.sh      # NVIDIA CUDA -> warpvec/lib/libwarpvec_f2.so
# bash csrc/build_hip.sh  # AMD RDNA 3/4, CDNA, or Hygon DCU HIP

# Launch zero-dependency HTTP REST vector server (for Go/Java/Node/Dify/n8n/FastGPT)
warpvec serve --host 0.0.0.0 --port 8090 --data-dir ./warpvec_data

# Verify CPU + GPU unit tests & reproduce RTX 3060 benchmark
pytest -v tests/
python examples/bench_v21_rtx3060.py
```

```python
from warpvec import WarpVecIndex, WarpVecVaultKey

vault = WarpVecVaultKey.from_passphrase("tenant-384b-projection-key")
index = WarpVecIndex(dim=1536, vault=vault, rotation_mode="rand_h128")  # auto-pads to multiple of 128

index.build(embeddings)           # 0 s training, 0 B codebook
index.save("./my_index")          # portable cross-device persistence (CPU <-> GPU)
reloaded = WarpVecIndex.load("./my_index", device="auto", vault=vault)
ids, scores, meta = reloaded.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256)
```

See **[`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md)** for REST `curl`/client examples, drop-in RAG `WarpVecStore`, Docker (`docker/Dockerfile.cuda`), and the `warpvec.backends` third-party hardware plugin ABI.

---

## What Changed in v2.1

```mermaid
flowchart LR
    V["Unit Vectors u_i\n(Any Dim -> Pad 128)"] --> C["Streaming Cone-Centering\nr_i = u_i - mu (2 KB)"]
    C --> R["Keyed Rand-Sign H_128\n128/128 Full Support · 2x FWHT"]
    R --> L1["Layer-1 1-Bit Sign Pack\n64 B/vec · 0-LUT __popc Scan"]
    R --> L2["Layer-2 Max-Lloyd 2b / 4b\nProgressive Top-K Rerank"]
    L1 --> Q["4-Bit Query Bit-Slicing\nCUDA & AMD ROCm/HIP"]
    Q & L2 --> Out["Top-K IDs & Scores\n~1.01–1.02 bits/dim eff."]
```

1. **Single-Pass `Rand-Sign H_128` Replaces `F2-Chirp` as Default (`rotation_mode="rand_h128"`)**:
   - Eliminates the partial 64/128 support of `F2-Chirp` (`max |R_ij| = 0.3438`) in favor of exact 128/128 full-support orthogonal dispersion (`max |R_ij| = 1/sqrt(128) = 0.0884`, `||R^T R - I|| = 5.96e-8`), cutting FWHT-128 passes from 6 to 2 per 128-dim block (`1.67x` faster rotation and `+13.83%` Layer-1 recall on heavy-tailed outlier vectors).
   - Legacy `rotation_mode="f2_chirp"` remains supported for backward compatibility.
2. **Single-Source NVIDIA CUDA + AMD ROCm/HIP + Hygon DCU Kernel (`csrc/warpvec_compat.h`, `csrc/build_hip.sh`)**:
   - Uses Wave32/Wave64-safe 32-lane sub-warp shuffles and ballots with zero PTX inline assembly.

---

## Verified Benchmarks (RTX 3060 12 GB)

### 1. Live v2.1 (`Rand-Sign H_128`) vs v2.0 (`F2-Chirp`) Head-to-Head ([raw JSON](results/v2.1/bench_v21_rtx3060.json))

| Metric (NVIDIA RTX 3060 12 GB, CUDA 13.0, PyTorch 2.14) | v2.0 `F2-Chirp` | **v2.1 `Rand-Sign H_128`** | Improvement |
| :--- | :---: | :---: | :---: |
| **128-D Support / Max `|R_ij|`** | 64 / 128 (`0.3438`) | **128 / 128 (`0.0884`)** | Full minimax dispersion |
| **Pure Rotation Throughput** (`200K x 512`, n=5 median) | 43.01M vec/s (4.65 ms) | **71.76M vec/s (2.79 ms)** | **1.67x faster** |
| **100K Heavy-Tail L1 1-Bit Recall** (NN5@10, 512 queries) | 46.95% | **60.78%** | **+13.83%** (0 extra bytes) |
| **100K Heavy-Tail Top-256 4-Bit Recall** (`1.010 b/d`) | 96.60% | **98.87%** | **+2.27%** |
| **100K Heavy-Tail Top-512 4-Bit Recall** (`1.020 b/d`) | 97.62% | **99.18%** | **+1.56%** |
| **1M-Vector Build Time** (`0 B` codebook, `0.0 s` train) | 0.133 s (7.51M/s) | **0.127 s (7.89M/s)** | Faster zero-train ingest |
| **1M-Vector Pure L1 `__popc` Kernel / E2E Latency** | 0.267 ms / 1.175 ms | **0.269 ms (3,721 QPS) / 1.180 ms E2E** | 16/16 needles, 61.04 MiB L1 |
| **Wrong-Key 256-Query Recall** (uncentered) | 0.00% | **0.00%** | Tenant query separation |

*Timing transparency*: `0.269 ms` (`3,721 QPS`) is the CUDA-Event pure GPU 1M 0-LUT `__popc` scan kernel; `1.180 ms` (`848 QPS`) is full Python+CUDA end-to-end `index.search()` latency including `torch.topk` and host copy.

### 2. Real 100K 512-D CLIP Blind Retrieval Reference (v2.0 Baseline vs Faiss OPQ/PQ)

| Method | Codebook / Train | GPU Scan (100K) | Effective b/d | Panel 1 NN5@10 | Panel 2 Blind NN5@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Exact FP32 Oracle* | *—* | *204.8 MB* | *32.00* | *100.00%* | *100.00%* |
| Faiss OPQ/PQ 64B (Baseline) | 1.84 MB / 7.6 s | 8.24 MB | 1.00 | 67.27% | 66.52% |
| Faiss OPQ/PQ 128B | 1.84 MB / 10.7 s | 14.64 MB | 2.00 | 75.35% | 73.67% |
| **WarpVec (`64B L1 -> Top512 4b`)** | **0 B / 0.00 s** | **6.80 MB** | **1.021** | **92.89%** | **92.66%** |

---

## Keyed-Projection Cloud RAG (Scope & Boundaries)

Because `Rand-Sign H_128(VaultKey)` is strictly orthogonal ($\langle R_K q, R_K x \rangle = \langle q, x \rangle$), authorized clients search rotated indexes with **0 ms extra query overhead**, while unauthorized probes without the 384-byte `SHAKE-256` key collapse to **0.00% recall**.

> **Security boundary**: Deterministic orthogonal rotation preserves pairwise inner products among stored vectors ($\langle R_K x_i, R_K x_j \rangle = \langle x_i, x_j \rangle$). Therefore, `WarpVecVaultKey` provides **keyed orthogonal projection obfuscation / tenant separation**, **not IND-CPA cryptographic encryption**. See [`SECURITY.md`](SECURITY.md) for deployment recommendations.

---

## Open-Core & Commercial Licensing

- **Open Core (`AGPL-3.0-or-later`, this repo)**: Single-source CUDA & AMD ROCm/HIP 0-LUT `__popc` engine, keyed `Rand-Sign H_128` + legacy `F2-Chirp`, progressive 2-bit/4-bit Max-Lloyd rerank, pure-PyTorch CPU reference, and reproducible benchmarks.
- **WarpVec Enterprise ([Commercial License](COMMERCIAL_LICENSE.md))**: AGPL-free rights, billion-scale (`1B–10B`) sharded NVMe `io_uring` engine, AVX-512 `VPOPCNTDQ` CPU & domestic AI accelerator native backends (Hygon DCU, Huawei Ascend, MetaX, Iluvatar, Moore Threads), and Milvus / Qdrant / pgvector connectors.
- **Contact**: [founder@lishudijun.com](mailto:founder@lishudijun.com) · WeChat: `MG31t96` · Sister Project: [Lishu-Technologies/WarpBit](https://github.com/Lishu-Technologies/WarpBit)
