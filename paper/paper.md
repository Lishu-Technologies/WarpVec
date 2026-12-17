---
title: 'WarpVec v2.1: A Zero-Codebook, Training-Free CUDA & ROCm/HIP Engine for GPU Vector Retrieval'
tags:
  - Python
  - CUDA
  - ROCm
  - vector search
  - approximate nearest neighbor
  - quantization
  - RaBitQ
  - retrieval-augmented generation
authors:
  - name: Shu Li
    affiliation: 1
    corresponding: true
affiliations:
  - name: Lishu Technologies
    index: 1
date: 17 December 2026
bibliography: paper.bib
---

# Summary

Dense vector retrieval underpins modern Retrieval-Augmented Generation (RAG), multimodal image-text search, and large-scale scientific literature indexing. However, widely deployed vector quantization libraries rely on offline clustering to learn codebooks, suffer from GPU shared-memory lookup-table (LUT) bottlenecks, lose accuracy under streaming distribution drift, and store plaintext indices vulnerable to embedding inversion in multi-tenant clouds.

**WarpVec v2.1** is an open-source Python, CUDA, and AMD ROCm/HIP software package for zero-training, zero-codebook (`0 B` LUT) approximate nearest neighbor (ANN) vector compression and search on GPUs. Built in the randomized orthogonal binary quantization lineage of RaBitQ [@gao2024rabitq], WarpVec combines a fast single-pass $O(D \log D)$ keyed `Rand-Sign H_128` full-support orthogonal transform (with legacy `F2-Chirp` compatibility), lightweight streaming cone-mean centering (`2 KB` for 512-dimensional embeddings), and register-level bit-plane `popcount` (`__popc`) kernels. WarpVec compresses 512-dimensional embeddings by `32×` (`64 B/vector`, or `61.04 MiB` per million vectors) for Level-1 GPU scanning while optionally performing risk-triggered Level-2 re-ranking using post-rotation 2-bit/4-bit Max-Lloyd Gaussian codes (`~1.01–1.02 bits/dim` effective bandwidth). Parameterizing the orthogonal transform with a 384-byte tenant key simultaneously decorrelates embedding coordinates and provides zero-overhead keyed projection obfuscation for multi-tenant separation (noting that pairwise inner products are preserved, so this constitutes projection obfuscation rather than IND-CPA cryptographic encryption).

# Statement of need

Researchers and engineers building large-scale RAG pipelines, semantic search engines, and multimodal retrieval systems face a sharp tension between memory footprint, indexing agility, retrieval recall, and tenant privacy:

1. **Offline training and domain drift:** Classical Product Quantization (PQ) [@jegou2011product] and Optimized Product Quantization (OPQ) [@ge2013optimized] require expensive $k$-means training to fit subspace centroids. When new corpora, languages, or embedding models arrive continuously, static codebooks become stale and accuracy degrades substantially.
2. **GPU LUT gather bottlenecks:** On modern GPUs, evaluating Asymmetric Distance Computation (ADC) via repeated random lookups into multi-megabyte centroid tables causes shared-memory bank conflicts and memory-bandwidth saturation, limiting throughput on consumer and workstation cards.
3. **Anisotropy of real neural embeddings:** Learned multimodal and text embeddings (such as CLIP [@radford2021learning]) concentrate inside a narrow high-dimensional cone (with mean vector norm $\|\mu\|_2 \approx 0.72$). Naive binary sign quantization without centering wastes substantial representational entropy.
4. **Cloud embedding privacy:** Hosting plaintext vector databases in shared cloud infrastructure exposes proprietary knowledge bases to embedding inversion and unauthorized semantic probing.

WarpVec v2.1 directly addresses all four needs in a compact, self-contained CUDA/ROCm-HIP/Python library that requires zero training (`0.00 s`), stores zero codebooks (`0 B`), runs comfortably on a single 12 GB consumer GPU, and embeds keyed tenant projection isolation natively inside the retrieval geometry.

# State of the field

Approximate nearest neighbor search has been extensively advanced by graph-based indices such as HNSW [@malkov2018efficient], tree- and quantization-based engines such as Faiss [@johnson2019billion] and ScaNN [@guo2020accelerating], and randomized binary quantization methods such as RaBitQ [@gao2024rabitq]. Graph indices like HNSW deliver high recall but incur large memory overhead for storing full-precision vectors and adjacency lists. Quantization indices in Faiss (`IVF-PQ` / `OPQ`) dramatically shrink memory but require dataset-specific training, maintain megabyte-scale codebooks, and perform LUT-heavy distance accumulation. RaBitQ eliminates learned codebooks through randomized orthogonal projections and unbiased geometric estimators, demonstrating the promise of data-independent quantization.

WarpVec v2.1 complements and extends this lineage along three practical engineering axes: (i) it replaces dense $O(D^2)$ random rotation matrices with a fast, deterministic $O(D \log D)$ single-pass keyed `Rand-Sign H_128` butterfly transform (128/128 full non-zero support, `1.67×` faster than v2.0 `F2-Chirp` and `+13.83%` higher Layer-1 recall on heavy-tailed outliers); (ii) it pairs streaming cone-mean centering with fused single-source CUDA/ROCm-HIP 4-bit query bit-slicing and bitwise `AND + __popc` scanning (completely avoiding LUT gathers); and (iii) it integrates a progressive 4-bit Max-Lloyd Gaussian Level-2 re-ranker and optional margin-based risk triggering (`risk_margin_tau`), achieving near-FP32 recall at `~1.02 bits/dim` effective bandwidth while providing built-in multi-tenant keyed-projection obfuscation.

# Software design and mathematical architecture

WarpVec 2.0 is structured as a lightweight Python package (`warpvec`) backed by a single compiled shared library (`libwarpvec_f2.so`) built from `csrc/warpvec_f2_bitplane.cu` via `csrc/build.sh`. The user-facing API centers on two classes: `WarpVecVaultKey` and `WarpVecIndex`.

![End-to-end architecture and verified 100K CLIP recall comparison of WarpVec 2.0 against legacy 64B and 128B Product Quantization baselines on an NVIDIA RTX 3060 12 GB.\label{fig:arch}](fig_arch.png)

As illustrated in \autoref{fig:arch}, indexing and retrieval follow four deterministic stages:

1. **Streaming cone-mean centering:** Given unit-normalized embeddings $u_i \in \mathbb{R}^D$ (zero-padded to a multiple of 128 when needed), `WarpVecIndex.build()` computes the streaming mean $\mu \in \mathbb{R}^D$ (`2 KB` for $D=512$) in a single pass and forms centered residuals $r_i = u_i - \mu$ with exact norms $\|r_i\|_2$.
2. **Tenant-keyed orthogonal `F2-Chirp` rotation:** A 384-byte `SHAKE-256` digest derived from the tenant passphrase parameterizes an orthogonal butterfly operator $R(K_{\text{tenant}})$ satisfying $R^\top R = I$ (verified numerically to error $2.98 \times 10^{-8}$). Inner products are preserved identically for holders of $K_{\text{tenant}}$, whereas rotated codes stored in the cloud appear statistically isotropic to unauthorized parties.
3. **Zero-LUT CUDA bit-plane `__popc` Level-1 scan:** Rotated residuals are packed into 1-bit sign words (`64 B/vec` for $D=512$, or `64.0 MiB` per million vectors). At search time, rotated queries are dynamically sliced into 4-bit unsigned bit-planes in GPU registers, and a fused CUDA kernel evaluates asymmetric weighted inner products solely via bitwise operations and hardware `__popc` instructions—zero global or shared-memory LUT lookups.
4. **Progressive 4-bit Max-Lloyd Level-2 re-ranking:** Because post-chirp coordinates closely follow an isotropic Gaussian distribution, WarpVec stores exact 2-bit and 4-bit Max-Lloyd Gaussian codes per vector and fetches them *only* for the top-$K$ candidates (or selectively when the top-1/top-2 score margin falls below `risk_margin_tau`).

# Empirical verification

Reproducible scripts in `examples/` (`bench_1m_rtx3060.py`, `encrypted_rag_demo.py`) and the automated test suite in `tests/test_warpvec.py` verify correctness, latency, and security. As documented in the companion technical report [@li2026warpvec] and evaluated on a single consumer **NVIDIA RTX 3060 12 GB**:

- **Real 100,000-vector 512-D CLIP retrieval:** Across two non-overlapping blind query panels (`1,024` queries and `512` blind holdout queries), WarpVec 2.0 (`64 B` L1 scan $\to$ Top-512 4-bit Max-Lloyd L2, `1.021 bits/dim` effective bandwidth) achieves **92.89% Float-NN5@10** on Panel 1 and **92.66% Float-NN5@10** (`Top-1 = 183/512`, within one query of the exact FP32 brute-force oracle `184/512`) on Panel 2. This outperforms legacy 64B OPQ/PQ (`67.27%`), 64B OPQ/PQ + refinement (`73.55%`), and 128B OPQ/PQ (`75.35%`) while using a smaller GPU L1 scan pool (`6.80 MB` vs. `8.24 MB`).
- **One-million-vector stress test:** On `1,000,000 × 512-D` embeddings, `WarpVecIndex.build()` completes in **0.13 s** (`7.7M vectors/s`, `0.00 s` training, `0 B` codebook), occupies **64.0 MiB** GPU L1 scan memory, recovers **16/16 (100%)** injected needles, and executes single queries in **0.288 ms** median latency.
- **Encrypted cloud RAG isolation:** When queried with the authorized 384-byte tenant key, WarpVec recovers **64/64 (100%)** exact Top-1 targets at zero extra latency. Under a 256-query wrong-key attack against the identical encrypted index, adversarial retrieval collapses to **Top-1 = 0/256**, **0.00% Float-NN5@10**, and mean cosine similarity **$-0.0204$**.

WarpVec 2.0 is released under the GNU AGPL-3.0 license (with optional commercial licensing for proprietary enterprise deployments) and integrates cleanly alongside the WarpBit sub-bit inference ecosystem [@li2026warpbit].

# Acknowledgements

The author thanks the open-source CUDA, PyTorch, and approximate nearest neighbor research communities for public benchmarking methodologies and tooling.

# References
