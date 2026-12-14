# WarpVec 2.0 — Architecture & Open-Core / Commercial Decoupling Plan

## 1. Strategic Positioning

**WarpVec** is the standalone vector-compression and encrypted-retrieval sister project to [**WarpBit**](https://github.com/Lishu-Technologies/WarpBit). While WarpBit compresses neural network weights and dynamic KV caches, **WarpVec** targets the **Enterprise RAG, E-Commerce Search, and Private Knowledge Base** market where teams face two critical bottlenecks:

1. **Memory Bill Explosion**: Storing 100M–1B `512–3072`-dim embeddings in FP32/HNSW demands `200 GB – 12 TB` of RAM/GPU memory. Legacy Faiss OPQ/PQ requires domain-specific K-Means training (`7–11 s+` per 100K), carries `~1.84 MB` codebooks, suffers `-26%` cross-domain transfer collapse, and is bottlenecked by random LUT gathers.
2. **Data Sovereignty & Embedding Inversion Leaks**: Plaintext vectors stored in third-party cloud vector databases can be inverted back into sensitive source text. Traditional Fully Homomorphic Encryption (FHE) slows search by `$10^4\times$`.

---

## 2. Open-Core vs. Commercial Enterprise Boundary

To maximize developer adoption while protecting core commercial IP and recurring enterprise revenue, **WarpVec** enforces a strict architectural boundary:

### Layer A — Public Open Core (`Lishu-Technologies/WarpVec`, GNU AGPL-3.0)
Everything needed for a developer or enterprise architect to verify the generational leap on their own GPU in under 60 seconds:
- **Mod-01 `F2-Chirp(VaultKey)` Zero-Training Orthogonal Whitening** (`csrc/warpvec_f2_bitplane.cu`): Exact `$O(D \log D)$` orthogonality (`2.98e-8` error), `0 B` codebook, `0 s` training, zero cross-domain collapse.
- **Streaming `2 KB` Cone-Centering (`mu`)**: Removes the universal embedding-cone bias (`||mu|| ~ 0.72` on CLIP/LLM embeddings) with a single `O(N)` pass.
- **0-LUT Hardware Bit-Op Scan (`__popc`)**: In-CUDA 4-bit query bit-slicing + asymmetric `AND + __popc` over `64 B/vec` (512-dim) Layer-1 bitplanes (`64.0 MiB` for 1M vectors, `0.288 ms` single-query on RTX 3060).
- **Risk-Triggered Progressive Max-Lloyd 2-Bit / 4-Bit Rerank**: Fetches Stage-2 codes only for Top-K candidates (`1.01–1.02 bit/dim` effective read bandwidth → **`92.89%` Float-NN5@10**, beating trained 128B OPQ/PQ by **`+17.5%`**!).
- **Single-Key Encrypted Search Proof**: Verifies `0.00%` attacker recall and `0.00 ms` encryption overhead.

### Layer B — Closed-Source Commercial & Enterprise Tier (`WarpVec Enterprise`, Proprietary)
Strictly excluded from the public repository and licensed under `COMMERCIAL_LICENSE.md`:
1. **AGPL-Free Commercial SaaS & Appliance License**: Required for closed-source production APIs, SaaS RAG platforms, and embedded search appliances.
2. **Offline & Incremental `Boundary Bit-Flip` Optimizer**: Analytical single-bit boundary gradient refinement (`20×–27×` faster than PQ two-round refine, `+15%` Layer-1 recall at `0` extra bytes).
3. **Enterprise Vault KMS / HSM & Multi-Tenant Security**: Hardware-rooted 384B key lifecycle, zero-downtime key rotation, per-tenant encrypted namespaces, and **anti-collusion forensic vector watermarking** (traces leaked cloud indexes back to the exact tenant).
4. **Billion-Scale (`1B–10B`) Distributed Engine + NVMe `io_uring` Tier-2 Store**: Keeps Stage-1 (`64 GB` per 1B 512-dim vectors) in RAM/GPU while streaming Stage-2 `4-bit` rerank codes from NVMe SSDs in `< 1.5 ms`.
5. **Multi-Platform Native Kernels & DB Connectors**:
   - **CPU**: AVX-512 `VPOPCNTDQ` / ARM NEON SVE2 zero-GPU servers;
   - **Accelerators**: AMD ROCm (HIP), Hygon DCU, Huawei Ascend (`AscendC`);
   - **Connectors**: Drop-in index plugins for Milvus, Qdrant, pgvector, and vLLM-RAG.

---

## 3. Commercial Go-to-Market Ladder

| Stage | Motion | Target Customer | Monetization |
| :--- | :--- | :--- | :--- |
| **Phase 1 (Now)** | Open-Core GitHub + Reproducible 100K/1M Benchmarks | AI Infra engineers, RAG startups, E-Commerce search teams | Inbound PoC leads + AGPL-free Commercial SDK licenses |
| **Phase 2** | Milvus / Qdrant / pgvector Drop-In Plugin + AVX-512 CPU Engine | SaaS RAG platforms paying high Pinecone/Zilliz RAM bills | Per-node / per-100M-vectors annual enterprise subscription |
| **Phase 3** | Encrypted Cloud RAG + KMS/HSM + Huawei Ascend / Hygon DCU | Banking, Healthcare, Legal, Gov/Defense on-prem AI | High-ACV enterprise contracts + turnkey deployment |
