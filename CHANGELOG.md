# Changelog

## [2.2.0] - 2026-12-17

### Added
- **Portable Disk Persistence** (`WarpVecIndex.save()` / `WarpVecIndex.load()`): Saves packed bit-plane tensors + `manifest.json` with safe `weights_only=True` reload and seamless CPU ↔ GPU cross-device unpacking.
- **Zero-Dependency HTTP REST Micro-Server & CLI** (`warpvec/server.py`, `warpvec/cli.py`): `warpvec serve`, `warpvec doctor`, `warpvec backends`, `warpvec build` plus `WarpVecHTTPClient` for Go / Java / Node.js / Dify / FastGPT / n8n integrations.
- **Framework-Agnostic RAG Store Adapter** (`warpvec/integrations.py`): `WarpVecStore` (`add_texts`, `similarity_search`, `save_local`, `load_local`).
- **Third-Party Hardware Backend Plugin ABI** (`warpvec/backends.py`): `[project.entry-points."warpvec.backends"]` auto-discovery and `WARPVEC_BACKEND` override.
- **Docker & Ecosystem Docs**: `docker/Dockerfile.cuda`, `docs/INTEGRATIONS.md`, and end-to-end persistence/HTTP/plugin tests (`tests/test_server_and_persistence.py`).

## [2.1.0] - 2026-12-17

### Added
- **Single-Pass Keyed `Rand-Sign H_128` Orthogonal Whitening** (`rotation_mode="rand_h128"`, default in v2.1):
  - Achieves **128/128 full non-zero support** per 128-dim block (`max |R_ij| = 1/sqrt(128) = 0.0884` vs `0.3438` in composed v2.0 `F2-Chirp`), using **3x fewer FWHT-128 butterfly passes** (`2` vs `6` for `D > 128`).
  - Live RTX 3060 12 GB head-to-head (`results/v2.1/bench_v21_rtx3060.json`): **`1.67x`** faster pure rotation (`71.76M` vs `43.01M vec/s`), **`+13.83%`** higher Layer-1 1-bit recall on 100K heavy-tailed anisotropic embeddings (`60.78%` vs `46.95%`), and **`99.18%`** Top-512 4-bit recall (`1.020 b/d`).
  - Full backward compatibility retained via `rotation_mode="f2_chirp"`.
- **Single-Source NVIDIA CUDA + AMD ROCm/HIP + Hygon DCU Portability**:
  - Added `csrc/warpvec_compat.h` (Wave32 & Wave64 safe sub-warp shuffles/ballots) and `csrc/build_hip.sh`.
- **Pure-PyTorch Reference Fallback & Expanded CPU CI**:
  - `WarpVecIndex` now supports `device="cpu"` and graceful fallback when `libwarpvec_f2.so` is not compiled, verifying exact orthogonality, 128/128 full support, retrieval recall, and wrong-key isolation directly in GitHub Actions CI (Python 3.10 & 3.12 + `python -O` + pinned `ruff==0.6.9`).
- **Reproducible Figures, Raw Telemetry & Chinese README**:
  - Committed `results/v2.1/bench_v21_rtx3060.json`, `docs/assets/make_figures.py`, dark/light SVG logos and hero charts, `social_preview_v21.png`, `README_zh.md`, and `SECURITY.md`.

### Changed
- Clarified security positioning from "Encrypted Cloud RAG" to **Keyed-Projection Cloud RAG (deterministic keyed orthogonal projection obfuscation; preserves pairwise inner products, not IND-CPA encryption)**.
- Explicitly positioned WarpVec relative to **RaBitQ (Gao & Long, SIGMOD 2024)** across `README.md`, `README_zh.md`, and `paper/paper.md`.
- Separated pure GPU 1M `__popc` kernel scan timing (`0.269 ms`, `3,721 QPS`) from full Python+CUDA end-to-end query latency (`1.18 ms`, including `torch.topk` + host copy).

## [2.0.0] - 2026-12-14
- Initial open-core release: CUDA 0-LUT `__popc` 1-bit scan + progressive 2-bit/4-bit Max-Lloyd rerank + `F2-Chirp(VaultKey)` rotation + JOSS manuscript.
