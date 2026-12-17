# WarpVec Raw Hardware Telemetry

- **[`v2.1/bench_v21_rtx3060.json`](v2.1/bench_v21_rtx3060.json)** — Unmodified live NVIDIA RTX 3060 12 GB (PyTorch 2.14.0+cu130, CUDA 13.0) head-to-head comparison of `v2.1 Rand-Sign H_128` vs `v2.0 F2-Chirp` across pure rotation throughput (`200K x 512`), 1M-vector scale build/scan/E2E latency, 100K heavy-tailed anisotropic retrieval recall (`512` queries), and 256-query wrong-key isolation.

Regenerate README figures from this log via `python docs/assets/make_figures.py`.
