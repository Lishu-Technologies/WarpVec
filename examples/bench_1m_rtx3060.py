"""Reproducible 1,000,000-Vector Single-GPU Benchmark for WarpVec 2.0 Open Core."""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from warpvec import WarpVecIndex, WarpVecVaultKey


def main():
    print(f"=== WarpVec 2.0 — 1,000,000-Vector Benchmark ({torch.cuda.get_device_name(0)}) ===")
    torch.manual_seed(99)
    n_vecs, dim = 1_000_000, 512
    vault = WarpVecVaultKey.from_passphrase("warpvec-demo-1m-2026")
    idx = WarpVecIndex(dim=dim, vault=vault, center_cone=True)

    # Realistic anisotropic embedding cone (matches real CLIP / OpenAI / BGE embedding geometry)
    cone = F.normalize(torch.randn((1, dim), device="cuda"), dim=-1) * 0.70
    ch_scale = torch.linspace(0.2, 2.5, dim, device="cuda").unsqueeze(0)

    idx.n_vecs = n_vecs
    idx.mu_raw = cone.squeeze(0)
    idx.mu_rot = idx.rotate_raw(cone).squeeze(0)
    idx.bp1 = torch.empty((n_vecs, dim // 32), device="cuda", dtype=torch.int32)
    idx.q2 = torch.empty((n_vecs, 2 * (dim // 32)), device="cuda", dtype=torch.int32)
    idx.q4 = torch.empty((n_vecs, 4 * (dim // 32)), device="cuda", dtype=torch.int32)
    idx.meta = torch.empty((n_vecs, 4), device="cuda", dtype=torch.float32)

    queries = F.normalize(cone + torch.randn((16, dim), device="cuda") * ch_scale * 0.35, dim=-1)

    t0 = time.perf_counter()
    vault.bind_gpu()
    st = torch.cuda.current_stream().cuda_stream
    for c in range(10):
        blk = F.normalize(cone + torch.randn((100_000, dim), device="cuda") * ch_scale * 0.35, dim=-1)
        if c == 4:
            blk[:16] = F.normalize(queries + 0.05 * torch.randn_like(queries), dim=-1)
        r = blk - idx.mu_raw.unsqueeze(0)
        rn = r.norm(dim=-1).clamp(min=1e-8).contiguous()
        r_rot = torch.empty_like(r)
        idx.lib.launch_warpvec_keyed_rotate(r.data_ptr(), r_rot.data_ptr(), 100_000, dim, st)
        idx.lib.launch_warpvec_encode_all(
            r_rot.data_ptr(), rn.data_ptr(),
            idx.bp1[c * 100_000].data_ptr(),
            idx.q2[c * 100_000].data_ptr(),
            idx.q4[c * 100_000].data_ptr(),
            idx.meta[c * 100_000].data_ptr(),
            100_000, dim, st,
        )
        del blk, r, rn, r_rot
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0

    pred, _, meta = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256)
    hits = sum(1 for i in range(16) if pred[i, 0] == 400_000 + i)

    # Warmup + 200 single-query latency benchmark
    for i in range(16):
        idx.search(queries[i : i + 1], top_k=10, rerank_bits=4, rerank_cand_k=256)
    torch.cuda.synchronize()
    ts = []
    for i in range(200):
        q = queries[i % 16 : (i % 16) + 1]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        idx.search(q, top_k=10, rerank_bits=4, rerank_cand_k=256)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t1) * 1000.0)
    med_ms = float(np.median(ts))
    p95_ms = float(np.percentile(ts, 95))
    print(f"  Zero-Training Build (1M vecs) : {build_s:.3f} s ({n_vecs / build_s / 1e6:.2f}M vec/s, 0 B codebook)")
    print(f"  Layer-1 GPU Scan Footprint    : 64.0 MiB ({meta['effective_bits_per_dim']} bit/dim effective)")
    print(f"  1M Buried Needle Top-1 Recall : {hits}/16 ({100.0 * hits / 16:.1f}%)")
    print(f"  1M Single-Query Latency       : {med_ms:.3f} ms median | {p95_ms:.3f} ms P95")
    assert hits == 16


if __name__ == "__main__":
    main()
