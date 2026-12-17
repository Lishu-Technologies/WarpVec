"""Reproducible WarpVec v2.1 Live Silicon Benchmark Suite (NVIDIA RTX 3060 12 GB).

Compares v2.1 `Rand-Sign H_128` (1x FWHT per stage, 128/128 full support) against
v2.0 `F2-Chirp` (2x FWHT per stage, 64/128 partial support) across:
  1. Pure Rotation Throughput (1M x 512-dim, n=5 median/IQR)
  2. 1,000,000-Vector End-to-End Build + Single-Query Search Latency (200 queries)
  3. 100,000-Vector Heavy-Tailed Anisotropic Retrieval Recall (512 queries vs FP32 Oracle)
  4. Keyed-Projection Wrong-Key Isolation (256 queries)

Outputs unmodified raw JSON telemetry to `results/v2.1/bench_v21_rtx3060.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from warpvec import WarpVecIndex, WarpVecVaultKey


def bench_rotation_1m(mode: str, dim: int = 512, n_vecs: int = 200_000, repeats: int = 5) -> dict:
    """Measure pure keyed orthogonal rotation throughput (n=5 median/IQR, scaled to M vec/s)."""
    vault = WarpVecVaultKey.from_passphrase("warpvec-v21-bench-key")
    idx = WarpVecIndex(dim=dim, vault=vault, device="cuda", rotation_mode=mode)
    assert idx.use_native_lib and idx.lib is not None
    x = F.normalize(torch.randn((n_vecs, dim), device="cuda", dtype=torch.float32), dim=-1).contiguous()
    y = torch.empty_like(x)
    vault.bind_gpu()
    st = torch.cuda.current_stream().cuda_stream

    # Warmup
    for _ in range(3):
        idx._launch_native_rotate(x, y, n_vecs, st)
    torch.cuda.synchronize()

    ms_runs = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        idx._launch_native_rotate(x, y, n_vecs, st)
        torch.cuda.synchronize()
        ms_runs.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.median(ms_runs))
    iqr_ms = float(np.percentile(ms_runs, 75) - np.percentile(ms_runs, 25))
    mvec_s = (n_vecs / (med_ms / 1000.0)) / 1e6
    # Verify single-block support & orthogonality on 128-dim block
    eye128 = torch.eye(128, device="cuda", dtype=torch.float32)
    idx128 = WarpVecIndex(dim=128, vault=vault, device="cuda", rotation_mode=mode)
    R128 = idx128.rotate_raw(eye128)
    ortho_err = float((R128.T @ R128 - eye128).abs().max().item())
    nnz_per_row = int((R128.abs() > 1e-6).sum(dim=-1).min().item())
    max_entry = float(R128.abs().max().item())

    del x, y
    torch.cuda.empty_cache()
    return {
        "rotation_mode": mode,
        "dim": dim,
        "batch_vecs": n_vecs,
        "n_runs": repeats,
        "median_ms": round(med_ms, 3),
        "iqr_ms": round(iqr_ms, 3),
        "throughput_mvec_s": round(mvec_s, 2),
        "raw_runs_ms": [round(v, 3) for v in ms_runs],
        "block128_ortho_err": float(f"{ortho_err:.3e}"),
        "block128_min_nnz_per_row": nnz_per_row,
        "block128_max_abs_entry": round(max_entry, 6),
    }


def bench_1m_scale(mode: str, n_vecs: int = 1_000_000, dim: int = 512) -> dict:
    """Measure 1,000,000-vector build time, memory footprint, needle recall, and single-query latency."""
    torch.manual_seed(99)
    vault = WarpVecVaultKey.from_passphrase("warpvec-demo-1m-2026")
    idx = WarpVecIndex(dim=dim, vault=vault, device="cuda", center_cone=True, rotation_mode=mode)
    assert idx.use_native_lib and idx.lib is not None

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

    # Pre-generate chunk tensor once per chunk outside timer? Measure encode+rotate+pack (matching v2.0 protocol)
    torch.cuda.synchronize()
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
        idx._launch_native_rotate(r, r_rot, 100_000, st)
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
    hits = sum(1 for i in range(16) if int(pred[i, 0]) == 400_000 + i)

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

    # Also measure pure GPU 1M 0-LUT __popc scan kernel via CUDA Events (zero Python/host sync overhead)
    q_rot = idx.rotate(queries[:1])
    q_mu_dot = (q_rot @ idx.mu_rot).contiguous()
    q_bp4 = torch.empty((1, 4, idx.n_words), device="cuda", dtype=torch.int32)
    q_meta = torch.empty((1, 4), device="cuda", dtype=torch.float32)
    scores_buf = torch.empty((1, n_vecs), device="cuda", dtype=torch.float32)
    idx.lib.launch_warpvec_quantize_query_4bit(q_rot.data_ptr(), q_bp4.data_ptr(), q_meta.data_ptr(), 1, dim, st)
    for _ in range(10):
        idx.lib.launch_warpvec_scan_0lut_popc(
            idx.bp1.data_ptr(), idx.meta.data_ptr(), q_bp4.data_ptr(), q_meta.data_ptr(),
            q_mu_dot.data_ptr(), scores_buf.data_ptr(), n_vecs, 1, dim, st,
        )
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    scan_ms_runs = []
    for _ in range(50):
        ev_s.record()
        idx.lib.launch_warpvec_scan_0lut_popc(
            idx.bp1.data_ptr(), idx.meta.data_ptr(), q_bp4.data_ptr(), q_meta.data_ptr(),
            q_mu_dot.data_ptr(), scores_buf.data_ptr(), n_vecs, 1, dim, st,
        )
        ev_e.record()
        torch.cuda.synchronize()
        scan_ms_runs.append(float(ev_s.elapsed_time(ev_e)))
    scan_kernel_med_ms = float(np.median(scan_ms_runs))

    med_ms = float(np.median(ts))
    p95_ms = float(np.percentile(ts, 95))
    iqr_ms = float(np.percentile(ts, 75) - np.percentile(ts, 25))
    qps = 1000.0 / med_ms

    del idx, q_rot, q_mu_dot, q_bp4, q_meta, scores_buf
    torch.cuda.empty_cache()
    return {
        "rotation_mode": mode,
        "n_vecs": n_vecs,
        "dim": dim,
        "build_s": round(build_s, 4),
        "build_mvec_s": round((n_vecs / build_s) / 1e6, 2),
        "layer1_mib": round((n_vecs * (dim // 8)) / (1024.0 * 1024.0), 2),
        "effective_bits_per_dim": meta["effective_bits_per_dim"],
        "needle_hits": f"{hits}/16",
        "scan_kernel_1m_median_ms": round(scan_kernel_med_ms, 4),
        "scan_kernel_1m_qps": round(1000.0 / scan_kernel_med_ms, 1),
        "e2e_query_median_ms": round(med_ms, 4),
        "e2e_query_iqr_ms": round(iqr_ms, 4),
        "e2e_query_p95_ms": round(p95_ms, 4),
        "e2e_single_query_qps": round(qps, 1),
    }


def bench_100k_recall(n_db: int = 100_000, n_q: int = 512, dim: int = 512) -> dict:
    """Head-to-head recall on 100K heavy-tailed anisotropic cone vectors (with strong channel outliers)."""
    torch.manual_seed(2026)
    cone = F.normalize(torch.randn((1, dim), device="cuda"), dim=-1) * 0.72
    # Heavy-tailed channel scales simulating real LLM/CLIP outlier dimensions
    ch_scale = torch.ones((1, dim), device="cuda")
    ch_scale[0, :8] = 8.0
    ch_scale[0, 8:24] = 3.0

    # Cluster-structured realistic manifold + noise
    n_clusters = 64
    centers = F.normalize(cone + torch.randn((n_clusters, dim), device="cuda") * ch_scale * 0.25, dim=-1)
    assign = torch.randint(0, n_clusters, (n_db,), device="cuda")
    db = F.normalize(centers[assign] + torch.randn((n_db, dim), device="cuda") * ch_scale * 0.14, dim=-1)

    q_assign = torch.randint(0, n_clusters, (n_q,), device="cuda")
    queries = F.normalize(centers[q_assign] + torch.randn((n_q, dim), device="cuda") * ch_scale * 0.14, dim=-1)

    # Exact FP32 Oracle Top-5 ground truth
    gt_scores = queries @ db.T
    gt_top5 = torch.topk(gt_scores, k=5, dim=-1).indices.cpu().numpy()

    def recall_nn5_at_k(pred_idx: np.ndarray, k: int) -> float:
        hits = 0
        for g_row, p_row in zip(gt_top5, pred_idx[:, :k], strict=True):
            pset = set(p_row.tolist())
            hits += sum(1 for g in g_row if g in pset)
        return round(100.0 * hits / (n_q * 5), 2)

    out = {}
    key_auth = WarpVecVaultKey.from_passphrase("warpvec-v21-tenant-A")
    key_wrong = WarpVecVaultKey.from_passphrase("warpvec-v21-attacker-B")

    for mode in ("rand_h128", "f2_chirp"):
        idx = WarpVecIndex(dim=dim, vault=key_auth, device="cuda", center_cone=True, rotation_mode=mode)
        b_stats = idx.build(db)

        p_l1, _, _ = idx.search(queries, top_k=10, rerank_bits=1)
        p_256, _, m_256 = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256)
        p_512, _, m_512 = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=512)

        # Wrong-key isolation on uncentered index (256 queries)
        idx_nc = WarpVecIndex(dim=dim, vault=key_auth, device="cuda", center_cone=False, rotation_mode=mode)
        idx_nc.build(db[:20_000])
        gt_nc = torch.topk(queries[:256] @ db[:20_000].T, k=5, dim=-1).indices.cpu().numpy()
        bad_idx, _, _ = idx_nc.search(queries[:256], top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=key_wrong)
        bad_hits = sum(sum(1 for g in gr if g in set(pr.tolist())) for gr, pr in zip(gt_nc, bad_idx, strict=True))
        wrong_key_rec = round(100.0 * bad_hits / (256 * 5), 3)

        out[mode] = {
            "build_s": b_stats["encode_time_s"],
            "l1_1bit_nn5_at_10_pct": recall_nn5_at_k(p_l1, 10),
            "top256_4bit_nn5_at_10_pct": recall_nn5_at_k(p_256, 10),
            "top256_eff_bpd": m_256["effective_bits_per_dim"],
            "top512_4bit_nn5_at_10_pct": recall_nn5_at_k(p_512, 10),
            "top512_eff_bpd": m_512["effective_bits_per_dim"],
            "wrong_key_256q_nn5_at_10_pct": wrong_key_rec,
        }
        del idx, idx_nc
        torch.cuda.empty_cache()
    return out


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== WarpVec v2.1 Live Silicon Benchmark ({gpu_name}, PyTorch {torch.__version__}) ===")

    rot_v21 = bench_rotation_1m("rand_h128")
    rot_v20 = bench_rotation_1m("f2_chirp")
    rot_speedup = round(rot_v20["median_ms"] / rot_v21["median_ms"], 2)
    print(f"  Pure Rotation (200K x 512): rand_h128={rot_v21['median_ms']} ms ({rot_v21['throughput_mvec_s']}M vec/s) "
          f"vs f2_chirp={rot_v20['median_ms']} ms ({rot_v20['throughput_mvec_s']}M vec/s) -> {rot_speedup}x speedup!")

    s1m_v21 = bench_1m_scale("rand_h128")
    s1m_v20 = bench_1m_scale("f2_chirp")
    print(f"  1M Scale (rand_h128): build={s1m_v21['build_s']}s ({s1m_v21['build_mvec_s']}M/s), "
          f"L1_scan={s1m_v21['scan_kernel_1m_median_ms']} ms ({s1m_v21['scan_kernel_1m_qps']} QPS), "
          f"e2e={s1m_v21['e2e_query_median_ms']} ms, needles={s1m_v21['needle_hits']}")
    print(f"  1M Scale (f2_chirp) : build={s1m_v20['build_s']}s ({s1m_v20['build_mvec_s']}M/s), "
          f"L1_scan={s1m_v20['scan_kernel_1m_median_ms']} ms ({s1m_v20['scan_kernel_1m_qps']} QPS), "
          f"e2e={s1m_v20['e2e_query_median_ms']} ms, needles={s1m_v20['needle_hits']}")

    rec = bench_100k_recall()
    print(f"  100K Heavy-Tail Recall: rand_h128={rec['rand_h128']} | f2_chirp={rec['f2_chirp']}")

    payload = {
        "hardware": f"{gpu_name} (PyTorch {torch.__version__}, CUDA {torch.version.cuda})",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pure_rotation_200k_512d": {
            "rand_h128": rot_v21,
            "f2_chirp": rot_v20,
            "rand_h128_speedup_x": rot_speedup,
        },
        "scale_1m_512d": {
            "rand_h128": s1m_v21,
            "f2_chirp": s1m_v20,
        },
        "heavy_tail_100k_512d_recall": rec,
    }

    out_repo = Path(__file__).resolve().parents[1] / "results" / "v2.1" / "bench_v21_rtx3060.json"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    out_repo.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved raw telemetry JSON -> {out_repo}")


if __name__ == "__main__":
    main()
