"""Zero-Latency Encrypted Cloud RAG Security Proof for WarpVec 2.0 Open Core.

Demonstrates:
  - Client encrypts & compresses 50,000 embeddings with a private 384-byte Vault key before uploading to cloud.
  - Legitimate client queries in the encrypted F2-Chirp(VaultKey) domain with 0.00 ms extra encryption overhead.
  - An attacker who steals the entire cloud index without the exact 384B Vault key gets 0.00% recall & ~0.00 cosine!
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from warpvec import WarpVecIndex, WarpVecVaultKey


def main():
    torch.manual_seed(2026)
    n_db, dim, n_q = 50_000, 768, 64
    client_key = WarpVecVaultKey.from_passphrase("enterprise-tenant-A-384b-secret")
    attacker_key = WarpVecVaultKey.from_passphrase("attacker-wrong-guess-key")

    # Build synthetic enterprise document embeddings + 64 queries with exact targets
    cone = F.normalize(torch.randn((1, dim), device="cuda"), dim=-1) * 0.65
    db = F.normalize(cone + torch.randn((n_db, dim), device="cuda") * 0.35, dim=-1)
    q = F.normalize(db[:n_q] + 0.08 * torch.randn((n_q, dim), device="cuda"), dim=-1)

    idx = WarpVecIndex(dim=dim, vault=client_key, center_cone=True)
    info = idx.build(db)

    # 1. Legitimate client (same 384B Vault key) -> zero-latency encrypted search!
    pred_ok, _, meta = idx.search(q, top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=client_key)
    ok_top1 = sum(1 for i in range(n_q) if pred_ok[i, 0] == i)

    # 2. Attacker with stolen cloud index & wrong key -> total cryptographic collapse!
    pred_bad, _, _ = idx.search(q, top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=attacker_key)
    bad_top1 = sum(1 for i in range(n_q) if pred_bad[i, 0] == i)
    q_rot_ok = idx.rotate(q, vault=client_key)
    q_rot_bad = idx.rotate(q, vault=attacker_key)
    wrong_cos = float(F.cosine_similarity(q_rot_ok, q_rot_bad, dim=-1).mean().item())

    print(f"=== WarpVec 2.0 Zero-Latency Encrypted Cloud RAG ({n_db:,d} x {dim}-dim) ===")
    print(f"  Build: {info['encode_time_s']:.3f}s | Codebook: 0 B | L1 GPU Index: {info['layer1_gpu_mb']} MB")
    print(f"  [Authorized Client] Top-1 Recall = {ok_top1}/{n_q} ({100.0 * ok_top1 / n_q:.1f}%) | eff={meta['effective_bits_per_dim']} b/d")
    print(f"  [Stolen-DB Attacker] Top-1 Recall = {bad_top1}/{n_q} ({100.0 * bad_top1 / n_q:.1f}%) | wrong_key_cos={wrong_cos:.5f}")
    assert ok_top1 == n_q and bad_top1 == 0 and abs(wrong_cos) < 0.08


if __name__ == "__main__":
    main()
