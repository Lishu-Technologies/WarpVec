"""Automated pytest verification suite for WarpVec 2.0 (Open Core)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from warpvec import WarpVecIndex, WarpVecVaultKey
from warpvec.engine import _pad_dim


def _has_cuda_and_lib() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from warpvec.engine import _get_lib
        _get_lib()
        return True
    except Exception:
        return False


CUDA_AVAILABLE = _has_cuda_and_lib()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU and compiled libwarpvec_f2.so required")


# ---------------------------------------------------------------------------
# CPU-Safe Unit Tests (run in standard CI without GPU)
# ---------------------------------------------------------------------------

def test_pad_dim_alignment():
    assert _pad_dim(1) == 128
    assert _pad_dim(128) == 128
    assert _pad_dim(300) == 384
    assert _pad_dim(512) == 512
    assert _pad_dim(768) == 768
    assert _pad_dim(1000) == 1024


def test_vault_key_determinism_and_uniqueness():
    k1 = WarpVecVaultKey.from_passphrase("tenant-alpha-2026")
    k2 = WarpVecVaultKey.from_passphrase("tenant-alpha-2026")
    k3 = WarpVecVaultKey.from_passphrase("tenant-beta-2026")
    assert k1 == k2
    assert (k1.k0, k1.k1, k1.k2, k1.k3) != (k3.k0, k3.k1, k3.k2, k3.k3)
    assert (k1.k0 & 1) == 1  # Odd multiplier invariant


# ---------------------------------------------------------------------------
# GPU / CUDA Kernel Tests (verified on NVIDIA RTX 3060 12 GB)
# ---------------------------------------------------------------------------

@requires_cuda
def test_f2_chirp_orthogonality_and_inner_product():
    """Verify R(K)^T R(K) = I, norm preservation, and exact inner-product preservation."""
    key = WarpVecVaultKey.from_passphrase("warpvec-orthogonality-test")
    idx = WarpVecIndex(dim=512, vault=key, device="cuda")

    rng = np.random.default_rng(42)
    x = rng.standard_normal((64, 512)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = rng.standard_normal((64, 512)).astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True)

    rx = idx.rotate(x)
    ry = idx.rotate(y)

    # 1. Norm preservation: ||R(x)||_2 == ||x||_2 == 1
    norm_err = (rx.norm(dim=-1) - 1.0).abs().max().item()
    assert norm_err < 1e-5, f"Norm preservation error too large: {norm_err}"

    # 2. Inner-product preservation: <Rx, Ry> == <x, y>
    dots_raw = x @ y.T
    dots_rot = (rx @ ry.T).cpu().numpy()
    ip_err = float(np.max(np.abs(dots_raw - dots_rot)))
    assert ip_err < 1e-5, f"Inner product error too large: {ip_err}"

    # 3. Full matrix orthogonality check: ||R^T R - I||_max < 1e-5
    eye = torch.eye(512, device="cuda", dtype=torch.float32)
    R = idx.rotate_raw(eye)
    gram_err = (R.T @ R - eye).abs().max().item()
    assert gram_err < 1e-5, f"Orthogonality ||R^T R - I|| error too large: {gram_err}"


@requires_cuda
def test_zero_training_cone_centered_retrieval_recall():
    """Verify 0 B codebook, 0.0 s training, and high Top-10 recall on anisotropic cone data."""
    rng = np.random.default_rng(123)
    n_db, n_q, dim = 20000, 64, 512

    # Simulate realistic CLIP-like anisotropic cone (||mu|| ~ 0.7)
    cone_axis = rng.standard_normal((1, dim)).astype(np.float32)
    cone_axis /= np.linalg.norm(cone_axis)
    db = 0.72 * cone_axis + 0.69 * (rng.standard_normal((n_db, dim)).astype(np.float32) / np.sqrt(dim))
    db /= np.linalg.norm(db, axis=1, keepdims=True)

    # Create queries perturbed slightly from known database vectors
    gt_ids = rng.choice(n_db, size=n_q, replace=False)
    queries = db[gt_ids] + 0.08 * (rng.standard_normal((n_q, dim)).astype(np.float32) / np.sqrt(dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    idx = WarpVecIndex(dim=dim, device="cuda", center_cone=True)
    stats = idx.build(db)
    assert stats["codebook_bytes"] == 0
    assert stats["train_time_s"] == 0.0
    assert stats["n_vecs"] == n_db

    # 4-bit Max-Lloyd rerank
    top_idx, _, s_meta = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256)
    recall_top1 = float(np.mean(top_idx[:, 0] == gt_ids))
    recall_top10 = float(np.mean([g in row for g, row in zip(gt_ids, top_idx)]))
    assert recall_top1 >= 0.95, f"Expected >=0.95 Top-1 recall, got {recall_top1}"
    assert recall_top10 == 1.0, f"Expected 1.0 Top-10 recall, got {recall_top10}"
    assert s_meta["effective_bits_per_dim"] < 1.15

    # Risk-triggered selective rerank
    top_idx_r, _, s_risk = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256, risk_margin_tau=0.05)
    assert top_idx_r.shape == (n_q, 10)
    assert 0.0 <= s_risk["refetch_frac"] <= 1.0


@requires_cuda
@pytest.mark.parametrize("dim", [300, 384, 768])
def test_non_512_dimensions_supported(dim: int):
    """Verify automatic padding to 128-dim blocks for arbitrary embedding widths."""
    rng = np.random.default_rng(7 + dim)
    db = rng.standard_normal((2048, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    gt = np.arange(16)
    q = db[gt]

    idx = WarpVecIndex(dim=dim, device="cuda")
    stats = idx.build(db)
    assert stats["dim"] == dim
    assert stats["padded_dim"] % 128 == 0
    top_idx, _, _ = idx.search(q, top_k=5, rerank_bits=4, rerank_cand_k=128)
    assert float(np.mean(top_idx[:, 0] == gt)) == 1.0


@requires_cuda
def test_encrypted_cloud_rag_wrong_key_isolation():
    """Verify authorized tenant recovers 100% targets while wrong-key attacker collapses to ~0%."""
    rng = np.random.default_rng(999)
    n_db, n_q, dim = 16384, 64, 512
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    gt = rng.choice(n_db, size=n_q, replace=False)
    queries = db[gt]

    tenant_key = WarpVecVaultKey.from_passphrase("enterprise-tenant-secret-key-A")
    attacker_key = WarpVecVaultKey.from_passphrase("wrong-attacker-key-B")

    idx = WarpVecIndex(dim=dim, vault=tenant_key, device="cuda", center_cone=False)
    idx.build(db)

    # Authorized search
    auth_idx, _, _ = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=tenant_key)
    assert float(np.mean(auth_idx[:, 0] == gt)) == 1.0

    # Unauthorized wrong-key search
    bad_idx, _, _ = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=attacker_key)
    bad_top1 = float(np.mean(bad_idx[:, 0] == gt))
    assert bad_top1 <= 0.02, f"Wrong-key attacker should collapse near 0%, got {bad_top1}"
