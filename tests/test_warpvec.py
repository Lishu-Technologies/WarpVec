"""Automated pytest verification suite for WarpVec v2.1 (CPU + CUDA/HIP Open Core)."""

from __future__ import annotations

import math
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
        return _get_lib(required=False) is not None
    except Exception:
        return False


CUDA_AVAILABLE = _has_cuda_and_lib()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU and compiled libwarpvec_f2.so required")


# ---------------------------------------------------------------------------
# Pure-CPU Unit Tests (run in standard GitHub Actions CI without GPU)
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
    assert (k1.k0 & 1) == 1


@pytest.mark.parametrize("rotation_mode", ["rand_h128", "f2_chirp"])
def test_cpu_orthogonality_and_full_support(rotation_mode: str):
    """Verify exact orthogonality R^T R = I and confirm Rand-Sign H_128 achieves 128/128 full support."""
    key = WarpVecVaultKey.from_passphrase("warpvec-v21-ortho-cpu")
    idx = WarpVecIndex(dim=128, vault=key, device="cpu", rotation_mode=rotation_mode)
    eye = torch.eye(128, dtype=torch.float32)
    R = idx.rotate_raw(eye)

    gram_err = (R.T @ R - eye).abs().max().item()
    assert gram_err < 1e-5, f"{rotation_mode} orthogonality error: {gram_err}"

    if rotation_mode == "rand_h128":
        # Full 128/128 support: every entry has exact magnitude 1/sqrt(128) ~= 0.08839
        expected = 1.0 / math.sqrt(128.0)
        assert (R.abs() - expected).abs().max().item() < 1e-5


@pytest.mark.parametrize("rotation_mode", ["rand_h128", "f2_chirp"])
def test_cpu_cone_centered_retrieval_and_wrong_key_isolation(rotation_mode: str):
    """Verify end-to-end 1-bit scan + 4-bit Max-Lloyd rerank and wrong-key collapse on pure CPU."""
    rng = np.random.default_rng(2026)
    n_db, n_q, dim = 2048, 32, 256
    cone_axis = rng.standard_normal((1, dim)).astype(np.float32)
    cone_axis /= np.linalg.norm(cone_axis)
    db = 0.72 * cone_axis + 0.69 * (rng.standard_normal((n_db, dim)).astype(np.float32) / np.sqrt(dim))
    db /= np.linalg.norm(db, axis=1, keepdims=True)

    gt = rng.choice(n_db, size=n_q, replace=False)
    queries = db[gt] + 0.06 * (rng.standard_normal((n_q, dim)).astype(np.float32) / np.sqrt(dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    key_a = WarpVecVaultKey.from_passphrase("tenant-key-A")
    key_b = WarpVecVaultKey.from_passphrase("wrong-key-B")
    idx = WarpVecIndex(dim=dim, vault=key_a, device="cpu", center_cone=True, rotation_mode=rotation_mode)
    stats = idx.build(db)
    assert stats["codebook_bytes"] == 0
    assert stats["rotation_mode"] == rotation_mode

    top_idx, _, s_meta = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=128)
    assert float(np.mean(top_idx[:, 0] == gt)) >= 0.95
    assert s_meta["effective_bits_per_dim"] < 1.30

    # Unauthorized wrong-key probe on uncentered index collapses near 0%
    idx_nc = WarpVecIndex(dim=dim, vault=key_a, device="cpu", center_cone=False, rotation_mode=rotation_mode)
    idx_nc.build(db)
    bad_idx, _, _ = idx_nc.search(queries, top_k=5, rerank_bits=4, rerank_cand_k=64, query_vault=key_b)
    assert float(np.mean(bad_idx[:, 0] == gt)) <= 0.05


def test_invalid_rotation_mode_raises():
    with pytest.raises(ValueError):
        WarpVecIndex(dim=128, device="cpu", rotation_mode="unknown_mode")


# ---------------------------------------------------------------------------
# GPU / Native CUDA-HIP Kernel Tests (verified on NVIDIA RTX 3060 12 GB)
# ---------------------------------------------------------------------------

@requires_cuda
@pytest.mark.parametrize("rotation_mode", ["rand_h128", "f2_chirp"])
def test_gpu_orthogonality_and_cpu_parity(rotation_mode: str):
    """Verify GPU native rotation matches CPU reference bit-accurately and preserves inner products."""
    key = WarpVecVaultKey.from_passphrase("warpvec-orthogonality-test")
    idx_gpu = WarpVecIndex(dim=512, vault=key, device="cuda", rotation_mode=rotation_mode)
    idx_cpu = WarpVecIndex(dim=512, vault=key, device="cpu", rotation_mode=rotation_mode)
    assert idx_gpu.use_native_lib

    rng = np.random.default_rng(42)
    x = rng.standard_normal((64, 512)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = rng.standard_normal((64, 512)).astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True)

    rx = idx_gpu.rotate(x)
    ry = idx_gpu.rotate(y)
    rx_cpu = idx_cpu.rotate(x)
    assert (rx.cpu() - rx_cpu).abs().max().item() < 1e-5

    norm_err = (rx.norm(dim=-1) - 1.0).abs().max().item()
    assert norm_err < 1e-5
    ip_err = float(np.max(np.abs((x @ y.T) - (rx @ ry.T).cpu().numpy())))
    assert ip_err < 1e-5

    eye = torch.eye(512, device="cuda", dtype=torch.float32)
    R = idx_gpu.rotate_raw(eye)
    gram_err = (R.T @ R - eye).abs().max().item()
    assert gram_err < 1e-5


@requires_cuda
@pytest.mark.parametrize("rotation_mode", ["rand_h128", "f2_chirp"])
def test_zero_training_cone_centered_retrieval_recall(rotation_mode: str):
    """Verify 0 B codebook, 0.0 s training, and high Top-10 recall on anisotropic cone data."""
    rng = np.random.default_rng(123)
    n_db, n_q, dim = 20000, 64, 512

    cone_axis = rng.standard_normal((1, dim)).astype(np.float32)
    cone_axis /= np.linalg.norm(cone_axis)
    db = 0.72 * cone_axis + 0.69 * (rng.standard_normal((n_db, dim)).astype(np.float32) / np.sqrt(dim))
    db /= np.linalg.norm(db, axis=1, keepdims=True)

    gt_ids = rng.choice(n_db, size=n_q, replace=False)
    queries = db[gt_ids] + 0.08 * (rng.standard_normal((n_q, dim)).astype(np.float32) / np.sqrt(dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    idx = WarpVecIndex(dim=dim, device="cuda", center_cone=True, rotation_mode=rotation_mode)
    stats = idx.build(db)
    assert stats["codebook_bytes"] == 0
    assert stats["train_time_s"] == 0.0
    assert stats["n_vecs"] == n_db

    top_idx, _, s_meta = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256)
    recall_top1 = float(np.mean(top_idx[:, 0] == gt_ids))
    recall_top10 = float(np.mean([g in row for g, row in zip(gt_ids, top_idx, strict=True)]))
    assert recall_top1 >= 0.95
    assert recall_top10 == 1.0
    assert s_meta["effective_bits_per_dim"] < 1.15

    top_idx_r, _, s_risk = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256, risk_margin_tau=0.05)
    assert top_idx_r.shape == (n_q, 10)
    assert 0.0 <= s_risk["refetch_frac"] <= 1.0


@requires_cuda
@pytest.mark.parametrize("dim", [300, 384, 768])
def test_non_512_dimensions_supported(dim: int):
    rng = np.random.default_rng(7 + dim)
    db = rng.standard_normal((2048, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    gt = np.arange(16)
    q = db[gt]

    idx = WarpVecIndex(dim=dim, device="cuda", rotation_mode="rand_h128")
    stats = idx.build(db)
    assert stats["dim"] == dim
    assert stats["padded_dim"] % 128 == 0
    top_idx, _, _ = idx.search(q, top_k=5, rerank_bits=4, rerank_cand_k=128)
    assert float(np.mean(top_idx[:, 0] == gt)) == 1.0


@requires_cuda
def test_keyed_projection_wrong_key_isolation():
    """Verify authorized key recovers 100% targets while wrong-key probe collapses near 0%."""
    rng = np.random.default_rng(999)
    n_db, n_q, dim = 16384, 64, 512
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    gt = rng.choice(n_db, size=n_q, replace=False)
    queries = db[gt]

    tenant_key = WarpVecVaultKey.from_passphrase("enterprise-tenant-secret-key-A")
    attacker_key = WarpVecVaultKey.from_passphrase("wrong-attacker-key-B")

    idx = WarpVecIndex(dim=dim, vault=tenant_key, device="cuda", center_cone=False, rotation_mode="rand_h128")
    idx.build(db)

    auth_idx, _, _ = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=tenant_key)
    assert float(np.mean(auth_idx[:, 0] == gt)) == 1.0

    bad_idx, _, _ = idx.search(queries, top_k=10, rerank_bits=4, rerank_cand_k=256, query_vault=attacker_key)
    assert float(np.mean(bad_idx[:, 0] == gt)) <= 0.02
