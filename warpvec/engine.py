"""WarpVec v2.1 Open Core — Zero-Training, Zero-Codebook, 0-LUT Bit-Op RaBitQ-Style Progressive Vector Engine.

Licensed under GNU AGPL-3.0-or-later (Community / Research) or Commercial License (see COMMERCIAL_LICENSE.md).

v2.1 Highlights:
  - Single-pass keyed Rand-Sign H_128 orthogonal whitening (`rotation_mode="rand_h128"`, default):
    128/128 full-support dispersion per block (max entry 1/sqrt(128) = 0.0884 vs 0.125 in v2.0 F2-Chirp)
    and 3x fewer FWHT-128 butterfly passes than v2.0 F2-Chirp.
  - Full backward compatibility with `rotation_mode="f2_chirp"`.
  - Single-source CUDA + AMD ROCm/HIP + Hygon DCU C++ kernel (`csrc/warpvec_compat.h`).
  - Pure-PyTorch CPU/GPU reference fallback so unit tests run identically without compiled binaries.
  - Keyed-projection cloud RAG obfuscation (`WarpVecVaultKey`): preserves inner products for key holders
    while randomizing unauthorized probes (note: deterministic orthogonal projection obfuscation,
    NOT IND-CPA cryptographic encryption).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

_LIB = None
_LLOYD2 = (-1.5104, -0.4528, 0.4528, 1.5104)


def _get_lib(required: bool = True) -> ctypes.CDLL | None:
    global _LIB
    if _LIB is None:
        env_p = os.environ.get("WARPVEC_LIB_PATH", "").strip()
        pkg_dir = Path(__file__).resolve().parent
        cands = [
            Path(env_p) if env_p else pkg_dir / "lib" / "libwarpvec_f2.so",
            pkg_dir / "lib" / "libwarpvec_f2.so",
            pkg_dir.parent / "lib" / "libwarpvec_f2.so",
        ]
        so_path = next((c for c in cands if c.exists()), cands[0])
        if not so_path.exists():
            if not required:
                return None
            raise FileNotFoundError(
                f"libwarpvec_f2.so not found in {[str(c) for c in cands]}. "
                "Run `bash csrc/build.sh` (NVIDIA CUDA) or `bash csrc/build_hip.sh` (AMD ROCm / Hygon DCU) first."
            )
        lib = ctypes.CDLL(str(so_path))
        lib.warpvec_set_vault_keys.argtypes = [ctypes.c_uint32] * 4
        lib.launch_warpvec_keyed_rotate.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
        ]
        if hasattr(lib, "launch_warpvec_keyed_rotate_randh128"):
            lib.launch_warpvec_keyed_rotate_randh128.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
            ]
        lib.launch_warpvec_encode_all.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_warpvec_quantize_query_4bit.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
        ]
        lib.launch_warpvec_scan_0lut_popc.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_warpvec_rerank_maxlloyd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


@dataclass(frozen=True)
class WarpVecVaultKey:
    """384-Byte SHAKE-256 key deriving 4 subkeys for deterministic keyed orthogonal projection obfuscation.

    Note: Keyed orthogonal rotation preserves pairwise inner products (<R x_i, R x_j> == <x_i, x_j>)
    and is intended as keyed projection obfuscation / tenant separation, not IND-CPA encryption.
    """

    name: str
    k0: int
    k1: int
    k2: int
    k3: int

    @classmethod
    def from_passphrase(cls, passphrase: str, name: str = "warpvec_vault") -> "WarpVecVaultKey":
        raw = hashlib.shake_256(passphrase.encode("utf-8")).digest(384)
        words = np.frombuffer(raw, dtype=np.uint32)
        return cls(name=name, k0=int(words[0]) | 1, k1=int(words[17]), k2=int(words[41]), k3=int(words[79]))

    def bind_gpu(self) -> None:
        lib = _get_lib(required=True)
        assert lib is not None
        lib.warpvec_set_vault_keys(self.k0, self.k1, self.k2, self.k3)

    def sign_vector(self, dim: int, salt: int, device: torch.device) -> torch.Tensor:
        """Exact bit-for-bit Python/NumPy match to CUDA `wv_key_sign(idx, salt)`."""
        idx = np.arange(dim, dtype=np.uint32)
        k0 = np.uint32(self.k0)
        k1 = np.uint32(self.k1)
        k2 = np.uint32(self.k2)
        k3 = np.uint32(self.k3)
        s = np.uint32(salt)
        with np.errstate(over="ignore"):
            h = (((idx ^ s) ^ k2) * k0 + k1) ^ k3
            h ^= h >> np.uint32(16)
            h = h * (k0 | np.uint32(1))
        signs = np.where((h & np.uint32(0x80000000)) != 0, -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(signs).to(device=device)


def _pad_dim(d: int) -> int:
    return ((d + 127) // 128) * 128


def _fwht128_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact unnormalized 128-point Sylvester FWHT on last dimension [..., 128]."""
    orig_shape = x.shape
    h = x.reshape(-1, 128)
    step = 1
    while step < 128:
        h = h.reshape(-1, 128 // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        step <<= 1
    return h.reshape(orig_shape)


def _f2_chirp_sign128_torch(device: torch.device) -> torch.Tensor:
    idx = torch.arange(128, device=device, dtype=torch.int64)
    q = (
        ((idx >> 0) & 1) & ((idx >> 1) & 1)
        ^ (((idx >> 2) & 1) & ((idx >> 3) & 1))
        ^ (((idx >> 4) & 1) & ((idx >> 5) & 1))
        ^ ((idx >> 6) & 1)
    )
    return torch.where(q != 0, -1.0, 1.0).to(torch.float32)


def _f2_chirp128_torch(x: torch.Tensor) -> torch.Tensor:
    sgn = _f2_chirp_sign128_torch(x.device)
    y = _fwht128_torch(x) * sgn
    return _fwht128_torch(y) * (1.0 / 128.0)


def _cross_block_butterfly_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact match to CUDA cross-block Hadamard butterfly on [N, n_blk, 128]."""
    n_blk = x.size(1)
    if n_blk <= 1:
        return x
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    y = x.clone()
    stride = 1
    while stride < n_blk:
        for b0 in range(0, n_blk, stride << 1):
            if b0 + stride < n_blk:
                for j in range(stride):
                    if b0 + j + stride < n_blk:
                        a = y[:, b0 + j, :].clone()
                        c = y[:, b0 + j + stride, :].clone()
                        y[:, b0 + j, :] = (a + c) * inv_sqrt2
                        y[:, b0 + j + stride, :] = (a - c) * inv_sqrt2
        stride <<= 1
    return y


def _rotate_torch_reference(t: torch.Tensor, vault: WarpVecVaultKey, rotation_mode: str) -> torch.Tensor:
    """Bit-accurate PyTorch reference for both `rand_h128` (v2.1) and `f2_chirp` (v2.0)."""
    n, dim = t.shape
    n_blk = dim // 128
    inv_sqrt128 = 1.0 / math.sqrt(128.0)
    s1 = vault.sign_vector(dim, 0x11111111, t.device).reshape(1, n_blk, 128)

    if rotation_mode == "rand_h128":
        xb = t.reshape(n, n_blk, 128)
        y = _fwht128_torch(xb * s1) * inv_sqrt128
        if n_blk == 1:
            return y.reshape(n, dim)
        y = _cross_block_butterfly_torch(y)
        s3 = vault.sign_vector(dim, 0x33333333, t.device).reshape(1, n_blk, 128)
        y = _fwht128_torch(y * s3) * inv_sqrt128
        return y.reshape(n, dim)

    if rotation_mode == "f2_chirp":
        s2 = vault.sign_vector(dim, 0x22222222, t.device).reshape(1, n_blk, 128)
        xb = t.reshape(n, n_blk, 128)
        y = _f2_chirp128_torch(_f2_chirp128_torch(xb * s1) * s2)
        if n_blk == 1:
            return y.reshape(n, dim)
        y = _cross_block_butterfly_torch(y)
        s3 = vault.sign_vector(dim, 0x33333333, t.device).reshape(1, n_blk, 128)
        y = _f2_chirp128_torch(y * s3)
        return y.reshape(n, dim)

    raise ValueError(f"Unsupported rotation_mode={rotation_mode!r}; expected 'rand_h128' or 'f2_chirp'.")


class WarpVecIndex:
    """Zero-Training, Zero-Codebook, 0-LUT Bit-Op Progressive Multi-Bitplane Vector Index (v2.1)."""

    def __init__(
        self,
        dim: int,
        vault: WarpVecVaultKey | None = None,
        device: str | torch.device = "cuda",
        center_cone: bool = True,
        rotation_mode: str = "rand_h128",
    ):
        if rotation_mode not in ("rand_h128", "f2_chirp"):
            raise ValueError(f"rotation_mode must be 'rand_h128' or 'f2_chirp', got {rotation_mode!r}")
        self.orig_dim = int(dim)
        self.dim = _pad_dim(self.orig_dim)
        self.n_words = self.dim // 32
        self.vault = vault or WarpVecVaultKey.from_passphrase("warpvec-v2-public-default")
        self.device = torch.device(device)
        self.center_cone = center_cone
        self.rotation_mode = rotation_mode

        self.use_native_lib = self.device.type == "cuda"
        self.lib = _get_lib(required=False) if self.use_native_lib else None
        if self.use_native_lib and self.lib is None:
            # Graceful fallback to PyTorch GPU reference if native library is not yet compiled
            self.use_native_lib = False

        self.mu_rot: torch.Tensor | None = None
        self.mu_raw: torch.Tensor | None = None
        self.bp1: torch.Tensor | None = None
        self.q2: torch.Tensor | None = None
        self.q4: torch.Tensor | None = None
        self.meta: torch.Tensor | None = None
        # Pure-PyTorch fallback buffers (used only when native CUDA/HIP .so is unavailable or device=="cpu")
        self._ref_sign1: torch.Tensor | None = None
        self._ref_q2_idx: torch.Tensor | None = None
        self._ref_q4_idx: torch.Tensor | None = None
        self.n_vecs = 0

    def _prep_unit(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.size(1) < self.dim:
            t = F.pad(t, (0, self.dim - t.size(1)))
        return F.normalize(t, dim=-1).contiguous()

    def _launch_native_rotate(self, x_in: torch.Tensor, y_out: torch.Tensor, n_vecs: int, st: int) -> None:
        assert self.lib is not None
        if self.rotation_mode == "rand_h128" and hasattr(self.lib, "launch_warpvec_keyed_rotate_randh128"):
            self.lib.launch_warpvec_keyed_rotate_randh128(x_in.data_ptr(), y_out.data_ptr(), n_vecs, self.dim, st)
        else:
            self.lib.launch_warpvec_keyed_rotate(x_in.data_ptr(), y_out.data_ptr(), n_vecs, self.dim, st)

    @torch.inference_mode()
    def rotate_raw(self, t: torch.Tensor, vault: WarpVecVaultKey | None = None) -> torch.Tensor:
        t = t.to(device=self.device, dtype=torch.float32).contiguous()
        v = vault or self.vault
        if self.use_native_lib and self.lib is not None:
            y = torch.empty_like(t)
            v.bind_gpu()
            st = torch.cuda.current_stream(self.device).cuda_stream
            self._launch_native_rotate(t, y, int(t.size(0)), st)
            return y
        return _rotate_torch_reference(t, v, self.rotation_mode)

    @torch.inference_mode()
    def rotate(self, x: np.ndarray | torch.Tensor, vault: WarpVecVaultKey | None = None) -> torch.Tensor:
        return self.rotate_raw(self._prep_unit(x), vault=vault)

    @torch.inference_mode()
    def build(self, vectors: np.ndarray | torch.Tensor, batch_size: int = 32768) -> dict:
        """Zero-training streaming index build (0-byte codebook, O(D log D) keyed orthogonal rotation)."""
        t0 = time.perf_counter()
        n = int(len(vectors))
        self.n_vecs = n
        self.meta = torch.empty((n, 4), device=self.device, dtype=torch.float32)

        if self.center_cone:
            mu_acc = torch.zeros((self.dim,), device=self.device, dtype=torch.float64)
            for i0 in range(0, n, batch_size):
                i1 = min(n, i0 + batch_size)
                mu_acc += self._prep_unit(vectors[i0:i1]).double().sum(dim=0)
            self.mu_raw = (mu_acc / max(n, 1)).float()
            self.mu_rot = self.rotate_raw(self.mu_raw.unsqueeze(0)).squeeze(0)
        else:
            self.mu_raw = torch.zeros((self.dim,), device=self.device, dtype=torch.float32)
            self.mu_rot = torch.zeros((self.dim,), device=self.device, dtype=torch.float32)

        if self.use_native_lib and self.lib is not None:
            self.bp1 = torch.empty((n, self.n_words), device=self.device, dtype=torch.int32)
            self.q2 = torch.empty((n, 2 * self.n_words), device=self.device, dtype=torch.int32)
            self.q4 = torch.empty((n, 4 * self.n_words), device=self.device, dtype=torch.int32)
            self.vault.bind_gpu()
            st = torch.cuda.current_stream(self.device).cuda_stream
            for i0 in range(0, n, batch_size):
                i1 = min(n, i0 + batch_size)
                u = self._prep_unit(vectors[i0:i1])
                r = u - self.mu_raw.unsqueeze(0)
                rn = r.norm(dim=-1).clamp(min=1e-8).contiguous()
                r_rot = torch.empty_like(r)
                self._launch_native_rotate(r, r_rot, i1 - i0, st)
                self.lib.launch_warpvec_encode_all(
                    r_rot.data_ptr(),
                    rn.data_ptr(),
                    self.bp1[i0].data_ptr(),
                    self.q2[i0].data_ptr(),
                    self.q4[i0].data_ptr(),
                    self.meta[i0].data_ptr(),
                    i1 - i0,
                    self.dim,
                    st,
                )
                del u, r, rn, r_rot
            torch.cuda.synchronize(self.device)
        else:
            # Pure-PyTorch fallback (identical math to native CUDA/HIP encoder)
            self._ref_sign1 = torch.empty((n, self.dim), device=self.device, dtype=torch.float32)
            self._ref_q2_idx = torch.empty((n, self.dim), device=self.device, dtype=torch.uint8)
            self._ref_q4_idx = torch.empty((n, self.dim), device=self.device, dtype=torch.uint8)
            inv_sd = 1.0 / math.sqrt(float(self.dim))
            for i0 in range(0, n, batch_size):
                i1 = min(n, i0 + batch_size)
                u = self._prep_unit(vectors[i0:i1])
                r = u - self.mu_raw.unsqueeze(0)
                rn = r.norm(dim=-1).clamp(min=1e-8)
                r_rot = _rotate_torch_reference(r, self.vault, self.rotation_mode)
                u_rot = r_rot / rn.unsqueeze(-1)
                c1 = (u_rot.abs().sum(dim=-1) * inv_sd).clamp(min=1e-6)
                mu_u = u_rot.mean(dim=-1, keepdim=True)
                sigma = ((u_rot - mu_u).pow(2).mean(dim=-1)).clamp(min=1e-12).sqrt()
                self._ref_sign1[i0:i1] = torch.where(u_rot >= 0.0, 1.0, -1.0)
                z = u_rot / sigma.unsqueeze(-1)
                c2 = torch.where(z < 0.0, torch.where(z < -0.9816, 0, 1), torch.where(z < 0.9816, 2, 3)).to(torch.uint8)
                q4_lim = 2.95 * sigma.unsqueeze(-1)
                c4 = torch.round((u_rot + q4_lim) * (15.0 / (2.0 * q4_lim))).clamp(0, 15).to(torch.uint8)
                self._ref_q2_idx[i0:i1] = c2
                self._ref_q4_idx[i0:i1] = c4
                self.meta[i0:i1, 0] = rn
                self.meta[i0:i1, 1] = 1.0 / c1
                self.meta[i0:i1, 2] = rn / c1
                self.meta[i0:i1, 3] = sigma

        elapsed_s = time.perf_counter() - t0
        return {
            "n_vecs": n,
            "dim": self.orig_dim,
            "padded_dim": self.dim,
            "rotation_mode": self.rotation_mode,
            "backend": "native_cuda_hip" if self.use_native_lib else "torch_reference",
            "codebook_bytes": 0,
            "mu_vector_bytes": self.dim * 4 if self.center_cone else 0,
            "train_time_s": 0.0,
            "encode_time_s": round(elapsed_s, 4),
            "layer1_bytes_per_vec": self.n_words * 4 + 4,
            "layer1_gpu_mb": round((n * (self.n_words * 4 + 4) + self.dim * 4) / 1e6, 3),
        }

    @torch.inference_mode()
    def search(
        self,
        queries: np.ndarray | torch.Tensor,
        top_k: int = 10,
        rerank_bits: int = 4,
        rerank_cand_k: int = 512,
        risk_margin_tau: float | None = None,
        query_vault: WarpVecVaultKey | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """0-LUT Bit-Op scan (Layer 1: 1-bit/dim) + optional Risk-Triggered Progressive Max-Lloyd Rerank."""
        assert self.meta is not None and self.mu_rot is not None
        q_rot = self.rotate(queries, vault=query_vault)
        Q = int(q_rot.size(0))
        q_mu_dot = (q_rot @ self.mu_rot).contiguous()

        if self.use_native_lib and self.lib is not None:
            assert self.bp1 is not None and self.q2 is not None and self.q4 is not None
            st = torch.cuda.current_stream(self.device).cuda_stream
            q_bp4 = torch.empty((Q, 4, self.n_words), device=self.device, dtype=torch.int32)
            q_meta = torch.empty((Q, 4), device=self.device, dtype=torch.float32)
            self.lib.launch_warpvec_quantize_query_4bit(
                q_rot.data_ptr(), q_bp4.data_ptr(), q_meta.data_ptr(), Q, self.dim, st
            )

            scores = torch.empty((Q, self.n_vecs), device=self.device, dtype=torch.float32)
            self.lib.launch_warpvec_scan_0lut_popc(
                self.bp1.data_ptr(),
                self.meta.data_ptr(),
                q_bp4.data_ptr(),
                q_meta.data_ptr(),
                q_mu_dot.data_ptr(),
                scores.data_ptr(),
                self.n_vecs,
                Q,
                self.dim,
                st,
            )
        else:
            assert self._ref_sign1 is not None
            qmin = q_rot.min(dim=-1, keepdim=True).values
            qmax = q_rot.max(dim=-1, keepdim=True).values
            qstep = ((qmax - qmin) / 15.0).clamp(min=1e-7)
            q_quant = torch.round((q_rot - qmin) / qstep).clamp(0, 15) * qstep + qmin
            inv_sd = 1.0 / math.sqrt(float(self.dim))
            dot_q_s = q_quant @ self._ref_sign1.T
            scores = q_mu_dot.unsqueeze(-1) + (dot_q_s * inv_sd) * self.meta[:, 2].unsqueeze(0)

        if rerank_bits <= 1:
            vals, idx = torch.topk(scores, k=top_k, dim=-1, largest=True, sorted=True)
            return idx.cpu().numpy(), vals.cpu().numpy(), {"effective_bits_per_dim": 1.0, "refetch_frac": 0.0}

        cand_k = min(rerank_cand_k, self.n_vecs)
        cand_vals, cand_idx = torch.topk(scores, k=cand_k, dim=-1, largest=True, sorted=True)

        if risk_margin_tau is not None and cand_k >= 2:
            margins = cand_vals[:, 0] - cand_vals[:, 1]
            risky_mask = margins < risk_margin_tau
            refetch_frac = float(risky_mask.float().mean().item())
        else:
            risky_mask = torch.ones((Q,), device=self.device, dtype=torch.bool)
            refetch_frac = 1.0

        final_idx = cand_idx[:, :top_k].clone()
        final_vals = cand_vals[:, :top_k].clone()

        if risky_mask.any():
            r_rows = torch.nonzero(risky_mask, as_tuple=False).squeeze(-1)
            r_q = q_rot[r_rows].contiguous()
            r_mu = q_mu_dot[r_rows].contiguous()
            if self.use_native_lib and self.lib is not None:
                assert self.q2 is not None and self.q4 is not None
                st = torch.cuda.current_stream(self.device).cuda_stream
                r_cands = cand_idx[r_rows].to(torch.int32).contiguous()
                r_scores = torch.empty((int(r_rows.size(0)), cand_k), device=self.device, dtype=torch.float32)
                self.lib.launch_warpvec_rerank_maxlloyd(
                    self.q2.data_ptr(),
                    self.q4.data_ptr(),
                    self.meta.data_ptr(),
                    r_q.data_ptr(),
                    r_mu.data_ptr(),
                    r_cands.data_ptr(),
                    r_scores.data_ptr(),
                    int(r_rows.size(0)),
                    self.dim,
                    cand_k,
                    int(rerank_bits),
                    st,
                )
            else:
                assert self._ref_q2_idx is not None and self._ref_q4_idx is not None
                cids = cand_idx[r_rows]  # [R, K]
                rn = self.meta[cids, 0]  # [R, K]
                sig = self.meta[cids, 3]  # [R, K]
                if int(rerank_bits) == 2:
                    lut = torch.tensor(_LLOYD2, device=self.device, dtype=torch.float32)
                    recon = lut[self._ref_q2_idx[cids].long()] * sig.unsqueeze(-1)
                else:
                    lim = 2.95 * sig.unsqueeze(-1)
                    recon = self._ref_q4_idx[cids].float() * (2.0 * lim / 15.0) - lim
                dots = torch.einsum("rd,rkd->rk", r_q, recon)
                r_scores = r_mu.unsqueeze(-1) + rn * dots

            rv, rpos = torch.topk(r_scores, k=top_k, dim=-1, largest=True, sorted=True)
            final_idx[r_rows] = torch.gather(cand_idx[r_rows], 1, rpos)
            final_vals[r_rows] = rv

        eff_bpd = 1.0 + refetch_frac * float(rerank_bits) * (cand_k / max(self.n_vecs, 1))
        return (
            final_idx.cpu().numpy(),
            final_vals.cpu().numpy(),
            {"effective_bits_per_dim": round(eff_bpd, 5), "refetch_frac": round(refetch_frac, 4)},
        )

    def _export_packed_words(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return portable CPU int32 packed tensors (bp1 [N,W], q2 [N,2W], q4 [N,4W])."""
        if self.bp1 is not None and self.q2 is not None and self.q4 is not None:
            return self.bp1.cpu(), self.q2.cpu(), self.q4.cpu()
        assert self._ref_sign1 is not None and self._ref_q2_idx is not None and self._ref_q4_idx is not None
        n = self.n_vecs
        # Pack sign1 (+1/-1) -> bp1 [N, n_words] uint32 bitmasks
        bits1 = (self._ref_sign1.cpu() > 0.0).to(torch.int64).reshape(n, self.n_words, 32)
        shifts1 = torch.arange(32, dtype=torch.int64)
        bp1 = (bits1 << shifts1).sum(dim=-1).to(torch.int32)
        # Pack q2 (0..3, 16 per u32) -> q2 [N, 2*n_words]
        c2 = self._ref_q2_idx.cpu().to(torch.int64).reshape(n, 2 * self.n_words, 16)
        shifts2 = torch.arange(16, dtype=torch.int64) * 2
        q2 = (c2 << shifts2).sum(dim=-1).to(torch.int32)
        # Pack q4 (0..15, 8 per u32) -> q4 [N, 4*n_words]
        c4 = self._ref_q4_idx.cpu().to(torch.int64).reshape(n, 4 * self.n_words, 8)
        shifts4 = torch.arange(8, dtype=torch.int64) * 4
        q4 = (c4 << shifts4).sum(dim=-1).to(torch.int32)
        return bp1.contiguous(), q2.contiguous(), q4.contiguous()

    def _unpack_words_to_ref(self, bp1: torch.Tensor, q2: torch.Tensor, q4: torch.Tensor) -> None:
        """Unpack portable int32 packed words into pure-PyTorch reference buffers on `self.device`."""
        n = self.n_vecs
        bp1_u = bp1.to(dtype=torch.int64) & 0xFFFFFFFF
        shifts1 = torch.arange(32, dtype=torch.int64)
        bits1 = ((bp1_u.unsqueeze(-1) >> shifts1) & 1).reshape(n, self.dim)
        self._ref_sign1 = torch.where(bits1 != 0, 1.0, -1.0).to(device=self.device, dtype=torch.float32)

        q2_u = q2.to(dtype=torch.int64) & 0xFFFFFFFF
        shifts2 = torch.arange(16, dtype=torch.int64) * 2
        self._ref_q2_idx = ((q2_u.unsqueeze(-1) >> shifts2) & 3).reshape(n, self.dim).to(device=self.device, dtype=torch.uint8)

        q4_u = q4.to(dtype=torch.int64) & 0xFFFFFFFF
        shifts4 = torch.arange(8, dtype=torch.int64) * 4
        self._ref_q4_idx = ((q4_u.unsqueeze(-1) >> shifts4) & 15).reshape(n, self.dim).to(device=self.device, dtype=torch.uint8)

    def save(self, directory: str | Path) -> Path:
        """Persist a built index (portable packed bit-planes + metadata) to `directory`."""
        assert self.meta is not None and self.mu_raw is not None and self.mu_rot is not None
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        bp1, q2, q4 = self._export_packed_words()
        manifest = {
            "format": "warpvec_v2.2",
            "orig_dim": self.orig_dim,
            "dim": self.dim,
            "n_vecs": self.n_vecs,
            "center_cone": self.center_cone,
            "rotation_mode": self.rotation_mode,
            "vault_name": self.vault.name,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        torch.save(
            {
                "bp1": bp1,
                "q2": q2,
                "q4": q4,
                "meta": self.meta.cpu(),
                "mu_raw": self.mu_raw.cpu(),
                "mu_rot": self.mu_rot.cpu(),
            },
            out / "index_tensors.pt",
        )
        return out

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        device: str | torch.device = "auto",
        vault: WarpVecVaultKey | None = None,
    ) -> "WarpVecIndex":
        """Reload a persisted WarpVec index onto GPU (native 0-LUT) or CPU seamlessly."""
        in_dir = Path(directory)
        manifest = json.loads((in_dir / "manifest.json").read_text(encoding="utf-8"))
        dev_str = str(device)
        if dev_str == "auto":
            dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        idx = cls(
            dim=int(manifest["orig_dim"]),
            vault=vault,
            device=dev_str,
            center_cone=bool(manifest["center_cone"]),
            rotation_mode=str(manifest.get("rotation_mode", "rand_h128")),
        )
        blobs = torch.load(in_dir / "index_tensors.pt", map_location="cpu", weights_only=True)
        idx.n_vecs = int(manifest["n_vecs"])
        idx.meta = blobs["meta"].to(device=idx.device, dtype=torch.float32).contiguous()
        idx.mu_raw = blobs["mu_raw"].to(device=idx.device, dtype=torch.float32).contiguous()
        idx.mu_rot = blobs["mu_rot"].to(device=idx.device, dtype=torch.float32).contiguous()
        if idx.use_native_lib and idx.lib is not None:
            idx.bp1 = blobs["bp1"].to(device=idx.device, dtype=torch.int32).contiguous()
            idx.q2 = blobs["q2"].to(device=idx.device, dtype=torch.int32).contiguous()
            idx.q4 = blobs["q4"].to(device=idx.device, dtype=torch.int32).contiguous()
        else:
            idx._unpack_words_to_ref(blobs["bp1"], blobs["q2"], blobs["q4"])
        return idx
