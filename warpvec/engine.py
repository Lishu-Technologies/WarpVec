"""WarpVec 2.0 Open Core — Zero-Training, Zero-Codebook, 0-LUT Bit-Op & Encrypted Progressive Vector Engine.

Licensed under GNU AGPL-3.0 (Community / Research) or Commercial License (see COMMERCIAL_LICENSE.md).
Built on WarpBit v0.6 Mod-01 F2-Chirp (R^T = R, R^2 = I) + 384-Byte Native64 Gauge Key Vault.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

_LIB = None


def _get_lib() -> ctypes.CDLL:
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
            raise FileNotFoundError(
                f"libwarpvec_f2.so not found in {[str(c) for c in cands]}. Run `bash csrc/build.sh` first."
            )
        lib = ctypes.CDLL(str(so_path))
        lib.warpvec_set_vault_keys.argtypes = [ctypes.c_uint32] * 4
        lib.launch_warpvec_keyed_rotate.argtypes = [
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
    """384-Byte Native64-compatible key deriving 4 subkeys for F2-Chirp(VaultKey) encrypted search."""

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
        _get_lib().warpvec_set_vault_keys(self.k0, self.k1, self.k2, self.k3)


def _pad_dim(d: int) -> int:
    return ((d + 127) // 128) * 128


class WarpVecIndex:
    """Zero-Training, Zero-Codebook, 384B-Vault Encrypted Progressive Multi-Bitplane Index (Single-GPU Core)."""

    def __init__(
        self,
        dim: int,
        vault: WarpVecVaultKey | None = None,
        device: str | torch.device = "cuda",
        center_cone: bool = True,
    ):
        self.orig_dim = int(dim)
        self.dim = _pad_dim(self.orig_dim)
        self.n_words = self.dim // 32
        self.vault = vault or WarpVecVaultKey.from_passphrase("warpvec-v2-public-default")
        self.device = torch.device(device)
        self.center_cone = center_cone
        self.lib = _get_lib()

        self.mu_rot: torch.Tensor | None = None
        self.mu_raw: torch.Tensor | None = None
        self.bp1: torch.Tensor | None = None
        self.q2: torch.Tensor | None = None
        self.q4: torch.Tensor | None = None
        self.meta: torch.Tensor | None = None
        self.n_vecs = 0

    def _prep_unit(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.size(1) < self.dim:
            t = F.pad(t, (0, self.dim - t.size(1)))
        return F.normalize(t, dim=-1).contiguous()

    @torch.inference_mode()
    def rotate_raw(self, t: torch.Tensor, vault: WarpVecVaultKey | None = None) -> torch.Tensor:
        t = t.contiguous()
        y = torch.empty_like(t)
        (vault or self.vault).bind_gpu()
        st = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.launch_warpvec_keyed_rotate(t.data_ptr(), y.data_ptr(), int(t.size(0)), self.dim, st)
        return y

    @torch.inference_mode()
    def rotate(self, x: np.ndarray | torch.Tensor, vault: WarpVecVaultKey | None = None) -> torch.Tensor:
        return self.rotate_raw(self._prep_unit(x), vault=vault)

    @torch.inference_mode()
    def build(self, vectors: np.ndarray | torch.Tensor, batch_size: int = 32768) -> dict:
        """Zero-training streaming index build (0-byte codebook, O(D log D) keyed F2-Chirp)."""
        t0 = time.perf_counter()
        n = int(len(vectors))
        self.n_vecs = n
        self.bp1 = torch.empty((n, self.n_words), device=self.device, dtype=torch.int32)
        self.q2 = torch.empty((n, 2 * self.n_words), device=self.device, dtype=torch.int32)
        self.q4 = torch.empty((n, 4 * self.n_words), device=self.device, dtype=torch.int32)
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

        self.vault.bind_gpu()
        st = torch.cuda.current_stream(self.device).cuda_stream
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            u = self._prep_unit(vectors[i0:i1])
            r = u - self.mu_raw.unsqueeze(0)
            rn = r.norm(dim=-1).clamp(min=1e-8).contiguous()
            r_rot = torch.empty_like(r)
            self.lib.launch_warpvec_keyed_rotate(r.data_ptr(), r_rot.data_ptr(), i1 - i0, self.dim, st)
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
        elapsed_s = time.perf_counter() - t0
        return {
            "n_vecs": n,
            "dim": self.orig_dim,
            "padded_dim": self.dim,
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
        assert self.bp1 is not None and self.meta is not None and self.mu_rot is not None
        q_rot = self.rotate(queries, vault=query_vault)
        Q = int(q_rot.size(0))
        st = torch.cuda.current_stream(self.device).cuda_stream

        q_mu_dot = (q_rot @ self.mu_rot).contiguous()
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
            rv, rpos = torch.topk(r_scores, k=top_k, dim=-1, largest=True, sorted=True)
            final_idx[r_rows] = torch.gather(cand_idx[r_rows], 1, rpos)
            final_vals[r_rows] = rv

        eff_bpd = 1.0 + refetch_frac * float(rerank_bits) * (cand_k / max(self.n_vecs, 1))
        return (
            final_idx.cpu().numpy(),
            final_vals.cpu().numpy(),
            {"effective_bits_per_dim": round(eff_bpd, 5), "refetch_frac": round(refetch_frac, 4)},
        )
