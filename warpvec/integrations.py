"""Framework-agnostic RAG VectorStore adapter (`WarpVecStore`).

Drop-in friendly with LangChain, LlamaIndex, OpenAI embeddings, or local BGE/SentenceTransformers
without requiring any heavy third-party framework as a hard dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from warpvec.engine import WarpVecIndex, WarpVecVaultKey


@dataclass
class RetrievedDocument:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]


EmbedFn = Callable[[list[str]], np.ndarray]


class WarpVecStore:
    """High-level document & metadata store wrapping `WarpVecIndex` with disk persistence."""

    def __init__(
        self,
        dim: int,
        embed_fn: EmbedFn | None = None,
        *,
        passphrase: str | None = None,
        device: str = "auto",
        rotation_mode: str = "rand_h128",
        center_cone: bool = True,
    ):
        dev = device
        if dev == "auto":
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        vault = WarpVecVaultKey.from_passphrase(passphrase) if passphrase else None
        self.index = WarpVecIndex(
            dim=dim,
            vault=vault,
            device=dev,
            center_cone=center_cone,
            rotation_mode=rotation_mode,
        )
        self.embed_fn = embed_fn
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metadatas: list[dict[str, Any]] = []

    def add_embeddings(
        self,
        vectors: np.ndarray,
        texts: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, Any]] | None = None,
        ids: Sequence[str] | None = None,
    ) -> dict:
        vecs = np.asarray(vectors, dtype=np.float32)
        n = int(vecs.shape[0])
        self.ids = [str(i) for i in ids] if ids is not None else [str(i) for i in range(n)]
        self.texts = list(texts) if texts is not None else [""] * n
        self.metadatas = [dict(m) for m in metadatas] if metadatas is not None else [{} for _ in range(n)]
        return self.index.build(vecs)

    def add_texts(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict[str, Any]] | None = None,
        ids: Sequence[str] | None = None,
    ) -> dict:
        if self.embed_fn is None:
            raise RuntimeError("`embed_fn` must be provided to call `add_texts()`.")
        text_list = list(texts)
        vecs = np.asarray(self.embed_fn(text_list), dtype=np.float32)
        return self.add_embeddings(vecs, texts=text_list, metadatas=metadatas, ids=ids)

    def similarity_search_by_vector(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        *,
        rerank_bits: int = 4,
        rerank_cand_k: int = 256,
        passphrase: str | None = None,
    ) -> list[RetrievedDocument]:
        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        qv = WarpVecVaultKey.from_passphrase(passphrase) if passphrase else None
        idx_arr, score_arr, _ = self.index.search(
            q, top_k=min(k, max(self.index.n_vecs, 1)),
            rerank_bits=rerank_bits, rerank_cand_k=rerank_cand_k, query_vault=qv,
        )
        out: list[RetrievedDocument] = []
        for pos, sc in zip(idx_arr[0].tolist(), score_arr[0].tolist(), strict=True):
            out.append(RetrievedDocument(
                id=self.ids[pos],
                text=self.texts[pos],
                score=float(sc),
                metadata=self.metadatas[pos],
            ))
        return out

    def similarity_search(self, query: str, k: int = 5, **kwargs) -> list[RetrievedDocument]:
        if self.embed_fn is None:
            raise RuntimeError("`embed_fn` must be provided to call `similarity_search()`.")
        qv = np.asarray(self.embed_fn([query]), dtype=np.float32)
        return self.similarity_search_by_vector(qv, k=k, **kwargs)

    def save_local(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        self.index.save(out_dir)
        payload = {"ids": self.ids, "texts": self.texts, "metadatas": self.metadatas}
        (out_dir / "documents.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return out_dir

    @classmethod
    def load_local(
        cls,
        directory: str | Path,
        *,
        embed_fn: EmbedFn | None = None,
        passphrase: str | None = None,
        device: str = "auto",
    ) -> "WarpVecStore":
        in_dir = Path(directory)
        vault = WarpVecVaultKey.from_passphrase(passphrase) if passphrase else None
        idx = WarpVecIndex.load(in_dir, device=device, vault=vault)
        store = cls.__new__(cls)
        store.index = idx
        store.embed_fn = embed_fn
        doc_path = in_dir / "documents.json"
        if doc_path.exists():
            payload = json.loads(doc_path.read_text(encoding="utf-8"))
            store.ids = payload.get("ids", [])
            store.texts = payload.get("texts", [])
            store.metadatas = payload.get("metadatas", [])
        else:
            store.ids = [str(i) for i in range(idx.n_vecs)]
            store.texts = [""] * idx.n_vecs
            store.metadatas = [{} for _ in range(idx.n_vecs)]
        return store
