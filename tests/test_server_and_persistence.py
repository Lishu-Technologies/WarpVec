"""Pure-CPU & cross-device tests for WarpVec v2.2 persistence, REST micro-server, RAG store & plugin ABI."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from warpvec import WarpVecHTTPClient, WarpVecIndex, WarpVecStore, WarpVecVaultKey
from warpvec.backends import (
    BackendCapabilities,
    WarpVecBackend,
    get_backend,
    list_backends,
    register_backend,
    unregister_backend,
)
from warpvec.server import create_http_server


def test_index_save_and_load_exact_parity(tmp_path: Path):
    rng = np.random.default_rng(77)
    n_db, n_q, dim = 1024, 16, 256
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    gt = rng.choice(n_db, size=n_q, replace=False)
    queries = db[gt]

    key = WarpVecVaultKey.from_passphrase("persist-test-key-2026")
    idx = WarpVecIndex(dim=dim, vault=key, device="cpu", rotation_mode="rand_h128")
    idx.build(db)
    ids_before, scores_before, _ = idx.search(queries, top_k=5, rerank_bits=4, rerank_cand_k=64)

    save_dir = tmp_path / "saved_index"
    idx.save(save_dir)
    assert (save_dir / "manifest.json").exists()
    assert (save_dir / "index_tensors.pt").exists()

    reloaded = WarpVecIndex.load(save_dir, device="cpu", vault=key)
    ids_after, scores_after, _ = reloaded.search(queries, top_k=5, rerank_bits=4, rerank_cand_k=64)

    assert np.array_equal(ids_before, ids_after)
    assert np.allclose(scores_before, scores_after, atol=1e-5)
    assert float(np.mean(ids_after[:, 0] == gt)) == 1.0


def test_warpvec_store_rag_adapter_and_save_load(tmp_path: Path):
    rng = np.random.default_rng(101)
    dim = 128
    vocab_vecs = rng.standard_normal((8, dim)).astype(np.float32)
    vocab_vecs /= np.linalg.norm(vocab_vecs, axis=1, keepdims=True)
    docs = [f"document topic {i}" for i in range(8)]

    def fake_embed(texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            idx_num = int(t.split()[-1])
            out.append(vocab_vecs[idx_num])
        return np.stack(out, axis=0)

    store = WarpVecStore(dim=dim, embed_fn=fake_embed, passphrase="rag-tenant-key", device="cpu")
    store.add_texts(docs, metadatas=[{"topic": i} for i in range(8)], ids=[f"doc-{i}" for i in range(8)])

    hits = store.similarity_search("query topic 3", k=3, rerank_bits=4, rerank_cand_k=8)
    assert hits[0].id == "doc-3"
    assert hits[0].metadata["topic"] == 3

    save_dir = tmp_path / "rag_store"
    store.save_local(save_dir)
    store2 = WarpVecStore.load_local(save_dir, embed_fn=fake_embed, passphrase="rag-tenant-key", device="cpu")
    hits2 = store2.similarity_search("query topic 5", k=3, rerank_bits=4, rerank_cand_k=8)
    assert hits2[0].id == "doc-5"
    assert hits2[0].text == "document topic 5"


def test_http_rest_server_and_client_end_to_end(tmp_path: Path):
    srv = create_http_server("127.0.0.1", 0, data_dir=tmp_path / "srv_data", device="cpu")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = WarpVecHTTPClient(f"http://127.0.0.1:{port}")
        h = client.health()
        assert h["status"] == "ok"

        rng = np.random.default_rng(321)
        dim = 128
        vecs = rng.standard_normal((64, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        client.create_collection("kb_demo", dim=dim, passphrase="secret-a", center_cone=False)
        cols = client.list_collections()
        assert len(cols) == 1 and cols[0]["name"] == "kb_demo"

        client.upsert(
            "kb_demo",
            vecs.tolist(),
            ids=[f"item-{i}" for i in range(64)],
            texts=[f"chunk {i}" for i in range(64)],
            metadatas=[{"idx": i} for i in range(64)],
        )
        res = client.search("kb_demo", [vecs[11].tolist()], top_k=3, passphrase="secret-a")
        assert res["results"][0][0]["id"] == "item-11"

        # Save & reload via HTTP
        saved = client.save("kb_demo")
        assert "saved_to" in saved
        loaded = client.load("kb_demo", passphrase="secret-a")
        assert loaded["n_vecs"] == 64
        res2 = client.search("kb_demo", [vecs[7].tolist()], top_k=3, passphrase="secret-a")
        assert res2["results"][0][0]["id"] == "item-7"
    finally:
        srv.shutdown()
        srv.server_close()


class _DummyAvxBackend(WarpVecBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="dummy_avx512",
            vendor="TestCPU",
            device_type="cpu",
            supports_0lut_popc=True,
            is_commercial=True,
        )

    def is_available(self) -> bool:
        return True


def test_warpvec_backend_plugin_abi_and_cli(monkeypatch):
    try:
        register_backend("dummy_avx512", _DummyAvxBackend, priority=150, overwrite=True)
        assert get_backend().capabilities.name == "dummy_avx512"
        monkeypatch.setenv("WARPVEC_BACKEND", "cpu_ref")
        assert get_backend().capabilities.name == "cpu_ref"
        assert len(list_backends()) >= 4
    finally:
        unregister_backend("dummy_avx512")

    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-m", "warpvec.cli", "backends", "--json"],
        capture_output=True, text=True, check=True, env={**subprocess.os.environ, "PYTHONPATH": str(repo_root)},
    )
    data = json.loads(res.stdout)
    assert "active_backend" in data
    assert len(data["backends"]) >= 3


def test_unknown_backend_raises():
    with pytest.raises(KeyError):
        get_backend("unknown_backend_xyz")
