# WarpVec v2.2 Developer & Platform Integrations Guide

This guide covers disk persistence (`save`/`load`), the zero-dependency HTTP REST micro-server (`warpvec serve`), RAG framework integration (`WarpVecStore`), Docker deployment, and the third-party hardware backend plugin ABI (`warpvec.backends`).

---

## 1. Zero-Dependency HTTP REST Server (Any Language / Dify / n8n / FastGPT)

```bash
# Start HTTP REST server on port 8090 (auto-uses GPU if available, else CPU fallback)
warpvec serve --host 0.0.0.0 --port 8090 --data-dir ./warpvec_data
```

### Example `curl` Flow
```bash
# 1. Health check
curl http://localhost:8090/health

# 2. Create a keyed collection (auto-pads any dim to multiple of 128)
curl -X POST http://localhost:8090/v1/collections \
  -H "Content-Type: application/json" \
  -d '{"name": "docs", "dim": 512, "passphrase": "tenant-key-A", "rotation_mode": "rand_h128"}'

# 3. Upsert vectors + text/metadata
curl -X POST http://localhost:8090/v1/collections/docs/upsert \
  -H "Content-Type: application/json" \
  -d '{"vectors": [[0.1, ...]], "ids": ["doc-1"], "texts": ["WarpVec v2.2"], "metadatas": [{"src": "kb"}]}'

# 4. Search (Top-K with 4-bit Max-Lloyd progressive rerank)
curl -X POST http://localhost:8090/v1/collections/docs/search \
  -H "Content-Type: application/json" \
  -d '{"vectors": [[0.1, ...]], "top_k": 5, "rerank_bits": 4, "passphrase": "tenant-key-A"}'

# 5. Persist to disk (reloads cleanly via POST /v1/collections/docs/load)
curl -X POST http://localhost:8090/v1/collections/docs/save -d '{}'
```

### Python HTTP Client
```python
from warpvec import WarpVecHTTPClient

client = WarpVecHTTPClient("http://localhost:8090")
print(client.health())
```

---

## 2. Drop-In RAG Store Adapter (`WarpVecStore`) & Disk Persistence

```python
import numpy as np
from warpvec import WarpVecStore

def my_embedder(texts: list[str]) -> np.ndarray:
    # Plug in OpenAI embeddings, BGE, Jina, or SentenceTransformers
    ...

store = WarpVecStore(dim=1024, embed_fn=my_embedder, passphrase="tenant-key-A")
store.add_texts(["doc A", "doc B"], metadatas=[{"source": "a"}, {"source": "b"}])
store.save_local("./my_warpvec_kb")

# Reload on GPU or CPU later (portable packed bit-planes)
reloaded = WarpVecStore.load_local("./my_warpvec_kb", embed_fn=my_embedder, passphrase="tenant-key-A")
hits = reloaded.similarity_search("query text", k=5)
```

---

## 3. Third-Party Hardware Backend Plugin ABI (`warpvec.backends`)

Hardware vendors and commercial extension packages (CPU AVX-512 `VPOPCNTDQ`, AMD ROCm/HIP, Hygon DCU, Huawei Ascend, MetaX, Iluvatar, Moore Threads) can register via standard Python entry points:

```toml
[project.entry-points."warpvec.backends"]
my_accelerator = "my_warpvec_plugin.backend:create_backend"
```

Verify discovery via `warpvec backends` or override with `WARPVEC_BACKEND=<name>`.
