"""Zero-dependency HTTP REST Micro-Server & Client for WarpVec v2.2.

Exposes clean JSON endpoints over Python's stdlib `ThreadingHTTPServer` so any language
or workflow platform (Go, Java, Node.js, Python, Dify, FastGPT, n8n, curl) can build,
search, and persist WarpVec GPU/CPU vector collections over HTTP.

Endpoints:
  GET  /health
  GET  /v1/collections
  POST /v1/collections                    {"name", "dim", "passphrase"?, "rotation_mode"?, "center_cone"?}
  POST /v1/collections/{name}/upsert      {"vectors": [[...]], "ids"?: [...], "texts"?: [...], "metadatas"?: [...]}
  POST /v1/collections/{name}/search      {"vectors": [[...]], "top_k"?: 10, "rerank_bits"?: 4, "rerank_cand_k"?: 256, "passphrase"?: ...}
  POST /v1/collections/{name}/save        {}
  POST /v1/collections/{name}/load        {"passphrase"?: ...}
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from warpvec import __version__
from warpvec.backends import get_backend
from warpvec.integrations import WarpVecStore


class CollectionManager:
    """Thread-safe in-memory + disk-backed registry of `WarpVecStore` collections."""

    def __init__(self, data_dir: str | Path = "./warpvec_data", device: str = "auto"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self._lock = threading.RLock()
        self._stores: dict[str, WarpVecStore] = {}

    def _safe_name(self, name: str) -> str:
        clean = name.strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean:
            raise ValueError(f"Invalid collection name: {name!r}")
        return clean

    def list_collections(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for name, store in sorted(self._stores.items()):
                out.append({
                    "name": name,
                    "dim": store.index.orig_dim,
                    "padded_dim": store.index.dim,
                    "n_vecs": store.index.n_vecs,
                    "rotation_mode": store.index.rotation_mode,
                    "device": str(store.index.device),
                })
            return out

    def create_collection(
        self,
        name: str,
        dim: int,
        *,
        passphrase: str | None = None,
        rotation_mode: str = "rand_h128",
        center_cone: bool = True,
    ) -> dict[str, Any]:
        key = self._safe_name(name)
        with self._lock:
            store = WarpVecStore(
                dim=int(dim),
                passphrase=passphrase,
                device=self.device,
                rotation_mode=rotation_mode,
                center_cone=bool(center_cone),
            )
            self._stores[key] = store
            return {"name": key, "dim": store.index.orig_dim, "padded_dim": store.index.dim, "rotation_mode": rotation_mode}

    def upsert(
        self,
        name: str,
        vectors: list[list[float]],
        *,
        ids: list[str] | None = None,
        texts: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        key = self._safe_name(name)
        with self._lock:
            if key not in self._stores:
                raise KeyError(f"Collection '{key}' not found.")
            arr = np.asarray(vectors, dtype=np.float32)
            return self._stores[key].add_embeddings(arr, texts=texts, metadatas=metadatas, ids=ids)

    def search(
        self,
        name: str,
        vectors: list[list[float]],
        *,
        top_k: int = 10,
        rerank_bits: int = 4,
        rerank_cand_k: int = 256,
        passphrase: str | None = None,
    ) -> dict[str, Any]:
        key = self._safe_name(name)
        with self._lock:
            if key not in self._stores:
                raise KeyError(f"Collection '{key}' not found.")
            store = self._stores[key]
            q = np.asarray(vectors, dtype=np.float32)
            if q.ndim == 1:
                q = q[None, :]
            results = []
            for row in q:
                docs = store.similarity_search_by_vector(
                    row, k=int(top_k), rerank_bits=int(rerank_bits),
                    rerank_cand_k=int(rerank_cand_k), passphrase=passphrase,
                )
                results.append([
                    {"id": d.id, "score": round(d.score, 6), "text": d.text, "metadata": d.metadata}
                    for d in docs
                ])
            return {"collection": key, "results": results}

    def save(self, name: str) -> dict[str, Any]:
        key = self._safe_name(name)
        with self._lock:
            if key not in self._stores:
                raise KeyError(f"Collection '{key}' not found.")
            out = self._stores[key].save_local(self.data_dir / key)
            return {"collection": key, "saved_to": str(out)}

    def load(self, name: str, *, passphrase: str | None = None) -> dict[str, Any]:
        key = self._safe_name(name)
        with self._lock:
            target = self.data_dir / key
            if not target.is_dir():
                raise FileNotFoundError(f"No saved collection at {target}")
            store = WarpVecStore.load_local(target, passphrase=passphrase, device=self.device)
            self._stores[key] = store
            return {"collection": key, "n_vecs": store.index.n_vecs, "dim": store.index.orig_dim}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8090,
    *,
    data_dir: str | Path = "./warpvec_data",
    device: str = "auto",
) -> ThreadingHTTPServer:
    mgr = CollectionManager(data_dir=data_dir, device=device)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                be = get_backend()
                self._send_json(HTTPStatus.OK, {
                    "status": "ok",
                    "version": __version__,
                    "backend": be.capabilities.name,
                    "device": be.device_summary(),
                    "collections": len(mgr.list_collections()),
                })
                return
            if path == "/v1/collections":
                self._send_json(HTTPStatus.OK, {"collections": mgr.list_collections()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                body = self._read_json()
                if path == "/v1/collections":
                    res = mgr.create_collection(
                        name=body["name"],
                        dim=int(body["dim"]),
                        passphrase=body.get("passphrase"),
                        rotation_mode=body.get("rotation_mode", "rand_h128"),
                        center_cone=body.get("center_cone", True),
                    )
                    self._send_json(HTTPStatus.CREATED, res)
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "v1" and parts[1] == "collections":
                    col_name, action = parts[2], parts[3]
                    if action == "upsert":
                        res = mgr.upsert(
                            col_name,
                            body["vectors"],
                            ids=body.get("ids"),
                            texts=body.get("texts"),
                            metadatas=body.get("metadatas"),
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if action == "search":
                        res = mgr.search(
                            col_name,
                            body["vectors"],
                            top_k=int(body.get("top_k", 10)),
                            rerank_bits=int(body.get("rerank_bits", 4)),
                            rerank_cand_k=int(body.get("rerank_cand_k", 256)),
                            passphrase=body.get("passphrase"),
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if action == "save":
                        self._send_json(HTTPStatus.OK, mgr.save(col_name))
                        return
                    if action == "load":
                        self._send_json(HTTPStatus.OK, mgr.load(col_name, passphrase=body.get("passphrase")))
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {self.path}"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except (ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return ThreadingHTTPServer((host, int(port)), Handler)


class WarpVecHTTPClient:
    """Minimal zero-dependency Python client for `warpvec serve`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8090", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health")

    def list_collections(self) -> list[dict[str, Any]]:
        return self._req("GET", "/v1/collections")["collections"]

    def create_collection(self, name: str, dim: int, **kwargs) -> dict[str, Any]:
        return self._req("POST", "/v1/collections", {"name": name, "dim": dim, **kwargs})

    def upsert(self, name: str, vectors: list[list[float]], **kwargs) -> dict[str, Any]:
        return self._req("POST", f"/v1/collections/{name}/upsert", {"vectors": vectors, **kwargs})

    def search(self, name: str, vectors: list[list[float]], **kwargs) -> dict[str, Any]:
        return self._req("POST", f"/v1/collections/{name}/search", {"vectors": vectors, **kwargs})

    def save(self, name: str) -> dict[str, Any]:
        return self._req("POST", f"/v1/collections/{name}/save", {})

    def load(self, name: str, passphrase: str | None = None) -> dict[str, Any]:
        return self._req("POST", f"/v1/collections/{name}/load", {"passphrase": passphrase})
