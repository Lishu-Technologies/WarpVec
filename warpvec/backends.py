"""WarpVec Hardware Backend Plugin Registry (`warpvec.backends`).

Allows external hardware vendors and commercial extension packages (e.g., CPU AVX-512
`VPOPCNTDQ`, AMD ROCm/HIP, Hygon DCU, Huawei Ascend, MetaX, Iluvatar, Moore Threads)
to register native vector-scan backends via Python entry points:

    [project.entry-points."warpvec.backends"]
    my_backend = "my_pkg.backend:create_backend"

Override selection via `WARPVEC_BACKEND=<name>` or `get_backend("<name>")`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from importlib.metadata import entry_points
import os
from typing import Callable

import torch

ENTRYPOINT_GROUP = "warpvec.backends"


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    vendor: str
    device_type: str
    supports_rand_h128: bool = True
    supports_0lut_popc: bool = False
    supports_progressive_rerank: bool = True
    is_commercial: bool = False
    version: str = "2.2.0"
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class WarpVecBackend(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return static capability metadata for this backend."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the target hardware/runtime is available locally."""

    def device_summary(self) -> str:
        return self.capabilities.device_type


class CudaBackend(WarpVecBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cuda",
            vendor="NVIDIA",
            device_type="cuda",
            supports_0lut_popc=True,
            notes="Open-source AGPL-3.0 native CUDA 0-LUT __popc kernels (`csrc/build.sh`)",
        )

    def is_available(self) -> bool:
        return torch.cuda.is_available() and getattr(torch.version, "hip", None) is None

    def device_summary(self) -> str:
        if not self.is_available():
            return "unavailable"
        cc = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return f"{torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}, {mem:.2f} GiB)"


class RocmHipBackend(WarpVecBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="rocm_hip",
            vendor="AMD / Hygon DCU",
            device_type="cuda",
            supports_0lut_popc=True,
            notes="Open-source AGPL-3.0 single-source HIP 0-LUT __popc kernels (`csrc/build_hip.sh`)",
        )

    def is_available(self) -> bool:
        return torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None

    def device_summary(self) -> str:
        if not self.is_available():
            return "unavailable"
        props = torch.cuda.get_device_properties(0)
        gcn = getattr(props, "gcnArchName", "gfx")
        mem = props.total_memory / (1024 ** 3)
        return f"{torch.cuda.get_device_name(0)} ({gcn}, {mem:.2f} GiB, HIP {torch.version.hip})"


class CpuReferenceBackend(WarpVecBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cpu_ref",
            vendor="Generic CPU",
            device_type="cpu",
            supports_0lut_popc=False,
            notes="Built-in pure-PyTorch CPU reference engine (zero external binaries required)",
        )

    def is_available(self) -> bool:
        return True

    def device_summary(self) -> str:
        return f"CPU ({os.cpu_count() or 1} logical cores, PyTorch {torch.__version__})"


BackendFactory = Callable[[], WarpVecBackend]
_REGISTRY: dict[str, tuple[int, BackendFactory]] = {}
_ENTRYPOINTS_LOADED = False


def register_backend(name: str, factory: BackendFactory, *, priority: int = 50, overwrite: bool = False) -> None:
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name must be non-empty.")
    if key in _REGISTRY and not overwrite:
        raise ValueError(f"Backend '{key}' already registered (pass overwrite=True to replace).")
    _REGISTRY[key] = (int(priority), factory)


def unregister_backend(name: str) -> None:
    _REGISTRY.pop(name.strip().lower(), None)


def _register_builtins() -> None:
    if "cuda" not in _REGISTRY:
        register_backend("cuda", CudaBackend, priority=100, overwrite=True)
    if "rocm_hip" not in _REGISTRY:
        register_backend("rocm_hip", RocmHipBackend, priority=95, overwrite=True)
    if "cpu_ref" not in _REGISTRY:
        register_backend("cpu_ref", CpuReferenceBackend, priority=10, overwrite=True)


def discover_entrypoint_backends(force: bool = False) -> list[str]:
    global _ENTRYPOINTS_LOADED
    _register_builtins()
    if _ENTRYPOINTS_LOADED and not force:
        return []
    loaded: list[str] = []
    try:
        eps = entry_points(group=ENTRYPOINT_GROUP)
    except TypeError:
        eps = entry_points().get(ENTRYPOINT_GROUP, [])
    for ep in eps:
        try:
            obj = ep.load()
            factory = obj if callable(obj) else (lambda o=obj: o)
            register_backend(ep.name, factory, priority=120, overwrite=True)
            loaded.append(ep.name)
        except Exception:
            continue
    _ENTRYPOINTS_LOADED = True
    return loaded


def list_backends() -> list[dict]:
    discover_entrypoint_backends()
    rows: list[dict] = []
    for name, (prio, factory) in sorted(_REGISTRY.items(), key=lambda kv: (-kv[1][0], kv[0])):
        try:
            be = factory()
            avail = bool(be.is_available())
            cap = be.capabilities.to_dict()
            summary = be.device_summary()
        except Exception as exc:
            avail = False
            cap = {"name": name, "vendor": "unknown", "device_type": "unknown", "notes": f"init error: {exc}"}
            summary = f"error: {exc}"
        rows.append({"name": name, "priority": prio, "available": avail, "device": summary, "capabilities": cap})
    return rows


def get_backend(preferred: str | None = None) -> WarpVecBackend:
    discover_entrypoint_backends()
    choice = (preferred or os.environ.get("WARPVEC_BACKEND", "")).strip().lower()
    if choice:
        if choice not in _REGISTRY:
            raise KeyError(f"Unknown WarpVec backend '{choice}'. Available: {sorted(_REGISTRY.keys())}")
        return _REGISTRY[choice][1]()

    for _, (_, factory) in sorted(_REGISTRY.items(), key=lambda kv: (-kv[1][0], kv[0])):
        be = factory()
        if be.is_available():
            return be
    return CpuReferenceBackend()
