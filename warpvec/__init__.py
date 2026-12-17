"""WarpVec v2.2 Open Core — Zero-Codebook, 0-LUT Hardware Bit-Op RaBitQ-Style GPU Vector Engine."""

__version__ = "2.2.0"

from warpvec import backends
from warpvec.engine import WarpVecIndex, WarpVecVaultKey
from warpvec.integrations import RetrievedDocument, WarpVecStore
from warpvec.server import WarpVecHTTPClient

__all__ = [
    "RetrievedDocument",
    "WarpVecHTTPClient",
    "WarpVecIndex",
    "WarpVecStore",
    "WarpVecVaultKey",
    "__version__",
    "backends",
]
