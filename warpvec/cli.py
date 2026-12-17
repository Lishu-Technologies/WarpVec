"""Command-line interface for WarpVec v2.2 (`serve`, `doctor`, `backends`, `build`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from warpvec import __version__
from warpvec.backends import get_backend, list_backends
from warpvec.engine import _get_lib
from warpvec.server import create_http_server


def cmd_doctor(_args: argparse.Namespace) -> int:
    import torch

    be = get_backend()
    print(f"WarpVec version : {__version__}")
    print(f"Active backend  : {be.capabilities.name} ({be.device_summary()})")
    print(f"Python          : {sys.version.split()[0]}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"GPU available   : {torch.cuda.is_available()}")
    lib = _get_lib(required=False)
    print(f"Native 0-LUT .so: {'LOADED' if lib is not None else 'NOT BUILT (pure-PyTorch fallback active; run `warpvec build`)'}")
    return 0


def cmd_backends(args: argparse.Namespace) -> int:
    rows = list_backends()
    active = get_backend().capabilities.name
    if args.json:
        print(json.dumps({"active_backend": active, "backends": rows}, indent=2))
        return 0
    print(f"Active WarpVec backend : {active}")
    print(f"{'NAME':<14} {'PRIO':>4} {'AVAIL':<6} {'VENDOR':<18} {'DEVICE'}")
    print("-" * 80)
    for r in rows:
        mark = "*" if r["name"] == active else " "
        print(f"{mark}{r['name']:<13} {r['priority']:>4} {str(r['available']):<6} {r['capabilities'].get('vendor', ''):<18} {r['device']}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    is_hip = False
    try:
        import torch
        is_hip = getattr(torch.version, "hip", None) is not None
    except Exception:
        pass
    script = repo_root / "csrc" / ("build_hip.sh" if is_hip else "build.sh")
    if not script.exists():
        print(f"ERROR: build script not found at {script}", file=sys.stderr)
        return 1
    env = os.environ.copy()
    if args.arch:
        env["ROCM_ARCH" if is_hip else "CUDA_ARCH"] = args.arch
    return subprocess.call(["bash", str(script)], env=env)


def cmd_serve(args: argparse.Namespace) -> int:
    srv = create_http_server(args.host, args.port, data_dir=args.data_dir, device=args.device)
    print(
        f"[WarpVec v{__version__}] HTTP REST server listening on http://{args.host}:{args.port} "
        f"(data_dir={args.data_dir}, device={args.device})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[WarpVec] Shutting down cleanly.")
    finally:
        srv.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="warpvec", description="WarpVec v2.2 GPU Vector Compression Engine CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPU, backend, PyTorch, and compiled 0-LUT kernel status")
    p_doc.set_defaults(func=cmd_doctor)

    p_be = sub.add_parser("backends", help="List built-in and third-party backends (`warpvec.backends` plugins)")
    p_be.add_argument("--json", action="store_true")
    p_be.set_defaults(func=cmd_backends)

    p_bld = sub.add_parser("build", help="Compile native CUDA (`build.sh`) or AMD ROCm/Hygon HIP (`build_hip.sh`) library")
    p_bld.add_argument("--arch", default="", help="Optional arch override (e.g. sm_86, gfx1100, gfx936)")
    p_bld.set_defaults(func=cmd_build)

    p_srv = sub.add_parser("serve", help="Start zero-dependency HTTP REST vector server for any language / RAG platform")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8090)
    p_srv.add_argument("--data-dir", default="./warpvec_data")
    p_srv.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_srv.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
