# Contributing to WarpVec 2.0

Thank you for your interest in contributing to **WarpVec 2.0**!

## Reporting Issues & Asking Questions

- **Bug reports & feature requests:** Please open an issue on [GitHub Issues](https://github.com/Lishu-Technologies/WarpVec/issues) with your GPU model, CUDA version (`nvcc --version`), PyTorch version, and a minimal reproduction script.
- **General discussions & benchmarks:** Share hardware benchmark results or architecture questions in [Lishu Discussions](https://github.com/Jugan65/lishu/discussions).
- **Security vulnerabilities:** Do **not** open a public issue. Please report confidentially to `security@lishudijun.com`.

## Development & Testing Workflow

1. Fork the repository and create a feature branch from `main`.
2. Build the native CUDA library:
   ```bash
   bash csrc/build.sh
   ```
3. Run the automated test suite and verify all tests pass:
   ```bash
   pytest -v tests/
   ```
4. Submit a clear Pull Request describing your motivation, implementation, and benchmark/test verification.

## License & Commercial Contributions

Community contributions to this repository are licensed under **GNU AGPL-3.0**. For enterprise commercial licensing inquiries, see [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) or contact `contact@lishudijun.com`.
