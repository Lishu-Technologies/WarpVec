<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
  <img src="docs/assets/logo_light.svg" width="340" alt="WarpVec">
</picture>

### 零训练 · 零码本 · 零查找表硬件位运算 RaBitQ 类 GPU 向量压缩引擎
### 单遍 Rand-Sign H_128 全维正交白化 · 原生支持 NVIDIA CUDA 与 AMD ROCm / 海光 HIP

[![CI](https://github.com/Lishu-Technologies/WarpVec/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishu-Technologies/WarpVec/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v2.2.0-10b981.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-AGPL_3.0_%2F_Commercial-2563eb.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173750.svg)](https://doi.org/10.5281/zenodo.25173750)
[![姊妹项目](https://img.shields.io/badge/生态联动-WarpBit_v0.7-0ea5e9.svg)](https://github.com/Lishu-Technologies/WarpBit)

[快速开始](#快速开始) · [HTTP REST 与平台集成](docs/INTEGRATIONS.md) · [v2.1 实测对比](#rtx-3060-12-gb-实机实测数据) · [密钥投影混淆边界](#密钥化正交投影-rag与安全边界) · [原始 JSON](results/README.md) · [English](README.md)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_v21_dark.png">
  <img src="docs/assets/hero_v21_light.png" width="100%" alt="WarpVec v2.1 RTX 3060 实测总览">
</picture>

| 100 万向量 L1 扫描 0.269 ms | 重尾检索召回 99.18% | 旋转吞吐提速 1.67× | 0 B 码本 / 0.0 s 训练 |
| :--- | :--- | :--- | :--- |
| 纯内核 3,721 QPS（端到端 1.18 ms） | 100K NN5@10（有效 1.020 b/d） | 71.8M vec/s（`Rand-Sign H_128`） | 百万向量 L1 仅占 61.04 MiB |

*WarpVec 属于 **RaBitQ**（Gao & Long, SIGMOD 2024）随机正交二值量化谱系，使用单遍 O(D log D) 密钥化 `Rand-Sign H_128` 蝶形变换替代稠密 O(D²) 矩阵，并实现单源 CUDA / AMD ROCm HIP `__popc` 零查找表扫描内核。上图全部数据由 [`docs/assets/make_figures.py`](docs/assets/make_figures.py) 直接读取 [`results/v2.1/bench_v21_rtx3060.json`](results/v2.1/bench_v21_rtx3060.json) 生成。*

---

## 快速开始

**环境要求**：Linux / WSL2，Python >= 3.10，PyTorch >= 2.5，NVIDIA CUDA（`nvcc`）或 AMD ROCm / 海光 DCU（`hipcc`）。内置纯 PyTorch CPU/GPU 参考实现，无显卡环境下亦可直接运行单测。

```bash
git clone https://github.com/Lishu-Technologies/WarpVec.git && cd WarpVec
pip install --no-build-isolation -e .

# 编译原生 GPU 动态库（CUDA 或 AMD ROCm / 海光 HIP）
bash csrc/build.sh
# bash csrc/build_hip.sh

# 启动零依赖 HTTP REST 向量服务（跨语言 / Dify / FastGPT / n8n 直接调用）
warpvec serve --host 0.0.0.0 --port 8090 --data-dir ./warpvec_data

# 运行全套 CPU + GPU 单测与 RTX 3060 实测脚本
pytest -v tests/
python examples/bench_v21_rtx3060.py
```

完整持久化（`save`/`load`）、HTTP REST 协议、RAG `WarpVecStore` 适配器、Docker 镜像及 `warpvec.backends` 硬件插件协议见 **[`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md)**。

---

## RTX 3060 12 GB 实机实测数据

全部原始数据归档于 [`results/v2.1/bench_v21_rtx3060.json`](results/v2.1/bench_v21_rtx3060.json)：

| 实测指标（单卡 RTX 3060 12 GB，CUDA 13.0） | v2.0 `F2-Chirp` | **v2.1 `Rand-Sign H_128`** | 提升幅度 |
| :--- | :---: | :---: | :---: |
| **128 维支撑数 / 最大矩阵元 `|R_ij|`** | 64 / 128（`0.3438`） | **128 / 128（`0.0884`）** | 全维极小极大均匀分散 |
| **纯旋转吞吐**（`200K × 512`，n=5 中位数） | 43.01M vec/s（4.65 ms） | **71.76M vec/s（2.79 ms）** | **提速 1.67×** |
| **100K 重尾离群分布 L1 1-Bit 召回**（NN5@10） | 46.95% | **60.78%** | **+13.83%**（零额外字节） |
| **100K 重尾 Top-256 4-Bit 精排**（`1.010 b/d`） | 96.60% | **98.87%** | **+2.27%** |
| **100K 重尾 Top-512 4-Bit 精排**（`1.020 b/d`） | 97.62% | **99.18%** | **+1.56%** |
| **100 万向量构索引耗时**（0 B 码本） | 0.133 s（7.51M/s） | **0.127 s（7.89M/s）** | 更快零训练入库 |
| **100 万向量纯内核扫描 / 端到端单查询延迟** | 0.267 ms / 1.175 ms | **0.269 ms（3,721 QPS）/ 1.180 ms** | 16/16 针全中，L1 占 61.04 MiB |
| **无密钥 256 次查询召回率** | 0.00% | **0.00%** | 租户投影隔离 |

*延迟口径说明*：`0.269 ms` 为 CUDA Event 测得的纯 GPU 100 万向量 `__popc` 扫描内核耗时；`1.180 ms` 为包含 PyTorch `torch.topk` 与主机拷贝的完整端到端 `index.search()` 耗时。

---

## 密钥化正交投影 RAG与安全边界

`Rand-Sign H_128(VaultKey)` 严格保内积（$\langle R_K q, R_K x \rangle = \langle q, x \rangle$），授权查询零额外延迟，无正确 384 字节密钥的探测召回坍塌至 **0.00%**。

> **安全边界声明**：确定性正交旋转保持库内向量两两之间的内积不变，因此 `WarpVecVaultKey` 属于**密钥化正交投影混淆与租户逻辑隔离**，**并非密码学意义上的 IND-CPA 加密**。如面临高敏感密态检索威胁模型，请配合传输/存储加密与访问控制使用（详见 [`SECURITY.md`](SECURITY.md)）。

---

## 开源与商业授权

- **开源核心（`AGPL-3.0-or-later`）**：单源 CUDA & AMD ROCm/HIP 零查找表 `__popc` 引擎、`Rand-Sign H_128` 与向后兼容 `F2-Chirp`、2/4-bit 渐进精排与纯 PyTorch CPU 参考实现。
- **商业企业版（[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)）**：去 AGPL 商业授权、十亿级（1B–10B）NVMe `io_uring` 分片检索、CPU AVX-512 与国产芯片原生后端（海光 / 昇腾 / 沐曦 / 天数 / 摩尔）、Milvus / Qdrant / pgvector 接入件。
- **联系方式**：[founder@lishudijun.com](mailto:founder@lishudijun.com) · 微信 `MG31t96` · 姊妹项目 [Lishu-Technologies/WarpBit](https://github.com/Lishu-Technologies/WarpBit)
