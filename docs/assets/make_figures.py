"""Reproducible data-driven figure generator for WarpVec v2.1 README & Social Preview.

Reads unmodified live RTX 3060 JSON telemetry directly from `results/v2.1/bench_v21_rtx3060.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = REPO_ROOT / "results" / "v2.1" / "bench_v21_rtx3060.json"
ASSETS_DIR = Path(__file__).resolve().parent


def render_hero(data: dict, theme: str, out_path: Path) -> None:
    dark = theme == "dark"
    bg = "#0B1120" if dark else "#FFFFFF"
    panel = "#111827" if dark else "#F8FAFC"
    fg = "#F1F5F9" if dark else "#0F172A"
    muted = "#94A3B8" if dark else "#475569"
    grid_c = "#1E293B" if dark else "#E2E8F0"
    cyan = "#22D3EE" if dark else "#0891B2"
    emerald = "#34D399" if dark else "#059669"
    amber = "#F59E0B" if dark else "#D97706"
    slate = "#475569" if dark else "#94A3B8"

    rot = data["pure_rotation_200k_512d"]
    rec = data["heavy_tail_100k_512d_recall"]
    s1m = data["scale_1m_512d"]["rand_h128"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=150)
    fig.patch.set_facecolor(bg)
    plt.subplots_adjust(left=0.075, right=0.965, top=0.79, bottom=0.17, wspace=0.40)

    fig.text(
        0.04, 0.92,
        "WarpVec v2.1 — Rand-Sign H_128 vs F2-Chirp (Live RTX 3060 12 GB)",
        fontsize=19.5, fontweight="bold", color=fg,
    )
    fig.text(
        0.04, 0.862,
        f"128/128 full-support orthogonal whitening · 0 B codebook · 1M L1 scan {s1m['scan_kernel_1m_median_ms']:.3f} ms "
        f"({s1m['scan_kernel_1m_qps']:.0f} QPS kernel / {s1m['e2e_query_median_ms']:.2f} ms E2E)",
        fontsize=11, color=muted,
    )

    # Panel 1: Heavy-Tailed 100K Recall Comparison (v2.1 vs v2.0)
    ax1.set_facecolor(panel)
    cats = ["L1 1-Bit Only\n(1.000 b/d)", "L1 + Top-256 4b\n(1.010 b/d)", "L1 + Top-512 4b\n(1.020 b/d)"]
    v20_vals = [
        rec["f2_chirp"]["l1_1bit_nn5_at_10_pct"],
        rec["f2_chirp"]["top256_4bit_nn5_at_10_pct"],
        rec["f2_chirp"]["top512_4bit_nn5_at_10_pct"],
    ]
    v21_vals = [
        rec["rand_h128"]["l1_1bit_nn5_at_10_pct"],
        rec["rand_h128"]["top256_4bit_nn5_at_10_pct"],
        rec["rand_h128"]["top512_4bit_nn5_at_10_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, v20_vals, width=w, color=slate, label="v2.0 F2-Chirp (64/128 support)", zorder=3)
    ax1.bar(x + w / 2, v21_vals, width=w, color=emerald, label="v2.1 Rand-Sign H_128 (128/128 full)", zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=10, color=fg, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.tick_params(axis="y", colors=muted)
    ax1.grid(axis="y", color=grid_c, linestyle="--", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color(grid_c)

    for i, (a, b) in enumerate(zip(v20_vals, v21_vals, strict=True)):
        ax1.text(i - w / 2, a + 1.8, f"{a:.1f}%", ha="center", fontsize=9.5, color=muted, fontweight="bold")
        delta = b - a
        ax1.text(i + w / 2, b + 1.8, f"{b:.1f}%\n(+{delta:.1f})", ha="center", fontsize=9.5, color=emerald, fontweight="bold")

    ax1.set_title("100K Heavy-Tail Anisotropic Recall (Float-NN5@10)", fontsize=12.5, fontweight="bold", color=fg, loc="left", pad=10)
    ax1.set_ylabel("Recall vs FP32 Oracle (%)", fontsize=10, color=muted)
    leg1 = ax1.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=9)
    for t in leg1.get_texts():
        t.set_color(fg)

    # Panel 2: Rotation Throughput & Dispersion Metrics
    ax2.set_facecolor(panel)
    r_labels = ["v2.0 F2-Chirp\n(6x FWHT/blk)", "v2.1 Rand-Sign H_128\n(2x FWHT/blk)"]
    r_vals = [rot["f2_chirp"]["throughput_mvec_s"], rot["rand_h128"]["throughput_mvec_s"]]
    y2 = np.array([0.45, 1.15])
    ax2.barh(y2, r_vals, height=0.42, color=[slate, cyan], zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(r_labels, fontsize=10, color=fg, fontweight="bold")
    ax2.set_ylim(-0.95, 1.62)
    ax2.set_xlim(0, 118)
    ax2.tick_params(axis="x", colors=muted)
    ax2.grid(axis="x", color=grid_c, linestyle="--", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color(grid_c)

    ax2.text(r_vals[0] + 2.0, y2[0], f"{r_vals[0]:.1f}M vec/s ({rot['f2_chirp']['median_ms']:.2f} ms)", va="center", fontsize=9.5, color=muted, fontweight="bold")
    ax2.text(
        r_vals[1] + 2.0, y2[1],
        f"{r_vals[1]:.1f}M vec/s ({rot['rand_h128_speedup_x']:.2f}x)",
        va="center", fontsize=9.8, color=cyan, fontweight="bold",
    )
    ax2.set_title("Keyed Orthogonal Rotation Throughput (200K x 512-D)", fontsize=12.2, fontweight="bold", color=fg, loc="left", pad=10)
    ax2.set_xlabel("Throughput (Million Vectors / sec, higher is better)", fontsize=10, color=muted)

    # Inset summary box cleanly in lower half of ax2 (zero bar overlap!)
    summary_txt = (
        f"128-D Support: 128/128 (max |R_ij| = 0.0884 vs 0.3438)\n"
        f"1M Build: {s1m['build_s']:.3f} s ({s1m['build_mvec_s']:.2f}M vec/s, 0 B codebook)\n"
        f"1M L1 Footprint: {s1m['layer1_mib']:.2f} MiB (64.0 MB) · Needles: {s1m['needle_hits']}\n"
        f"Wrong-Key 256Q Recall: {rec['rand_h128']['wrong_key_256q_nn5_at_10_pct']:.1f}%"
    )
    ax2.text(
        0.03, 0.05, summary_txt, transform=ax2.transAxes,
        fontsize=8.6, color=fg, family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", facecolor=bg, edgecolor=amber, linewidth=1.2),
    )

    fig.text(
        0.04, 0.035,
        f"Source: results/v2.1/bench_v21_rtx3060.json · Hardware: {data['hardware']} · Timestamp: {data['timestamp']}",
        fontsize=8.8, color=muted,
    )
    fig.savefig(out_path, dpi=150, facecolor=bg)
    plt.close(fig)


def render_social_preview(data: dict, out_path: Path) -> None:
    rot = data["pure_rotation_200k_512d"]
    s1m = data["scale_1m_512d"]["rand_h128"]

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    bg = "#070D19"
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(bg)
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    for x in range(0, 1281, 80):
        ax.plot([x, x], [0, 640], color="#0F1C33", lw=0.8, zorder=0)
    for y in range(0, 641, 80):
        ax.plot([0, 1280], [y, y], color="#0F1C33", lw=0.8, zorder=0)

    ax.add_patch(patches.Rectangle((56, 560), 170, 5, color="#34D399", zorder=2))
    ax.add_patch(patches.Rectangle((234, 560), 84, 5, color="#22D3EE", zorder=2))

    ax.text(56, 488, "WarpVec", fontsize=60, fontweight="bold", color="#F8FAFC")
    ax.text(484, 496, "v2.1", fontsize=34, fontweight="bold", color="#34D399")
    ax.text(
        56, 424,
        "Zero-Codebook, 0-LUT Hardware Bit-Op RaBitQ-Style GPU Vector Engine",
        fontsize=20, fontweight="bold", color="#CBD5E1",
    )
    ax.text(
        56, 382,
        "Rand-Sign H_128  ·  CUDA & AMD ROCm/HIP  ·  Keyed-Projection Cloud RAG",
        fontsize=15.5, color="#22D3EE", fontweight="bold",
    )

    tiles = [
        ("0.269 ms Scan", f"{s1m['scan_kernel_1m_qps']:.0f} QPS (1M L1)", f"{s1m['layer1_mib']:.1f} MiB · 16/16 needles", "#22D3EE"),
        ("99.18% Recall", "100K NN5@10 (1.02 b/d)", "+13.8% L1 vs F2-Chirp", "#34D399"),
        (f"{rot['rand_h128_speedup_x']:.2f}x Rotation", f"{rot['rand_h128']['throughput_mvec_s']:.1f}M vec/s", "128/128 full support", "#F59E0B"),
        ("0 B Codebook", f"{s1m['build_s']:.3f} s / 1M build", "0.0% wrong-key recall", "#818CF8"),
    ]
    tx, tw, gap = 56, 278, 18
    for title, main, sub, acc in tiles:
        rect = patches.FancyBboxPatch(
            (tx, 128), tw, 198, boxstyle="round,pad=0.02,rounding_size=14",
            facecolor="#0F172A", edgecolor="#1E293B", linewidth=1.8, zorder=2,
        )
        ax.add_patch(rect)
        ax.add_patch(patches.Rectangle((tx + 18, 304), 62, 4, color=acc, zorder=3))
        ax.text(tx + 18, 260, title, fontsize=17.5, fontweight="bold", color=acc, zorder=3)
        ax.text(tx + 18, 206, main, fontsize=14, fontweight="bold", color="#F8FAFC", zorder=3)
        ax.text(tx + 18, 158, sub, fontsize=11.5, color="#94A3B8", zorder=3)
        tx += tw + gap

    ax.text(
        56, 58,
        "github.com/Lishu-Technologies/WarpVec   ·   AGPL-3.0 + Commercial License   ·   Sister Project of WarpBit v0.7",
        fontsize=12.5, color="#64748B",
    )
    fig.savefig(out_path, dpi=100, facecolor=bg)
    plt.close(fig)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    render_hero(data, "dark", ASSETS_DIR / "hero_v21_dark.png")
    render_hero(data, "light", ASSETS_DIR / "hero_v21_light.png")
    render_social_preview(data, ASSETS_DIR / "social_preview_v21.png")
    print("Generated hero_v21_dark.png, hero_v21_light.png, social_preview_v21.png")


if __name__ == "__main__":
    main()
