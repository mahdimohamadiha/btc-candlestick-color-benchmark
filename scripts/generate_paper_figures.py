#!/usr/bin/env python3
"""
Generate all publication-grade vector PDF figures for:
"A Data-Driven Approach for Candlestick Color Prediction"

Generates:
  - figures/fig1_pipeline.pdf            : 4-stage leakage-free benchmark pipeline
  - figures/fig2_candlesticks.pdf        : Bullish vs. Bearish candlestick anatomy
  - figures/fig4_correlation_matrix.pdf  : Hierarchically clustered lower-triangle 28x28 correlation matrix
  - figures/fig5_dl_architectures.pdf    : Unified 3-panel DL architectures (Hybrid LSTM-CNN, Transformer, TCN)
  - figures/fig6_ml_dl_heatmap.pdf       : 8 datasets x 11 models Balanced Accuracy heatmap
  - figures/fig7_loss_ablation.pdf       : Cost-sensitive loss ablation (BCE, Weighted BCE, Focal 1.5/2.0)
  - figures/fig8_top_models_ci.pdf       : Best ML & DL models per dataset with 95% Wilson CIs vs. Baselines

All numeric plots are strictly parsed from the verified Kaggle benchmark bundle
and the frozen causal dataset_EFS2.csv.
"""

import io
import os
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

NAVY_CMAP = LinearSegmentedColormap.from_list(
    'paper_navy', ['#F8FAFC', '#E0EEFA', '#93C5FD', '#2563EB', '#1B365D']
)
TEAL_NAVY_CMAP = LinearSegmentedColormap.from_list(
    'paper_teal_navy', ['#F8FAFC', '#E2F1F5', '#7CC4D8', '#1F6F9F', '#1B365D']
)
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/working_dir/c_627376256206f3a8")
BUNDLE_PATH = ROOT / "user_uploaded_files/ttl=63d/user_uploaded/btc_benchmark_bundle.txt"
EFS2_CSV = ROOT / "artifacts/file_generation/ttl=63d/intermediate/btc_color_overhaul/data/processed/dataset_EFS2.csv"
ORIG_FIG3 = ROOT / "artifacts/file_generation/ttl=63d/intermediate/latex_build/v20_imgs/image3.png"
OUT_DIR = ROOT / "artifacts/file_generation/ttl=63d/intermediate/latex_paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global Publication Styling (Times-compatible serif typography)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe academic palette
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER_GRAY = "#CBD5E1"
GREEN_BULL = "#15803D"
RED_BEAR = "#B91C1C"

# ---------------------------------------------------------------------------
# Parse Benchmark Bundle
# ---------------------------------------------------------------------------
def extract_section_df(bundle_text: str, header_substring: str) -> pd.DataFrame:
    lines = bundle_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if header_substring in line:
            start = i + 2  # skip closing === line
            break
    if start is None:
        raise ValueError(f"Section not found: {header_substring}")
    buf = []
    for line in lines[start:]:
        if line.startswith("===="):
            break
        if line.strip():
            buf.append(line)
    return pd.read_csv(io.StringIO("\n".join(buf)))

def parse_mean_std(val: str):
    m = re.match(r"\s*([+-]?\d+\.\d+)\s*±\s*([+-]?\d+\.\d+)", str(val))
    if not m:
        return np.nan, np.nan
    return float(m.group(1)), float(m.group(2))

bundle_txt = BUNDLE_PATH.read_text(encoding="utf-8")
df_ml = extract_section_df(bundle_txt, "TABLE A: ML WALK-FORWARD")
df_dl = extract_section_df(bundle_txt, "TABLE B: DL WALK-FORWARD")
df_loss = extract_section_df(bundle_txt, "TABLE C: DL LOSS ABLATION")
df_wilson = extract_section_df(bundle_txt, "TABLE D1: WILSON 95% CIs")
df_base = extract_section_df(bundle_txt, "BASELINES SUMMARY")

# Copy original Fig 3 untouched
# Fig 3 is now generated as a clean vector PDF directly from dataset_EFS2.csv

# ---------------------------------------------------------------------------
# FIGURE 1: 4-Stage Leakage-Free Benchmark Pipeline
# ---------------------------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    stages = [
        ("Stage 1: Data & Target",
         "Bitcoin-Color 4200 (V1)\nDaily OHLCV (2012–2023)\n4,177 clean causal days\nTarget: $y_t = \\mathbb{I}(C_{t+1} < O_{t+1})$\n46.06% Red / 53.94% Green",
         "#EFF6FF", BLUE),
        ("Stage 2: Causal Features",
         "28 strictly causal features ($\\leq t$)\nOHLCV + Ichimoku + Streaks\n8 Frozen Feature Sets:\nBFS (5), EFS1 (10), EFS2 (28)\nFSS1–FSS5 (1–16 features)",
         "#F0FDFA", TEAL),
        ("Stage 3: Leakage-Free Splits",
         "Chronological 70/15/15 &\n5-Fold Walk-Forward CV\n($n_{\\mathrm{eval}} = 2,298$ test days)\nFold-internal StandardScaler\nNo SVMSMOTE / No PCA",
         "#FFFBEB", AMBER),
        ("Stage 4: Cost-Sensitive Eval",
         "6 ML + 5 PyTorch DL models\nClass weights & Loss ablation\n(BCE, Weighted BCE, Focal)\nWilson 95% CI, McNemar,\nHolm–Bonferroni & Sanity Checks",
         "#FEF2F2", CRIMSON),
    ]

    w, h = 2.28, 2.35
    xs = [0.18, 2.80, 5.42, 8.04]
    y0 = 0.35

    for idx, (title, body, bg, accent) in enumerate(stages):
        x = xs[idx]
        # Main card
        card = FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                              facecolor=bg, edgecolor=accent, linewidth=1.4)
        ax.add_patch(card)
        # Header banner
        hdr = FancyBboxPatch((x, y0 + h - 0.44), w, 0.44, boxstyle="round,pad=0.04,rounding_size=0.10",
                             facecolor=accent, edgecolor=accent, linewidth=1.0)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y0 + h - 0.22, title, ha="center", va="center",
                color="white", fontsize=8.6, fontweight="bold")
        ax.text(x + w / 2, y0 + (h - 0.44) / 2 - 0.02, body, ha="center", va="center",
                color="#1E293B", fontsize=7.6, linespacing=1.45)

        if idx < 3:
            arrow = FancyArrowPatch((x + w + 0.07, y0 + h / 2),
                                    (xs[idx + 1] - 0.07, y0 + h / 2),
                                    arrowstyle="-|>,head_length=6,head_width=3.8",
                                    color=NAVY, linewidth=1.5)
            ax.add_patch(arrow)

    # Bottom causality verification bar
    bar = FancyBboxPatch((0.18, 0.02), 10.14, 0.23, boxstyle="round,pad=0.02,rounding_size=0.05",
                         facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.8)
    ax.add_patch(bar)
    ax.text(5.25, 0.135,
            "Verified Zero Look-Ahead Leakage: Future-perturbation invariance test max |Δx| = 0.0000  |  Shuffled-label & reverse-time sanity checks passed",
            ha="center", va="center", fontsize=7.5, color=NAVY, style="italic")

    fig.savefig(OUT_DIR / "fig1_pipeline.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 2: Redesigned Bullish vs. Bearish Candlesticks
# ---------------------------------------------------------------------------
def make_fig2():
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Bullish candle (left)
    bx = 2.6
    # Upper & lower wicks
    ax.plot([bx, bx], [0.8, 4.4], color=GREEN_BULL, linewidth=2.0, zorder=1)
    # Body
    rect_b = patches.Rectangle((bx - 0.55, 1.6), 1.1, 2.0, facecolor="#22C55E",
                               edgecolor=GREEN_BULL, linewidth=1.6, zorder=2)
    ax.add_patch(rect_b)
    ax.text(bx, 4.80, "(a)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=NAVY)

    # Annotations for Bullish
    ann_style = dict(arrowstyle="-", color="#475569", lw=0.9, ls="--")
    ax.annotate("High ($H_t$)", xy=(bx + 0.06, 4.4), xytext=(bx + 1.15, 4.4),
                va="center", fontsize=8.3, arrowprops=ann_style)
    ax.annotate("Close ($C_t$)", xy=(bx + 0.56, 3.6), xytext=(bx + 1.15, 3.6),
                va="center", fontsize=8.3, fontweight="bold", color=GREEN_BULL, arrowprops=ann_style)
    ax.annotate("Real Body\n($C_t > O_t$)", xy=(bx - 0.56, 2.6), xytext=(0.25, 2.6),
                va="center", ha="left", fontsize=8.1, color="#1E293B", arrowprops=ann_style)
    ax.annotate("Open ($O_t$)", xy=(bx + 0.56, 1.6), xytext=(bx + 1.15, 1.6),
                va="center", fontsize=8.3, arrowprops=ann_style)
    ax.annotate("Low ($L_t$)", xy=(bx + 0.06, 0.8), xytext=(bx + 1.15, 0.8),
                va="center", fontsize=8.3, arrowprops=ann_style)
    ax.annotate("Upper Shadow", xy=(bx - 0.05, 4.0), xytext=(0.25, 4.0),
                va="center", ha="left", fontsize=7.9, color=SLATE, arrowprops=ann_style)
    ax.annotate("Lower Shadow", xy=(bx - 0.05, 1.2), xytext=(0.25, 1.2),
                va="center", ha="left", fontsize=7.9, color=SLATE, arrowprops=ann_style)

    # Divider
    ax.plot([5.05, 5.05], [0.45, 4.95], color="#CBD5E1", linewidth=0.9, linestyle=":")

    # Bearish candle (right)
    rx = 7.2
    ax.plot([rx, rx], [0.8, 4.4], color=RED_BEAR, linewidth=2.0, zorder=1)
    rect_r = patches.Rectangle((rx - 0.55, 1.6), 1.1, 2.0, facecolor="#EF4444",
                               edgecolor=RED_BEAR, linewidth=1.6, zorder=2)
    ax.add_patch(rect_r)
    ax.text(rx, 4.80, "(b)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=NAVY)

    ax.annotate("High ($H_t$)", xy=(rx + 0.06, 4.4), xytext=(rx + 1.15, 4.4),
                va="center", fontsize=8.3, arrowprops=ann_style)
    ax.annotate("Open ($O_t$)", xy=(rx + 0.56, 3.6), xytext=(rx + 1.15, 3.6),
                va="center", fontsize=8.3, arrowprops=ann_style)
    ax.annotate("Real Body\n($C_t < O_t$)", xy=(rx - 0.56, 2.6), xytext=(5.25, 2.6),
                va="center", ha="left", fontsize=8.1, color="#1E293B", arrowprops=ann_style)
    ax.annotate("Close ($C_t$)", xy=(rx + 0.56, 1.6), xytext=(rx + 1.15, 1.6),
                va="center", fontsize=8.3, fontweight="bold", color=RED_BEAR, arrowprops=ann_style)
    ax.annotate("Low ($L_t$)", xy=(rx + 0.06, 0.8), xytext=(rx + 1.15, 0.8),
                va="center", fontsize=8.3, arrowprops=ann_style)

    fig.savefig(OUT_DIR / "fig2_candlesticks.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 3: Vector Ichimoku Cloud Chart on Real Bitcoin Daily Data (EFS2)
# ---------------------------------------------------------------------------
def make_fig3():
    import matplotlib.dates as mdates
    df = pd.read_csv(EFS2_CSV)
    df["dt"] = pd.to_datetime(df["timestamp"])
    sub = df[(df["dt"] >= "2022-04-01") & (df["dt"] <= "2022-07-10")].copy().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    dates_num = mdates.date2num(sub["dt"])
    w = 0.62

    # Candlesticks
    for i, r in sub.iterrows():
        x = dates_num[i]
        o, h, l, c = r["Open"], r["High"], r["Low"], r["Close"]
        bull = c >= o
        col = "#16A34A" if bull else "#DC2626"
        ax.plot([x, x], [l, h], color=col, linewidth=0.85, zorder=2)
        body_lo = min(o, c)
        body_h = max(abs(c - o), 120.0)
        ax.add_patch(patches.Rectangle((x - w / 2, body_lo), w, body_h,
                                       facecolor=col, edgecolor=col, linewidth=0.5, alpha=0.88, zorder=3))

    # Ichimoku Cloud (Kumo) shading
    span_a = sub["Senkou Span A"].values
    span_b = sub["Senkou Span B"].values
    ax.fill_between(dates_num, span_a, span_b, where=(span_a >= span_b),
                    interpolate=True, color="#22C55E", alpha=0.16, zorder=1)
    ax.fill_between(dates_num, span_a, span_b, where=(span_a < span_b),
                    interpolate=True, color="#EF4444", alpha=0.16, zorder=1)

    # 5 Ichimoku Lines
    ax.plot(dates_num, sub["Tenkansen"], color="#2563EB", linewidth=1.35, label="Tenkan-sen (Conversion, 9d)", zorder=4)
    ax.plot(dates_num, sub["Kijun-sen"], color="#B91C1C", linewidth=1.35, label="Kijun-sen (Base, 26d)", zorder=4)
    ax.plot(dates_num, span_a, color="#15803D", linewidth=1.0, linestyle="--", label="Senkou Span A (Leading A)", zorder=4)
    ax.plot(dates_num, span_b, color="#DC2626", linewidth=1.0, linestyle="--", label="Senkou Span B (Leading B)", zorder=4)
    ax.plot(dates_num, sub["Chikou Span"], color="#7C3AED", linewidth=1.1, alpha=0.85, label="Chikou Span (Lagging, 26d)", zorder=4)

    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_ylabel("Bitcoin Price (USD)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_xlabel("Date (2022)", fontsize=9.0, fontweight="bold", color=NAVY)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=1, frameon=True, facecolor="white", edgecolor="#CBD5E1",
              fontsize=8.0, framealpha=0.96)
    fig.savefig(OUT_DIR / "fig3_ichimoku.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 4: 2-Panel Feature-Family Correlation & Top-12 Target Correlations
# ---------------------------------------------------------------------------
def make_fig4():
    df = pd.read_csv(EFS2_CSV)
    families = [
        ("Basic\nOHLCV (5)", ["Close", "Open", "High", "Low", "Vol."]),
        ("Body &\nStreaks (6)", ["Change", "MA-Change (3)", "NSR", "NSG", "MA-NSR (3)", "MA-NSG (3)"]),
        ("Ichimoku\nLines (5)", ["Tenkansen", "Kijun-sen", "Chikou Span", "Senkou Span A", "Senkou Span B"]),
        ("Cloud\nPolarity (4)", ["CC0", "CC-26", "CC+26", "CC3"]),
        ("Color\nLookback (8)", [
            "Lookback (Candle Color,-4)", "Lookback (Candle Color,-3)",
            "Lookback (Candle Color,-2)", "Lookback (Candle Color,0)",
            "MA3(Lookback (Candle Color,0))", "MA5(Lookback (Candle Color,0))",
            "MA7(Lookback (Candle Color,0))", "MA14(Lookback (Candle Color,0))"
        ]),
    ]
    all_feats = [f for _, cols in families for f in cols]
    corr_full = df[all_feats].corr().abs()

    # 5x5 family-level mean |r| block matrix (excluding diagonal self-1s for within-family)
    nf = len(families)
    block = np.zeros((nf, nf))
    for i in range(nf):
        cols_i = families[i][1]
        for j in range(nf):
            cols_j = families[j][1]
            sub_m = corr_full.loc[cols_i, cols_j].values
            if i == j:
                off = sub_m[~np.eye(len(cols_i), dtype=bool)]
                block[i, j] = float(np.mean(off)) if len(off) > 0 else 1.0
            else:
                block[i, j] = float(np.mean(sub_m))

    # Top-12 individual features by |r| with next-day target y
    short_names = {
        "Close": "Close", "Open": "Open", "High": "High", "Low": "Low", "Vol.": "Volume",
        "Change": "Change", "MA-Change (3)": "MA3(Change)", "NSR": "NSR", "NSG": "NSG",
        "MA-NSR (3)": "MA3(NSR)", "MA-NSG (3)": "MA3(NSG)",
        "Tenkansen": "Tenkan-sen", "Kijun-sen": "Kijun-sen", "Chikou Span": "Chikou Span",
        "Senkou Span A": "Senkou Span A", "Senkou Span B": "Senkou Span B",
        "CC0": "CC0", "CC-26": "CC-26", "CC+26": "CC+26", "CC3": "CC3",
        "Lookback (Candle Color,-4)": "Color(t-4)", "Lookback (Candle Color,-3)": "Color(t-3)",
        "Lookback (Candle Color,-2)": "Color(t-2)", "Lookback (Candle Color,0)": "Color(t)",
        "MA3(Lookback (Candle Color,0))": "MA3(Color)", "MA5(Lookback (Candle Color,0))": "MA5(Color)",
        "MA7(Lookback (Candle Color,0))": "MA7(Color)", "MA14(Lookback (Candle Color,0))": "MA14(Color)",
    }
    target_corrs = df[all_feats].apply(lambda s: s.corr(df["y"]))
    top12_cols = target_corrs.abs().sort_values(ascending=False).head(12).index.tolist()[::-1]
    top12_vals = [float(target_corrs[c]) for c in top12_cols]
    top12_lbls = [short_names[c] for c in top12_cols]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0),
                                   gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.42})

    # Panel (a): 5x5 family block heatmap
    im = ax1.imshow(block, cmap=NAVY_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    fam_labels_y = [lbl for lbl, _ in families]
    fam_labels_x = ["Basic\nOHLCV", "Body &\nStreaks", "Ichimoku\nLines", "Cloud\nPolarity", "Color\nLookback"]
    ax1.set_xticks(range(nf))
    ax1.set_yticks(range(nf))
    ax1.set_xticklabels(fam_labels_x, fontsize=7.6, rotation=0, ha="center")
    ax1.set_yticklabels(fam_labels_y, fontsize=7.9)
    ax1.set_title("(a)", fontsize=10.5, fontweight="bold", pad=10, color=NAVY)
    for i in range(nf):
        for j in range(nf):
            v = block[i, j]
            tc = "white" if v > 0.58 else "#0F172A"
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center",
                     fontsize=8.8, fontweight="bold" if (i == j or v >= 0.70) else "normal", color=tc)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.6)

    # Panel (b): Top-12 feature correlations with next-day target y_t
    y_pos = np.arange(len(top12_cols))
    colors = [CRIMSON if v >= 0 else BLUE for v in top12_vals]
    ax2.barh(y_pos, top12_vals, color=colors, height=0.66, alpha=0.88)
    ax2.axvline(0.0, color="#334155", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top12_lbls, fontsize=8.3)
    ax2.set_xlim(-0.098, 0.098)
    ax2.set_title("(b)", fontsize=10.5, fontweight="bold", pad=10, color=NAVY)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for idx, v in enumerate(top12_vals):
        ha = "left" if v >= 0 else "right"
        dx = 0.003 if v >= 0 else -0.003
        ax2.text(v + dx, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=7.6,
                 fontweight="bold" if abs(v) >= 0.08 else "normal", color="#0F172A")

    fig.savefig(OUT_DIR / "fig4_correlation_matrix.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 5: Unified 3-Panel Deep Learning Architectures
# ---------------------------------------------------------------------------
def make_fig5():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.15), gridspec_kw={"wspace": 0.12})
    BORDER_COL = "#2C5282"  # Unified cool steel-navy border across all three panels

    def draw_stack(ax, label_abc, blocks):
        n = len(blocks)
        bh = 0.64
        pad_box = 0.02
        step = 1.16
        top_y = (n - 1) * step + bh / 2 + 0.10
        title_y = top_y + bh / 2 + 0.44
        ax.set_xlim(0.05, 3.15)
        ax.set_ylim(0.0, title_y + 0.22)
        ax.axis("off")
        ax.text(1.6, title_y, label_abc, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=NAVY)
        for i, (label, sub, col) in enumerate(blocks):
            yc = top_y - i * step
            box = FancyBboxPatch((0.20, yc - bh / 2), 2.80, bh,
                                 boxstyle=f"round,pad={pad_box},rounding_size=0.08",
                                 facecolor=col, edgecolor=BORDER_COL, linewidth=1.05, zorder=2)
            ax.add_patch(box)
            ax.text(1.6, yc + (0.12 if sub else 0.0), label,
                    ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=3)
            if sub:
                ax.text(1.6, yc - 0.14, sub, ha="center", va="center",
                        fontsize=6.9, color="#334155", zorder=3)
            if i < n - 1:
                y_next = top_y - (i + 1) * step
                y_start = yc - bh / 2 - pad_box
                y_end = y_next + bh / 2 + pad_box
                arr = FancyArrowPatch((1.6, y_start), (1.6, y_end),
                                      arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                      shrinkA=0, shrinkB=0,
                                      color="#334155", linewidth=1.35, zorder=4)
                ax.add_patch(arr)

    draw_stack(axes[0], "(a)", [
        ("Input Sequence", "$(B, L{=}30, F)$", "#F1F5F9"),
        ("1D Conv + BatchNorm + ReLU", "64 filters, kernel $k{=}3$, Dropout 0.2", "#DBEAFE"),
        ("MaxPool1D", "stride $2 \\rightarrow (B, 15, 64)$", "#E0F2FE"),
        ("2-Layer LSTM", "hidden $= 64$, Dropout $0.2$", "#CCFBF1"),
        ("Last-Step Hidden State", "$(B, 64)$", "#FEF3C7"),
        ("Linear Classifier", "$(64 \\rightarrow 1)$ logit + Weighted BCE", "#FEE2E2"),
    ])

    draw_stack(axes[1], "(b)", [
        ("Input Sequence", "$(B, L{=}30, F)$", "#F1F5F9"),
        ("Linear Projection + Pos. Enc.", "$F \\rightarrow d_{\\mathrm{model}}{=}64$", "#DBEAFE"),
        ("2× Transformer Encoder", "4 heads, FFN $128$, Dropout $0.2$", "#CCFBF1"),
        ("Global Average Pooling", "mean over $L{=}30 \\rightarrow (B, 64)$", "#E0F2FE"),
        ("LayerNorm + Dropout", "regularization $p{=}0.2$", "#FEF3C7"),
        ("Linear Classifier", "$(64 \\rightarrow 1)$ logit + Loss Ablation", "#FEE2E2"),
    ])

    draw_stack(axes[2], "(c)", [
        ("Input Sequence", "$(B, L{=}30, F)$", "#F1F5F9"),
        ("Causal Conv Block 1", "64 ch., $k{=}3$, dilation $d{=}1$ + Residual", "#DBEAFE"),
        ("Causal Conv Block 2", "64 ch., $k{=}3$, dilation $d{=}2$ + Residual", "#CCFBF1"),
        ("Causal Conv Block 3", "64 ch., $k{=}3$, dilation $d{=}4$ + Residual", "#E0F2FE"),
        ("Last Causal Time Step", "receptive field covers $L{=}30$", "#FEF3C7"),
        ("Linear Classifier", "$(64 \\rightarrow 1)$ logit + Weighted BCE", "#FEE2E2"),
    ])

    fig.savefig(OUT_DIR / "fig5_dl_architectures.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 6: Full 8 Datasets x 11 Models Balanced Accuracy Heatmap
# ---------------------------------------------------------------------------
def make_fig6():
    datasets = ["BFS", "EFS1", "EFS2", "FSS1", "FSS2", "FSS3", "FSS4", "FSS5"]
    ml_models = ["SVM", "RandomForest", "LGBMClassifier", "XGBClassifier", "NearestCentroid", "QDA"]
    dl_models = ["LSTM", "CNN", "Hybrid_LSTM_CNN", "Transformer", "TCN"]
    all_models = ml_models + dl_models

    pretty_model = {
        "SVM": "SVM", "RandomForest": "RF", "LGBMClassifier": "LightGBM",
        "XGBClassifier": "XGBoost", "NearestCentroid": "Centroid", "QDA": "QDA",
        "LSTM": "LSTM", "CNN": "1D-CNN", "Hybrid_LSTM_CNN": "LSTM--CNN",
        "Transformer": "Transformer", "TCN": "TCN"
    }

    mat = np.zeros((len(datasets), len(all_models)))
    for i, ds in enumerate(datasets):
        for j, m in enumerate(ml_models):
            row = df_ml[(df_ml["dataset"] == ds) & (df_ml["model"] == m)]
            mat[i, j] = parse_mean_std(row["balanced_accuracy"].values[0])[0]
        for j, m in enumerate(dl_models):
            row = df_dl[(df_dl["dataset"] == ds) & (df_dl["model"] == m)]
            mat[i, len(ml_models) + j] = parse_mean_std(row["balanced_accuracy"].values[0])[0]

    fig, ax = plt.subplots(figsize=(10.0, 4.3))
    im = ax.imshow(mat, cmap=TEAL_NAVY_CMAP, vmin=0.485, vmax=0.536, aspect="auto")

    for i in range(len(datasets)):
        best_j = int(np.argmax(mat[i]))
        for j in range(len(all_models)):
            v = mat[i, j]
            txt_col = "white" if v >= 0.517 else "#0F172A"
            weight = "bold" if j == best_j else "normal"
            ax.text(j, i, f"{v:.4f}", ha="center", va="center",
                    fontsize=7.3, color=txt_col, fontweight=weight)
            if j == best_j:
                rect = patches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                         fill=False, edgecolor=CRIMSON, linewidth=1.4)
                ax.add_patch(rect)

    # Vertical divider between ML and DL
    ax.axvline(len(ml_models) - 0.5, color=NAVY, linewidth=2.0)

    ax.set_xticks(range(len(all_models)))
    ax.set_xticklabels([pretty_model[m] for m in all_models], rotation=28, ha="right", fontsize=8.4)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=8.6, fontweight="bold")

    ax.text(2.5, -0.78, "Classical Machine Learning (6 Models)", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=NAVY)
    ax.text(8.0, -0.78, "Deep Learning (5 PyTorch Models)", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=TEAL)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("5-Fold Walk-Forward Balanced Accuracy", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    fig.savefig(OUT_DIR / "fig6_ml_dl_heatmap.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 7: Cost-Sensitive Loss Function Ablation (Transformer)
# ---------------------------------------------------------------------------
def make_fig7():
    datasets = ["FSS1", "EFS2", "FSS3"]
    losses = ["bce", "weighted_bce", "focal_1.5", "focal_2.0"]
    loss_labels = ["Unweighted BCE", "Weighted BCE", "Focal ($\\gamma{=}1.5$)", "Focal ($\\gamma{=}2.0$)"]
    colors = [SLATE, BLUE, TEAL, AMBER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"wspace": 0.22})
    x = np.arange(len(datasets))
    w = 0.19

    for idx, (loss_key, lbl, col) in enumerate(zip(losses, loss_labels, colors)):
        ba_means, ba_stds = [], []
        f1_means, f1_stds = [], []
        for ds in datasets:
            r = df_loss[(df_loss["dataset"] == ds) & (df_loss["loss"] == loss_key)].iloc[0]
            bm, bs = parse_mean_std(r["balanced_accuracy"])
            fm, fs = parse_mean_std(r["f1"])
            ba_means.append(bm); ba_stds.append(bs)
            f1_means.append(fm); f1_stds.append(fs)
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, ba_means, w, yerr=ba_stds, capsize=2.5, color=col,
                label=lbl, alpha=0.9, error_kw={"lw": 0.9})
        ax2.bar(x + offset, f1_means, w, yerr=f1_stds, capsize=2.5, color=col,
                label=lbl, alpha=0.9, error_kw={"lw": 0.9})

    ax1.axhline(0.50, color=CRIMSON, linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, fontweight="bold")
    ax1.set_ylim(0.45, 0.545)
    ax1.set_ylabel("Balanced Accuracy (Mean $\\pm$ SD)")
    ax1.set_title("(a)", fontsize=10.5, fontweight="bold", pad=8, color=NAVY)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, fontweight="bold")
    ax2.set_ylim(0.0, 0.95)
    ax2.set_ylabel("F1 Score (Mean $\\pm$ SD)")
    ax2.set_title("(b)", fontsize=10.5, fontweight="bold", pad=8, color=NAVY)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=5, frameon=False, fontsize=8.0)

    fig.savefig(OUT_DIR / "fig7_loss_ablation.pdf")
    plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 8: Top Models per Dataset with 95% Wilson CIs vs. Naive Baselines
# ---------------------------------------------------------------------------
def make_fig8():
    datasets = ["BFS", "EFS1", "EFS2", "FSS1", "FSS2", "FSS3", "FSS4", "FSS5"]
    rows = []
    for ds in datasets:
        sub_ml = df_ml[df_ml["dataset"] == ds].copy()
        sub_ml["ba"] = sub_ml["balanced_accuracy"].apply(lambda s: parse_mean_std(s)[0])
        best_ml = sub_ml.sort_values("ba", ascending=False).iloc[0]

        sub_dl = df_dl[df_dl["dataset"] == ds].copy()
        sub_dl["ba"] = sub_dl["balanced_accuracy"].apply(lambda s: parse_mean_std(s)[0])
        best_dl = sub_dl.sort_values("ba", ascending=False).iloc[0]

        # Match Wilson CI rows
        w_ml = df_wilson[(df_wilson["family"] == "ML") & (df_wilson["dataset"] == ds) & (df_wilson["model"] == best_ml["model"])].iloc[0]
        w_dl = df_wilson[(df_wilson["family"] == "DL") & (df_wilson["dataset"] == ds) & (df_wilson["model"] == best_dl["model"])].iloc[0]
        rows.append((ds, best_ml["model"], w_ml["accuracy"], w_ml["wilson_95_lo"], w_ml["wilson_95_hi"],
                     best_dl["model"], w_dl["accuracy"], w_dl["wilson_95_lo"], w_dl["wilson_95_hi"]))

    short = {
        "SVM": "SVM", "RandomForest": "RF", "LGBMClassifier": "LGBM",
        "XGBClassifier": "XGB", "NearestCentroid": "NC", "QDA": "QDA",
        "LSTM": "LSTM", "CNN": "CNN", "Hybrid_LSTM_CNN": "LSTM-CNN",
        "Transformer": "Transf.", "TCN": "TCN"
    }

    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    x = np.arange(len(datasets))
    dx = 0.16

    ml_acc = [r[2] for r in rows]
    ml_err = [[r[2] - r[3] for r in rows], [r[4] - r[2] for r in rows]]
    dl_acc = [r[6] for r in rows]
    dl_err = [[r[6] - r[7] for r in rows], [r[8] - r[6] for r in rows]]

    ax.errorbar(x - dx, ml_acc, yerr=ml_err, fmt="o", color=BLUE, capsize=4, lw=1.4,
                markersize=6.2, label="Best ML Model (95% Wilson CI)")
    ax.errorbar(x + dx, dl_acc, yerr=dl_err, fmt="s", color=TEAL, capsize=4, lw=1.4,
                markersize=5.8, label="Best DL Model (95% Wilson CI)")

    # Reference baselines
    maj_acc = df_base[df_base["baseline"] == "Majority_Class"]["accuracy_mean"].values[0]
    pers_acc = df_base[df_base["baseline"] == "Persistence"]["accuracy_mean"].values[0]
    ax.axhline(0.50, color="#64748B", linestyle="--", lw=1.0, label="Coin-Flip (0.500)")
    ax.axhline(maj_acc, color=AMBER, linestyle="-.", lw=1.2, label=f"Majority Class ({maj_acc:.3f})")
    ax.axhline(pers_acc, color=CRIMSON, linestyle=":", lw=1.2, label=f"Persistence ({pers_acc:.3f})")

    # Label model names above CI bars
    for i, r in enumerate(rows):
        ax.text(i - dx, r[4] + 0.004, short[r[1]], ha="center", va="bottom", fontsize=7.0, color=BLUE, fontweight="bold")
        ax.text(i + dx, r[8] + 0.004, short[r[5]], ha="center", va="bottom", fontsize=7.0, color=TEAL, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontweight="bold")
    ax.set_ylim(0.445, 0.568)
    ax.set_ylabel("Walk-Forward Accuracy ($n_{\\mathrm{eval}} = 2,298$)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER_GRAY, fontsize=7.7)

    fig.savefig(OUT_DIR / "fig8_top_models_ci.pdf")
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("All figures generated successfully in:", OUT_DIR)
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name}: {f.stat().st_size:,} bytes")
