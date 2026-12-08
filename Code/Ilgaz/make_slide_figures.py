"""Slide figures for Ilgaz's part of the group presentation.

Same look as img/easy_results.png (horizontal bars, one blue highlight, grey rest).
Every number is copied from a result file named next to it:
  - data quality: step4_data_quality.py output (results/data_quality_*.csv)
  - order models: step2b_order_models.ipynb re-run on the cleaned data
  - BiGRU: step3_gru_attention.ipynb (Colab T4 run) and Group_Report.qmd table 6.1 (BiLSTM)

AI use: Claude helped write this script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent.parent.parent / "Final-Group-Presentation" / "img"
BLUE, GREY, INK = "#0d62aa", "#c5c3bd", "#1f1f1f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})


def hbars(ax, labels, values, highlight, fmt, title, xmax):
    y = list(range(len(labels)))[::-1]
    colors = [BLUE if i == highlight else GREY for i in range(len(labels))]
    ax.barh(y, values, color=colors, height=0.62)
    for yi, v, i in zip(y, values, range(len(labels))):
        ax.text(v + xmax * 0.015, yi, fmt(v), va="center", color=INK,
                fontweight="bold" if i == highlight else "normal")
    ax.set_yticks(y, labels)
    for t, i in zip(ax.get_yticklabels(), range(len(labels))):
        if i == highlight:
            t.set_fontweight("bold")
    ax.set_xlim(0, xmax)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontweight="bold", pad=18)


def save(fig, name):
    fig.savefig(OUT / name, dpi=80, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# 1. What the negatives are (all splits, cleaned data)
fig, ax = plt.subplots(figsize=(14, 4.4))
hbars(ax, ["Promoters", "Randomized promoters", "Other DNA"], [29462, 26532, 3013], 1,
      lambda v: f"{v:,}", "What the 59,007 sequences are", 36000)
save(fig, "ilgaz_negatives.png")

# 2. Shortcut: entropy alone, and the 6-mer baseline by kind of sequence (test)
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"wspace": 0.9})
hbars(a, ["All test negatives", "Other DNA only"], [0.900, 0.603], 1,
      lambda v: f"{v:.2f}", "Entropy alone (ROC-AUC)", 1.18)
hbars(b, ["Randomized promoters", "Promoters", "Other DNA"], [94.8, 88.0, 28.7], 2,
      lambda v: f"{v:.0f}%", "6-mer baseline: share correct", 118)
save(fig, "ilgaz_shortcut.png")

# 3. Order: shuffle control and Markov chain order (dev MCC)
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"wspace": 0.75})
hbars(a, ["Real order", "Letters shuffled"], [0.769, 0.357], 1,
      lambda v: f"{v:.2f}", "6-mer model (dev MCC)", 0.95)
hbars(b, ["Order 6", "Order 3", "Order 1", "Order 0"], [0.740, 0.651, 0.554, 0.337], 0,
      lambda v: f"{v:.2f}", "Markov chain (dev MCC)", 0.95)
save(fig, "ilgaz_order.png")

# 4. BiGRU with attention vs the BiLSTMs (test MCC)
fig, ax = plt.subplots(figsize=(14, 4.4))
hbars(ax, ["BiLSTM (Dan)", "BiLSTM (Alejandro)", "BiGRU + attention"], [0.833, 0.832, 0.829], 2,
      lambda v: f"{v:.3f}", "Test MCC, single letters", 1.02)
save(fig, "ilgaz_gru.png")
