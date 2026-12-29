"""Fig. 3: label budget (Plan v2 addendum A9, post-lock exploratory). Building-level AUROC against the number of
labelled tiles of the target event, for the source-only probe (S0), the target-only probe (S1) and the
source + target probe (S2), averaged over events (mean of each event's median over 10 draws).

Values are the A9 outputs of 29 Dec 2026 (runs 2026-12-29_a9-label-budget-stage-1 and -stage-2, commit fd739f5):
the per-event medians of a9_rows_*.csv, averaged over the 5 confirmatory events (right) and over the 5
development events and Marshall (left). S1 at k = 1 on the left averages 4 events (one event had no fittable
draw). Run: python make_fig_budget.py  ->  fig_budget.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K = [1, 2, 4, 8, 16]
VALUES = {  # group -> setting -> (S0, S1 per k, S2 per k)
    "Development events and Marshall": {
        "DINOv3 ViT-L sat.": (0.5970, [0.7245, 0.6890, 0.8221, 0.8464, 0.8980], [0.6115, 0.6178, 0.6608, 0.6947, 0.8300]),
        "ImageNet ViT-B": (0.6717, [0.7741, 0.7352, 0.7288, 0.7951, 0.8301], [0.6761, 0.6796, 0.6982, 0.7279, 0.7613]),
        "Image-free control": (0.4749, [0.5185, 0.5887, 0.6550, 0.5830, 0.6607], [0.4749, 0.4765, 0.4750, 0.4756, 0.4781]),
    },
    "Confirmatory events": {
        "DINOv3 ViT-L sat.": (0.5764, [0.5477, 0.5136, 0.5333, 0.5971, 0.6034], [0.5771, 0.5770, 0.5715, 0.5919, 0.5990]),
        "ImageNet ViT-B": (0.5770, [0.5224, 0.5255, 0.5218, 0.5728, 0.5750], [0.5763, 0.5761, 0.5745, 0.5708, 0.5820]),
        "Image-free control": (0.5262, [0.6079, 0.5945, 0.5924, 0.6235, 0.6452], [0.5269, 0.5275, 0.5257, 0.5261, 0.5270]),
    },
}
COLOURS = {"DINOv3 ViT-L sat.": "#2a8a4a", "ImageNet ViT-B": "#c2571a", "Image-free control": "#555555"}

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Liberation Serif", "TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05), sharey=True)
xs = [0] + list(range(1, len(K) + 1))
for ax, (title, sets) in zip(axes, VALUES.items()):
    ax.axhline(0.5, color="#999999", lw=0.7, ls="--", zorder=0)
    for name, (s0, s1, s2) in sets.items():
        c = COLOURS[name]
        ax.plot(xs, [s0] + s2, color=c, lw=1.2, marker="o", ms=2.6, zorder=3)
        ax.plot(xs[1:], s1, color=c, lw=0.9, ls=(0, (3, 2)), marker="s", ms=2.2, mfc="white", zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0"] + [str(k) for k in K], fontsize=7)
    ax.set_xlabel("Labeled tiles of the target event", fontsize=7.5)
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_ylim(0.44, 0.92)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Building-level AUROC")
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=c, lw=1.2, label=n) for n, c in COLOURS.items()]
handles += [Line2D([], [], color="black", lw=1.2, marker="o", ms=2.6, label="S2 source + target (S0 at 0)"),
            Line2D([], [], color="black", lw=0.9, ls=(0, (3, 2)), marker="s", ms=2.2, mfc="white",
                   label="S1 target only")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.8,
           handletextpad=0.4, columnspacing=0.9)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(Path(__file__).with_name("fig_budget.pdf"), bbox_inches="tight", pad_inches=0.02)
print("wrote fig_budget.pdf")
