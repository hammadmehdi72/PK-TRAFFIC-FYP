"""Regenerates fig_density_recall.pdf (zero-shot micro recall by number of labelled vehicles per image).
The values are the 'All' columns of the density table in main.tex (Table 'tab:density'), which come from
results/paper_revision_stats/R.json ("density").  Run:  python make_density_fig.py   (needs matplotlib)"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

BINS = ["1–10", "11–25", "26–45", "46+"]
GPT = [0.574, 0.454, 0.409, 0.312]      # GPT-4o, all classes (Table density; re-run of the 28 failed calls included)
CLAUDE = [0.573, 0.466, 0.483, 0.468]
BLUE, ORANGE = "#1F5FA6", "#C8501E"

fig, ax = plt.subplots(figsize=(3.4, 2.1))
x = range(len(BINS))
ax.plot(x, GPT, "-o", color=BLUE, lw=1.6, ms=5, label="GPT-4o", zorder=3)
ax.plot(x, CLAUDE, "--s", color=ORANGE, lw=1.6, ms=4.5, label="Claude", zorder=3)
for i, (g, c) in enumerate(zip(GPT, CLAUDE)):
    ax.annotate(f"{g:.2f}", (i, g), (0, -8.5), textcoords="offset points", ha="center", va="center", fontsize=6.3, color=BLUE)
    ax.annotate(f"{c:.2f}", (i, c), (0, 8.5), textcoords="offset points", ha="center", va="center", fontsize=6.3, color=ORANGE)
ax.set_xticks(list(x)); ax.set_xticklabels(BINS)
ax.set_xlim(-0.25, 3.25); ax.set_ylim(0.25, 0.65)
ax.set_yticks([0.3, 0.4, 0.5, 0.6])
ax.set_xlabel("Labelled vehicles per image"); ax.set_ylabel("Micro recall")
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="lower left", frameon=False, handlelength=2.2)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(OUT, "fig_density_recall.pdf")); plt.close(fig)
print("ok")
