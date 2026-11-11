"""Regenerates fig_subsetB_results.pdf and fig_examples.pdf from the files in this folder.
Run:  python make_figs.py   (needs matplotlib, numpy, pandas, pillow)"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
U = HERE                                   # source images and data sit next to this script
OUT = os.path.dirname(HERE)                # figures are written to the figures/ folder
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

MODELS = [("gpt4o", "GPT-4o (ZS)", "#5B7BB5"), ("claude", "Claude (ZS)", "#D9694B"),
          ("qwen2", "Qwen v2 (LoRA)", "#E9B949"), ("qwen3", "Qwen v3 (LoRA)", "#C77C02"), ("yolo26", "YOLO26 (FT)", "#1B8A8F")]
# Subset B, from all_models_subsetB_stats.txt
MAE = {"gpt4o": (0.540, 0.507, 0.577), "claude": (0.509, 0.476, 0.543), "qwen2": (0.501, 0.464, 0.540),
       "qwen3": (0.463, 0.426, 0.499), "yolo26": (0.452, 0.424, 0.480)}
PR = {"gpt4o": (0.925, 0.579), "claude": (0.920, 0.612), "qwen2": (0.750, 0.849), "qwen3": (0.758, 0.878), "yolo26": (0.825, 0.772)}
YOLO_CLASSES = ["bicycle", "bus", "car", "donkey_cart", "motorcycle", "qingqi", "rickshaw", "truck"]
COL = {"car": "#1f9bd1", "motorcycle": "#e6a700", "rickshaw": "#2ca02c", "auto_rickshaw": "#2ca02c", "truck": "#d62728",
       "bus": "#9467bd", "qingqi": "#e377c2", "bicycle": "#8c9d1c", "donkey_cart": "#ff7f0e"}

# ---------------------------------------------------------------- Fig: results on Subset B
per = pd.read_csv(os.path.join(U, "subsetB_per_image.csv"))
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.15), gridspec_kw={"width_ratios": [1.05, 1, 1.15]})
a = ax[0]
for i, (k, lab, c) in enumerate(MODELS):
    m, lo, hi = MAE[k]
    a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=c, ms=4.5, capsize=2.5, lw=1.1)
a.set_yticks(range(len(MODELS))); a.set_yticklabels([l for _, l, _ in MODELS]); a.invert_yaxis()
a.set_xlabel("MAE per image per class (lower is better)"); a.set_title("(a) Counting error, 95% CI", loc="left")
a.axvline(MAE["gpt4o"][0], color="#999", lw=0.6, ls=":")
a.set_xlim(0.40, 0.60)
b = ax[1]
for k, lab, c in MODELS:
    p, r = PR[k]
    b.scatter(r, p, s=34, color=c, zorder=3, edgecolor="white", linewidth=0.5)
    dx, dy, ha = {"gpt4o": (0.014, 0.006, "left"), "claude": (0.014, -0.010, "left"), "qwen2": (0.0, -0.02, "center"),
                  "qwen3": (-0.004, 0.018, "center"), "yolo26": (-0.014, 0.0, "right")}[k]
    b.annotate(lab, (r, p), (r + dx, p + dy), fontsize=6.6, ha=ha, va="center", color=c)
rr = np.linspace(0.5, 0.95, 50)
for f1 in (0.7, 0.75, 0.8):
    pp = f1 * rr / (2 * rr - f1); ok = (pp > 0.6) & (pp < 1.0)
    b.plot(rr[ok], pp[ok], color="#bbb", lw=0.6, ls="--", zorder=1)
b.set_xlim(0.52, 0.93); b.set_ylim(0.70, 0.96)
b.set_xlabel("Micro recall (share of vehicles found)"); b.set_ylabel("Micro precision")
b.set_title("(b) Precision vs. recall", loc="left")
c_ = ax[2]
data = [per[f"{k}_signed"].values for k, _, _ in MODELS]
bp = c_.boxplot(data, orientation='horizontal', widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=0.9),
                whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7), boxprops=dict(lw=0.6))
for patch, (_, _, col) in zip(bp["boxes"], MODELS):
    patch.set_facecolor(col); patch.set_alpha(0.75)
for i, (k, _, col) in enumerate(MODELS):
    c_.plot(per[f"{k}_signed"].mean(), i + 1, marker="D", color="black", ms=3, zorder=4)
c_.axvline(0, color="#444", lw=0.7)
c_.set_yticks(range(1, len(MODELS) + 1)); c_.set_yticklabels([l for _, l, _ in MODELS]); c_.invert_yaxis()
c_.set_xlabel("Predicted minus true vehicles per image")
c_.set_title("(c) Count bias per image", loc="left")
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(OUT, "fig_subsetB_results.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig: examples (C training frame, B test frame + counts)
def draw_yolo(axh, img, txt):
    im = Image.open(img); W, H = im.size; axh.imshow(im)
    for ln in open(txt).read().split("\n"):
        p = ln.split()
        if len(p) == 5:
            k = YOLO_CLASSES[int(p[0])]; cx, cy, bw, bh = map(float, p[1:])
            axh.add_patch(Rectangle(((cx - bw / 2) * W, (cy - bh / 2) * H), bw * W, bh * H, fill=False, lw=0.8, ec=COL[k]))
    axh.set_axis_off()

ex = json.load(open(os.path.join(U, "B_example.json")))
fig = plt.figure(figsize=(7.16, 1.95))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.05)
a1 = fig.add_subplot(gs[0]); draw_yolo(a1, os.path.join(U, "C_example.jpg"), os.path.join(U, "C_example.txt"))
a1.set_title("(a) Subset C (training), 24 vehicles", loc="left")
a2 = fig.add_subplot(gs[1]); im = Image.open(os.path.join(U, "B_example.jpg")); a2.imshow(im)
for an in ex["anns"]:
    x, y, w, h = an["bbox"]; k = an["cat"].strip().lower()
    a2.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.9, ec=COL.get(k, "white")))
a2.set_axis_off(); a2.set_title("(b) Subset B (held-out test), 12 vehicles", loc="left")
a3 = fig.add_subplot(gs[2]); a3.set_axis_off()
rows = [("car", "Car"), ("motorcycle", "Motorcycle"), ("auto_rickshaw", "Auto-rickshaw"), ("truck", "Truck"), ("bus", "Bus"),
        ("qingqi", "Qingqi"), ("bicycle", "Bicycle"), ("donkey_cart", "Donkey cart")]
cols = [("gt", "GT"), ("gpt4o", "GPT"), ("claude", "Claude"), ("qwen3", "Qwen"), ("yolo26", "YOLO")]
cell = [[str(int(round(ex["counts"][m][c]))) for m, _ in cols] for c, _ in rows]
tot = [str(int(round(sum(ex["counts"][m].values())))) for m, _ in cols]
err = ["–"] + [str(int(round(sum(abs(ex["counts"][m][c] - ex["counts"]["gt"][c]) for c, _ in rows)))) for m, _ in cols[1:]]
tb = a3.table(cellText=cell + [tot, err], rowLabels=[r for _, r in rows] + ["Total", "Abs. error"],
              colLabels=[l for _, l in cols], cellLoc="center", bbox=[0.34, 0.0, 0.66, 1.0])
tb.auto_set_font_size(False); tb.set_fontsize(6.0)
for (r_, c__), cl in tb.get_celld().items():
    cl.set_linewidth(0.3); cl.set_edgecolor("#bbb")
    if r_ == 0: cl.set_text_props(weight="bold"); cl.set_facecolor("#eef1f6")
    if r_ in (9, 10): cl.set_facecolor("#f6f6f6")
    if c__ == -1 and 1 <= r_ <= 8:
        cl.get_text().set_color(COL[rows[r_ - 1][0]])
a3.set_title("(c) Counts for image (b)", loc="left", x=0.0)
fig.savefig(os.path.join(OUT, "fig_examples.pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("ok", os.listdir(OUT))
print("B example counts:", {m: sum(v.values()) for m, v in ex["counts"].items()})
