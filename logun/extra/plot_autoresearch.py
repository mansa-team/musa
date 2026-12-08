import csv, os
import plot_style as ps
from matplotlib.ticker import NullFormatter, ScalarFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.normpath(os.path.join(HERE, "..", "inference", "autoresearch-results.tsv"))

cfgs, vals, notes = [], [], []
with open(TSV, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        cfgs.append(row["config"])
        try:
            vals.append(float(row["toksPerSec"]))
        except ValueError:
            vals.append(None)
        notes.append(row.get("note", ""))

kept = [(n == "sane" or "new-best" in n) for n in notes]
x_all = list(range(len(cfgs)))

best, last = [], None
for v in vals:
    if v is not None:
        last = v if last is None else max(last, v)
    best.append(last)

n_new = sum("new-best" in n for n in notes)
GREEN, DARK, GREY, RED = ps.KEEP, ps.TEXT, ps.NEUTRAL, ps.DROP
fig, (ax,) = ps.newFigure()
ax.step(x_all, best, where="post", color=GREEN, linewidth=ps.STEP_W,
        label="Running best")

# Linear zoom on the kept runs: 5th percentile to max, 10% headroom each side.
keptVals = sorted(v for v, k in zip(vals, kept) if v is not None and k)
p5 = keptVals[max(0, round(0.05 * (len(keptVals) - 1)))] if keptVals else 1.0
span = (keptVals[-1] - p5) if keptVals else 1.0
span = span if span > 0 else max(abs(p5) * 0.1, 1.0)
ax.set_ylim(p5 - 0.10 * span, keptVals[-1] + 0.10 * span if keptVals else p5 + 0.2)
ax.set_yticks([t for t in (140, 145, 150, 155, 160, 170)
               if ax.get_ylim()[0] < t < ax.get_ylim()[1]])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
BAND = 0.08
ax.axhspan(0, BAND, transform=ax.get_xaxis_transform(), color=ps.LIGHT,
           alpha=0.18, linewidth=0, zorder=0)


for x, v, k in zip(x_all, vals, kept):
    if v is None:
        ax.scatter([x], [0.025], transform=ax.get_xaxis_transform(),
                   c=RED, marker="x", s=ps.MARKER_FAIL, zorder=4,
                   label="Load-fail")
    elif not k:
        ax.scatter([x], [0.025], transform=ax.get_xaxis_transform(),
                   c=GREY, s=ps.MARKER_SMALL, zorder=3, label="Discarded")
    else:
        ax.scatter([x], [v], c=GREEN, s=ps.MARKER_LARGE, edgecolors=ps.INK_TEXT,
                   linewidths=ps.STROKE, zorder=4, label="Kept")

# Name the top three runs by throughput; everything else stays unlabeled.
top3 = sorted([(v, x, name) for x, v, name in zip(x_all, vals, cfgs)
               if v is not None], reverse=True)[:3]
for rank, (v, x, name) in enumerate(top3):
    dx, dy, ha, va = [(-8, 10, "right", "bottom"), (-8, 10, "right", "bottom"),
                      (8, -14, "left", "top")][rank]
    ax.annotate(f"{name} \u00b7 {v:.1f}", xy=(x, v),
                xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=ps.ANNOT_SIZE,
                fontfamily=ps.ANNOT_FONT, fontstyle="italic", color=DARK)
ax.text(0.01, 0.065, "failed / discarded", transform=ax.transAxes,
        fontsize=ps.ANNOT_SIZE, color=GREY, fontfamily=ps.ANNOT_FONT,
        fontstyle="italic", va="center")
ps.style(ax, xlabel="Experiment",
         ylabel="Throughput (tok/s)")
ps.figureTitle(ax, "AUTORESEARCH THROUGHPUT", center=False)
ax.text(0.01, 0.96, "Experiment: autoresearch-results \u00b7 logun-base decode throughput\n"
        f"{len(cfgs)} runs, {n_new} kept; linear y-axis zoomed to kept runs; failed / discarded in bottom band",
        transform=ax.transAxes, fontsize=ps.ANNOT_SIZE, color=GREY,
        fontfamily=ps.ANNOT_FONT, fontstyle="italic", va="top")
ps.legendBelow(fig, ax, ncol=3, pad=0.17)
ps.save(fig, os.path.join(HERE, "autoresearch-progress.png"))
print("saved")
