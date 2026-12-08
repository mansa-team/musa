"""MLM holdout per model scale: base vs DAPT (loss, perplexity, masked accuracy).

Data: logun/extra/holdout_mlm.json (base) and holdout_mlm_large.json (large),
each with base / dapt: loss, ppl, acc.
Output: mlm-holdout-base.png and mlm-holdout-large.png (1600x1120, three panels).
Run: python logun/extra/plot_mlm_holdout.py
"""
import json
from pathlib import Path

import plot_style as ps

HERE = Path(__file__).resolve().parent
SCALES = [
    ("base", "holdout_mlm.json", "mlm-holdout-base.png",
     [("base", "Base", ps.MODEL_COLORS["NorBERTo"]),
      ("dapt", "DAPT", ps.MODEL_COLORS["Logun"])]),
    ("large", "holdout_mlm_large.json", "mlm-holdout-large.png",
     [("base", "Base", ps.MODEL_COLORS["NorBERTo"]),
      ("dapt", "DAPT", ps.MODEL_COLORS["Logun"])]),
]
METRICS = [("loss", "Loss", "{:.4f}"), ("ppl", "Perplexity", "{:.2f}"),
           ("acc", "Masked accuracy", "{:.4f}")]


def plotScale(data: dict, series: list, outPath: Path, scale: str) -> None:
    fig, axes = ps.newFigure(len(METRICS))
    fig._wspace = 0.22
    labelSize = ps.ANNOT_SIZE + 2
    for ax, (key, metric, fmt) in zip(axes, METRICS):
        vals = [data[s][key] for s, _, _ in series]
        bars = ps.bar(ax, range(len(series)), vals,
                      color=[c for _, _, c in series])
        for bar, v in zip(bars, vals):
            ps.annot(ax, fmt.format(v), (bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 4), ha="center", va="bottom", size=labelSize)
        ax.set_xticks(range(len(series)))
        ax.set_xticklabels([ps.caps(name) for _, name, _ in series])
        ax.set_ylim(0, max(vals) * 1.35)
        ps.style(ax, ylabel=metric, gridAxis="y")
        ps.sectionLabel(ax, metric, y=1.02)
    ps.figureTitle(fig, f"LOGUN-{scale.upper()} \u00b7 MLM HOLDOUT METRICS", center=True)
    ps.save(fig, outPath)


def main() -> None:
    for scale, fileName, outName, series in SCALES:
        with open(HERE / fileName, encoding="utf-8") as handle:
            data = json.load(handle)
        plotScale(data, series, HERE / outName, scale)
        print(f"saved {outName}", flush=True)


if __name__ == "__main__":
    main()
