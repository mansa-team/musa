"""MLM holdout per model scale: base vs DAPT (loss, perplexity, masked accuracy).

Data: logun/extra/holdout_mlm.json (base) and holdout_mlm_large.json (large),
each with base / dapt: loss, ppl, acc.
Output: mlm-holdout-base.png and mlm-holdout-large.png (1600x1120, three panels).
Run: python logun/extra/plot_mlm_holdout.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

import plot_style as ps

HERE = Path(__file__).resolve().parent
SCALES = [
    ("base", "holdout_mlm.json", "mlm-holdout-base.png",
     [("base", "Base (NorBERTo-base)", ps.MODEL_COLORS["NorBERTo"]),
      ("dapt", "DAPT (Logun-base)", ps.MODEL_COLORS["Logun"])]),
    ("large", "holdout_mlm_large.json", "mlm-holdout-large.png",
     [("base", "Base (NorBERTo-large)", ps.MODEL_COLORS["NorBERTo"]),
      ("dapt", "DAPT (Logun-large)", ps.MODEL_COLORS["Logun"])]),
]
METRICS = [("loss", "Loss", "{:.4f}"), ("ppl", "Perplexity", "{:.2f}"),
           ("acc", "Masked accuracy", "{:.4f}")]


def plotScale(data: dict, series: list, outPath: Path, title: str) -> None:
    # Three panels on the shared single-panel canvas -> 1600x1120.
    fig, axes = plt.subplots(1, len(METRICS), figsize=ps.SINGLE)
    for ax, (key, metric, fmt) in zip(axes, METRICS):
        vals = [data[s][key] for s, _, _ in series]
        bars = ax.bar(range(len(series)), vals,
                      color=[c for _, _, c in series],
                      edgecolor=ps.AXIS, linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=ps.ANNOT_SIZE,
                    color=ps.TEXT)
        ax.set_xticks(range(len(series)))
        ax.set_xticklabels([name for _, name, _ in series], rotation=15, ha="right")
        ax.set_ylim(0, max(vals) * 1.18)
        ps.style(ax, title=f"{metric} - {title}")
    ps.save(fig, outPath)


def main() -> None:
    for scale, fileName, outName, series in SCALES:
        with open(HERE / fileName, encoding="utf-8") as handle:
            data = json.load(handle)
        plotScale(data, series, HERE / outName, f"MLM holdout ({scale})")
        print(f"saved {outName}", flush=True)


if __name__ == "__main__":
    main()
