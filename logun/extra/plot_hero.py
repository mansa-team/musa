"""Plot live hero-extension run (Hub heitorrosa/logun-base folder sft/). Read-only, single pass."""
import json
import sys
from pathlib import Path

import plot_style as ps
from huggingface_hub import hf_hub_download, list_repo_files

REPO = "heitorrosa/logun-base"
LINEAGES = {
    "logun": {"run": "sft", "title": "Logun-base SFT (DAPT)", "outPrefix": "logun-base-"},
    "norberto": {"run": "norberto/sft", "title": "NorBERTo-base SFT (no DAPT)", "outPrefix": "norberto-base-"},
}
_key = sys.argv[1] if len(sys.argv) > 1 else "logun"
if _key not in LINEAGES:
    raise SystemExit(f"unknown lineage {_key!r}; expected 'logun' or 'norberto'")
LINEAGE = LINEAGES[_key]
MODEL = "NORBERTO-BASE" if _key == "norberto" else "LOGUN-BASE"
RUN = LINEAGE["run"]
GA, W = 16, 20
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
COLOR = ps.LINEAGE_COLORS["Logun-base" if _key == "logun" else "NorBERTo-base"]


def main():
    allf = list_repo_files(REPO)
    nums = sorted({int(p.split("checkpoint-")[1].split("/")[0])
                   for p in allf
                   if p.startswith(RUN + "/checkpoint-") and "/trainer_state.json" in p})
    assert nums, f"no checkpoints found under {RUN}/"
    hist = None
    ck_used = None
    for ck in sorted(nums, reverse=True):  # single read pass, latest first
        try:
            p = hf_hub_download(REPO, f"{RUN}/checkpoint-{ck}/trainer_state.json")
            hist = json.load(open(p)).get("log_history", [])
            ck_used = ck
            print(f"{RUN}: ckpt-{ck} n_log={len(hist)}", flush=True)
            break
        except Exception as e:
            print(f"skip {RUN}/{ck}: {type(e).__name__}")
    assert hist, "failed to read hero trainer_state.json"
    tr = sorted([(e["step"], e["loss"] / GA, e.get("epoch")) for e in hist
                 if "loss" in e and "eval_loss" not in e])
    evf = sorted([(e["step"], e.get("eval_macro_f1")) for e in hist
                  if e.get("eval_macro_f1") is not None])
    evl = sorted([(e.get("epoch"), e.get("eval_loss"), e.get("step")) for e in hist
                  if e.get("eval_loss") is not None and e.get("epoch") is not None])
    best = max(evf, key=lambda t: t[1])
    print(f"BEST hero[{RUN}](ckpt-{ck_used}): step={best[0]} macroF1={best[1]:.4f} "
          f"n_train={len(tr)} n_eval={len(evf)}", flush=True)
    print(f"MIN train_loss_true={min(t[1] for t in tr):.4f} "
          f"min_eval_loss={min(t[1] for t in evl):.4f}" if evl else "", flush=True)

    fig, (ax,) = ps.newFigure()  # (a) F1 vs steps, linear x
    xs, ys = zip(*evf)
    ps.f1Panel(ax, xs, ys, COLOR, label=f"best macro-F1 {best[1]:.4f}",
               title=LINEAGE["title"])
    ps.star(ax, best[0], best[1], COLOR)
    ps.annotBest(ax, best[0], best[1], f"best {best[1]:.4f}",
                 color=ps.TEXT, mode="best")
    ps.figureTitle(ax, f"{MODEL} \u00b7 HERO F1 VS STEPS", center=False)
    ps.legendBelow(fig, ax, ncol=1, pad=0.14)
    ps.save(fig, OUT / (LINEAGE["outPrefix"] + "hero-f1-vs-steps.png"))
    print("saved hero-f1-vs-steps.png", flush=True)

    fig, (ax,) = ps.newFigure()  # (b) loss vs epochs, linear y
    ps.lossPanel(ax, [t[2] for t in tr], [t[1] for t in tr], COLOR,
                 label=f"train (/16, mean{W})", smooth=W,
                 evalEpochs=[t[0] for t in evl],
                 evalLosses=[t[1] for t in evl], evalLabel="eval",
                 title=LINEAGE["title"],
                 ylabel="Loss")
    mel = min(evl, key=lambda t: t[1])
    ps.star(ax, mel[0], mel[1], COLOR)
    ps.annotBest(ax, mel[0], mel[1], f"min eval {mel[1]:.4f}",
                 color=ps.TEXT, mode="minimum")
    ps.figureTitle(ax, f"{MODEL} \u00b7 HERO LOSS VS EPOCHS", center=False)
    ps.legendBelow(fig, ax, ncol=2, pad=0.17)
    ps.save(fig, OUT / (LINEAGE["outPrefix"] + "hero-loss-vs-epochs.png"))
    print("saved hero-loss-vs-epochs.png", flush=True)

    # (c) hero merged: loss vs epochs + macro-F1 vs steps, one double canvas
    fig, (axl, axf) = ps.newFigure(2)
    ps.lossPanel(axl, [t[2] for t in tr], [t[1] for t in tr], COLOR,
                 label=f"train (/16, mean{W})", smooth=W,
                 evalEpochs=[t[0] for t in evl],
                 evalLosses=[t[1] for t in evl], evalLabel="eval",
                 ylabel="Loss")
    mel = min(evl, key=lambda t: t[1])
    ps.star(axl, mel[0], mel[1], COLOR)
    ps.annotBest(axl, mel[0], mel[1],
                 f"min eval {mel[1]:.4f}\nepoch {mel[0]:.2f}",
                 color=ps.TEXT, mode="minimum")
    ps.sectionLabel(axl, "LOSS VS EPOCHS")
    ps.f1Panel(axf, xs, ys, COLOR)
    ps.star(axf, best[0], best[1], COLOR)
    ps.annotBest(axf, best[0], best[1],
                 f"best {best[1]:.4f}\nstep {best[0]}",
                 color=ps.TEXT, mode="best")
    ps.sectionLabel(axf, "MACRO-F1 VS STEPS")
    ps.figureTitle(fig, f"{MODEL} \u00b7 HERO LOSS AND F1", center=True)
    ps.legendBelow(fig, axl, ncol=2, pad=0.17)
    ps.save(fig, OUT / (LINEAGE["outPrefix"] + "hero-loss-f1.png"))
    print("saved hero-loss-f1.png", flush=True)


if __name__ == "__main__":
    main()
