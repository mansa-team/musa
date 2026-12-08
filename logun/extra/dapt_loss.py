import glob
import json
import logging
import os
import plot_style as ps

logger = logging.getLogger(__name__)


def findTrainerStates(searchRoot: str) -> list[str]:
    pattern = os.path.join(
        searchRoot,
        "**",
        "trainer_state.json",
    )
    found = glob.glob(
        pattern,
        recursive=True,
    )
    found.sort()
    return found


def loadCurve(statePath: str) -> tuple[list[float], list[float], list[tuple[float, float]]]:
    with open(
        statePath,
        "r",
        encoding="utf-8",
    ) as handle:
        payload = json.load(handle,)
    history = payload.get(
        "log_history",
        [],
    )
    pairs = [
        (
            float(entry["epoch"]),
            float(entry["loss"]),
        )
        for entry in history
        if "epoch" in entry and "loss" in entry
    ]
    pairs.sort(key=lambda pair: pair[0],)
    epochs = [pair[0] for pair in pairs]
    losses = [pair[1] for pair in pairs]
    evals = [(float(entry["epoch"]), float(entry["eval_loss"]))
             for entry in history
             if entry.get("eval_loss") is not None and entry.get("epoch") is not None]
    evals.sort()
    return epochs, losses, evals


def plotStates(states: list[str], outDir: str) -> str:
    fig, (ax,) = ps.newFigure()
    curves = [loadCurve(path) for path in states]
    base = ps.LINEAGE_COLORS["DAPT-base"]
    # The bold run is the one with the lowest final eval loss.
    sel = min(range(len(curves)),
              key=lambda i: curves[i][2][-1][1] if curves[i][2] else float("inf"))
    epochs, losses, evals = curves[sel]
    ps.lossPanel(ax, epochs, losses, base, label="train (mean20)", smooth=20,
                 evalEpochs=[e for e, _ in evals],
                 evalLosses=[l for _, l in evals], evalLabel="eval")
    best = min(evals, key=lambda pair: pair[1])
    ps.star(ax, best[0], best[1], base)
    ps.annotBest(ax, best[0], best[1],
                 f"min eval {best[1]:.4f}\nepoch {best[0]:.2f}",
                 color=ps.TEXT, mode="minimum")
    ys = losses + [l for _, l in evals]
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or (abs(hi) * 0.1) or 1.0
    ax.set_ylim(lo - 0.05 * span, hi + 0.10 * span)
    ps.figureTitle(ax, "LOGUN-BASE \u00b7 DAPT LOSS VS EPOCHS", center=False)
    ps.legendBelow(fig, ax)
    pngPath = os.path.join(
        outDir,
        "dapt-base-loss.png",
    )
    ps.save(fig, pngPath)
    return pngPath


def loadToken() -> None:
    envPath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.environ.get("HF_TOKEN") or not os.path.exists(envPath):
        return
    for line in open(envPath, encoding="utf-8"):
        if line.startswith("HF_TOKEN="):
            os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()
            return


def hubStates() -> list[str]:
    """Download the DAPT trainer states when none are on disk."""
    from huggingface_hub import snapshot_download
    loadToken()
    root = snapshot_download("heitorrosa/logun-base",
                             allow_patterns=["dapt/checkpoint-*/trainer_state.json"])
    return findTrainerStates(root)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,)
    scriptDir = os.path.dirname(os.path.abspath(__file__),)
    searchRoot = os.path.dirname(os.path.dirname(os.path.dirname(scriptDir,),),)
    outDir = scriptDir
    os.makedirs(
        outDir,
        exist_ok=True,
    )
    states = [
        path
        for path in findTrainerStates(searchRoot,)
        if os.path.basename(os.path.dirname(path,)) != "checkpoint-8500"
    ]
    if not states:
        states = [path for path in hubStates()
                  if os.path.basename(os.path.dirname(path)) != "checkpoint-8500"]
    if not states:
        print(f"No trainer_state.json found under {searchRoot}")
    else:
        pngPath = plotStates(
            states,
            outDir,
        )
        logger.info(f"Plotted {len(states)} curves to {pngPath}")
        print(f"Wrote {pngPath} from {len(states)} files")
