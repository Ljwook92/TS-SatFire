"""Plot observed and predicted same-day AF for two archived official test dates."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch


def example_rows(rows):
    excess = rows.assign(excess=rows.fp - rows.fn).query("excess > 0").sort_values(["event", "date"])
    if excess.empty:
        raise ValueError("No net overprediction cases")
    typical = excess.loc[(excess.excess - excess.excess.median()).abs().idxmin()]
    largest = excess.loc[excess.excess.idxmax()]
    return [("Median excess case", typical), ("Largest excess case", largest)]


def draw(axes, actual, predicted, known, name, row):
    hit = known & actual & predicted
    extra = known & ~actual & predicted
    missed = known & actual & ~predicted
    r,c = np.where(hit | extra | missed)
    bounds = [max(c.min()-5,0)-.5, min(c.max()+5,known.shape[1]-1)+.5,
              min(r.max()+5,known.shape[0]-1)+.5, max(r.min()-5,0)-.5]
    colors = ["#f8f9f6","#144e65","#db7824","#7755a6","#c9cdd0"]
    overlay = np.select([~known,hit,extra,missed],[4,1,2,3],default=0)
    maps = [np.where(~known,4,actual.astype(int)),np.where(~known,4,predicted.astype(int)),overlay]
    titles = [f"Observed AF  |  {hit.sum()+missed.sum():,} pixels",
              f"Predicted AF  |  {hit.sum()+extra.sum():,} pixels",
              f"Overlap {hit.sum():,}   /   Extra {extra.sum():,}   /   Missed {missed.sum():,}"]
    for ax, arr, title in zip(axes,maps,titles):
        ax.imshow(arr,cmap=ListedColormap(colors),vmin=-.5,vmax=4.5,interpolation="nearest")
        ax.set(xlim=bounds[:2],ylim=bounds[2:],title=title,xlabel="Crop column")
    axes[0].set_ylabel(f"{name}\n{row.event}  |  {row.date}\nCrop row")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    run = args.run
    snap = Path((run/"source").read_text().strip())/"lengths_2_4_6/code"
    sys.path[:0] = list(map(str,(run,snap,snap/"shared")))
    from clean_ts4 import dataset
    from window_run import NightViT
    table = pd.read_csv(run/"test_dates.csv",dtype={"event":str}).query("task == 'AF' and model == 'clean'")
    if (len(table),table.event.nunique(),*table[["tp","fp","fn"]].sum()) != (85,17,51183,23121,2920):
        raise ValueError("Cohort or archived counts differ from requested evaluation")
    data = dataset(run/"cache",["test_af"],set(table[["task","event","date"]].itertuples(index=False,name=None)))
    lut = {(e,slots[-1].date):i for i,(e,_,slots) in enumerate(data.windows)}
    ck = torch.load(run/"best.pt",map_location="cpu",weights_only=True)
    net = NightViT(ts=4).eval()
    net.load_state_dict(ck["model"])
    fig, axes = plt.subplots(2,3,figsize=(15,9),layout="constrained")
    for group,(name,row) in zip(axes,example_rows(table)):
        x,y,*_ = data[lut[row.event,row.date]]
        with torch.inference_mode():
            predicted = net(x[:1],0)[0,-1].sigmoid().ge(.5).numpy()
        actual, known = y[0,-1].numpy(), y[2,-1].numpy()
        counts = ((known & predicted & actual).sum(), (known & predicted & ~actual).sum(),
                  (known & ~predicted & actual).sum())
        print(name,row.event,row.date,"CPU replay TP/FP/FN",counts,"archived",(row.tp,row.fp,row.fn))
        draw(group,actual,predicted,known,name,row)
    fig.suptitle("Same-day active fire  |  TS=4 day + night ViT  |  threshold 0.5",fontsize=17)
    axes[1,1].legend(handles=[Patch(color=c,label=s) for c,s in [
        ("#144e65","Both"),("#db7824","Predicted only"),("#7755a6","Observed only"),("#c9cdd0","Unknown")]],
        loc="upper center", bbox_to_anchor=(.5,-.19), ncol=4,frameon=False)
    fig.savefig(args.output,dpi=160,bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
