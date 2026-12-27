"""Check sensitivity of the first 3-seed ensembles to leaving out a storm.

Run after sh replay.sh --refit. Use --train to refit the 22 training
deletions on CPU, or --score to include existing training deletions.
The default changes calibration only, without retraining.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
group = parser.add_mutually_exclusive_group()
group.add_argument("--train", action="store_true")
group.add_argument("--score", action="store_true")
args = parser.parse_args()
d = pd.read_pickle("features.pkl")
dev = sorted(d.tag[~d.test].str[:10].unique())
assert len(dev) == 28
mask = d[["oldx", "end", "fill", "new", "delay", "archive"]].all(axis=1)
mask &= d[["target", "old", "median", "two", "one", "raw", "lag"]].notna().all(axis=1)
keep = np.load("keep.npy")
assert np.array_equal(keep, (d.groupby("tag").cumcount().values >= 95)[mask])
z = d[mask].iloc[keep]
storm = z.tag.str[:10].to_numpy()
cal = np.isin(storm, dev[-6:])
test = z.test.to_numpy()
assert (cal.sum(), test.sum(), len(z)) == (12542, 5204, 54975)
f = pd.read_csv("first.csv", parse_dates=["first"])
windows = {}
for k, event in [("May", "2024-05-10/ABG"), ("Oct", "2024-10-10/ABG")]:
    first = f.loc[(f.tag == event) & (f.level == 0.1), "first"].item()
    lead = (first - z.index).total_seconds() / 60
    site = z.tag.to_numpy() == event
    windows[k] = site & (lead >= 42) & (lead <= 60)
    windows[k + "Prior"] = site & (lead > 60) & (lead <= 420)
assert [sum(x) for x in windows.values()] == [4, 10, 3, 72]


def inspect(mode, exc, name, p):
    use = cal & (storm != exc)
    for j, level in enumerate([0.1, 0.3]):
        y = z.target.to_numpy() >= level
        cutoff = np.quantile(p[use & ~y, j], 0.95, method="higher")
        a = p[:, j] > cutoff
        stats = dict(
            mode=mode, excluded=exc, inputs=name, level=level,
            hits=sum(a[test & y]), false=sum(a[test & ~y])
        )
        if j == 0:
            stats.update({k: sum(a[b]) for k, b in windows.items()})
        yield stats


def files(exc):
    return [Path(f"omissions/{exc}-{name}{s}.npy")
            for name in ("oldx", "new") for s in (1, 2, 3)]


if args.train:
    for exc in dev[:-6]:
        if not all(p.exists() for p in files(exc)):
            print("Excluding", exc, flush=True)
            subprocess.run([sys.executable, "refit.py", "--omit-training", exc], check=True)

full = args.train or args.score
data = []
for name in ["oldx", "new"]:
    for exc in ["all"] + (dev if full else dev[-6:]):
        train = exc in dev[:-6]
        prefix = f"omissions/{exc}-{name}" if train else name
        p = np.mean([np.load(f"{prefix}{s}.npy") for s in (1, 2, 3)], axis=0)
        assert p.shape == (len(z), 2) and np.isfinite(p).all()
        mode = "all" if exc == "all" else "training" if train else "calibration"
        data.extend(inspect(mode, exc, name, p))
frame = pd.DataFrame(data)
frame.to_csv("omission_scores.csv" if full else "cutoffs.csv", index=False)
for key, g in frame.groupby(["mode", "inputs", "level"]):
    print(*key, len(g), "hits", g.hits.min(), g.hits.max(),
          "false", g.false.min(), g.false.max())
    if key[2] == 0.1:
        print("May MayPrior Oct OctPrior May+Prior",
              *[int((g[k] > 0).sum()) for k in windows],
              int(((g.May > 0) & (g.MayPrior > 0)).sum()))
