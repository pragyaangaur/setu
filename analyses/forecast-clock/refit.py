"""Run the three original fits per input, or extra corrected fits with --extra-seeds."""

import argparse
from pathlib import Path
import torch, numpy as np, pandas as pd
from torch import nn

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--extra-seeds",
    action="store_true",
    help="Train only corrected inputs, using seeds 4 through 10.",
)
parser.add_argument(
    "--omit-training", metavar="STORM", help="Omit one training storm by ISO date and save separate 19-channel fits."
)
args = parser.parse_args()
extra = args.extra_seeds
omit = args.omit_training
if omit and extra:
    parser.error("Use --omit-training with the original seeds only.")
torch.set_num_threads(1 if omit else 4)
d = pd.read_pickle("features.pkl")
dev = sorted(d.loc[~d.test, "tag"].str[:10].unique())
if omit:
    if omit not in dev[:-6]:
        parser.error("Expected a training storm from " + ", ".join(dev[:-6]))
    Path("omissions").mkdir(exist_ok=True)
val = d.tag.str[:10].isin(dev[-6:])
mask = (
    d.archive
    & d[["oldx", "end", "fill", "new", "delay"]].all(axis=1)
    & d[["target", "old", "median", "two", "one", "raw", "lag"]].notna().all(axis=1)
)
d = d[mask].copy()
tr = (~val[mask] & ~d.test).values
if omit:
    tr = tr & (d.tag.str[:10].to_numpy() != omit)
y = torch.tensor(
    np.stack([(d.target >= t).values for t in [0.1, 0.3]], 1), dtype=torch.float
)
for name in ["new"] if extra else ["oldx", "new", "indicator"]:
    if omit and name == "indicator":
        continue
    z = pd.read_pickle("features.pkl")
    pref = "new" if name == "indicator" else name
    x = z[
        [pref + "_last" + str(j) for j in range(20 if name == "indicator" else 19)]
    ].values
    # Only use windows with full in-record history.
    ok = mask.values & (z.groupby("tag").cumcount().values >= 95)
    assert np.all(z.tag.values[ok] == z.tag.values[np.flatnonzero(ok) - 95])
    x = np.lib.stride_tricks.sliding_window_view(x, 96, axis=0)[ok[95:]].astype(
        "float32"
    )
    keep = ok[mask.values]
    fit = tr[keep]
    # one scaler per channel, estimated over training windows
    avg = x[fit].mean((0, 2), dtype="float64", keepdims=True)
    sd = x[fit].std((0, 2), dtype="float64", keepdims=True)
    x = torch.from_numpy(
        np.clip((x - avg) / np.maximum(sd, 1e-6), -8, 8).astype("float32")
    )
    assert torch.isfinite(x).all()
    labels = y[keep]
    print(name, len(x), fit.sum(), flush=True)
    for seed in range(4, 11) if extra else [1, 2, 3]:
        torch.manual_seed(seed)
        layers = []
        for j in range(5):
            layers.extend(
                [
                    nn.Conv1d(24 if j else x.shape[1], 24, 3, dilation=2**j),
                    nn.ReLU(),
                    nn.Dropout(0.15),
                ]
            )
        model = nn.Sequential(*layers, nn.Conv1d(24, 2, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        ix = np.flatnonzero(fit)
        for epoch in range(8):
            for b in torch.tensor(ix)[torch.randperm(len(ix))].split(256):
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(x[b])[:, :, -1], labels[b]
                )
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(b)[:, :, -1] for b in x.split(256)]).numpy()
        prefix = f"omissions/{omit}-" if omit else ""
        np.save(f"{prefix}{name}{seed}.npy", p)
        print(seed, flush=True)
if omit:
    np.testing.assert_array_equal(np.load("keep.npy"), keep)
else:
    np.save("keep.npy", keep)
