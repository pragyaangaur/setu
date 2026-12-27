import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root)]
import numpy as np, pandas as pd
from setu.ml.dataset import *
from setu.data.omni import advection_delay_s, MIN_TIMESHIFT_S, MAX_TIMESHIFT_S
from setu.data.storms import test_events, training_events
from setu.ml.model import GICNet
from setu.ml.train import quantile_exceedance
from setu.ml.calibration import QuantileCalibrator
from setu.ml.features import RAW_INPUTS
import requests, warnings

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def offline(*a, **k):
    raise RuntimeError("uncached data")


requests.get = offline
art = root / "artifacts"
net = GICNet.load(art / "gicnet_l1.npz")
sc = Standardiser.from_state(np.load(art / "scaler_l1.npz"))
cal = QuantileCalibrator.from_state(np.load(art / "calibrator_l1.npz"))


def forward(x):
    z = sc.transform(x.reshape(-1, 19)).reshape(x.shape).transpose(0, 2, 1)
    q = cal.calibrate(net.forward(z, training=False))[:, 2]
    return np.stack([quantile_exceedance(q, t) for t in (0.1, 0.3)], 1)


def ground(g):
    g = g[["bx", "by"]]
    c = to_disturbance(g)
    d = g - g.rolling("6h", min_periods=1).median()

    def rate(v, k):
        return np.hypot(v.bx.diff(k), v.by.diff(k)) / (60 * k)

    def legacy(v):
        z = pd.Series(dbdt(*v.ffill().bfill().values.T, 60), index=g.index)
        return (
            z.mask(v.isna().any(axis=1))
            .rolling(15, center=True, min_periods=8)
            .max()
            .resample("5min")
            .max()
        )

    return pd.DataFrame(
        dict(
            old=legacy(c),
            median=legacy(d),
            two=rate(d, 2).rolling(19).max(),
            one=rate(d, 1).rolling(19).max(),
            raw=rate(g, 2).rolling(19).max(),
            instant=rate(g, 2),
        )
    )


def wind(w):
    delay = advection_delay_s(w)
    a = w.loc[delay.between(MIN_TIMESHIFT_S, MAX_TIMESHIFT_S)].copy()
    a.index = a.index - pd.to_timedelta(delay.loc[a.index].values, unit="s")
    a = a[~a.index.duplicated(keep="last")].sort_index()
    return a


def causal(a, until=None):
    m = a.resample("1min", closed="right", label="right").mean()
    if until is not None:
        m = m.reindex(pd.date_range(m.index[0], until, freq="min"))
    v = build_features(m.ffill(limit=30))
    v["missing"] = m[RAW_INPUTS].isna().any(axis=1).astype(float)
    return v.resample("5min", closed="right", label="right").mean()


def block(v, idx):
    b = v.reindex(idx).values
    return np.lib.stride_tricks.sliding_window_view(b, 96, axis=0).transpose(0, 2, 1)


def check(a, g, t):
    # Change every future value while keeping time stamps fixed.
    b = a.copy()
    b.loc[b.index > t, :] = 777
    h = g.copy()
    h.loc[h.index > t, :] = 9999
    for w, x in [(b, h), (a.loc[:t], g.loc[:t])]:
        i = pd.date_range(end=t, periods=96, freq="5min")
        p, q = [v.reindex(i).values for v in (causal(a), causal(w, t))]
        np.testing.assert_allclose(p, q, atol=1e-10)
        np.testing.assert_allclose(
            forward(p[None, :, :19]), forward(q[None, :, :19]), atol=1e-8
        )
        np.testing.assert_allclose(
            ground(g).loc[t, ["two", "one", "raw"]],
            ground(x).loc[t, ["two", "one", "raw"]],
        )
    return [ground(x).loc[t, "old"] for x in (g, h)]


def main():
    rows = []
    tests = []
    onsets = []
    for e in test_events() + training_events():
        print(e.key, flush=True)
        test = e in test_events()
        w = fetch_range(e.start, e.end)
        a = wind(w)
        o = build_features(fill_gaps(to_l1_time_base(w))).resample("5min").mean()
        v = causal(a)
        for s in ["ABG", "HYB"]:
            g = fetch_observatory(s, e.start, (e.end - e.start).days + 1)
            assert (g.index.to_series().diff().dropna() == pd.Timedelta("1min")).all()
            r = ground(g)
            idx = g.index.intersection(o.index)
            assert (idx.to_series().diff().dropna() == pd.Timedelta("5min")).all()
            times = idx[95:]
            df = r.reindex(times).copy()
            df["target"] = r.raw.shift(-60).reindex(times)
            df["hist"] = r.old.shift(-60).reindex(times)
            df["archive"] = np.logical_and.reduce(
                [r.old.shift(-i).reindex(times).notna() for i in [0, 30, 45, 60, 90]]
            )
            df.iloc[-18:, df.columns.get_loc("archive")] = False
            df["lag"] = r.raw.shift(10).reindex(times)
            df["past"] = r.instant.rolling(60).max().reindex(times)
            df["tag"] = e.key + "/" + s
            df["test"] = test
            for t in [0.1, 0.3]:
                hits = r.index[r.instant >= t]
                if len(hits):
                    onsets.append((e.key + "/" + s, t, hits[0]))
            for name, z in [
                ("oldx", o),
                ("end", o.shift(1)),
                (
                    "fill",
                    build_features(a.resample("1min").mean().ffill(limit=30))
                    .resample("5min")
                    .mean()
                    .shift(1),
                ),
                ("new", v),
                ("delay", v.shift(2)),
            ]:
                x = block(z, idx)
                ok = np.isfinite(x).all(axis=(1, 2))
                df[name] = ok
                if test:
                    p = (
                        np.concatenate(
                            [
                                forward(b[:, :, :19])
                                for b in np.array_split(x[ok], max(1, ok.sum() // 128))
                                if len(b)
                            ]
                        )
                        if ok.any()
                        else np.empty((0, 2))
                    )
                    df.loc[ok, [name + "10", name + "30"]] = p
                    if name == "new":
                        for t in times[ok][::300]:
                            tests.append([e.key, s, t, *check(a, g, t)])
                for n, u in [
                    ("last", x[:, -1]),
                    ("avg", x[:, -12:].mean(1)),
                    ("long", x.mean(1)),
                ]:
                    for j in range(u.shape[1]):
                        df[f"{name}_{n}{j}"] = u[:, j]
                df = df.copy()
            rows.append(df)
    pd.concat(rows).to_pickle("features.pkl")
    pd.DataFrame(tests).to_csv("invariance.csv", index=False)
    pd.DataFrame(onsets, columns=["tag", "level", "first"]).to_csv(
        "first.csv", index=False
    )


if __name__ == "__main__":
    main()
