import numpy as np, pandas as pd, json
from scipy.optimize import minimize
from scipy.special import expit

d = pd.read_pickle("features.pkl")
report = json.load(open("../../artifacts/training_report_l1.json"))
first = pd.read_csv("first.csv", parse_dates=["first"])


def counts(y, a):
    h, f, m, c = [
        int(np.sum((y == i) & (a == j))) for i, j in [(1, 1), (0, 1), (1, 0), (0, 0)]
    ]
    return (
        h,
        f,
        m,
        c,
        round(2 * (h * c - f * m) / max(1, (h + m) * (m + c) + (h + f) * (f + c)), 4),
    )


def fit(x, y):
    mu = x.mean(0)
    std = x.std(0)
    std[std < 1e-8] = 1

    def scale(x):
        return np.c_[np.ones(len(x)), np.clip((x - mu) / std, -8, 8)]

    z = scale(x)

    def loss(b):
        v = z @ b
        return (np.logaddexp(0, v) - y * v).sum() + 5 * (b[1:] @ b[1:]), z.T @ (
            expit(v) - y
        ) + 10 * np.r_[0, b[1:]]

    r = minimize(
        loss,
        np.zeros(z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000},
    )
    assert r.success
    return lambda x: scale(x) @ r.x


dev = sorted(d.loc[~d.test, "tag"].str[:10].unique())
val = d.tag.str[:10].isin(dev[-6:])
print("validation", dev[-6:])
a = d[d.test & d.archive & d.oldx]
print("archive", len(a))
names = ["oldx", "end", "fill", "new", "delay"]
mask = (
    d.archive
    & d[names].all(axis=1)
    & d[["target", "old", "median", "two", "one", "raw", "lag"]].notna().all(axis=1)
)
print("train,val,test", sum(mask & ~d.test & ~val), sum(mask & val), sum(mask & d.test))
print(
    "coverage",
    pd.DataFrame(
        dict(
            all=d.test,
            archive=d.archive & d.oldx,
            target=d.target.notna(),
            new=d.new & d.target.notna(),
            common=mask,
        )
    )
    .loc[d.test]
    .groupby(d.tag[d.test].values)
    .sum(),
)
