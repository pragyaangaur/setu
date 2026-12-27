from panel import *

keep = np.load("keep.npy")
z = d[mask].iloc[keep].copy()
validation = val[mask].values[keep]
test = z.test.values
assert sum(validation & test) == 0
print("counts", sum(~validation & ~test), sum(validation), sum(test))
for j, t in enumerate([0.1, 0.3]):
    print("level", t)
    y = z.target.values >= t
    for name in ["raw", "oldx", "new", "indicator"]:
        for seed in [0] if name == "raw" else [1, 2, 3, 0]:
            if name == "raw":
                p = z.raw.values
            else:
                p = np.mean(
                    [
                        np.load(f"{name}{k}.npy")[:, j]
                        for k in ([seed] if seed else [1, 2, 3])
                    ],
                    axis=0,
                )
            c = np.quantile(p[validation & ~y], 0.95, method="higher")
            flag = p > c
            b = int(0.05 * sum(test & ~y))
            roc = np.sort(p[test & ~y])[::-1][b]
            print(
                name,
                seed,
                "val false",
                sum(flag & validation & ~y),
                sum(validation & ~y),
                "test",
                counts(y[test], flag[test]),
                "cap",
                counts(y[test], p[test] > roc),
            )
            if seed == 0:
                for r in first[first.level == t].itertuples():
                    if r.tag not in set(z[test].tag):
                        continue
                    lead = (r.first - z.index).total_seconds() / 60
                    q = (z.tag == r.tag) & (lead >= 42) & (lead <= 60)
                    print("onset", r.tag, sum(q), sum(q & flag))
