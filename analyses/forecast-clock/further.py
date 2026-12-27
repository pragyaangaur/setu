"""Audit the stronger persistence variant and check identical aggregate counts."""

from panel import *

u = d[mask & d.test]
for t in (0.1, 0.3):
    y = u.target >= t
    for k in ("one", "raw", "new" + str(int(t * 100))):
        p = u[k].values
        assert np.isfinite(p).all()
        cut = np.sort(p[~y])[::-1][int(0.05 * sum(~y))]
        print(
            t,
            k,
            "cut, fixed, equal budget",
            cut,
            counts(y, p >= t) if k in ("one", "raw") else "",
            counts(y, p > cut),
        )
    print("original label, one", counts(u["hist"] >= t, u.one >= t))
keep = np.load("keep.npy")
z = d[mask].iloc[keep].copy()
validation = val[mask].values[keep]
test = z.test.values
flags = {}
for j, t in enumerate((0.1, 0.3)):
    y = z.target.values >= t
    for name in ("new", "indicator"):
        for seed in [1, 2, 3, 0]:
            p = np.mean(
                [
                    np.load(f"{name}{k}.npy")[:, j]
                    for k in ([seed] if seed else [1, 2, 3])
                ],
                axis=0,
            )
            c = np.quantile(p[validation & ~y], 0.95, method="higher")
            flag = p > c
            if seed == 0:
                flags[t, name] = flag
            for r in first[first.level == t].itertuples():
                if r.tag not in ["2024-05-10/ABG", "2024-10-10/ABG"]:
                    continue
                lead = (r.first - z.index).total_seconds() / 60
                q = (z.tag == r.tag) & (lead >= 42) & (lead <= 60)
                b = (z.tag == r.tag) & (lead > 60) & (lead <= 420)
                if name == "new" and t == 0.1:
                    print(
                        t,
                        r.tag,
                        seed,
                        "eligible",
                        sum(q & flag),
                        sum(q),
                        "prior",
                        sum(b & flag),
                        sum(b),
                    )
        print("ensemble", t, name, counts(y[test], flag[test]))
    print("different flags", t, sum((flags[t, "new"] != flags[t, "indicator"]) & test))
