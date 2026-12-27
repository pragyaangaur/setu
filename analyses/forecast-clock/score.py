from panel import *

for t, l in [(0.1, "10"), (0.3, "30")]:
    print("\nLEVEL", t)
    rep = report["thresholds"][str(t)]["60min"]
    cut = rep["probability_cut"]
    for k, x in [("model", a["oldx" + l] >= cut), ("persistence", a.old >= t)]:
        q = counts(a["hist"] >= t, x)
        print(k, q)
        assert q[:4] == tuple(
            (rep if k == "model" else rep["persistence"])[v]
            for v in ["hits", "false_alarms", "misses", "correct_rejections"]
        )
    u = d[mask & d.test].copy()
    y = u.target >= t
    for k in ["old", "median", "two", "one", "raw", "lag"] + names:
        flag = u[k] >= t if k not in names else u[k + l] >= cut
        print(
            k,
            counts(u["hist"] >= t, flag),
            counts(y, flag),
            sum(flag != (u.old >= t if k not in names else u["oldx" + l] >= cut)),
        )
    for k in ["raw", "lag"] + names + ["indicator"]:
        if k in ["raw", "lag"]:
            v = d[k]
        else:
            pref = ("new" if k == "indicator" else k) + "_"
            cols = [
                c
                for c in d
                if c.startswith(pref) and (k == "indicator" or not c.endswith("19"))
            ]
            x = d[cols].values
            tr = mask & ~d.test & ~val
            model = fit(x[tr], (d.target.values[tr] >= t).astype(float))
            v = pd.Series(model(x), index=d.index)
        neg = v[mask & val & (d.target < t)]
        c = np.quantile(neg, 0.95, method="higher")
        u[k + "flag"] = v[mask & d.test].values > c
        print("refit", k, round(c, 5), sum(neg > c), len(neg), counts(y, u[k + "flag"]))
        # Matched retrospective ROC point with deterministic tie handling, stop before exceeding budget.
        b = int(0.05 * sum(~y))
        z = v[mask & d.test].values
        threshold = np.sort(z[~y])[::-1][b]
        print("roc", k, counts(y, z > threshold))
    for tag, b in u.groupby("tag"):
        print(
            tag,
            len(b),
            sum(b.target >= t),
            *[
                counts(b.target >= t, p)[:2]
                for p in (
                    b.old >= t,
                    b.raw >= t,
                    b["oldx" + l] >= cut,
                    b["new" + l] >= cut,
                    b.indicatorflag,
                )
            ],
        )
    for r in first[first.level == t].itertuples():
        if r.tag not in set(d[d.test].tag):
            continue
        b = u[u.tag == r.tag]
        lead = (r.first - b.index).total_seconds() / 60
        z = b[(lead >= 42) & (lead <= 60)]
        print(
            "onset",
            r.tag,
            len(z),
            sum(z["new" + l] >= cut),
            sum(z.indicatorflag),
            sum(z.raw >= t),
        )
    u.to_csv(
        "events" + l + ".csv",
        columns=[
            "tag",
            "target",
            "hist",
            "old",
            "raw",
            "oldx" + l,
            "new" + l,
            "indicatorflag",
            "rawflag",
        ],
    )
v = pd.read_csv("invariance.csv")
print("invariance", len(v), np.sum(~np.isclose(v["3"], v["4"], equal_nan=True)))
