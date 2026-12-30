from panel import *

for t, l in [(0.1, "10"), (0.3, "30")]:
    u = d[mask & d.test]
    y = u.target >= t
    cut = report["thresholds"][str(t)]["60min"]["probability_cut"]
    print(t, "retrospective FPR cap")
    for k in ["raw", "oldx" + l, "end" + l, "new" + l, "delay" + l]:
        z = u[k].values
        threshold = np.sort(z[~y])[::-1][int(0.05 * sum(~y))]
        print(k, threshold, counts(y, z > threshold))
    a, b, c = [u[k + l] >= cut for k in ["oldx", "end", "new"]]
    print("switches", sum(a != b), sum(b != c), sum(a != c))
    for r in first[first.level == t].itertuples():
        x = u[u.tag == r.tag]
        if x.empty:
            continue
        z = x.loc[r.first - pd.Timedelta("60min") : r.first - pd.Timedelta("42min")]
        print("onset", r.tag, len(z), z["new" + l].max(), z.new_last14.max())
        if len(z):
            h = x.loc[r.first - pd.Timedelta("60min") : r.first + pd.Timedelta("60min")]
            print(
                "first over 10 nPa",
                h.index[h.new_last14 > 10][:1],
                "alert",
                h.index[h["new" + l] >= cut][:1],
            )
    for key, g in u.groupby(u.tag.str[:10]):
        print(
            key,
            "eligible",
            len(g),
            "persistence",
            counts(g.target >= t, g.raw >= t),
            "net",
            counts(g.target >= t, g["new" + l] >= cut),
        )
    # Each of the last 12 bins averages five binary minute flags.
    # Compare integer counts so a value at the cutoff stays eligible.
    minutes = 60 * u.new_avg19
    missing = np.rint(minutes)
    np.testing.assert_allclose(minutes, missing, rtol=0, atol=1e-10)
    missing = missing.astype(int)
    for limit in (12, 30, 48):
        keep = missing <= limit
        print("gate", limit / 60, keep.sum(), sum(y & keep), counts(y, keep & c))
print("invariance finite", pd.read_csv("invariance.csv").dropna().shape)
