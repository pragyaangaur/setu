from audit import *
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--all-issues", action="store_true", help="Check every common issue and count alarm changes")
full = parser.parse_args().all_issues
cuts = np.array([0.20, 0.02])
errors = np.zeros((2, 2))
changes = np.zeros((2, 2), dtype=int)

d = pd.read_pickle("features.pkl")
common = (
    d.test
    & d.archive
    & d[["oldx", "end", "fill", "new", "delay"]].all(axis=1)
    & d[["target", "old", "median", "two", "one", "raw", "lag"]].notna().all(axis=1)
)


def archived(a):
    m = (
        a.resample("1min")
        .mean()
        .interpolate(method="time", limit=3, limit_area="inside")
    )
    return build_features(fill_gaps(m)).resample("5min").mean()


rows = []
for e in test_events():
    a = wind(fetch_range(e.start, e.end))
    for s in ["ABG", "HYB"]:
        g = fetch_observatory(s, e.start, (e.end - e.start).days + 1)
        issues = d[common & (d.tag == e.key + "/" + s)].index
        for t in (issues if full else issues[::100]):
            times = pd.date_range(end=t, periods=96, freq="5min")
            b = a.copy()
            b.loc[b.index > t, "bz_gsm"] += 5
            z = g.copy()
            z.loc[z.index > t, "bx"] += 100
            h = g.copy()
            h.loc[h.index > t + pd.Timedelta("12min"), "bx"] += 100

            def features(f):
                return f.reindex(times).values

            x = features(causal(a))
            y = features(causal(b))
            q = features(causal(a.loc[:t], t))
            for variant, m in enumerate([y, q]):
                np.testing.assert_allclose(x, m, atol=1e-8, rtol=0)
                base = forward(x[None, :, :19])
                trial = forward(m[None, :, :19])
                np.testing.assert_allclose(base, trial, atol=1e-8, rtol=0)
                errors[variant] = np.maximum(errors[variant], [np.max(abs(x-m)), np.max(abs(base-trial))])
                np.testing.assert_array_equal(base >= cuts, trial >= cuts)
            for other in [z, h, g.loc[:t]]:
                np.testing.assert_allclose(
                    ground(g).loc[t, ["two", "one", "raw"]],
                    ground(other).loc[t, ["two", "one", "raw"]],
                    atol=0, rtol=0,
                )
            old, alt = [features(archived(w)) for w in (a, b)]
            p = forward(np.stack([old, alt]))
            np.testing.assert_allclose(
                p[0],
                d.loc[
                    (d.tag == e.key + "/" + s) & (d.index == t), ["oldx10", "oldx30"]
                ].values[0],
                atol=1e-6,
            )
            before, after = p >= cuts
            changes[0] += ~before & after
            changes[1] += before & ~after
            rows.append(
                [
                    e.key,
                    s,
                    t,
                    np.max(abs(old - alt)),
                    *abs(p[0] - p[1]),
                    *[ground(v).loc[t, "old"] for v in [g, z, h]],
                ]
            )
r = pd.DataFrame(
    rows, columns="storm station time inputs prob10 prob30 old jump late".split()
)
r.to_csv("perturb_all.csv" if full else "perturb.csv", index=False)
if full:
    assert len(r) == common.sum() == 5608
    print("Maximum feature and probability differences for perturbation and truncation", errors.tolist())
    print("Archived alarms added and removed at 0.1 and 0.3 nT/s", changes.tolist())
    print("Corrected alarms unchanged at both thresholds")
print(
    len(r),
    (r.inputs > 1e-8).sum(),
    (r.prob10 > 1e-6).sum(),
    (r.prob30 > 1e-6).sum(),
    ((r.old - r.jump).abs() > 1e-8).sum(),
    ((r.old - r.late).abs() > 1e-8).sum(),
)
