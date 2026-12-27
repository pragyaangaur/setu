"""After the offline replay, rerun each forecast with all later rows removed."""

from audit import (
    wind,
    fetch_range,
    test_events,
    fetch_observatory,
    causal,
    forward,
    pd,
    np,
)
from panel import d, mask, report

cuts = np.array(
    [report["thresholds"][t]["60min"]["probability_cut"] for t in ("0.1", "0.3")]
)
u = d[mask & d.test]
n = 0
nr = 0
dx = dp = dg = 0
for e in test_events():
    a = wind(fetch_range(e.start, e.end))
    v = causal(a)
    station = {
        s: fetch_observatory(s, e.start, (e.end - e.start).days + 1)
        for s in ["ABG", "HYB"]
    }
    eligible = u[u.tag.str.startswith(e.key)]
    issues = eligible.index.unique().sort_values()
    print(e.key, len(eligible), len(issues), flush=True)
    for t in issues:
        rows = eligible.loc[[t]]
        times = pd.date_range(end=t, periods=96, freq="5min")
        x = causal(a.loc[:t], t).reindex(times).values
        z = v.reindex(times).values
        assert np.isfinite(x).all()
        dx = max(dx, float(abs(x - z).max()))
        np.testing.assert_allclose(x, z, atol=1e-10, rtol=1e-10)
        p = forward(x[None, :, :19])[0]
        for r in rows.itertuples():
            pr = np.array([r.new10, r.new30])
            dp = max(dp, float(abs(pr - p).max()))
            np.testing.assert_allclose(pr, p, atol=1e-6, rtol=1e-6)
            assert np.array_equal(pr >= cuts, p >= cuts)
            g = station[r.tag.split("/")[-1]].loc[:t, ["bx", "by"]]
            # Only trailing operations are inputs. Rebuild the detrended series from its necessary prefix.
            q = g.iloc[-380:]
            residual = q - q.rolling("6h", min_periods=1).median()

            def rate(y, k):
                return np.hypot(y.bx.diff(k), y.by.diff(k)).iloc[-19:].max(
                    skipna=False
                ) / (60 * k)

            vv = np.array([rate(residual, 2), rate(residual, 1), rate(q, 2)])
            original = np.array([r.two, r.one, r.raw])
            dg = max(dg, float(abs(vv - original).max()))
            np.testing.assert_allclose(vv, original, rtol=1e-10, atol=1e-10)
            assert np.array_equal(
                vv[:, None] >= [0.1, 0.3], original[:, None] >= [0.1, 0.3]
            )
            nr += 1
        n += 1
assert nr == 5608
print(
    "PASS distinct storm-times, station-times, max discrepancies in inputs, probability, ground",
    n,
    nr,
    dx,
    dp,
    dg,
)
