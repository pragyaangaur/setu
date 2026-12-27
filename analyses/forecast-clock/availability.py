"""Run in this directory using the same local offline inputs as audit.py.
Named rows are a timing diagnostic only. There is no identified upstream driver."""

from audit import (
    pd,
    np,
    fetch_range,
    advection_delay_s,
    training_events,
    test_events,
    MIN_TIMESHIFT_S,
    MAX_TIMESHIFT_S,
    fetch_observatory,
    ground,
    wind,
    causal,
)


def mins(t):
    return pd.Timedelta(minutes=t)


rows = []
for group, events in [("test", test_events()), ("development", training_events())]:
    for e in events:
        w = fetch_range(e.start, e.end)
        delay = advection_delay_s(w).reindex(w.index) / 60
        delay = delay.where(delay.between(MIN_TIMESHIFT_S / 60, MAX_TIMESHIFT_S / 60))
        v = causal(wind(w))
        complete = v.rolling(96).count().min(axis=1) == 96
        series = {
            s: ground(fetch_observatory(s, e.start, (e.end - e.start).days + 1)).instant
            for s in ["ABG", "HYB"]
        }
        for level in [0.1, 0.3]:
            t = []
            for station, r in series.items():
                hits = r >= level
                if group == "development":
                    hits &= r.shift(1).rolling(60, min_periods=60).max() < level
                if hits.any():
                    t.append((r.index[hits][0], station))
            if not t:
                continue
            start, station = min(t)
            last = (start - mins(42)).floor("5min")
            issues = pd.date_range((start - mins(60)).ceil("5min"), last, freq="5min")
            for lag in [0, 10, 20]:
                b = start - mins(lag)
                travel = delay.get(b, np.nan)
                for latency in [0, 10]:
                    lead = (start - last) / mins(1)
                    available = travel + lag - latency - lead
                    valid = complete.reindex(issues - mins(latency), fill_value=False)
                    rows.append(
                        [
                            group,
                            e.key,
                            station,
                            start,
                            level,
                            lag,
                            latency,
                            lead,
                            travel,
                            available,
                            valid.sum(),
                            sum(
                                ok and (start - i) / mins(1) <= travel + lag - latency
                                for i, ok in zip(issues, valid)
                            ),
                        ]
                    )
d = pd.DataFrame(
    rows,
    columns="group event station onset level response latency lastlead travel slack windows usable".split(),
)
d.to_csv("availability.csv", index=False)
print(d.query("group=='test' and latency==0 and level==0.1").to_string(index=False))
for key, g in d.groupby(["group", "level", "response", "latency"]):
    print(
        key,
        "events, delay valid, window available, row early, both",
        len(g),
        g.slack.count(),
        sum(g.windows > 0),
        sum(g.slack >= 0),
        sum(g.usable > 0),
    )
