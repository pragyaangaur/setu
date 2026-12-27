from audit import *
import itertools

events = test_events() + training_events()
for e, h in itertools.combinations(events, 2):
    if max(e.start, h.start) <= min(e.end, h.end):
        print("overlap", e.key, h.key)
for e in test_events():
    w = fetch_range(e.start, e.end)
    a = wind(w)
    v = causal(a)
    for s in ["ABG", "HYB"]:
        g = fetch_observatory(s, e.start, (e.end - e.start).days + 1)
        r = ground(g)
        for t in [0.1, 0.3]:
            hit = r.index[r.instant >= t]
            if not len(hit):
                continue
            i = pd.date_range(
                hit[0] - pd.Timedelta("60min"),
                hit[0] - pd.Timedelta("42min"),
                freq="min",
            )
            i = i[i.minute % 5 == 0]
            print(
                e.key,
                s,
                t,
                "potential",
                len(i),
                "usable wind",
                sum(v.rolling(96).count().min(axis=1).reindex(i) == 96),
            )
