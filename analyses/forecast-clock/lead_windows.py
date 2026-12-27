"""Compare raw first-crossing coverage under the support of two outcome clocks."""

from panel import d, mask, np, first, pd, counts, report, val
from audit import ground, test_events, fetch_observatory, fetch_range, advection_delay_s
import sys

u = d[mask & d.test]
for t, l in [(0.1, "10"), (0.3, "30")]:
    cut = report["thresholds"][str(t)]["60min"]["probability_cut"]
    print("threshold, cut", t, cut)
    for prev, nxt in [("end", "fill"), ("fill", "new")]:
        print(
            "switches", prev, nxt, ((u[prev + l] >= cut) != (u[nxt + l] >= cut)).sum()
        )
    for e in test_events():
        delay = advection_delay_s(fetch_range(e.start, e.end))
        for station in ["ABG", "HYB"]:
            tag = e.key + "/" + station
            r = first[(first.tag == tag) & (first.level == t)]
            if r.empty:
                continue
            onset = r.iloc[0]["first"]
            data = u[u.tag == tag]
            for low, high in [(42, 60), (54, 72)]:
                lead = (onset - data.index).total_seconds() / 60
                x = data[(lead >= low) & (lead <= high)]
                if x.empty:
                    continue
                margin = delay[onset] / 60 - (onset - x.index[-1]).total_seconds() / 60
                print(
                    tag,
                    low,
                    high,
                    x.index.strftime("%H:%M").tolist(),
                    "margin",
                    round(margin, 3),
                    "archive labels",
                    int(sum(x["hist"] >= t)),
                    "max probabilities",
                    [
                        (m, round(x[m + l].max(), 6), int(sum(x[m + l] >= cut)))
                        for m in ["oldx", "new"]
                    ],
                )
        # Reconstruct the same uncentered outcome but offset by 12 minutes.
    matched = []
    for e in test_events():
        for station in ["ABG", "HYB"]:
            data = u[u.tag == e.key + "/" + station].copy()
            if data.empty:
                continue
            g = fetch_observatory(station, e.start, (e.end - e.start).days + 1)
            data["raw72"] = ground(g).raw.shift(-72).reindex(data.index)
            matched.append(data)
    z = pd.concat(matched).dropna(subset=["raw72"])
    for clock in ["hist", "raw72", "target"]:
        print(
            "same grid",
            len(z),
            clock,
            "hits false misses correct negatives HSS",
            counts(z[clock] >= t, z["new" + l] >= cut),
        )
    print(
        "labels changed hist to raw72, raw72 to target",
        sum((z["hist"] >= t) != (z.raw72 >= t)),
        sum((z.raw72 >= t) != (z.target >= t)),
    )
if "--refit" in sys.argv:
    keep = np.load("keep.npy")
    z = d[mask].iloc[keep].copy()
    validation = val[mask].values[keep]
    for j, t in enumerate([0.1, 0.3]):
        p = np.mean([np.load(f"new{k}.npy")[:, j] for k in [1, 2, 3]], axis=0)
        c = np.quantile(p[validation & (z.target < t)], 0.95, method="higher")
        flag = p > c
        for r in first[first.level == 0.1].itertuples():
            if r.tag not in ["2024-05-10/ABG", "2024-10-10/ABG"]:
                continue
            lead = (r.first - z.index).total_seconds() / 60
            b = (z.tag == r.tag) & (lead > 60) & (lead <= 420)
            print(
                t,
                r.tag,
                "prior to 0.1 window, alarms / eligible",
                sum(b & flag),
                sum(b),
            )
