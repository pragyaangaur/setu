from panel import *

for t, l in [(0.1, "10"), (0.3, "30")]:
    u = d[mask & d.test]
    y = u.target >= t
    cut = report["thresholds"][str(t)]["60min"]["probability_cut"]
    flags = u["new" + l] >= cut
    print("target", t)
    for group in (u.past >= t, u.past < t, u.past.isna()):
        print("by recent disturbance", sum(group), counts(y[group], flags[group]))
    for name in ["oldx", "end", "new", "delay"]:
        x = u[name + l] >= cut
        firsts = []
        for r in first[first.level == t].itertuples():
            if r.tag not in set(u.tag):
                continue
            lead = (r.first - u.index).total_seconds() / 60
            g = (u.tag == r.tag) & (lead >= 42) & (lead <= 60)
            firsts.append((sum(g), sum(g & x)))
        print(name, firsts)
    print(
        "qualifying wind only",
        sum(d.test & d.new & d.target.notna()),
        counts(
            d.target[d.test & d.new & d.target.notna()] >= t,
            d["new" + l][d.test & d.new & d.target.notna()] >= cut,
        ),
    )
