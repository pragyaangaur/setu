"""Vary the negative-row calibration budget without fitting new models."""

from panel import d, first, mask, val, counts, np

keep = np.load("keep.npy")
z = d[mask].iloc[keep].copy()
v = val[mask].values[keep]
test = z.test.values
assert not (test & v).any()
p = np.mean([np.load(f"new{k}.npy")[:, 0] for k in (1, 2, 3)], axis=0)
pos = z.target.values >= 0.1
for budget in (0.01, 0.025, 0.05, 0.075, 0.1):
    cut = np.quantile(p[v & ~pos], 1 - budget, method="higher")
    flag = p > cut
    print(
        "budget, cutoff, hits false misses correct negative HSS",
        budget,
        cut,
        counts(pos[test], flag[test]),
    )
    for r in first[first.level == 0.1].itertuples():
        if r.tag not in ("2024-05-10/ABG", "2024-10-10/ABG"):
            continue
        lead = (r.first - z.index).total_seconds() / 60
        during = (z.tag == r.tag) & (lead >= 42) & (lead <= 60)
        before = (z.tag == r.tag) & (lead > 60) & (lead <= 420)
        assert test[during | before].all()
        print(
            r.tag,
            "alarms/eligible",
            sum(flag & during),
            sum(during),
            "prior alarms/eligible",
            sum(flag & before),
            sum(before),
            z.index[before & flag].strftime("%H:%M").tolist(),
        )
