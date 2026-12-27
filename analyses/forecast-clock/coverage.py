from panel import *

print("tag,full_grid,raw_target,available,archive,paired,common_with_95")
for x, g in d[d.test].groupby("tag"):
    common = mask[d.tag == x]
    n = {"2024-05-10": 7, "2003-10-29": 7, "2024-10-10": 5}[x[:10]]
    print(
        x,
        n * 288 - 95 - 12,
        g.target.notna().sum(),
        sum(g.new & g.target.notna()),
        sum(g.archive & g.oldx),
        sum(common),
        sum(common.iloc[95:]),
    )
print(
    "refit masks",
    [
        (v, sum(mask & u & (d.groupby("tag").cumcount() >= 95)))
        for v, u in [("train", ~d.test & ~val), ("val", val), ("test", d.test)]
    ],
)
for fld in ["raw", "target", "hist"]:
    print(
        fld, (d[mask & d.test][fld] >= 0.1).sum(), (d[mask & d.test][fld] >= 0.3).sum()
    )
