"""Validate matching across both thresholds and the full perturbation replay."""

import csv
from collections import Counter


def read(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


p = read("perturb_all.csv")
keys = {(r["storm"] + "/" + r["station"], r["time"]) for r in p}
assert len(keys) == len(p) == 5608
for k, cut in [(10, 0.2), (30, 0.02)]:
    g = read(f"events{k}.csv")
    assert len(g) == len(keys) and {(r["tag"], r["time"]) for r in g} == keys
    print(
        "SETU",
        k,
        Counter(
            (float(r["target"]) >= k / 100, float(r["new" + str(k)]) >= cut) for r in g
        ),
    )

for field, expected in [
    ("inputs", 5608),
    ("prob10", 5129),
    ("prob30", 2683),
    ("jump", 5608),
    ("late", 5371),
]:
    tol = 1e-6 if field.startswith("prob") else 1e-8
    count = sum(
        abs(float(r[field]) - (float(r["old"]) if field in ("jump", "late") else 0))
        > tol
        for r in p
    )
    assert count == expected, field
    print(field, count)
print("distinct storm times", len({(r["storm"], r["time"]) for r in p}))
