"""Summarize the original and seven additional corrected fits separately.

Run after replay.sh --refit and python3 refit.py --extra-seeds.
"""

from panel import d, first, mask, np, val, counts

# A record must be contiguous on the five-minute clock before constructing
# 96-row features. Warm-up and gaps in eligibility are applied afterwards.
assert (d.tag != d.tag.shift()).sum() == d.tag.nunique()
steps = d.index.to_series().groupby(d.tag.values).diff().dropna()
assert (steps == np.timedelta64(5, "m")).all()
print("five-minute intervals checked", len(steps), "records", d.tag.nunique())
keep = np.load("keep.npy")
z = d[mask].iloc[keep]
validation = val[mask].values[keep]
test = z.test.values
positive = z.target.values >= 0.1
assert not (validation & test).any()
assert (sum(test), sum(validation & ~positive)) == (5204, 12191)


def windows(tag, size):
    onset = first.loc[(first.tag == tag) & (first.level == 0.1), "first"].item()
    lead = (onset - z.index).total_seconds() / 60
    inside = (z.tag == tag) & (lead >= 42) & (lead <= 60)
    before = (z.tag == tag) & (lead > 60) & (lead <= 420)
    assert inside.sum() == size and test[inside | before].all()
    return inside, before


may, earlier = windows("2024-05-10/ABG", 4)
october, oct_prior = windows("2024-10-10/ABG", 3)
assert earlier.sum() == 10 and oct_prior.sum() == 72


def summarize(name, p):
    assert np.isfinite(p).all()
    cutoff = np.quantile(p[validation & ~positive], 0.95, method="higher")
    alarm = p > cutoff
    hits, false, misses, correct, hss = counts(positive[test], alarm[test])
    result = [
        int((alarm & window).sum()) for window in [may, october, earlier, oct_prior]
    ]
    print(name, *result, hits, false, misses, correct, hss)
    return result


print(
    "seed May/4 October/3 MayPrior/10 OctPrior/72 hits false misses correct_negatives HSS"
)
for name, seeds in [("original", range(1, 4)), ("additional", range(4, 11))]:
    pred = [np.load(f"new{i}.npy")[:, 0] for i in seeds]
    results = np.array([summarize(seed, p) for seed, p in zip(seeds, pred)])
    print("fits with at least one alarm in each window", (results > 0).sum(axis=0))
    summarize(name + " ensemble", np.mean(pred, axis=0))
