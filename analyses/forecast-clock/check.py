import pandas as pd

for level, cut, tp, fa, npos, oldsw, base in [
    (10, 0.20, 532, 333, 736, 108, 279),
    (30, 0.02, 70, 352, 134, 238, 146),
]:
    d = pd.read_csv(f"events{level}.csv")
    t = level / 100
    y = d.target >= t
    flag = d["new" + str(level)] >= cut
    assert (len(d), sum(y), sum(y & flag), sum(~y & flag)) == (5608, npos, tp, fa)
    assert sum((d["oldx" + str(level)] >= cut) != flag) == oldsw
    assert sum((d.old >= t) != (d.raw >= t)) == base
    assert sum(d.tag.str.startswith("2003")) == 286
    assert sum(d.tag.str.startswith("2024-05")) == 2950
    assert not d.duplicated(["tag", "time"]).any()
    print(level, "matched records and alarm changes verified")
p = pd.read_csv("perturb.csv")
assert (
    len(p),
    sum(p.inputs > 1e-8),
    sum(p.prob10 > 1e-6),
    sum(abs(p.old - p.jump) > 1e-8),
    sum(abs(p.old - p.late) > 1e-8),
) == (58, 58, 50, 58, 56)
print("clock perturbations verified")
