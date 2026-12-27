from audit import *

for e in test_events():
    if not e.key.startswith("2024"):
        continue
    w = fetch_range(e.start, e.end)
    a = wind(w)
    delay = advection_delay_s(w)
    v = causal(a)
    t = pd.Timestamp("2024-05-10 17:07" if "05-10" in e.key else "2024-10-10 15:16")
    start = t - pd.Timedelta(minutes=60)
    first = v.loc[start:t].query("dyn_pressure>10").index[0]
    print(e.key, "first marked bin", first, v.loc[first, "dyn_pressure"])
    print(
        "crossing stamp, travel minutes, reconstructed, speed, density, dynamic pressure"
    )
    print(
        t,
        delay[t] / 60,
        t - pd.Timedelta(seconds=delay[t]),
        w.loc[t, "speed"],
        w.loc[t, "density"],
        1.6726e-6 * w.loc[t, "density"] * w.loc[t, "speed"] ** 2,
    )
    print("retimed raw rows in first marked bin, excluding left endpoint")
    raw = w.loc[delay.between(MIN_TIMESHIFT_S, MAX_TIMESHIFT_S)].copy()
    raw["upstream"] = raw.index - pd.to_timedelta(delay.loc[raw.index].values, unit="s")
    raw["travel"] = delay / 60
    raw["dyn"] = 1.6726e-6 * raw.density * raw.speed**2
    raw = raw[~raw.upstream.duplicated(keep="last")].sort_values("upstream")
    print(
        raw[(raw.upstream > first - pd.Timedelta(minutes=5)) & (raw.upstream <= first)][
            ["upstream", "travel", "speed", "density", "dyn"]
        ].to_string()
    )
