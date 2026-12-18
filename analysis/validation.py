"""Post hoc rating transfer and calibration sensitivity. Run from run.py after robust.py."""

from pathlib import Path
import hashlib, sys, zipfile
import numpy as np
import pandas as pd

out = Path("results")
cycles = ["UDDS", "HWFET", "US06"]
w = np.array([0.55, 0.45, 0.0])
models = [69, 75, 78, 81]
assert (
    hashlib.sha256(Path("data/ratings.csv").read_bytes()).hexdigest()
    == "f38bb6819a59985b09f91c8cee761640afb0bb3446d8054498039802e4861832"
)
ratings = pd.read_csv("data/ratings.csv").set_index("figure")
ratings["url"] = (
    "https://www.fueleconomy.gov/feg/Find.do?action=sbs&id=" + ratings.id.astype(str)
)
ratings.to_csv(out / "rating_sources.csv")
t = pd.read_csv(out / "simulation.csv").set_index("cycle").loc[cycles]
sims = pd.read_csv(out / "epa_runs.csv").pivot_table(
    index="figure", columns="cycle", values="terminal", aggfunc="mean"
)[cycles]
data = (
    pd.read_csv(out / "external_errors.csv")
    .query("method=='phase_mean' and scale=='pooled'")
    .pivot(index="figure", columns="cycle", values="obs")[cycles]
)


# This function receives no AAA observations for the four targets. US06 receives no weight.
def predict(bolt, carloads, labels):
    rate = labels[["city", "highway"]]
    rel = rate.loc[72].to_numpy() / rate.loc[models].to_numpy()
    ref = bolt[:2] * rel
    target_mean = ref @ w[:2]
    pred = carloads * (target_mean / (carloads @ w))[:, None]
    assert np.allclose(pred @ w, target_mean, rtol=0, atol=1e-10)
    return pred, target_mean


f = sims.loc[models].to_numpy()
bolt = data.loc[72].to_numpy()
pred, level = predict(bolt, f, ratings)
obs = data.loc[models].to_numpy()
# Target AAA levels are used below only to score forecasts and construct reference exposures.
gen = t.terminal.to_numpy()
common = np.tile(t.pooled.round(2).to_numpy(), (4, 1))
road = (
    pd.read_csv(out / "road.csv")
    .pivot(index="figure", columns="cycle", values="road_mean")
    .loc[models, cycles]
    .to_numpy()
)
by_cycle = (
    bolt
    * ratings.loc[72, ["city", "highway", "combined"]].to_numpy(dtype=float)
    / ratings.loc[models, ["city", "highway", "combined"]].to_numpy(dtype=float)
)
candidates = {
    "pooled": common,
    "road_bolt": road,
    "bolt_only": np.tile(bolt, (4, 1)),
    "direct_ratios": by_cycle,
    "generic_shape": level[:, None] * gen / (gen @ w),
    "combined_label": bolt[None, :]
    * ratings.loc[72, "combined"]
    / ratings.loc[models, "combined"].to_numpy()[:, None],
    "rating_fastsim": pred,
}


def metrics(d, y):
    return [
        d.size,
        d.mean(),
        abs(d).mean(),
        np.sqrt((d**2).mean()),
        100 * abs(d / y).mean(),
        int((abs(d) <= 0.05 * y).sum()),
        abs(d).max(),
    ]


rows = []
for name, a in candidates.items():
    d = a - obs
    for k in range(4):
        m = np.arange(4) != k
        rows.extend(
            [
                [name, "omit_" + str(models[k]), *metrics(d[m], obs[m])],
                [name, "only_" + str(models[k]), *metrics(d[k], obs[k])],
            ]
        )
    for j, n in enumerate(cycles):
        rows.append([name, n, *metrics(d[:, j], obs[:, j])])
    rows.extend(
        [[name, "all", *metrics(d, obs)], [name, "mix", *metrics(d @ w, obs @ w)]]
    )
m = pd.DataFrame(
    rows, columns="method sample n bias mae rmse mape within5 max_abs".split()
)
m.to_csv(out / "validation_metrics.csv", index=False)
print(m[m["sample"].isin(["all", "mix"])].round(4).to_string(index=False))
err = pred - obs
detail = pd.DataFrame(
    dict(
        figure=np.repeat(models, 3),
        cycle=cycles * 4,
        measured=obs.ravel(),
        predicted=pred.ravel(),
        error=err.ravel(),
        error_pct=(100 * err / obs).ravel(),
        pooled_error=(common - obs).ravel(),
        road_error=(road - obs).ravel(),
    )
)
detail.to_csv(out / "validation_detail.csv", index=False)
# Rebuild and sort survey distances. The outputs contain no respondent identifiers.
source = Path(sys.argv[1])
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "64530c396d5f164d2259a22f7042f27bee5147babcd367568ddbfafe6c8bf34c"
)
with zipfile.ZipFile(source) as z:
    trip, veh = [pd.read_csv(z.open(n + "v2pub.csv")) for n in ("trip", "veh")]
tr = trip.query(
    "HOUSEID>0 and VEHID>0 and DRVR_FLG==1 and TRPTRANS in [1,2,3,4,6,7] and VMT_MILE>=0"
)
key = ["HOUSEID", "VEHID"]
x = (
    tr.groupby(key, as_index=False)
    .VMT_MILE.sum()
    .merge(veh, on=key, validate="1:1")
    .sort_values("VMT_MILE")
)
assert len(x) == 6943
km = x.VMT_MILE.to_numpy() * 1.609344
cw = np.r_[0, 100 * np.cumsum(x.WTHHFIN.to_numpy()) / x.WTHHFIN.sum()]


def count(v):
    return np.searchsorted(km, v, "right")


def F(v):
    return cw[count(v)]


states = pd.read_csv(out / "states.csv")
nom = 482.8032
b = states.loc[states.original]
eta = (b.range_km / nom).to_numpy()
rho = eta.min()


def exposure(start):
    return F(start) - F(rho * start)


# Same scale as the common-pack stress test. Direction of the adjustment follows inverse intensity.
ref = 618.50 * (common[0] @ w)
observed = ref / (obs @ w)
results = []
for name, a in candidates.items():
    est = ref / (a @ w)
    for j, fig in enumerate(models):
        v = observed[j]
        u = est[j]
        e1 = (km > rho * v) & (km <= v)
        e2 = (km > rho * u) & (km <= u)
        results.append(
            [
                name,
                fig,
                obs[j] @ w,
                a[j] @ w,
                v,
                u,
                exposure(v),
                exposure(u),
                exposure(u) - exposure(v),
                sum(e1),
                sum(e2),
                sum(e1 & e2),
                sum(e1 != e2),
            ]
        )
h = pd.DataFrame(
    results,
    columns="method figure observed_mix predicted_mix reference_km predicted_km reference_peak predicted_peak difference_pp reference_n predicted_n overlap switches".split(),
)
h.to_csv(out / "exposure.csv", index=False)
print(h[h.method == "rating_fastsim"].round(5).to_string(index=False))
print(h.groupby("method").difference_pp.agg(lambda y: y.abs().mean()))


# Enumerate all breakpoints, grouping simultaneous entries and exits. At a tied distance
# the right-continuous CDF includes the point. Upper endpoint is included explicitly.
def sweep(lo, hi):
    grid = np.unique(np.r_[lo, hi, km, km / rho])
    grid = grid[(grid >= lo) & (grid <= hi)]
    v = (
        cw[np.searchsorted(km, grid, "right")]
        - cw[np.searchsorted(km / rho, grid, "right")]
    )
    assert np.allclose(v[:-1], exposure((grid[1:] + grid[:-1]) / 2), rtol=0, atol=1e-9)
    return pd.DataFrame(dict(fresh_km=grid, peak_pp=v))


env = []
for l, u in [
    (200 * 1.609344, 400 * 1.609344),
    (200 * 1.609344, 750.0),
    (min(observed), max(observed)),
]:
    z = sweep(l, u)
    env.append(
        [
            l,
            u,
            len(z),
            z.peak_pp.min(),
            z.peak_pp.max(),
            z.fresh_km[z.peak_pp.idxmin()],
            z.fresh_km[z.peak_pp.idxmax()],
        ]
    )
# Compare loss against capacity alone across the full primary window and every
# fresh range between 200 and 400 miles. A maximum occurs at the left endpoint
# or when the upper threshold q*R crosses a survey distance.
lo, hi = np.array([200, 400]) * 1.609344
gap = []
for q, s in zip(b.q, eta):
    if abs(q - s) < 1e-12:
        gap.append(0.0)
        continue
    upper = km / q
    lower = km / s
    starts = np.unique(np.r_[lo, hi, upper[(upper >= lo) & (upper <= hi)]])
    gap.append(
        (
            cw[np.searchsorted(upper, starts, "right")]
            - cw[np.searchsorted(lower, starts, "right")]
        ).max()
    )
en = pd.DataFrame(
    env,
    columns="lo_km hi_km points minimum_pp maximum_pp first_min_km first_max_km".split(),
)
en.to_csv(out / "envelope.csv", index=False)
pd.DataFrame({"row_id": b.row_id, "max_resistance_pp": gap}).to_csv(
    out / "resistance_bound.csv", index=False
)
print(en.round(6).to_string(index=False), max(gap))
np.testing.assert_allclose(
    [abs(err).mean(), np.sqrt(np.mean(err**2)), abs(err @ w).mean()],
    [5.930344, 7.903034, 5.329189],
    rtol=0,
    atol=1e-6,
)
assert sum((abs(err) <= 0.05 * obs).ravel()) == 8
np.testing.assert_allclose(
    [en.iloc[0].minimum_pp, en.iloc[0].maximum_pp, max(gap)],
    [0.134052, 0.459815, 0.045296],
    rtol=0,
    atol=1e-6,
)
assert h.loc[h.method == "rating_fastsim", "switches"].sum() == 28
