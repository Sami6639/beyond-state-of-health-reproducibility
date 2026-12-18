"""Reconstruct all weighted survey contrasts from simulated ranges and the public trip archive."""

import sys, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erfc

base = Path(__file__).resolve().parent
out = base / "results"
out.mkdir(exist_ok=True)
source = Path(sys.argv[1])
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "64530c396d5f164d2259a22f7042f27bee5147babcd367568ddbfafe6c8bf34c"
)
z = zipfile.ZipFile(source)
trip, veh, hh = [pd.read_csv(z.open(n + "v2pub.csv")) for n in ("trip", "veh", "hh")]
b = pd.read_csv(out / "states.csv")
assert len(b) == 3580
assert (b.original == (b.q.between(0.8254, 1) & b.r.between(1, 1.1238))).all()
fresh = 300 * 1.609344
aged = b.loc[b.original, "range_km"].min()
key = ["HOUSEID", "VEHID"]
t = trip.query(
    "HOUSEID>0 and VEHID>0 and DRVR_FLG==1 and TRPTRANS in [1,2,3,4,6,7] and VMT_MILE>=0"
).copy()
assert not t.duplicated(["HOUSEID", "PERSONID", "TRIPID"]).any()
t["ratio"] = t.VMT_MILE * 1.609344 * 60 / t.TRVLCMIN.where(t.TRVLCMIN > 0)
x = (
    t.groupby(key, as_index=False)
    .agg(
        miles=("VMT_MILE", "sum"),
        ratio=("ratio", "max"),
        minutes_min=("TRVLCMIN", "min"),
    )
    .merge(veh, on=key, how="left", validate="1:1")
)
assert (x.WTHHFIN > 0).all() and (x.DRVRCNT > 0).all()
x["km"] = x.miles * 1.609344
x["event"] = x.km.gt(aged) & x.km.le(fresh)
assert (len(trip), len(t), len(x), x.HOUSEID.nunique(), x.event.sum()) == (
    31074,
    20064,
    6943,
    5436,
    17,
)


def aggregate(dx, name, byhouse=False, full=False):
    if byhouse:
        dx = dx.sort_values("km").drop_duplicates("HOUSEID", keep="last")
    weight = dx.WTHHFIN / dx.WTHHFIN.sum()
    fresh_pct = 100 * weight @ dx.km.gt(fresh)
    delta = 100 * weight @ dx.event
    h = (
        dx.assign(v=weight, y=weight * dx.event * 100)
        .groupby("HOUSEID", as_index=False)
        .agg(v=("v", "sum"), y=("y", "sum"), st=("STRATUMID", "first"))
    )
    if full:
        h = (
            hh[["HOUSEID", "STRATUMID"]]
            .rename(columns={"STRATUMID": "st"})
            .merge(h, how="left", on=["HOUSEID", "st"], validate="1:1")
            .fillna(0)
        )
    h["lin"] = h.y - delta * h.v
    s = h.groupby("st").lin
    se = np.sqrt((s.size() * s.var()).sum())
    omitted = (delta - h.y) / (1 - h.v)
    return [
        name,
        len(dx),
        dx.HOUSEID.nunique(),
        dx.event.sum(),
        dx[dx.event].HOUSEID.nunique(),
        fresh_pct,
        fresh_pct + delta,
        delta,
        delta - 1.96 * se,
        delta + 1.96 * se,
        omitted.min(),
        omitted.max(),
        100 * h.y.max() / delta,
    ]


rows = [
    aggregate(x, "vehicle_day"),
    aggregate(x, "household_max", True),
    aggregate(x, "all_survey_clusters", full=True),
    aggregate(x[x.minutes_min.gt(0)], "positive_time"),
]
for v in (160, 200, 250):
    rows.append(
        aggregate(
            x[x.minutes_min.gt(0) & x.ratio.le(v)], "positive_time_ratio_le_" + str(v)
        )
    )
res = pd.DataFrame(
    rows,
    columns="screen n active_households events affected_households fresh_pct aged_pct delta_pp lo95_pp hi95_pp min_delete1_pp max_delete1_pp largest_share_pct".split(),
)
res.to_csv(out / "sensitivity.csv", index=False, float_format="%.9f")
# Recalculate the whole contrast grid from trip records conditional on simulated ranges.
gap = x.HHVEHCNT - x.DRVRCNT
groups = {
    "rural": x.URBRUR.eq(2),
    "urban": x.URBRUR.eq(1),
    "vehicle_deficit": gap.lt(0),
    "vehicle_driver_parity": gap.eq(0),
    "vehicle_surplus": gap.gt(0),
    "no_children_non_retired": x.LIF_CYC.between(1, 2),
    "household_with_children": x.LIF_CYC.between(3, 8),
    "retired_no_children": x.LIF_CYC.between(9, 10),
}
M = (
    np.array([np.ones(len(x))] + list(groups.values())).T
    * x.WTHHFIN.to_numpy()[:, None]
)
M = M / M.sum(0)
house, code = np.unique(x.HOUSEID, return_inverse=True)
st = x.groupby("HOUSEID").STRATUMID.first().loc[house].to_numpy()
km = x.km.to_numpy()


def compute(r):
    event = (km > r) & (km <= fresh)
    y = np.sum(M[event], axis=0)
    h = np.column_stack(
        [np.bincount(code, weights=M[:, j] * (event - y[j])) for j in range(9)]
    )
    v = h[:, 1:] - h[:, [0]]
    var = sum(
        np.var(g, ddof=1, axis=0) * len(g) for g in [v[st == k] for k in np.unique(st)]
    )
    return (
        np.column_stack([np.broadcast_to(y[0], 8), y[1:], y[1:] - y[0], np.sqrt(var)])
        * 100
    )


a = b[["row_id", "cell_key", "timestamp_s", "q", "r", "range_km", "original"]].merge(
    pd.DataFrame({"group": list(groups)}), how="cross"
)
n = np.searchsorted(np.sort(km), a.range_km, side="right")
a["covered_days"] = n
sets, ids = np.unique(n, return_index=True)
lookup = {k: compute(a.range_km.iloc[i]) for k, i in zip(sets, ids)}
u = np.array([lookup[k][list(groups).index(name)] for k, name in zip(n, a.group)])
a[["overall_loss_pp", "group_loss_pp", "contrast_pp", "se_pp"]] = u
a["estimable"] = a.se_pp > 1e-10


def holm(pp):
    p = np.sort(pp)
    return np.minimum(1, np.maximum.accumulate(p * np.arange(len(p), 0, -1)))


tt = np.divide(u[:, 2], u[:, 3], where=u[:, 3] > 1e-10, out=np.zeros(len(a)))
p = erfc(np.abs(tt) / np.sqrt(2))
a["p"] = p
a["lcl95_pp"] = a.contrast_pp - 1.96 * a.se_pp
a["ucl95_pp"] = a.contrast_pp + 1.96 * a.se_pp
a["holm_p"] = holm(p)[np.argsort(np.argsort(p))]
a.to_csv(out / "all_pairs.csv", index=False)
report = []
for title, keep in [
    ("primary", a.original),
    ("70_to_below_80", a.q.ge(0.7) & a.q.lt(0.8)),
    ("all", a.q > 0),
    ("drop_shortest", a.range_km > a.range_km.min()),
    ("drop_cell", a.cell_key != a.cell_key.iloc[a.range_km.argmin()]),
]:
    d = a.loc[keep].assign(prob=p[keep], se=u[keep, 3])
    ds = d[d.se > 1e-10].drop_duplicates(["group", "covered_days"])
    for label, df in [("all", d), ("distinct_estimable", ds)]:
        adjusted = holm(df.prob)
        report.append(
            [
                title,
                label,
                d.row_id.nunique(),
                d.covered_days.nunique(),
                len(df),
                adjusted.min(),
                sum(adjusted < 0.05),
            ]
        )
pd.DataFrame(
    report,
    columns="sample family states coverage_sets tests min_holm_p rejections".split(),
).to_csv(out / "holm.csv", index=False)
events = pd.DataFrame(
    [
        [g, int(mask.sum()), int((mask & x.event).sum())]
        for g, mask in dict(groups, VEHFUEL_5=x.VEHFUEL.eq(5)).items()
    ],
    columns=["group", "n", "events"],
)
events.to_csv(out / "event_counts.csv", index=False)
# Household resampling within each of the 20 active strata. Exploratory percentile limits only.
rng = np.random.default_rng(9557776)
tot = np.zeros((5000, 2))
h = (
    x.assign(ew=x.WTHHFIN * x.event)
    .groupby(["STRATUMID", "HOUSEID"])[["ew", "WTHHFIN"]]
    .sum()
)
for _, g in h.groupby(level=0):
    for i in range(0, len(tot), 100):
        idx = rng.integers(0, len(g), size=(100, len(g)))
        tot[i : i + 100] += g.to_numpy()[idx].sum(axis=1)
lo, hi = np.quantile(100 * tot[:, 0] / tot[:, 1], [0.025, 0.975])
with (out / "checks.txt").open("w") as f:
    print("Distances (km)", fresh, aged, file=f)
    print("Strata with new exposures", x[x.event].STRATUMID.nunique(), file=f)
    print("Bootstrap percentile interval, pp", lo, hi, file=f)
    print(
        "New exposure days with missing or nonpositive duration",
        sum(x.event & x.minutes_min.le(0)),
        file=f,
    )
    print(
        "Largest implied trip speed among new exposure days (km/h)",
        x[x.event].ratio.max(),
        file=f,
    )
# Each scale moves both boundaries. Sample-specific minimum over the same states.
bands = [
    ("window", b.original),
    ("82.54-100", b.q.between(0.8254, 1)),
    ("80-82.54", b.q.ge(0.8) & b.q.lt(0.8254)),
    ("70-80", b.q.ge(0.70) & b.q.lt(0.80)),
    ("below70", b.q.lt(0.7)),
    ("all", b.q > 0),
]
nom = fresh
dual = []
for scale, start in [
    ("nominal", nom),
    ("fit", 618.50),
    ("adjusted_raw", 747.22 * 0.70),
    ("adjusted_fit", 618.50 * 0.70),
]:
    for name, mask in bands:
        fresh = start
        aged = b.range_km[mask].min() * start / nom
        x["event"] = x.km.gt(aged) & x.km.le(fresh)
        r = aggregate(x, name)
        dual.append([scale, name, mask.sum(), fresh, aged, *r[3:10]])
pd.DataFrame(
    dual,
    columns="scale band states fresh_km minimum_km events affected_households fresh_pct aged_pct delta_pp lo95_pp hi95_pp".split(),
).to_csv(out / "two_scales.csv", index=False)
# Supplementary paired bootstrap for the fixed, shortest primary range.
event = (km > b.range_km[b.original].min()) & (km <= nom)
ww = M.copy()
ew = ww * event[:, None]
V = np.stack(
    [np.bincount(code, weights=j) for j in np.column_stack([ww, ew]).T], axis=1
)
rng = np.random.default_rng(9557776)
sums = np.zeros((5000, 18))
for k in sorted(set(st)):
    block = V[st == k]
    for i in range(0, len(sums), 100):
        idx = rng.integers(0, len(block), size=(100, len(block)))
        sums[i : i + 100] += block[idx].sum(axis=1)
D = 100 * sums[:, 9:] / sums[:, :9]
assert np.allclose(np.quantile(D[:, 0], [0.025, 0.975]), [lo, hi])
samp = D[:, 1:] - D[:, [0]]
gout = pd.DataFrame(
    dict(
        group=list(groups),
        observed_pp=100 * (ew.sum(axis=0)[1:] - ew[:, 0].sum()),
        lo_pp=np.quantile(samp, 0.025, axis=0),
        hi_pp=np.quantile(samp, 0.975, axis=0),
        zero_resamples=(D[:, 1:] == 0).sum(axis=0),
    )
)
gout.to_csv(out / "bootstrap_groups.csv", index=False)
