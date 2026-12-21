"""Sensitivity to travel quality, sample definition, battery bounds and cycle weights.
Run through reproduce.py. Only aggregates are written.
"""

from pathlib import Path
import hashlib
import sys
import zipfile
import pandas as pd
import numpy as np
from scipy.special import ndtr

results = out = Path(__file__).resolve().parent / "results"
survey = Path(sys.argv[1])
if survey.is_dir():
    survey = survey / "survey.zip"
assert (
    hashlib.sha256(survey.read_bytes()).hexdigest()
    == "64530c396d5f164d2259a22f7042f27bee5147babcd367568ddbfafe6c8bf34c"
)
with zipfile.ZipFile(survey) as z:
    trips, veh = [pd.read_csv(z.open(n + "v2pub.csv")) for n in ("trip", "veh")]
states = pd.read_csv(results / "states.csv")
b = states.loc[states.original]
assert len(b) == 1435
fresh = 300 * 1.609344
aged = b.range_km.min()
km_factor = 1.609344
t = trips.query(
    "HOUSEID>0 and VEHID>0 and DRVR_FLG==1 and TRPTRANS in [1,2,3,4,6,7] and VMT_MILE>=0"
).copy()
assert len(t) == 20064 and not t.duplicated(["HOUSEID", "PERSONID", "TRIPID"]).any()
t["speed"] = t.VMT_MILE * km_factor * 60 / t.TRVLCMIN.where(t.TRVLCMIN > 0)
key = ["HOUSEID", "VEHID"]
x = (
    t.groupby(key, as_index=False)
    .agg(
        miles=("VMT_MILE", "sum"),
        max_speed=("speed", "max"),
        min_duration=("TRVLCMIN", "min"),
    )
    .merge(veh, on=key, validate="1:1")
)
x["km"] = x.miles * km_factor
assert len(x) == 6943 and x.HOUSEID.nunique() == 5436


# A travel day starts at 04:00 local time. Use positive-duration trips with both times.
def clock(col):
    return 60 * (col // 100) + col % 100


timed = t[(t.STRTTIME >= 0) & (t.ENDTIME >= 0) & (t.TRVLCMIN > 0)].copy()
timed["start"] = (clock(timed.STRTTIME) - 240) % 1440
timed["end"] = timed.start + (clock(timed.ENDTIME) - clock(timed.STRTTIME)) % 1440
assert ((timed.end - timed.start) == timed.TRVLCMIN).all()
pairs = (
    timed.merge(timed, on=key, suffixes=("1", "2"))
    .query("PERSONID1 < PERSONID2")
    .copy()
)
minutes = np.minimum(pairs.end1, pairs.end2) - np.maximum(pairs.start1, pairs.start2)
match = (
    (pairs.VMT_MILE1 > 0)
    & (pairs.VMT_MILE1 == pairs.VMT_MILE2)
    & (pairs.WHYFROM1 == pairs.WHYFROM2)
    & (pairs.WHYTO1 == pairs.WHYTO2)
)
exact = match & (pairs.start1 == pairs.start2) & (pairs.end1 == pairs.end2)


def flag(mask):
    selected = pd.MultiIndex.from_frame(pairs.loc[mask, key])
    return pd.Series(pd.MultiIndex.from_frame(x[key]).isin(selected), index=x.index)


overlap = flag(minutes > 0)
time_speed = (x.min_duration > 0) & (x.max_speed <= 200)
samples = {
    "reference": x,
    "exact_match_excluded": x[~flag(exact)],
    "same_distance_purpose_overlap_excluded": x[~flag(match & (minutes > 0))],
    "overlap_at_least_30min_excluded": x[~flag(minutes >= 30)],
    "overlap_excluded": x[~overlap],
    "duration_speed_only": x[time_speed],
    "overlap_plus_duration_speed": x[~overlap & time_speed],
    "no_business_use_reported_code_2": x[x.VEHCOMMERCIAL == 2],
}
assert sum(overlap) == 68 and sum(flag(exact)) == 35


def crosses(y, lo, hi):
    return ((y.km > lo) & (y.km <= hi)).astype(float)


def estimate(y, indicator):
    weights = y.WTHHFIN / y.WTHHFIN.sum()
    avg = 100 * (weights @ indicator)
    line = (100 * indicator - avg) * weights
    g = (
        y.assign(line=line)
        .groupby(["STRATUMID", "HOUSEID"])
        .line.sum()
        .groupby(level=0)
    )
    se = (g.size() * g.var()).sum() ** 0.5
    return [avg, avg - 1.96 * se, avg + 1.96 * se]


# Stratified household linearisation at the same fixed thresholds as reference.
base = crosses(x, aged, fresh)
rows = []
for name, y in samples.items():
    nom = crosses(y, aged, fresh)
    fit = crosses(y, aged * 618.50 / fresh, 618.50)
    share = 100 * (1 - (y.WTHHFIN @ nom) / (x.WTHHFIN @ base))
    rows.append(
        [
            name,
            len(y),
            y.HOUSEID.nunique(),
            int(nom.sum()),
            int(fit.sum()),
            share,
            *estimate(y, nom),
            *estimate(y, fit),
            *estimate(y, fit - nom),
        ]
    )
assert abs(rows[0][6] - 0.22336958) < 1e-7
pd.DataFrame(
    rows,
    columns=[
        "sample",
        "vehicle_days",
        "households",
        "nominal_n",
        "fitted_n",
        "nominal_event_weight_removed_pct",
    ]
    + [
        sc + "_" + stat + "_pp"
        for sc in ["nominal", "fitted", "paired_fitted_minus_nominal"]
        for stat in ["estimate", "lcl95", "ucl95"]
    ],
).to_csv(out / "samples.csv", index=False, float_format="%.8f")

# Primary contrasts, repeated over each measured pair, adjusting over all 11,480 tests.
details = []
expanded = []


def primary(y, name, dataset, start):
    limits = dataset.range_km * start / fresh
    group = y.HHVEHCNT - y.DRVRCNT
    masks = [
        y.URBRUR == 2,
        y.URBRUR == 1,
        group < 0,
        group == 0,
        group > 0,
        y.LIF_CYC.between(1, 2),
        y.LIF_CYC.between(3, 8),
        y.LIF_CYC.between(9, 10),
    ]
    names = [
        "rural",
        "urban",
        "deficit",
        "parity",
        "surplus",
        "no_children_non_retired",
        "with_children",
        "retired_no_children",
    ]
    wt = np.column_stack([np.ones(len(y)), *masks]) * y.WTHHFIN.to_numpy()[:, None]
    wt /= wt.sum(axis=0)
    hh, hh_index = np.unique(y.HOUSEID, return_inverse=True)
    strata = y.groupby("HOUSEID").STRATUMID.first().loc[hh].to_numpy()
    blocks = [np.flatnonzero(strata == i) for i in np.unique(strata)]
    counts = np.searchsorted(np.sort(y.km), limits, side="right")
    data = []
    for k, ix, num in zip(*np.unique(counts, return_index=True, return_counts=True)):
        z = crosses(y, limits.iloc[ix], start).to_numpy()
        prob = z @ wt
        raw = np.zeros((len(hh), 9))
        np.add.at(raw, hh_index, (z[:, None] - prob) * wt)
        diff = 100 * (prob[1:] - prob[0])
        lin = 100 * (raw[:, 1:] - raw[:, [0]])
        se = np.sqrt(sum(len(blk) * lin[blk].var(axis=0, ddof=1) for blk in blocks))
        pv = 2 * ndtr(-np.abs(np.divide(diff, se, out=np.zeros(8), where=se > 1e-10)))
        data.extend([(k, n, d, s, p) for n, d, s, p in zip(names, diff, se, pv)] * num)
    stat = pd.DataFrame(
        data, columns=["covered", "group", "estimate", "se", "p"]
    ).sort_values("p", kind="stable")
    assert len(stat) == len(dataset) * 8
    stat["holm"] = (stat.p * np.arange(len(stat), 0, -1)).cummax().clip(upper=1)
    if len(dataset) == 1435 and start == fresh:
        for record in (
            stat[stat.covered == counts.min()].drop_duplicates("group").itertuples()
        ):
            details.append(
                [
                    name,
                    record.group,
                    record.estimate,
                    record.se,
                    record.estimate - 1.96 * record.se,
                    record.estimate + 1.96 * record.se,
                ]
            )
    unique = stat[stat.se > 1e-10].drop_duplicates(["covered", "group"])
    adj = (unique.p * np.arange(len(unique), 0, -1)).cummax().clip(upper=1)
    expanded.append(
        [
            name,
            len(dataset),
            start,
            len(stat),
            int((stat.holm < 0.05).sum()),
            len(unique),
            int((adj < 0.05).sum()),
        ]
    )
    top = stat.loc[stat.estimate.abs().idxmax()]
    hit = stat[(stat.covered == counts.min()) & (stat.group == "surplus")].iloc[0]
    return [
        len(stat),
        int((stat.holm < 0.05).sum()),
        top.group,
        top.estimate,
        hit.estimate,
        hit.estimate - 1.96 * hit.se,
        hit.estimate + 1.96 * hit.se,
    ]


grows = [[k, *primary(y, k, b, fresh)] for k, y in samples.items()]
assert round(grows[0][4], 3) == 0.231 and round(grows[0][5], 3) == 0.207
pd.DataFrame(
    grows,
    columns=[
        "sample",
        "tests",
        "reject_holm_05",
        "largest_abs_group",
        "signed_largest_pp",
        "surplus_at_minimum_pp",
        "lcl95_pp",
        "ucl95_pp",
    ],
).to_csv(out / "primary.csv", index=False, float_format="%.8f")

# Robustness of the fixed-capacity comparison to rounding the daily total, not the individual trips.
cap = fresh * b.q.to_numpy()
joint = b.range_km.to_numpy()


def switches(km):
    ix = np.flatnonzero((km[:, None] > joint[None, :]).any(1) & (km <= fresh))
    return (km[ix, None] > joint[None, :]) & (km[ix, None] <= cap[None, :])


round_rows = []
for label, km in [
    ("original", x.km),
    ("0.1_km", x.km.round(1)),
    ("1_km", x.km.round()),
    ("1_mile", x.miles.round() * km_factor),
]:
    sv = switches(km.to_numpy())
    round_rows.append(
        [
            label,
            int(sv.any(0).sum()),
            int(sv.any(1).sum()),
            int(((km > aged) & (km <= fresh)).sum()),
        ]
    )
assert round_rows[0][1:] == [23, 11, 17]
pd.DataFrame(
    round_rows,
    columns=[
        "distance_precision",
        "states_changed_by_resistance",
        "unique_vehicle_days_changed",
        "nominal_new_days",
    ],
).to_csv(out / "distance.csv", index=False)

# Change the duty-cycle mix holding the nominal multiplier fixed, including its effect on losses.
sim = pd.read_csv(results / "simulation.csv").set_index("cycle").loc[["UDDS", "HWFET"]]
denom = np.array([0.55, 0.45]) @ sim.chemical
cycles = []
for city in [0.55, 0.25, 0]:
    mix = np.array([city, 1 - city])
    intensity = mix @ sim.chemical
    loss = mix @ sim.loss
    u = fresh * denom / intensity
    l = (u * b.q / (1 + 0.75 * loss / intensity * (b.r - 1).clip(lower=0))).min()
    event = crosses(x, l, u)
    cycles.append(
        [city, 1 - city, u, l, int(event.sum()), int(event @ base), *estimate(x, event)]
    )
pd.DataFrame(
    cycles,
    columns=[
        "city",
        "highway",
        "fresh_km",
        "aged_km",
        "new_days",
        "shared_with_original",
        "increase_pp",
        "lcl95_pp",
        "ucl95_pp",
    ],
).to_csv(out / "cycles.csv", index=False, float_format="%.8f")
print("Computed travel screens, cycle mix and distance sensitivity.")

# Separate families for each sensitivity run, with no pooling of discoveries.
both = samples["overlap_plus_duration_speed"]
for name, day in [("reference", x), ("overlap_plus_duration_speed", both)]:
    for scale in [fresh, 618.50]:
        for subset in [
            b,
            states,
            states[states.q.between(0.70, 0.80, inclusive="left")],
        ]:
            if len(subset) == 1435 and scale == fresh:
                continue
            primary(day, name, subset, scale)
pd.DataFrame(
    details, columns="sample group contrast_pp se_pp low95 high95".split()
).to_csv(out / "screen_groups.csv", index=False)
pd.DataFrame(
    expanded,
    columns="sample states fresh_km tests rejected distinct_estimable rejected_distinct".split(),
).to_csv(out / "screen_families.csv", index=False)
assert len(timed) == 20055 and len(both) == 6841
assert abs(rows[6][6] - 0.15615286) < 1e-7 and abs(rows[6][9] - 0.18566889) < 1e-7
assert all(q[2] == 0 for q in grows)
# Keep the original domain for comparability. Test thresholds without reconstructing historical curves.
bands = []
for name, day in [("reference", x), ("overlap_plus_duration_speed", both)]:
    for label, subset in [
        ("original", b),
        ("all", states),
        ("70_to_below_80", states[(states.q >= 0.70) & (states.q < 0.80)]),
        ("below_70", states[states.q < 0.70]),
    ] + [(f"q_ge_{q}", states[states.q >= q]) for q in [0.80, 0.8254, 0.85]]:
        for high in [fresh, 618.5]:
            low = high * subset.range_km.min() / fresh
            event = crosses(day, low, high)
            v = day.loc[event.astype(bool)]
            bands.append(
                [
                    name,
                    label,
                    len(subset),
                    high,
                    low,
                    int(event.sum()),
                    int((day.km > high).sum()),
                    np.average(v.km - low, weights=v.WTHHFIN),
                    *estimate(day, event),
                ]
            )
pd.DataFrame(
    bands,
    columns="sample domain states fresh_km aged_km crossings already_beyond mean_excess_km peak_pp low95 high95".split(),
).to_csv(out / "domains.csv", index=False)
# Check whether the screening result depends on one influential household.
influence = []
for name, y in samples.items():
    z = crosses(y, aged, fresh)
    mass = y.WTHHFIN / y.WTHHFIN.sum()
    hh = y.assign(mass=mass, cross=z * mass).groupby("HOUSEID")[["mass", "cross"]].sum()
    deleted = 100 * (hh.cross.sum() - hh.cross) / (1 - hh.mass)
    imax = y.sort_values("km").drop_duplicates("HOUSEID", keep="last")
    influence.append(
        [
            name,
            deleted.min(),
            deleted.max(),
            100 * hh.cross.max() / hh.cross.sum(),
            len(imax),
            *estimate(imax, crosses(imax, aged, fresh)),
        ]
    )
pd.DataFrame(
    influence,
    columns="sample min_delete_pp max_delete_pp max_contribution_pct households household_pp low95 high95".split(),
).to_csv(out / "screen_influence.csv", index=False)
print("Travel and battery sensitivity checks passed.")


# Within-stratum household bootstrap, preserving both scales and multi-vehicle households.
def resample(day):
    nom = crosses(day, aged, fresh)
    fit = crosses(day, aged * 618.50 / fresh, 618.50)
    h = (
        day.assign(w=day.WTHHFIN, a=nom * day.WTHHFIN, b=fit * day.WTHHFIN)
        .groupby(["STRATUMID", "HOUSEID"])[["w", "a", "b"]]
        .sum()
    )
    rng = np.random.default_rng(9557776)
    draws = np.zeros((5000, 3))
    for _, frame in h.groupby(level=0):
        data = frame.to_numpy()
        for start in range(0, 5000, 100):
            sample = rng.integers(0, len(data), (100, len(data)))
            draws[start : start + 100] += data[sample].sum(axis=1)
    delta = 100 * draws[:, 1:] / draws[:, [0]]
    return np.quantile(
        np.column_stack([delta, delta[:, 1] - delta[:, 0]]), [0.025, 0.975], axis=0
    ).T.reshape(-1)


pd.DataFrame(
    [[n, *resample(samples[n])] for n in ["reference", "overlap_plus_duration_speed"]],
    columns="sample nom_low nom_high fitted_low fitted_high difference_low difference_high".split(),
).to_csv(out / "screen_bootstrap.csv", index=False)


# Propagate the two prediction rules to the screened sample in a separate pass.
def transfer(path):
    detail = pd.read_csv(path)
    rows = []
    for sample, y in [("reference", x), ("overlap_plus_duration_speed", both)]:
        for k in ("rating_fastsim", "US06_profile"):
            tests = detail[(detail.unit == "vehicle_day") & (detail.rule == k)]
            for model, subset in [
                ("four", tests[tests.model != "DOE_Leaf2012"]),
                (
                    "without_ModelS",
                    tests[~tests.model.isin(["DOE_Leaf2012", "ModelS"])],
                ),
                ("DOE", tests[tests.model == "DOE_Leaf2012"]),
            ]:
                errors = []
                changes = []
                for line in subset.itertuples():
                    ob = crosses(y, aged * line.start_km / fresh, line.start_km)
                    pr = crosses(
                        y,
                        aged * line.predicted_start_km / fresh,
                        line.predicted_start_km,
                    )
                    errors.append(abs(estimate(y, pr - ob)[0]))
                    changes.append((ob != pr).sum())
                    if sample == "reference":
                        assert abs(errors[-1] - abs(line.peak_gap_pp)) < 1e-8
                rows.append(
                    [sample, k, model, len(errors), np.mean(errors), sum(changes)]
                )
    pd.DataFrame(
        rows, columns="sample rule cars n mean_absolute_gap_pp disagreements".split()
    ).to_csv(out / "screen_transfer.csv", index=False)


if len(sys.argv) > 2:
    transfer(sys.argv[2])

from shortfall import run as compare_shortfalls

compare_shortfalls(out, x, both, states)

if len(sys.argv) > 2:
    from bands import run as compare_bands

    compare_bands(out, x, both, states, sys.argv[2])
    from pack_sensitivity import run as check_pack_and_distance

    check_pack_and_distance(out, x, both, states, sys.argv[2])

    from matching import run as check_matching

    check_matching(out, x, both, states)
