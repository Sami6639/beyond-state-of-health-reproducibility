"""Independent calculation of family-specific Holm tests and Table S6.
Run after the main study scripts. Writes only aggregate estimates.
Usage: python verify_methods.py /path/to/inputs /path/to/repository
"""

from pathlib import Path
import argparse, hashlib, zipfile
import numpy as np
import pandas as pd
from scipy.stats import norm

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("inputs", type=Path)
ap.add_argument("repository", type=Path)
ap.add_argument("--out", type=Path, default=Path("checks_output"))
args = ap.parse_args()
if not __debug__:
    raise RuntimeError("Python assertions must be enabled")
args.out.mkdir(exist_ok=True, parents=True)
results = args.repository / "analysis/results"
survey = args.inputs / "survey.zip"
assert (
    hashlib.sha256(survey.read_bytes()).hexdigest()
    == "64530c396d5f164d2259a22f7042f27bee5147babcd367568ddbfafe6c8bf34c"
)
with zipfile.ZipFile(survey) as z:
    t, v, persons = [
        pd.read_csv(z.open(f + "v2pub.csv")) for f in ["trip", "veh", "per"]
    ]
assert len(t) == 31074 and not t.duplicated(["HOUSEID", "PERSONID", "TRIPID"]).any()
t = t[(t.HOUSEID > 0) & (t.VEHID > 0)]
assert len(t) == 26307
t = t[t.DRVR_FLG == 1]
assert len(t) == 20067 and t.TRPTRANS.isin([1, 2, 3, 4, 6, 7]).all()
t = t[t.TRPTRANS.isin([1, 2, 3, 4, 6, 7]) & (t.VMT_MILE >= 0)].copy()
assert len(t) == 20064 and (t.VMT_MILE == 0).sum() == 14
keys = ["HOUSEID", "VEHID"]
pkeys = ["HOUSEID", "PERSONID"]
t = t.drop(columns="R_AGE").merge(
    persons[pkeys + ["R_AGE"]], on=pkeys, how="left", validate="m:1"
)
t["age"] = np.where(t.R_AGE >= 65, 1, np.where(t.R_AGE >= 0, 0, -1))
day = t.groupby(keys, as_index=False).agg(
    miles=("VMT_MILE", "sum"),
    low=("age", "min"),
    high=("age", "max"),
    trips=("VMT_MILE", "size"),
)
x = day.merge(v, on=keys, how="left", validate="1:1")
assert len(x) == 6943 and x.HOUSEID.nunique() == 5436 and x.STRATUMID.nunique() == 20
assert (x.WTHHFIN > 0).all() and (x.DRVRCNT > 0).all() and (x.miles == 0).sum() == 4
km = x.miles.to_numpy() * 1.609344
w = x.WTHHFIN.to_numpy()
group_id = x.HHVEHCNT - x.DRVRCNT
groups = {
    "rural": x.URBRUR == 2,
    "urban": x.URBRUR == 1,
    "vehicle_deficit": group_id < 0,
    "vehicle_driver_parity": group_id == 0,
    "vehicle_surplus": group_id > 0,
    "no_children_non_retired": x.LIF_CYC.between(1, 2),
    "household_with_children": x.LIF_CYC.between(3, 8),
    "retired_no_children": x.LIF_CYC.between(9, 10),
}
assert (np.column_stack(list(groups.values())).sum(1) == 3).all()
b = pd.read_csv(results / "states.csv")
assert (
    len(b) == 3580
    and b.cell_key.nunique() == 228
    and not b.duplicated(["cell_key", "timestamp_s"]).any()
)
assert len(b.drop_duplicates(["cell_key", "capacity_context_timestamp_s"])) == 3571
q, r = b.q.to_numpy(), b.r.to_numpy()
A = (q >= 0.8254) & (q <= 1) & (r >= 1) & (r <= 1.1238)
np.testing.assert_array_equal(A, b.original)
assert A.sum() == 1435
ref = 300 * 1.609344
sim = pd.read_csv(results / "simulation.csv").set_index("cycle").loc[["UDDS", "HWFET"]]
loss, raw, term = np.array([0.55, 0.45]) @ sim[["loss", "chemical", "terminal"]].values
ratio = q / (1 + 0.75 * loss / raw * np.maximum(0, r - 1))
np.testing.assert_allclose(ref * ratio, b.range_km, atol=1e-10, rtol=0)
fitted = float(
    np.mean(np.array([[109.0, 114.4], [101.9, 125.2]]) @ [0.55, 0.45]) / term
)
cal = 77.413145 * 0.9 * 1000 / (raw * fitted)
assert round(cal, 2) == 618.50
short = ref * ratio[A].min()


def crossed(start):
    return (km > start * ratio[A].min()) & (km <= start)


ev = crossed(ref)
ec = crossed(round(cal, 2))
assert (ev.sum(), ec.sum(), (ev & ec).sum()) == (17, 13, 0)
assert (x.VEHFUEL == 5).sum() == 120 and not ev[x.VEHFUEL == 5].any()
demo = {
    "Under 65": (x.low == 0) & (x.high == 0),
    "65 or older": x.low == 1,
    "Under $50,000": x.HHFAMINC.between(1, 5),
    "$50,000-99,999": x.HHFAMINC.between(6, 7),
    "$100,000 or more": x.HHFAMINC.between(8, 11),
}
rows = []
for name, g in {**groups, **demo}.items():
    z = w[g]
    f = 100 * np.average(km[g] <= ref, weights=z)
    h = 100 * np.average(km[g] <= short, weights=z)
    rows.append([name, g.sum(), z.sum() ** 2 / (z @ z), f, h, f - h, int(ev[g].sum())])
tab = pd.DataFrame(
    rows, columns="group days effective_n fresh_pct aged_pct increase_pp events".split()
)
tab.to_csv(args.out / "groups.csv", index=False)
print(tab.tail().round(5).to_string(index=False))
# Collapse vehicle-level influence terms to households, then centre within strata.
hh, code = np.unique(x.HOUSEID, return_inverse=True)
strata = x.groupby("HOUSEID").STRATUMID.first().loc[hh].to_numpy()
blocks = [np.flatnonzero(strata == u) for u in np.unique(strata)]
weights = np.column_stack([np.ones(len(km)), *groups.values()]) * w[:, None]
weights /= weights.sum(axis=0)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p, kind="stable")
    out = np.empty(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return out


def contrasts(start):
    # Each coverage count identifies one set because days are ordered by distance.
    limits = start * ratio
    counts = np.searchsorted(np.sort(km), limits, side="right")
    data = []
    for i in np.unique(counts, return_index=True)[1]:
        e = ((km > limits[i]) & (km <= start)).astype(float)
        rate = e @ weights
        contrib = np.zeros((len(hh), 9))
        np.add.at(contrib, code, (e[:, None] - rate) * weights)
        contrast = 100 * (rate[1:] - rate[0])
        cluster = 100 * (contrib[:, 1:] - contrib[:, [0]])
        variance = np.zeros(8)
        for block in blocks:
            vals = cluster[block]
            variance += (
                len(block) / (len(block) - 1) * ((vals - vals.mean(0)) ** 2).sum(0)
            )
        se = np.sqrt(variance)
        z = np.divide(contrast, se, where=se > 1e-10, out=np.zeros(8))
        for g, d, s, p in zip(groups, contrast, se, 2 * norm.sf(abs(z))):
            data.append([counts[i], g, d, s, p])
    stats = pd.DataFrame(data, columns="covered_days group contrast_pp se_pp p".split())
    return pd.DataFrame({"row_id": b.row_id, "covered_days": counts}).merge(
        stats, on="covered_days", how="left"
    )


families = {
    "window_A": A,
    "retention_70_to_below_80": (q >= 0.70) & (q < 0.80),
    "all_states": q > 0,
    "omit_minimum": ratio > ratio.min(),
    "omit_cell": b.cell_key != b.cell_key.iloc[ratio.argmin()],
}
out = []
for label, start in [("nominal", ref), ("fitted", round(cal, 2))]:
    allrows = contrasts(start)
    if label == "nominal":
        orig = pd.read_csv(results / "all_pairs.csv")
        joined = orig.merge(
            allrows,
            on=["row_id", "group", "covered_days"],
            suffixes=("_old", ""),
            validate="1:1",
        )
        assert len(joined) == len(allrows) == 28640
        for fld in ["contrast_pp", "se_pp", "p"]:
            diff = np.max(np.abs(joined[fld + "_old"] - joined[fld]))
            print("Maximum nominal absolute difference", fld, diff)
            assert diff < 1e-9
        np.testing.assert_allclose(holm(joined.p), joined.holm_p, rtol=0, atol=1e-9)
    for name, mask in families.items():
        subset = allrows[allrows.row_id.isin(b.row_id[mask])].copy()
        unique = (
            subset[subset.se_pp > 1e-10]
            .drop_duplicates(["group", "covered_days"])
            .copy()
        )
        for kind, table in [("full", subset), ("distinct_estimable", unique)]:
            adj = holm(table.p)
            out.append(
                [
                    label,
                    name,
                    kind,
                    mask.sum(),
                    subset.covered_days.nunique(),
                    len(adj),
                    adj.min(),
                    (adj < 0.05).sum(),
                ]
            )
            if name in ("window_A", "all_states") and kind == "full":
                table["holm_within_family"] = adj
                table.to_csv(args.out / f"{label}_{name}.csv", index=False)
fams = pd.DataFrame(
    out,
    columns="scale family tests_included states coverage_sets n_tests min_holm_p rejections".split(),
)
fams.to_csv(args.out / "holm_by_family.csv", index=False)
print(fams.to_string(index=False))
assert list(fams.n_tests[:6]) == [11480, 136, 5264, 192, 28640, 720]
assert list(fams.rejections[:10]) == [0, 0, 0, 0, 0, 2, 0, 0, 0, 0]
assert list(fams.n_tests[14:16]) == [28640, 488] and not fams.rejections[14:16].any()
print("Fresh fitted km before rounding", cal)
np.testing.assert_array_equal(
    tab.days.values,
    [1430, 5513, 666, 4694, 1583, 2246, 2260, 2437, 5027, 1886, 1399, 2307, 3144],
)
np.testing.assert_array_equal(
    tab.increase_pp.round(3),
    [
        0.336,
        0.195,
        0.291,
        0.141,
        0.430,
        0.248,
        0.183,
        0.252,
        0.192,
        0.336,
        0.035,
        0.435,
        0.168,
    ],
)
np.testing.assert_array_equal(
    tab.effective_n.iloc[-5:].round(1), [3018.0, 1085.0, 824.7, 1329.3, 1890.1]
)
np.testing.assert_array_equal(
    tab.fresh_pct.iloc[-5:].round(3), [99.391, 98.913, 99.745, 99.199, 99.080]
)
np.testing.assert_array_equal(
    tab.aged_pct.iloc[-5:].round(3), [99.199, 98.577, 99.710, 98.764, 98.912]
)
idx = np.argsort(km)
ordered = km[idx]
cum = np.r_[0, np.cumsum(w[idx])] / w.sum()


def coverage(ranges):
    return 100 * cum[np.searchsorted(ordered, ranges, side="right")]


def delta(ranges, start=ref):
    return coverage(start) - coverage(ranges)


primary = ref * ratio[A]
caponly = ref * q[A]
a = np.searchsorted(ordered, primary, side="right")
c = np.searchsorted(ordered, caponly, side="right")
distinct = np.unique([i for l, h in zip(a, c) for i in range(l, h)])
assert (np.sum(a != c), len(distinct)) == (23, 11)
assert (b.original.groupby(b.age_type).sum().to_numpy() == [543, 698, 194]).all()
assert len(b[A & (b.capacity_context_lag_days <= 1)]) == 1434
assert np.sum((q >= 0.6) & (q < 0.7)) == 117
stats = []
limits = ref * ratio
for name, m in [
    ("window_A", A),
    ("all", q > 0),
    ("capacity_only_filter", q >= 0.8254),
    ("resistance_only_filter", (r >= 1) & (r <= 1.1238)),
    ("archive_70_80", b.source_capacity_soh_percent.between(70, 80, inclusive="left")),
    ("q_70_80", (q >= 0.70) & (q < 0.8)),
    ("q_60_70", (q >= 0.6) & (q < 0.7)),
    ("below70", q < 0.7),
    ("lag_le_1_A", A & (b.capacity_context_lag_days <= 1)),
]:
    y = delta(limits[m])
    cells = b.cell_key[m]
    stats.append(
        [
            name,
            len(y),
            cells.nunique(),
            y.mean(),
            pd.Series(y).groupby(cells.to_numpy()).mean().mean(),
            np.median(y),
            y.max(),
        ]
    )
oth = pd.DataFrame(
    stats, columns="sample n cells mean_pp equal_cell_mean_pp median_pp peak_pp".split()
)
oth.to_csv(args.out / "selection.csv", index=False)
print(oth.round(6).to_string(index=False))
print(
    "Distance, mean / median / p99; trips; mean excess km",
    w @ km / w.sum(),
    ordered[np.searchsorted(cum[1:], [0.5, 0.99])],
    w @ x.trips.to_numpy() / w.sum(),
    np.average(km[km > short] - short, weights=w[km > short]),
)
summary = []
for label, start, eta in [
    ("nominal", ref, ratio),
    ("fitted", 618.50, ratio),
    ("unrounded_fit", cal, ratio),
    ("signed", ref, q / (1 + 0.75 * loss / raw * (r - 1))),
    ("capacity_only", ref, q),
]:
    rr = start * eta[A]
    f = (km > rr.min()) & (km <= start)
    summary.append(
        [
            label,
            start,
            rr.min(),
            int((km > start).sum()),
            f.sum(),
            x.HOUSEID[f].nunique(),
            np.sum(f & ev),
            100 * w[f].sum() / w.sum(),
            np.sum(np.searchsorted(ordered, rr, side="right") != a),
        ]
    )
ss = pd.DataFrame(
    summary,
    columns="scenario fresh_km min_km initially_beyond new_days households overlap_nominal_days peak_increase_pp states_with_different_aged_coverage_vs_nominal".split(),
)
ss.to_csv(args.out / "risk.csv", index=False)
print(ss.to_string(index=False))
print("Checks complete.")
