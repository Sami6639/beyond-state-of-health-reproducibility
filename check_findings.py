"""Check Section 4 after the main study scripts. Write aggregate results only."""

from pathlib import Path
import argparse, hashlib, zipfile
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("inputs", type=Path)
parser.add_argument("repository", type=Path)
parser.add_argument("--out", type=Path, default=Path("findings_output"))
args = parser.parse_args()
if not __debug__:
    raise RuntimeError("Enable Python assertions")
args.out.mkdir(parents=True, exist_ok=True)
src = args.repository / "analysis/results"
survey = args.inputs / "survey.zip"
assert (
    hashlib.sha256(survey.read_bytes()).hexdigest()
    == "64530c396d5f164d2259a22f7042f27bee5147babcd367568ddbfafe6c8bf34c"
)
with zipfile.ZipFile(survey) as z:
    t, v = [pd.read_csv(z.open(f + "v2pub.csv")) for f in ["trip", "veh"]]
assert len(t) == 31074 and not t.duplicated(["HOUSEID", "PERSONID", "TRIPID"]).any()
t = t[
    (t.HOUSEID > 0)
    & (t.VEHID > 0)
    & (t.DRVR_FLG == 1)
    & t.TRPTRANS.isin([1, 2, 3, 4, 6, 7])
    & (t.VMT_MILE >= 0)
]
keys = ["HOUSEID", "VEHID"]
x = (
    t.groupby(keys, as_index=False)
    .VMT_MILE.sum()
    .merge(v, on=keys, how="left", validate="1:1")
)
assert (
    len(t) == 20064
    and len(x) == 6943
    and x.HOUSEID.nunique() == 5436
    and x.STRATUMID.nunique() == 20
)
assert (x.WTHHFIN > 0).all() and (x.DRVRCNT > 0).all()
km = x.VMT_MILE * 1.609344
w = x.WTHHFIN
b = pd.read_csv(src / "states.csv")
a = b[b.original].copy()
assert (len(b), len(a)) == (3580, 1435)


def save(rows, name):
    tab = pd.DataFrame(rows)
    tab.to_csv(args.out / (name + ".csv"), index=False, float_format="%.10f")
    print(tab.round(6).to_string(index=False))
    return tab


def weighted_stat(y, mask):
    # Linearise the survey ratio and keep all active households for stratum centring.
    weights = w * mask
    weights = weights / weights.sum()
    mean = (weights * y).sum()
    lin = x[["HOUSEID", "STRATUMID"]].assign(score=weights * (y - mean))
    household = lin.groupby(["STRATUMID", "HOUSEID"]).score.sum().groupby(level=0)
    se = np.sqrt((household.size() * household.var()).sum())
    return dict(
        n=int(mask.sum()),
        estimate=mean,
        se=se,
        low95=mean - 1.96 * se,
        high95=mean + 1.96 * se,
    )


r0 = 300 * 1.609344
r = a.range_km.min()
rf = 618.50
af = r * rf / r0
new = (km > r) & (km <= r0)
old = km > r0
fit = (km > af) & (km <= rf)
assert (new.sum(), old.sum(), fit.sum(), (new & fit).sum()) == (17, 65, 13, 0)
records = []
for name, mask, limit in [
    ("new_at_aged", new, r),
    ("already_beyond_at_aged", old, r),
    ("all_beyond_at_aged", km > r, r),
    ("already_beyond_at_fresh", old, r0),
]:
    records.append(dict(sample=name, range_km=limit, **weighted_stat(km - limit, mask)))
dist = save(records, "excess_km")
assert abs(dist.estimate.iloc[2] - 311.98045) < 1e-4
assert abs(dist.estimate.iloc[1] - dist.estimate.iloc[3] - (r0 - r)) < 1e-9
events = []
for name, event in [
    ("nominal", new),
    ("fitted", fit),
    ("fitted_minus_nominal", fit.astype(int) - new.astype(int)),
]:
    events.append(dict(scenario=name, **weighted_stat(100 * event, w > 0)))
est = save(events, "paired_change_pp")
np.testing.assert_allclose(est.estimate[:2], [0.22336958, 0.18246230], atol=1e-7)
# Recalculate the paired standard error using a direct household sum of squares.
lin = (
    100 * w / w.sum() * (fit.astype(int) - new.astype(int) - est.estimate.iloc[2] / 100)
)
h = lin.groupby([x.STRATUMID, x.HOUSEID]).sum()
var = 0
for st, vals in h.groupby(level=0):
    var += len(vals) / (len(vals) - 1) * np.sum((vals - vals.mean()) ** 2)
assert abs(var**0.5 - est.se.iloc[2]) < 1e-10
pairs = pd.read_csv(src / "all_pairs.csv")
primary = pairs[pairs.original]
assert len(primary) == 11480 and primary.covered_days.nunique() == 18
assert (primary.se_pp <= 1e-10).sum() == 2096 and (primary.p < 0.05).sum() == 220
best = primary.loc[primary.contrast_pp.abs().idxmax()]
print(
    "Largest primary absolute contrast, first row by file order:",
    best[["range_km", "contrast_pp", "lcl95_pp", "ucl95_pp", "group"]].to_dict(),
)
matches = primary[
    (primary.group == best.group) & (primary.covered_days == best.covered_days)
]
print(
    "Count and range span of the same coverage set",
    len(matches),
    matches.range_km.min(),
    matches.range_km.max(),
)
# Accumulate weights of all days at or below a limit, including boundary ties.
order = np.argsort(km.to_numpy())
d = km.to_numpy()[order]
cw = np.r_[0, w.to_numpy()[order].cumsum()] / w.sum()


def count(lim):
    return np.searchsorted(d, lim, side="right")


bands = {
    "A": a,
    "82.54_to_100": b[b.q.between(0.8254, 1)],
    "80_to_below_82.54": b[(b.q >= 0.8) & (b.q < 0.8254)],
    "70_to_below_80": b[(b.q >= 0.70) & (b.q < 0.80)],
    "below_70": b[b.q < 0.7],
    "60_to_below_70": b[(b.q >= 0.60) & (b.q < 0.70)],
    "all": b,
}
summary = []
for label, g in bands.items():
    lim = g.range_km.min()
    ev = (km > lim) & (km <= r0)
    stats = weighted_stat(100 * ev, w > 0)
    rise = 100 * (cw[count(r0)] - cw[count(g.range_km)])
    assert abs(rise.max() - stats["estimate"]) < 1e-9
    summary.append(
        dict(
            band=label,
            states=len(g),
            cells=g.cell_key.nunique(),
            min_km=lim,
            days=ev.sum(),
            median_pp=np.median(rise),
            peak_pp=stats["estimate"],
            low95=stats["low95"],
            high95=stats["high95"],
        )
    )
save(summary, "capacity_bands")
joint = count(a.range_km)
capacity = count(a.q * r0)
unique = set(i for lo, hi in zip(joint, capacity) for i in range(lo, hi))
assert (len(unique), sum(joint != capacity), max(capacity - joint)) == (11, 23, 1)
print("States with a classification change (%)", 100 * np.mean(joint != capacity))
print("Largest extra risk at 300 miles (pp)", 100 * (cw[capacity] - cw[joint]).max())
peak = pairs.loc[
    pairs.range_km == r,
    ["group", "group_loss_pp", "contrast_pp", "lcl95_pp", "ucl95_pp"],
]
save(peak, "at_shortest_primary_range")
# Check the risk columns of Table 3 directly against the survey.
groups = {
    "all": w > 0,
    "rural": x.URBRUR == 2,
    "urban": x.URBRUR == 1,
    "vehicle_deficit": x.HHVEHCNT < x.DRVRCNT,
    "vehicle_driver_parity": x.HHVEHCNT == x.DRVRCNT,
    "vehicle_surplus": x.HHVEHCNT > x.DRVRCNT,
    "household_with_children": x.LIF_CYC.between(3, 8),
    "no_children_non_retired": x.LIF_CYC.between(1, 2),
    "retired_no_children": x.LIF_CYC.between(9, 10),
}
rows = []
for name, mask in groups.items():
    weights = w[mask]
    fresh = 100 * np.average(old[mask], weights=weights)
    aged = 100 * np.average((km > r)[mask], weights=weights)
    contrast = aged - fresh - est.estimate.iloc[0]
    if name != "all":
        assert abs(contrast - peak.set_index("group").loc[name, "contrast_pp"]) < 1e-9
    rows.append(
        dict(
            group=name,
            days=int(mask.sum()),
            effective_n=weights.sum() ** 2 / (weights @ weights),
            new_days=int(new[mask].sum()),
            fresh_pct=fresh,
            aged_pct=aged,
            increase_pp=aged - fresh,
            contrast_pp=contrast,
        )
    )
table = save(rows, "table_3")
assert abs(table.effective_n.iloc[0] - 4084.1) < 0.05
assert len(matches) == 62
assert np.allclose(
    [matches.range_km.min(), matches.range_km.max()],
    [408.49, 413.01],
    rtol=0,
    atol=0.005,
)
# Verify the requested splits for the original state window.
low = (b.q < 0.8254) | (b.q > 1)
outside = (b.r < 1) | (b.r > 1.1238)
print(
    "Exclusions",
    sum(low & ~outside),
    sum(~low & outside),
    sum(low & outside),
    sum(~low & (b.r < 1)),
)
assert (
    sum(low & ~outside),
    sum(~low & outside),
    sum(low & outside),
    sum(~low & (b.r < 1)),
) == (99, 1052, 994, 849)
external = pd.read_csv(src / "external_metrics.csv")
raw = external.loc[
    (external.scope == "new_models")
    & (external.scale == "raw")
    & (external.method == "phase_mean"),
    "mae",
].item()
print("Raw external error", raw)
assert round(raw, 2) == 29.54
summary = pd.read_csv(args.repository / "results/paired_summary.csv")
sub = summary[
    (summary.unit == "vehicle_day")
    & summary.rule.isin(["rating_fastsim", "US06_profile"])
    & summary.omission.isin(["none", "ModelS", "DOE_only"])
]
save(sub, "transfer_checks")
print("Checks passed.")
