"""Post hoc paired propagation tests. Usage: python conditional.py /path/to/inputs
Run analysis/run.py first with the same input directory. No per-household outputs.
"""

import sys, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
r = base / "analysis"
out = base / "results"
out.mkdir(exist_ok=True)
survey = Path(sys.argv[1]) / "survey.zip"
assert (
    hashlib.sha256(survey.read_bytes()).hexdigest()
    == "64530c396d5f164d2259a22f7042f27bee5147babcd367568ddbfafe6c8bf34c"
)
with zipfile.ZipFile(survey) as z:
    trip, veh = [pd.read_csv(z.open(f"{k}v2pub.csv")) for k in ("trip", "veh")]
x = (
    trip.query(
        "HOUSEID>0 and VEHID>0 and DRVR_FLG==1 and TRPTRANS in [1,2,3,4,6,7] and VMT_MILE>=0"
    )
    .groupby(["HOUSEID", "VEHID"], as_index=False)
    .VMT_MILE.sum()
    .merge(veh, on=["HOUSEID", "VEHID"], validate="1:1")
    .sort_values("VMT_MILE")
)
assert len(x) == 6943 and x.HOUSEID.nunique() == 5436
ss = pd.read_csv(r / "results/states.csv").query("original")
eta = ss.range_km.to_numpy() / 482.8032
assert len(eta) == 1435
models = [69, 75, 78, 81]
names = ["i3s", "Leaf2018", "ModelS", "eGolf", "DOE_Leaf2012"]
w = np.array([0.55, 0.45])
det = (
    pd.read_csv(r / "results/validation_detail.csv")
    .set_index(["figure", "cycle"])
    .loc[pd.MultiIndex.from_product([models, ["UDDS", "HWFET", "US06"]])]
)
leaf = (
    pd.read_csv(r / "results/doe2012.csv")
    .set_index("cycle")
    .loc[["UDDS", "HWFET", "US06"]]
)
P = np.vstack([det.predicted.to_numpy().reshape(4, 3), leaf.rating_fastsim])
O = np.vstack([det.measured.to_numpy().reshape(4, 3), leaf.measured])
raw = pd.read_csv(r / "data/aaa.csv").set_index("figure").loc[models]
phases = raw[["A1", "A2"]].to_numpy() * 1000 / 1.609344
np.testing.assert_allclose(phases.mean(1), O[:4, 2])
mpge = np.vstack(
    [
        pd.read_csv(r / "data/ratings.csv")
        .set_index("figure")
        .loc[models, ["city", "highway"]],
        [106, 92],
    ]
)


def estimate(sim, ratings, us06=None, use_ratio=True):
    # A common scalar on all three simulated cycles cancels in the US06 ratio.
    # This function is never passed target UDDS or HWFET observations.
    level = sim[:, :2] @ w
    if us06 is not None:
        level = level * us06 / sim[:, 2]
    profile = 1 / ratings if use_ratio else sim[:, :2]
    result = profile * (level / (profile @ w))[:, None]
    np.testing.assert_allclose(result @ w, level)
    return result


estimates = {
    "rating_fastsim": P[:, :2],
    "profile": estimate(P, mpge),
    "US06_only": estimate(P, mpge, O[:, 2], False),
    "US06_profile": estimate(P, mpge, O[:, 2]),
    "phase1": estimate(P[:4], mpge[:4], phases[:, 0]),
    "phase2": estimate(P[:4], mpge[:4], phases[:, 1]),
}
estimates["equal_pool"] = 0.5 * (estimates["profile"] + estimates["US06_profile"])
np.testing.assert_allclose(estimates["profile"] @ w, estimates["rating_fastsim"] @ w)
np.testing.assert_allclose(estimates["US06_profile"] @ w, estimates["US06_only"] @ w)
ref = 618.50 * (np.array([103.08, 122.69]) @ w)
details = []
masks = []
for unit, z in [
    ("vehicle_day", x),
    ("household_max", x.drop_duplicates("HOUSEID", keep="last")),
]:
    km = z.VMT_MILE.to_numpy() * 1.609344
    wt = z.WTHHFIN.to_numpy()
    cw = np.r_[0, 100 * np.cumsum(wt) / wt.sum()]

    def cdf(th):
        return cw[np.searchsorted(km, th, "right")]

    def risk(v):
        return cdf(v) - cdf(v * eta)

    def flags(v):
        return (km > v * eta.min()) & (km <= v)

    for method, est in estimates.items():
        for j, y in enumerate(est):
            obs = O[j, :2]
            d = y - obs
            v, u = ref / (obs @ w), ref / (y @ w)
            f, g = flags(v), flags(u)
            err = risk(u) - risk(v)
            np.testing.assert_allclose(
                err[eta.argmin()],
                100 * (wt[g].sum() - wt[f].sum()) / wt.sum(),
                atol=1e-10,
            )
            if unit == "vehicle_day" and j < 4 and method in ["rating_fastsim", "US06_profile"]:
                masks.append((g.astype(float) - f) * wt)
            details.append(
                [
                    unit,
                    method,
                    names[j],
                    *obs,
                    *y,
                    *d,
                    *list(100 * d / obs),
                    d @ w,
                    v,
                    u,
                    risk(v).max(),
                    risk(u).max(),
                    risk(u).max() - risk(v).max(),
                    abs(err).mean(),
                    f.sum(),
                    g.sum(),
                    (f & ~g).sum(),
                    (~f & g).sum(),
                    (f != g).sum(),
                    100 * wt[f != g].sum() / wt.sum(),
                ]
            )
d = pd.DataFrame(
    details,
    columns="unit rule model U H predicted_U predicted_H U_error H_error U_pct H_pct mix_error start_km predicted_start_km peak_pp predicted_peak_pp peak_gap_pp mean_state_abs_pp n_obs n_pred missed extra switches switched_weight_pp".split(),
)
d.to_csv(out / "paired_detail.csv", index=False)
m = []
for (unit, rule), g in d.groupby(["unit", "rule"], sort=False):
    for skip in ["none", *names[:4], "DOE_only"]:
        sub = (
            g[g.model == "DOE_Leaf2012"]
            if skip == "DOE_only"
            else g[~g.model.isin(["DOE_Leaf2012", skip])]
        )
        if len(sub) == 0:
            continue
        a = sub[["U_error", "H_error"]].to_numpy()
        m.append(
            [
                unit,
                rule,
                skip,
                len(sub),
                abs(a).mean(),
                np.mean(a * a) ** 0.5,
                sub[["U_pct", "H_pct"]].abs().to_numpy().mean(),
                (sub[["U_pct", "H_pct"]].abs() <= 5).sum().sum(),
                sub.mix_error.abs().mean(),
                sub.peak_gap_pp.abs().mean(),
                sub.mean_state_abs_pp.mean(),
                sub.switches.sum(),
                sub.switched_weight_pp.mean(),
            ]
        )
m = pd.DataFrame(
    m,
    columns="unit rule omission n mae rmse mape within5 mix_mae peak_abs_pp state_abs_pp switches mean_switched_weight_pp".split(),
)
m.to_csv(out / "paired_summary.csv", index=False)
print(
    m[m.omission.isin(["none", "DOE_only", "ModelS"]) & (m.unit == "vehicle_day")]
    .round(5)
    .to_string(index=False)
)
print(
    m[(m.omission == "none") & (m.unit == "household_max")]
    .round(5)
    .to_string(index=False)
)
# Household-cluster bootstrap. Use paired strata draws for every car and rule.
h = x[["STRATUMID", "HOUSEID", "WTHHFIN"]].copy()
for i, a in enumerate(masks):
    h[f"v{i}"] = a
h = h.groupby(["STRATUMID", "HOUSEID"]).sum()
assert len(h) == 5436 and len(masks) == 8
rng = np.random.default_rng(9557776)
tot = np.zeros((5000, 9))
for _, g in h.groupby(level=0):
    for i in range(0, 5000, 100):
        idx = rng.integers(0, len(g), size=(100, len(g)))
        tot[i : i + 100] += g.to_numpy()[idx].sum(axis=1)
paired = 100 * (abs(tot[:, 5:]).mean(1) - abs(tot[:, 1:5]).mean(1)) / tot[:, 0]
summary = pd.DataFrame(
    [
        dict(
            draws=len(paired),
            lower_pp=np.quantile(paired, 0.025),
            median_pp=np.median(paired),
            upper_pp=np.quantile(paired, 0.975),
            fraction_lower=(paired < 0).mean(),
        )
    ]
)
summary.to_csv(out / "paired_resampling.csv", index=False)
print(summary.to_string(index=False))
# Cross-check the common-pack reconstruction against the rating-calibrated FASTSim estimates and expected rounded outputs.
prev = pd.read_csv(r / "results/exposure.csv").query("method=='rating_fastsim'")
b = d.query("unit=='vehicle_day' and rule=='rating_fastsim'").iloc[:4]
np.testing.assert_allclose(b.peak_gap_pp, prev.difference_pp, atol=1e-10)
np.testing.assert_array_equal(b.switches, prev.switches)
for unit, counts, gaps in [
    ("vehicle_day", [28, 19], [0.02768443, 0.01317991]),
    ("household_max", [27, 18], [0.03201, 0.01373]),
]:
    sub = (
        m[(m.unit == unit) & (m.omission == "none")]
        .set_index("rule")
        .loc[["rating_fastsim", "US06_profile"]]
    )
    np.testing.assert_allclose(sub.peak_abs_pp, gaps, atol=0.000005)
    np.testing.assert_array_equal(sub.switches, counts)
    np.testing.assert_allclose(sub.mae, [5.985364, 3.241944], atol=0.000001)
np.testing.assert_allclose(
    summary[["lower_pp", "upper_pp"]].values, [[-0.047259, 0.005408]], atol=0.000001
)
print("Conditional analysis checks passed.")
