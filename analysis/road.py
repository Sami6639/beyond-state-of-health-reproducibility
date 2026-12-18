"""Vehicle-specific proxy inputs, held-out AAA car models, no target consumption used for tuning."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from vehicle import simulate, cycles, vehicle, out
from extract import digest

raw = Path(sys.argv[1])
rows = []
for year, file, sha, models in [
    (
        2017,
        "17tstcar-2018-05-30.xlsx",
        "2ce0f03f09ef7a35be34e599b80d83e9ce1ce6b3b5a52bee0bbaaa8cf3759a64",
        {"DS216-L2S": 78, "VW370-7-0722": 81},
    ),
    (
        2018,
        "18tstcar-2018-10-24.xlsx",
        "2345c2b4f54404b375091f14f2e1c953447f1d8c96afd9d01cba871f40d3b61a",
        {"VB88844": 69, "KWB115": 75, "001HFV5002": 72},
    ),
]:
    assert digest(raw / file) == sha
    d = pd.read_excel(raw / file)
    for key, fig in models.items():
        for w, A, B, C in (
            d.loc[d["Test Vehicle ID"] == key]
            .iloc[:, [21, 54, 55, 56]]
            .drop_duplicates()
            .values
        ):
            rows.append([year, key, fig, w, A, B, C])
e = pd.DataFrame(rows, columns="year test_id figure lb A B C".split())
assert len(e) == 7
e.to_csv(out / "epa_inputs.csv", index=False)
pred = []
for n, c in zip(["UDDS", "HWFET", "US06"], cycles(raw)):
    v = np.array(c.to_pydict()["speed_meters_per_second"])
    mid = 0.5 * (v[1:] + v[:-1])
    mph = mid / 0.44704
    X = np.column_stack([np.ones_like(mid), mph**2])
    a = vehicle()
    _, vs, _ = simulate(a, c)
    for i, r in e.iterrows():
        # Distance-weighted projection of F = A+Bv+Cv^2 on [1,v^2].
        F = 4.4482216152605 * (r.A + r.B * mph + r.C * mph**2)
        u, h = np.linalg.lstsq(X * np.sqrt(mid[:, None]), F * np.sqrt(mid), rcond=None)[
            0
        ]
        b = vehicle()
        b["mass_kilograms"] = r.lb * 0.45359237
        ch = b["chassis"]
        ch["wheel_rr_coef"] *= (
            u
            * mid.sum()
            / vs["energy_rr_joules"]
            * a["mass_kilograms"]
            / b["mass_kilograms"]
        )
        ch["drag_coef"] *= h * (mid @ mph**2) / vs["energy_drag_joules"]
        y, actual, _ = simulate(b, c)
        work = F @ mid
        difference = (
            actual["energy_rr_joules"] + actual["energy_drag_joules"]
        ) / work - 1
        assert abs(difference) < 1e-7
        pred.append(
            [
                r.figure,
                n,
                r.lb,
                ch["wheel_rr_coef"],
                ch["drag_coef"],
                work,
                difference,
                y[2],
            ]
        )
p = pd.DataFrame(
    pred, columns="figure cycle lb crr cd work_J rel_error terminal".split()
)
p.to_csv(out / "epa_runs.csv", index=False)
g = (
    p.groupby(["figure", "cycle"], sort=False)
    .terminal.agg(["mean", "min", "max"])
    .reset_index()
)
control = g[g.figure == 72].set_index("cycle")["mean"]
d = pd.read_csv(out / "external_errors.csv").query(
    "method=='phase_mean' and scale=='pooled'"
)
anchor = d[d.figure == 72].set_index("cycle").obs
r = d[d.figure != 72].merge(g, validate="1:1", on=["figure", "cycle"])
r["factor"] = r.cycle.map(anchor / control)
for k in ["mean", "min", "max"]:
    r["road_" + k] = r[k] * r.factor
r["road_error"] = r.road_mean - r.obs
r["road_pct"] = 100 * r.road_error / r.obs
r.to_csv(out / "road.csv", index=False)
print(
    r[["model", "cycle", "obs", "error", "mean", "road_mean", "road_error", "road_pct"]]
    .round(2)
    .to_string(index=False)
)


def stats(d):
    return pd.Series(
        [
            d.mean(),
            d.abs().mean(),
            np.sqrt((d**2).mean()),
            100 * (d / r.obs[d.index]).abs().mean(),
            (abs(d) <= 0.05 * r.obs[d.index]).sum(),
        ],
        index=["bias", "mae", "rmse", "mape", "within5"],
    )


table = {}
for k in ["pred", "mean", "road_mean", "road_min", "road_max"]:
    err = r[k] - r.obs
    table[k] = stats(err)
    for j in r.figure.unique():
        table[k + "_omit_" + str(j)] = stats(err[r.figure != j])
        table[k + "_only_" + str(j)] = stats(err[r.figure == j])
res = pd.DataFrame(table).T
print(res.loc[["pred", "mean", "road_mean", "road_min", "road_max"]])
res.to_csv(out / "road_metrics.csv")
# Conditional prediction requires two vehicle-specific observations per test.
for k in ["pred", "mean"]:
    ratio = r.obs / r[k]
    r["conditional_" + k] = (
        r[k] * (ratio.groupby(r.figure).transform("sum") - ratio) / 2
    )
    r["delta_" + k] = r["conditional_" + k] - r.obs
r.to_csv(out / "road.csv", index=False)
rr = {}
for k in ["pred", "mean"]:
    delta = r["delta_" + k]
    rr[k] = stats(delta)
    for j in r.figure.unique():
        rr[k + "_omit_" + str(j)] = stats(delta[r.figure != j])
        rr[k + "_only_" + str(j)] = stats(delta[r.figure == j])
    for j in r.cycle.unique():
        rr[k + "_" + j] = stats(delta[r.cycle == j])
pd.DataFrame(rr).T.to_csv(out / "conditional_metrics.csv")
