"""Source check after the AAA analysis. Reuse the rating rule with no new fitted parameters."""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from vehicle import cycles, vehicle, simulate, out
from extract import digest

# DOE FY 2012 Vehicle and Systems Simulation and Testing, Fig. 6 (PDF p. 107),
# https://www1.eere.energy.gov/vehiclesandfuels/pdfs/program/2012_vsst_report.pdf
# 2012 Nissan Leaf. Fig. 6 has separate AC and DC rows. Only DC is used.
# Ratings https://www.fueleconomy.gov/feg/Find.do?action=sbs&id=32154
# EPA 12tstcar.csv, KLC221, target coefficients and test weight.
raw = Path(sys.argv[1])
assert (
    digest(raw / "12tstcar.csv")
    == "b4167656b3b1cac2d2ef9bbe8ef852eb8dcb762d40688c5a9c9ec22701bcf697"
)
d = pd.read_csv(raw / "12tstcar.csv", encoding="latin1")
match = d.loc[
    d["Test Vehicle ID"] == "KLC221",
    [
        "Equivalent Test Weight (lbs.)",
        "Target Coef A (lbf)",
        "Target Coef B (lbf/mph)",
        "Target Coef C (lbf/mph**2)",
    ],
].drop_duplicates()
assert len(match) == 1
lb, A, B, C = match.values[0]
vals = []
for n, c in zip(["UDDS", "HWFET", "US06"], cycles(raw)):
    v = np.array(c.to_pydict()["speed_meters_per_second"])
    mid = 0.5 * (v[1:] + v[:-1])
    mph = mid / 0.44704
    X = np.column_stack([np.ones_like(mid), mph**2])
    a = vehicle()
    _, vs, _ = simulate(a, c)
    F = 4.4482216152605 * (A + B * mph + C * mph**2)
    u, h = np.linalg.lstsq(X * np.sqrt(mid[:, None]), F * np.sqrt(mid), rcond=None)[0]
    b = vehicle()
    b["mass_kilograms"] = lb * 0.45359237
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
    difference = (actual["energy_rr_joules"] + actual["energy_drag_joules"]) / work - 1
    assert abs(difference) < 1e-7
    vals.append(y[2])
sim = np.array(vals)
t = pd.read_csv(out / "simulation.csv")
ref = (
    pd.read_csv(out / "external_errors.csv")
    .query("figure==72 and scale=='pooled' and method=='phase_mean'")
    .set_index("cycle")
    .loc[["UDDS", "HWFET"], "obs"]
    .values
)
w = np.array([0.55, 0.45])
level = w @ (ref * np.array([128 / 106, 110 / 92]))
pred = sim * level / (w @ sim[:2])
measured = np.array([194.0, 228.0, 334.0]) / 1.609344
r = pd.DataFrame(
    dict(
        cycle=["UDDS", "HWFET", "US06"],
        measured=measured,
        pooled=t.pooled.round(2),
        rating_fastsim=pred,
        signed=pred - measured,
        error_pct=100 * (pred - measured) / measured,
    )
)
r.to_csv(out / "doe2012.csv", index=False)
print(r.round(4).to_string(index=False))
print(
    "DOE: pooled MAE, indexed MAE, indexed MAPE, indexed RMSE, mixed measured and forecast",
    abs(r.pooled - measured).mean(),
    abs(r.signed).mean(),
    abs(r.error_pct).mean(),
    np.sqrt(np.mean(r.signed**2)),
    w @ measured[:2],
    level,
)
np.testing.assert_allclose(
    [abs(r.signed).mean(), abs(r.error_pct).mean(), level],
    [7.6529504, 4.8214732, 130.3190740],
    rtol=0,
    atol=1e-6,
)
