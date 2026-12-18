"""Energy, exposure and engineering sensitivities. Run after road.py and dynamic.py."""

from dynamic import x, xx, nom, b, t, e0, K, out, loss
from vehicle import cycles, simulate, vehicle
from pathlib import Path
import sys, numpy as np, pandas as pd
from travel import M, groups

rows = []
cc = cycles(Path(sys.argv[2]))[:2]
for typ in [
    "base",
    "0.96",
    "0.94",
    "0.90",
    "750",
    "1500",
    "mass",
    "drag",
    "rr",
    "combined",
]:
    a = vehicle()
    if typ.startswith("0.") or typ == "combined":
        a["pt_type"]["BEV"]["transmission"]["eff_interp"] = (
            0.94 if typ == "combined" else float(typ)
        )
    if typ in ["750", "1500", "combined"]:
        a["pwr_aux_base_watts"] = 750 if typ == "750" else 1500
    if typ in ["mass", "combined"]:
        a["mass_kilograms"] *= 1.1
    if typ in ["drag", "combined"]:
        a["chassis"]["drag_coef"] *= 1.1
    if typ in ["rr", "combined"]:
        a["chassis"]["wheel_rr_coef"] *= 1.1
    y = np.array([simulate(a, c)[0][1] for c in cc])
    rows.append([typ, *y, y @ [0.55, 0.45]])
s = pd.DataFrame(rows, columns=["input", "UDDS", "HWFET", "weighted"])
s["difference"] = s.weighted - s.weighted[0]
s.to_csv(out / "component.csv", index=False)
print(s.round(3))
cap = (
    pd.read_csv(out / "capacity.csv")
    .sort_values("timestamp_s")
    .drop_duplicates("cell_key")
    .set_index("cell_key")
)
wh = b.measured_energy_wh / b.cell_key.map(cap.measured_energy_wh)
key = ["cell_key", "timestamp_s"]
checks = pd.read_csv(out / "capacity.csv").set_index(key)
charge = -checks.delta_q_dischg_Ah.reindex(
    pd.MultiIndex.from_arrays([b.cell_key, b.capacity_context_timestamp_s])
).to_numpy()
ah = charge / (-b.cell_key.map(cap.delta_q_dischg_Ah))
assert (ah > 0).all() and (wh > 0).all()
volts = wh / ah
L = 0.75 * (t.loss[:2] @ [0.55, 0.45]) * K / e0


def dist(q, r=b.r, alpha=0.75):
    return nom * q / (1 + L * alpha / 0.75 * (r - 1).clip(lower=0))


assert np.allclose(b.range_km, dist(b.q), atol=1e-9, rtol=0)
rows = []
for name, m in [
    ("primary", b.original),
    ("70-80", b.q.between(0.7, 0.8, inclusive="left")),
    ("below70", b.q < 0.7),
    ("all", b.q > 0),
]:
    base = loss(b.range_km[m])
    alt = loss(nom * wh[m])
    rows.append(
        [
            name,
            m.sum(),
            volts[m].median(),
            100 * (wh - b.q)[m].median(),
            base.max(),
            alt.max(),
            abs(base - alt).max(),
            (nom * b.q - b.range_km)[m].max(),
            loss(dist(b.q, b.r1s_rel)[m]).max(),
            loss(dist(b.q, alpha=0.50)[m]).max(),
            loss(dist(b.q, alpha=1)[m]).max(),
        ]
    )
q = pd.DataFrame(
    rows,
    columns="window n voltage energy_gap_pp peak_pp Wh_peak_pp max_gap_pp max_km pulse1s alpha50 alpha100".split(),
)
print(q.round(5).to_string(index=False))
q.to_csv(out / "energy.csv", index=False)
road = pd.read_csv(out / "road.csv")


def weighted(g, k):
    return g.set_index("cycle").loc[["UDDS", "HWFET"], k].values @ [0.55, 0.45]


scales = {str(mi) + "mi": mi * 1.609344 for mi in [200, 300, 400]}
scales.update(
    {
        j: 618.50 * weighted(g, "pred") / weighted(g, "obs")
        for j, g in road.groupby("model")
    }
)
W = np.vstack([np.zeros(9), np.cumsum(M[np.argsort(x.km.to_numpy())], axis=0)]) * 100


def cov(r):
    return W[np.searchsorted(xx.km, r, "right")]


rows = []
for j, start in scales.items():
    r = b.range_km[b.original] * start / nom
    mat = cov(start) - cov(r)
    delta = mat[:, 1:] - mat[:, [0]]
    i, k = np.unravel_index(abs(delta).argmax(), delta.shape)
    rows.append(
        [
            j,
            start,
            r.min(),
            cov(start)[0],
            cov(r.min())[0],
            mat[:, 0].max(),
            delta[i, k],
            list(groups)[k],
            sum((x.km > r.min()) & (x.km <= start)),
        ]
    )
z = pd.DataFrame(
    rows,
    columns="scenario start_km minimum_km fresh_coverage_pct minimum_coverage_pct peak_pp max_contrast_pp group events".split(),
)
print(z.round(5).to_string(index=False))
z.to_csv(out / "range_stress.csv", index=False)
