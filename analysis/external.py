"""Out-of-model check. Rounded simulated predictions (Wh/km) from Supplement Table S2.
American Automobile Association, AAA Electric Vehicle Range Testing (Feb 2019), Appendix 11, Figs. 69,72,75,78,81.
https://www.aaa.com/AAA/common/AAR/files/AAA-Electric-Vehicle-Range-Testing-Report.pdf
All AAA source values in kWh/mile. U = UDDS, H = HWFET, A = US06.
"""

import numpy as np, pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent
out = base / "results"
out.mkdir(exist_ok=True)
from extract import digest

assert (
    digest(base / "data" / "aaa.csv")
    == "c73ac09bd69f82008a745f80f8f9dfa06f5de5087ec34d88a44d9cecdf530e24"
)
aaa = pd.read_csv(base / "data/aaa.csv")
pred = (
    pd.read_csv(out / "simulation.csv")[["raw", "nominal", "pooled"]]
    .round(2)
    .to_dict("list")
)
rows = []
for _, v in aaa.iterrows():
    for k, (s, cycle, m) in enumerate(zip("UHA", ["UDDS", "HWFET", "US06"], [4, 2, 2])):
        phase = np.array([v[s + str(i + 1)] for i in range(m)])
        for method, value in [
            ("phase_mean", phase.mean()),
            ("reverse_0.7", v["adjusted_" + s] * 0.7),
        ]:
            obs = value * 1000 / 1.609344
            for name, z in pred.items():
                err = z[k] - obs
                rows.append(
                    (
                        method,
                        v.model,
                        v.figure,
                        cycle,
                        name,
                        obs,
                        z[k],
                        err,
                        100 * err / obs,
                        abs(err) <= obs * 0.05,
                    )
                )
d = pd.DataFrame(
    rows,
    columns="method model figure cycle scale obs pred error error_pct within_5pct".split(),
)
d.to_csv(out / "external_errors.csv", index=False)
res = []
for (method, scale), group in d.groupby(["method", "scale"]):
    for typ, sub in [
        ("new_models", group[group.figure != 72]),
        ("new_brands", group[~group.figure.isin([72, 78])]),
        ("bolt_only", group[group.figure == 72]),
    ] + [(m, g) for m, g in group.groupby("model") if g.figure.iloc[0] != 72]:
        e = sub.error
        res.append(
            [
                method,
                scale,
                typ,
                len(e),
                e.mean(),
                e.abs().mean(),
                np.sqrt((e**2).mean()),
                sub.error_pct.abs().mean(),
                sub.within_5pct.sum(),
                e.min(),
                e.max(),
            ]
        )
t = pd.DataFrame(
    res,
    columns="method scale scope n bias mae rmse mape within5 min_error max_error".split(),
)
t.to_csv(out / "external_metrics.csv", index=False)
