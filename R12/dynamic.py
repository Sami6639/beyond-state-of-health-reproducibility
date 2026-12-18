"""Time-resolved pulse-profile audit, using the trip filter in travel.py."""

from travel import b, out, x, nom
import pandas as pd, numpy as np

g = pd.read_csv(out / "blocks.csv")
g = g[g.r_ref_10ms_mOhm.between(1, 1000)]
t = pd.read_csv(out / "simulation.csv")
e0 = 77.413145 * 0.90 * 1000 / nom
K = e0 / (t.chemical[:2] @ [0.55, 0.45])
xx = x.sort_values("km")


def loss(r):
    w = np.r_[0, np.cumsum(xx.WTHHFIN) / xx.WTHHFIN.sum() * 100]
    return (
        w[np.searchsorted(xx.km, nom, "right")] - w[np.searchsorted(xx.km, r, "right")]
    )


sums = []
states = []
for room in [True, False]:
    sub = g[
        (g.is_rt.eq(1) & g.t_avg_degC.between(24.5, 25.5))
        if room
        else (g.is_rt.eq(0) & (g.t_avg_degC - g.age_temp).abs().le(5))
    ]

    def profile(field):
        z = (
            b[["cell_key", field]]
            .rename(columns={field: "timestamp_s"})
            .reset_index()
            .sort_values("timestamp_s")
        )
        return (
            np.column_stack(
                [
                    pd.merge_asof(
                        z,
                        sub.loc[
                            sub.soc_nom == n,
                            ["cell_key", "timestamp_s", "r_ref_10ms_mOhm"],
                        ].sort_values("timestamp_s"),
                        by="cell_key",
                        on="timestamp_s",
                        direction="nearest",
                        tolerance=(12 if room else 36) * 3600.0,
                    )
                    .sort_values("index")
                    .r_ref_10ms_mOhm
                    for n in (10, 30, 50, 70, 90)
                ]
            )
            / b.baseline_r10_mohm.to_numpy()[:, None]
        )

    pa = profile("timestamp_s")
    pf = profile("baseline_resistance_timestamp_s")
    ok = np.isfinite(pa + pf).all(1)
    a = b[ok].copy()
    pa, pf = pa[ok], pf[ok]
    for start in [0.2, 0.5, 0.8]:
        inc = 0
        for j, w in enumerate([0.55, 0.45]):
            h = pd.read_csv(out / (t.cycle[j] + ".csv"))
            weights = (h.pwr_out_electrical_watts.to_numpy() / 394.2) ** 2
            weights /= weights.sum()
            drop = 1 - h.soc.to_numpy()

            def average(p, q):
                # Each path remains within a single interpolation interval or is clipped at the endpoint.
                val = []
                for k in range(0, len(p), 180):
                    grid = np.clip(
                        (start - drop[None, :] / q[k : k + 180, None] - 0.1) / 0.2, 0, 4
                    )
                    l = np.minimum(3, grid.astype(int))
                    v = grid - l
                    z = p[k : k + 180]
                    val.extend(
                        np.sum(
                            (
                                np.take_along_axis(z, l, axis=1) * (1 - v)
                                + np.take_along_axis(z, l + 1, axis=1) * v
                            )
                            * weights,
                            axis=1,
                        )
                    )
                return np.array(val)

            inc += (
                w
                * t.loss[j]
                * (average(pa, a.q.to_numpy()) - average(pf, np.ones(len(a))))
            )
        signed = 0.75 * K * inc
        simple = 0.75 * K * (t.loss[:2] @ [0.55, 0.45]) * (a.r - 1).clip(lower=0)
        diff = signed.clip(min=0) - simple
        rr = nom * a.q / (1 + signed.clip(min=0) / e0)
        gap = abs(loss(rr) - loss(a.range_km))
        states.append(
            pd.DataFrame(
                dict(
                    room=room,
                    start=start,
                    state=a.row_id,
                    signed=signed,
                    simple=simple,
                    dynamic_range=rr,
                )
            )
        )
        for sample in ["primary", "all"]:
            m = a.original if sample == "primary" else a.q > 0
            sums.append(
                [
                    room,
                    start,
                    sample,
                    m.sum(),
                    a.cell_key[m].nunique(),
                    diff[m].abs().mean(),
                    np.sqrt((diff[m] ** 2).mean()),
                    (rr - a.range_km).abs()[m].max(),
                    gap[m].max(),
                    sum(gap[m] > 1e-9),
                    loss(rr[m]).max(),
                    sum(signed[m] < -1e-12),
                ]
            )
pd.concat(states).to_csv(out / "dynamic_states.csv", index=False)
res = pd.DataFrame(
    sums,
    columns="room start sample n cells mae rmse max_km max_pp changed peak negative".split(),
)
res.to_csv(out / "dynamic.csv", index=False)
print(res.round(5).to_string(index=False))
