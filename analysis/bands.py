"""Compare range classifications and consumption errors across capacity bands.

Run through reproduce.py. Only aggregate results are written. These are
sensitivity analyses. The comparison unit for vehicle errors is one model.
"""
import numpy as np
import pandas as pd

NOMINAL = 482.8032
FITTED = 618.50


def groups(states):
    q = states.q
    lowest = q.idxmin()
    parts = {
        "82.54-100": q >= .8254,
        "80-82.54": (q >= .8) & (q < .8254),
        "70-80": (q >= .7) & (q < .8),
        "below70": q < .7,
    }
    assert (sum(parts.values()) == 1).all()
    return {
        "A": states.original,
        "all": q > 0,
        **parts,
        "drop_min": states.index != lowest,
        "drop_cell": states.cell_key != states.loc[lowest, "cell_key"],
        "60-70": (q >= .6) & (q < .7),
    }


def bounds(km, cumulative, q, ratio):
    """Maximum within-state effect over 200 to 400 miles, in percentage points."""
    low, high = np.array([200, 400]) * 1.609344
    result = np.zeros(len(q))
    for i, (capacity, joint) in enumerate(zip(q, ratio)):
        if capacity - joint < 1e-12:
            continue
        # A day enters at equality with the capacity-only range and leaves
        # at equality with the joint range. Evaluate coincident events together.
        entry, exit_at = km / capacity, km / joint
        candidates = np.r_[low, entry[(entry >= low) & (entry <= high)], high]
        included = cumulative[np.searchsorted(entry, candidates, side="right")]
        excluded = cumulative[np.searchsorted(exit_at, candidates, side="right")]
        result[i] = (included - excluded).max()
    return result


def run(out, reference, screened, states, detail):
    q = states.q.to_numpy()
    ratio = states.range_km.to_numpy() / NOMINAL
    assert (ratio > 0).all() and (ratio <= q + 1e-12).all()
    ratio = np.where(np.abs(q - ratio) < 1e-12, q, ratio)
    cars = pd.read_csv(detail)
    cars = cars[(cars.unit == "vehicle_day") & (cars.model != "DOE_Leaf2012")]
    resistance, travel, sweep, transfer = [], [], [], []
    for sample, days in [("reference", reference), ("screened", screened)]:
        ordered = days.sort_values("km")
        km = ordered.km.to_numpy()
        w = ordered.WTHHFIN.to_numpy()
        w = w / w.sum()
        cumulative = np.r_[0., 100 * np.cumsum(w)]

        def count(z):
            return np.searchsorted(km, z, side="right")

        def risk(start, fractions):
            return cumulative[count(start)] - cumulative[count(start * fractions)]

        maxima = bounds(km, cumulative, q, ratio)
        for label, select in groups(states).items():
            a, r = q[select], ratio[select]
            sweep.append([sample, label, maxima[select].max()])
            for start in [NOMINAL, FITTED]:
                i, j = count(start * a), count(start * r)
                assert (i >= j).all()
                unique = {k for lo, hi in zip(j, i) for k in range(lo, hi)}
                peak_a, peak_r = risk(start, a.min()), risk(start, r.min())
                resistance.append([
                    sample, label, start, len(a), (i != j).sum(), 100 * (i != j).mean(),
                    len(unique), (i - j).sum(), (cumulative[i] - cumulative[j]).max(),
                    peak_a, peak_r, peak_r - peak_a,
                ])
                end = start * r.min()
                prior = km > start
                new = (km > end) & ~prior
                extra = np.maximum(km - end, 0) - np.maximum(km - start, 0)
                np.testing.assert_allclose(100 * w @ new, peak_r, atol=1e-9)
                # One full recharge can add at most one more modelled range.
                # No route, actual charging stop or monetary outcome is imputed.
                travel.append([
                    sample, label, start, end, new.sum(), peak_r, prior.sum(),
                    100 * (w @ (extra * prior)) / (w @ extra), (km > 2 * end).sum(),
                ])

            def flags(start):
                return (km > start * r.min()) & (km <= start)

            for method in ["common", "rating_fastsim", "US06_profile"]:
                source = "rating_fastsim" if method == "common" else method
                subset = cars[cars.rule == source]
                assert len(subset) == subset.model.nunique() == 4
                for tag, use in [("four", subset), ("omit_S", subset[subset.model != "ModelS"])]:
                    peaks, means, switches = [], [], []
                    for car in use.itertuples():
                        measured = car.start_km
                        estimate = FITTED if method == "common" else car.predicted_start_km
                        gap = np.abs(risk(estimate, r) - risk(measured, r))
                        peaks.append(gap[r.argmin()])
                        means.append(gap.mean())
                        switches.append((flags(measured) != flags(estimate)).sum())
                    transfer.append([
                        sample, label, tag, method, np.mean(peaks), np.mean(means), sum(switches)
                    ])

    def save(name, rows, columns):
        frame = pd.DataFrame(rows, columns=columns.split())
        assert frame.notna().all().all()
        frame.to_csv(out / ("band_" + name + ".csv"), index=False, float_format="%.9f")
        return frame

    result = save("resistance", resistance,
                  "sample band fresh_km n changed changed_pct unique_days state_day_pairs "
                  "max_gap_pp capacity_peak_pp joint_peak_pp peak_diff_pp")
    save("travel", travel,
         "sample band fresh_km aged_km new_days delta_pp prior_days prior_added_km_share_pct above_twice_aged")
    save("sweep", sweep, "sample band max_gap_pp_200_400mi")
    save("vehicle", transfer, "sample band models rule peak_mae_pp mean_state_mae_pp switches_at_peak")
    nom = result[(result.fresh_km == NOMINAL) & (result['sample'] == "reference")].set_index("band")
    assert nom.loc[["A", "all", "70-80"], "changed"].tolist() == [23, 294, 156]
    assert nom.loc["all", "unique_days"] == 97
    assert nom.loc["all", "changed"] == nom.loc[["82.54-100", "80-82.54", "70-80", "below70"], "changed"].sum()
