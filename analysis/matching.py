"""Assess discharge selection and agreement on the identity of newly uncovered days.

Run from sensitivity.py. No survey identifiers or travel records are exported.
"""
import numpy as np
import pandas as pd
from bands import NOMINAL, groups


def selection(out, states):
    cap = pd.read_csv(out / "capacity.csv").sort_values("timestamp_s")
    cap = cap.rename(columns={"timestamp_s": "check_s", "reconstructed_capacity_retention": "q"})
    keys = ["cell_key", "check_s"]
    assert len(cap) == 3999 and not cap.duplicated(keys).any()
    cells = cap.groupby("cell_key")
    cap["energy_Wh"] = cap.measured_energy_wh / cells.measured_energy_wh.transform("first")
    assert (cap.energy_Wh > 0).all()
    cap["capacity_only"] = cap.q
    blocks = pd.read_csv(out / "blocks.csv")
    pulses = blocks.loc[
        (blocks.is_rt == 1) & (blocks.soc_nom == 50)
        & blocks.r_ref_10ms_mOhm.between(1, 1000)
        & blocks.r_ref_1s_mOhm.between(1, 1000)
    ].sort_values(["timestamp_s", "sd_block_id"])
    # Relax the temperature restriction only. Even a pulse outside this
    # temperature window cannot supply resistance after the series ends.
    pairs = pd.merge_asof(pulses, cap[keys], by="cell_key", left_on="timestamp_s",
                          right_on="check_s", direction="backward").dropna(subset=["check_s"])
    nominal = pairs[pairs.t_avg_degC.between(24.5, 25.5)]
    paired = states.rename(columns={"capacity_context_timestamp_s": "check_s"})
    cols = [*keys, "timestamp_s", "sd_block_id"]
    assert len(nominal.merge(paired[cols], on=cols, validate="1:1")) == len(states) == 3580
    for label, df in [("matched", nominal), ("no_temp_limit", pairs)]:
        cap[label] = pd.MultiIndex.from_frame(cap[keys]).isin(pd.MultiIndex.from_frame(df[keys]))
    cap["last_check"] = cap.check_s == cells.check_s.transform("max")
    end = cap.cell_key.map(blocks.groupby("cell_key").timestamp_s.max())
    cap["days_since_last_pulse"] = (cap.check_s - end) / 86400
    cap["no_later_pulse"] = cap.days_since_last_pulse > 0
    cap["band"] = pd.cut(cap.q, [0, .5, .7, .8, .8254, np.inf], right=False, precision=5)
    table = cap.groupby("band", observed=True).agg(
        checks=("q", "size"), matched=("matched", "sum"),
        no_temp_limit=("no_temp_limit", "sum"), no_later_pulse=("no_later_pulse", "sum"))
    table["match_pct"] = 100 * table.matched / table.checks
    table.to_csv(out / "checkup_selection.csv")
    low = cap.loc[cap.q < .5, ["cell_key", "q", "energy_Wh", "matched", "last_check",
                                "days_since_last_pulse", "no_temp_limit"]]
    assert cap.matched.sum() == 3571 and len(low) == 16 and low.matched.sum() == 3
    assert low.last_check.all() and (low.loc[~low.matched, "days_since_last_pulse"] > 0).all()
    low.to_csv(out / "terminal_checks.csv", index=False)
    return cap


def intervals(days, vectors, draws=5000):
    """Paired changes, using the same households for all counterfactuals."""
    weighted = pd.DataFrame(vectors, index=days.index).mul(days.WTHHFIN, axis=0)
    h = weighted.groupby([days.STRATUMID, days.HOUSEID]).sum()
    rng = np.random.default_rng(9557776)
    totals = np.zeros((draws, len(vectors)))
    for _, group in h.groupby(level=0):
        block = group.to_numpy()
        for i in range(0, draws, 100):
            idx = rng.integers(len(block), size=(min(100, draws - i), len(block)))
            totals[i:i + len(idx)] += block[idx].sum(axis=1)
    delta = 100 * totals[:, 1:] / totals[:, :1]
    return dict(zip(list(vectors)[1:], np.quantile(delta, [.025, .975], axis=0).T))


def run(out, reference, screened, states):
    cap = selection(out, states)
    target = states.loc[states.range_km.idxmin(), "cell_key"]
    limits = dict(groups(states))
    detail = pd.read_csv(out / "pack_detail.csv")
    peaks, overlaps, contrasts = [], [], []
    for sample, days in [("reference", reference), ("screened", screened)]:
        km = days.km.to_numpy()
        weight = days.WTHHFIN.to_numpy()
        weight = weight / weight.sum()
        vectors = {"denominator": np.ones(len(days))}
        for band, mask in [("all", cap.q > 0), ("70-80", cap.q.between(.7, .8, inclusive="left"))]:
            for drop in [False, True]:
                sub = cap[mask & (cap.cell_key.ne(target) if drop else True)]
                for method in ["capacity_only", "energy_Wh"]:
                    for scope, obs in [("paired_only", sub[sub.matched]), ("all_checks", sub)]:
                        limiting = obs.loc[obs[method].idxmin()]
                        radius = NOMINAL * limiting[method]
                        fresh_gap = np.maximum(km - NOMINAL, 0)
                        added = np.maximum(km - radius, 0) - fresh_gap
                        events = (km > radius) & (km <= NOMINAL)
                        share = 100 * (weight @ (added * (fresh_gap > 0))) / (weight @ added)
                        peaks.append([sample, band, method, drop, scope, len(obs), obs.cell_key.nunique(),
                                      limiting.cell_key, radius, events.sum(), 100 * weight @ events, share])
                        if scope == "paired_only":
                            baseline = events
                        elif band == "all":
                            vectors[method + ("_drop" if drop else "_full")] = (
                                events.astype(float) - baseline)
        day_errors = {}
        for row in detail[detail["sample"] == sample].itertuples():
            ratio = states.loc[limits[row.band], "range_km"].min() / NOMINAL
            def crossings(start):
                return (km > start * ratio) & (km <= start)
            obs = crossings(row.measured_mix_range_km)
            pred = crossings(row.predicted_mix_range_km)
            missed, extra = obs & ~pred, pred & ~obs
            a, b = 100 * weight @ missed, 100 * weight @ extra
            assert abs(abs(a - b) - row.abs_gap_pp) < 1e-8
            overlaps.append([sample, row.band, row.pack, row.rule, row.model, obs.sum(),
                             pred.sum(), (obs & pred).sum(), missed.sum(), extra.sum(),
                             (obs != pred).sum(), a, b, a + b, abs(a - b)])
            if row.band == "A" and row.pack == "AAA_DC":
                day_errors.setdefault(row.rule, []).append(obs != pred)
        assert all(len(a) == 4 for a in day_errors.values())
        vectors["disagreement_E_minus_D"] = (
            np.mean(day_errors["US06_profile"], axis=0) - np.mean(day_errors["rating_fastsim"], axis=0))
        for name, ci in intervals(days, vectors).items():
            contrasts.append([sample, name, 5000, 100 * weight @ vectors[name], *ci])

    for name, data, columns in [
        ("checkup_peaks", peaks, "sample band method drop_cell scope checks cells limiting_cell "
         "min_km new_days peak_pp prior_share_pct"),
        ("crossing_agreement", overlaps, "sample band pack rule model reference_new predicted_new "
         "shared missed extra all_mismatch missed_pp extra_pp weighted_mismatch_pp abs_gap_pp"),
        ("matching_intervals", contrasts, "sample contrast draws change_pp low_pp high_pp"),
    ]:
        frame = pd.DataFrame(data, columns=columns.split())
        assert frame.notna().all().all()
        frame.to_csv(out / (name + ".csv"), index=False)
