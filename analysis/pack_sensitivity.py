"""Sensitivity to the energy budget, loss model and travel distance.

Run via reproduce.py. The vehicle inputs are DC discharge totals in the
75 F laboratory tests in AAA (2019), Appendix 11, figures 69, 75, 78 and 81.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from bands import NOMINAL, FITTED, groups


def paired_intervals(days, terms, draws=5000):
    """Resample households within strata, preserving all comparisons."""
    data = pd.DataFrame(terms, index=days.index).mul(days.WTHHFIN, axis=0)
    h = data.groupby([days.STRATUMID, days.HOUSEID]).sum()
    rng = np.random.default_rng(9557776)
    totals = np.zeros((draws, len(terms)))
    for _, g in h.groupby(level=0):
        block = g.to_numpy()
        for i in range(0, draws, 100):
            idx = rng.integers(len(block), size=(min(100, draws - i), len(block)))
            totals[i:i+len(idx)] += block[idx].sum(axis=1)
    values = pd.DataFrame(totals, columns=h.columns)
    # Each gap is signed until the household-weighted total has been formed.
    diff = values.filter(like="E_").abs().mean(axis=1) - values.filter(like="D_").abs().mean(axis=1)
    paired = 100 * diff / values.weight
    share = 100 * values.prior / values.added
    assert np.isfinite(share).all() and np.isfinite(paired).all()
    return [*np.quantile(paired, [.025, .975]), *np.quantile(share, [.025, .975])]


def run(out, reference, screened, states, detail):
    energy = pd.read_csv(Path(__file__).parent / "data/aaa_discharge.csv").set_index("model")
    cars = pd.read_csv(detail)
    cars = cars[(cars.unit == "vehicle_day") & cars.model.isin(energy.index)]
    assert len(energy) == 4 and (energy.dc_kwh > 0).all()
    sim = pd.read_csv(out / "simulation.csv").set_index("cycle").loc[["UDDS", "HWFET"]]
    w = np.array([.55, .45])
    loss_share = (w @ sim.loss) / (w @ sim.chemical)
    common = pd.read_csv(out / "calibration_inputs.csv").observed_mixed_Wh_km.mean()
    q, r, r1 = (states[k].to_numpy() for k in ["q", "r", "r1s_rel"])
    ratios = q / (1 + .75 * loss_share * np.maximum(0, r - 1))
    np.testing.assert_allclose(NOMINAL * ratios, states.range_km, atol=1e-8, rtol=0)
    masks = groups(states)
    checks, gaps, intervals = [], [], []
    for sample, days in [("reference", reference), ("screened", screened)]:
        km = days.km.to_numpy()
        weight = days.WTHHFIN.to_numpy()
        weight = weight / weight.sum()
        # Keep the same day identities even when rounding creates ties.
        cases = [
            ("nominal", .75, r, NOMINAL, km),
            ("alpha_050", .50, r, NOMINAL, km),
            ("alpha_100", 1., r, NOMINAL, km),
            ("pulse_1s", .75, r1, NOMINAL, km),
            ("fitted", .75, r, FITTED, km),
            ("km_round", .75, r, NOMINAL, np.round(km)),
            ("mile_round", .75, r, NOMINAL, np.round(days.miles.to_numpy()) * 1.609344),
            ("dist_plus_1pct", .75, r, NOMINAL, km * 1.01),
            ("dist_minus_1pct", .75, r, NOMINAL, km * .99),
        ]
        for band in ["A", "70-80", "all", "drop_cell"]:
            keep = np.asarray(masks[band])
            fraction = ratios[keep].min()
            for case, alpha, pulse, fresh, distances in cases:
                capacity = fresh * q[keep]
                joint = capacity / (1 + alpha * loss_share * np.maximum(0, pulse[keep]-1))
                ordered = np.sort(distances)
                i = ordered.searchsorted(capacity, side="right")
                j = ordered.searchsorted(joint, side="right")
                changed = i > j
                if case == "nominal":
                    baseline = changed.copy()
                affected = {k for l, u in zip(j, i) for k in range(l, u)}
                peak_gap = 100 * weight @ ((distances > joint.min()) & (distances <= capacity.min()))
                checks.append([sample, band, case, len(i), changed.sum(), len(affected),
                               (changed & baseline).sum(), peak_gap])

            end = fraction * NOMINAL
            added = np.maximum(0, km-end) - np.maximum(0, km-NOMINAL)
            terms = dict(weight=np.ones(len(km)), added=added, prior=added*(km>NOMINAL))
            for rule in ["common", "rating_fastsim", "US06_profile"]:
                subset = cars[cars.rule == ("rating_fastsim" if rule == "common" else rule)]
                assert len(subset) == 4 and set(subset.model) == set(energy.index)
                for car in subset.itertuples():
                    wh = energy.loc[car.model, "dc_kwh"] * 1000
                    measured = w @ [car.U, car.H]
                    estimated = common if rule == "common" else w @ [car.predicted_U, car.predicted_H]
                    fixed = FITTED if rule == "common" else car.predicted_start_km
                    for pack, obs, pred in [("common_pack", car.start_km, fixed),
                                            ("AAA_DC", wh/measured, wh/estimated)]:
                        obs_new = (km > obs * fraction) & (km <= obs)
                        pred_new = (km > pred * fraction) & (km <= pred)
                        obs_pp, pred_pp = 100 * weight @ obs_new, 100 * weight @ pred_new
                        gaps.append([sample, band, pack, rule, car.model, obs, pred,
                                     obs_pp, pred_pp, abs(pred_pp - obs_pp)])
                        if pack == "AAA_DC" and rule != "common":
                            panel = "D" if rule == "rating_fastsim" else "E"
                            terms[panel + "_" + car.model] = pred_new.astype(float) - obs_new
            assert len(terms) == 11
            intervals.append([sample, band, 5000, *paired_intervals(days, terms)])

    effects = pd.DataFrame(checks, columns=(
        "sample band case states affected_states affected_days same_states_as_nominal peak_difference_pp").split())
    detail = pd.DataFrame(gaps, columns=(
        "sample band pack rule model measured_mix_range_km predicted_mix_range_km "
        "measured_mix_delta_pp predicted_mix_delta_pp abs_gap_pp").split())
    means = detail.groupby(["sample", "band", "pack", "rule"], as_index=False).abs_gap_pp.mean()
    boot = pd.DataFrame(intervals, columns=(
        "sample band draws dc_E_minus_D_low_pp dc_E_minus_D_high_pp prior_low_pct prior_high_pct").split())
    previous = pd.read_csv(out / "band_vehicle.csv").query("models == 'four'")
    check = means.query("pack == 'common_pack'").merge(
        previous, on=["sample", "band", "rule"], validate="1:1")
    assert len(check) == 24
    np.testing.assert_allclose(check.abs_gap_pp, check.peak_mae_pp, rtol=0, atol=1.e-8)
    test = effects.query("sample == 'reference' and band == 'all'")
    assert test.affected_states.tolist() == [294, 196, 379, 403, 155, 257, 243, 265, 278]
    for name, df in [("resistance_sensitivity", effects), ("pack_detail", detail),
                     ("pack_gaps", means), ("pack_intervals", boot)]:
        assert df.notna().all().all()
        df.to_csv(out / (name + ".csv"), index=False, float_format="%.9f")
