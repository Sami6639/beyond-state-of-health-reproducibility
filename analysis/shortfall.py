"""Scenario checks and weighted changes in distance beyond single-charge range.

Called from sensitivity.py. All outputs are aggregates. The observation is an
active vehicle-day. Bootstrap draws retain every vehicle of a sampled household.
"""
import numpy as np
import pandas as pd


def excess(distance, lower, upper):
    """Partition additional km beyond range, with equality counted as covered."""
    prior = distance > upper
    new = (distance > lower) & ~prior
    added = np.maximum(distance - lower, 0) - np.maximum(distance - upper, 0)
    previous = np.where(prior, upper - lower, 0.0)
    first = np.where(new, distance - lower, 0.0)
    np.testing.assert_allclose(added, previous + first, rtol=0, atol=1e-10)
    return prior, new, added, previous, first


def partition(y, start, fraction):
    km = y.km.to_numpy()
    weight = y.WTHHFIN.to_numpy()
    weight = weight / weight.sum()
    end = start * fraction
    prior, new, added, previous, first = excess(km, end, start)
    change = 100 * (weight @ new)
    lin = pd.Series(weight * (100 * new - change), index=y.index)
    by_stratum = lin.groupby([y.STRATUMID, y.HOUSEID]).sum().groupby(level=0)
    se = np.nan
    if new.any() and by_stratum.size().min() > 1:
        se = np.sqrt(by_stratum.var() @ by_stratum.size())
    pickup = (y.VEHTYPE.to_numpy() == 4) & new
    mean = weight @ added
    return dict(
        days=len(y), households=y.HOUSEID.nunique(), fresh_km=start, aged_km=end,
        prior_days=prior.sum(), new_days=new.sum(), change_pp=change,
        low95=change - 1.96 * se, high95=change + 1.96 * se,
        pickup_new=pickup.sum(),
        pickup_weight_share_pct=100 * weight[pickup].sum() / weight[new].sum()
        if new.any() else np.nan,
        added_km_per_day=mean, prior_added_km_per_day=weight @ previous,
        new_added_km_per_day=weight @ first,
        prior_share_pct=100 * (weight @ previous) / mean if mean > 0 else np.nan,
    )


def bootstrap(y, fraction, starts, draws=5000):
    """Use the same resampled households for every component and consumption scale."""
    w = y.WTHHFIN.to_numpy()
    terms = {'weight': w}
    for scale, start in starts.items():
        _, _, added, previous, first = excess(y.km.to_numpy(), start * fraction, start)
        terms[scale + '_added'] = w * added
        terms[scale + '_prior'] = w * previous
        terms[scale + '_new'] = w * first
    h = pd.DataFrame(terms, index=y.index).groupby([y.STRATUMID, y.HOUSEID]).sum()
    rng = np.random.default_rng(9557776)
    totals = np.zeros((draws, len(terms)))
    for _, block in h.groupby(level=0):
        data = block.to_numpy()
        for i in range(0, draws, 100):
            ix = rng.integers(len(block), size=(min(100, draws - i), len(block)))
            totals[i:i+len(ix)] += data[ix].sum(axis=1)
    out = pd.DataFrame(totals, columns=h.columns)
    for scale in starts:
        for key in ('added', 'prior', 'new'):
            out[scale + '_' + key] /= out.weight
        out[scale + '_share_pct'] = 100 * out[scale + '_prior'] / out[scale + '_added']
    assert np.isfinite(out.to_numpy()).all()
    return out.drop(columns='weight').quantile([.025, .975]).T.rename(
        columns={.025: 'p025', .975: 'p975'}).rename_axis('metric').reset_index()


def run(out, reference, screened, states):
    nominal = 300 * 1.609344
    # Check both endpoints explicitly.
    old, new, *_ = excess(np.array([3., 4., 5.]), 3., 4.)
    assert new.tolist() == [False, True, False] and old.tolist() == [False, False, True]
    bands = {
        'all': states, '82.54-100': states[states.q >= .8254],
        '80-82.54': states[states.q.between(.8, .8254, inclusive='left')],
        '70-80': states[states.q.between(.7, .8, inclusive='left')],
        'below70': states[states.q < .7], 'window': states[states.original],
    }
    assert sum(len(bands[b]) for b in list(bands)[1:5]) == len(states) == 3580
    ratio = {k: z.range_km.min() / nominal for k, z in bands.items()}
    starts = {'nominal': nominal, 'fit': 618.50}
    # At fixed draw, changing usable energy changes both distance limits.
    extra = {'adjusted_raw': 747.22 * .70, 'adjusted_fit': 618.50 * .70,
             'usable_85': nominal * .85 / .90, 'usable_95': nominal * .95 / .90}
    rows, boot = [], []
    for name, y in [('reference', reference), ('screened', screened)]:
        subsets = {'all': y, 'car_only': y[y.VEHTYPE == 1],
                   'car_van_suv': y[y.VEHTYPE.between(1, 3)],
                   'exclude_pickup': y[y.VEHTYPE != 4], 'BEV': y[y.VEHFUEL == 5]}
        for band, fraction in ratio.items():
            for domain, z in subsets.items():
                if band != 'window' and domain != 'all':
                    continue
                for scenario, upper in (starts | (extra if domain == 'all' else {})).items():
                    rows.append(dict(sample=name, band=band, states=len(bands[band]),
                                     domain=domain, scenario=scenario,
                                     **partition(z, upper, fraction)))
        boot.append(bootstrap(y, ratio['window'], starts).assign(sample=name))
    complete = pd.DataFrame(rows)
    test = complete.query("sample == 'reference' and domain == 'all'").set_index(
        ['scenario', 'band'])
    for r in pd.read_csv(out / 'two_scales.csv').itertuples():
        s = test.loc[(r.scale, r.band)]
        np.testing.assert_allclose([s.change_pp, s.new_days, s.low95, s.high95],
                                   [r.delta_pp, r.events, r.lo95_pp, r.hi95_pp],
                                   atol=1e-8, rtol=0)
    a = test.loc[('nominal', 'window')]
    assert a.pickup_new == 5 and round(a.prior_share_pct, 2) == 85.56
    assert test.loc[('usable_85', 'window')].new_days == 24
    assert test.loc[('usable_95', 'window')].new_days == 13
    complete.to_csv(out / 'shortfall.csv', index=False, float_format='%.10f')
    pd.concat(boot).to_csv(out / 'shortfall_bootstrap.csv', index=False)
