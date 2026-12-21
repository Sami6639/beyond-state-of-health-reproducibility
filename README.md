# Electric Vehicle Battery Ageing and Household Mobility Risk

This repository provides the code and data sources for estimating how battery ageing changes the share of active vehicle-days with travel distances that exceed an electric vehicle’s single-charge range. The [main analysis](analysis/README.md) links battery measurements to travel distances. The [paired comparison](conditional.py) examines how errors in vehicle energy consumption affect the estimated increase in mobility risk.

## Interpretation

A vehicle-day contributes to the increase in risk when its distance exceeds the aged battery’s range but falls within the fresh battery’s range. The comparison holds the battery pack and ageing states fixed and changes the consumption estimate. The resulting gap, expressed in percentage points, measures how far the modelled increase in risk differs from the estimate based on laboratory consumption. The survey records travel distances. It does not establish whether a household actually stopped to charge.

### How the estimates differ

All 3,580 measured pairs from 228 cells enter the analysis by capacity band. The 1,435 observations in window A provide a fixed comparison with the original analysis. The four bands are disjoint. Window A overlaps the highest band and must not be added to the other rows. Its bounds have no established physical significance. The original group tests for A and the expanded tests for all pairs use separate Holm adjustments.

At the shortest nominal range in A, 17 of 6,943 active vehicle-days newly exceed range. Five pickup days account for 39.62% of their weighted total. Excluding pickups gives 12 crossings in 6,022 days (0.155 percentage points). These are observed itineraries across powertrains evaluated for a common vehicle. Only 120 days involve battery electric vehicles. Zero observed new crossings in that subset cannot establish zero population risk.

Frequency and additional distance measure different effects. At the nominal minimum in window A, days already above fresh range account for 85.56% of the weighted increase in distance beyond range, rising to 88.74% after the combined screen. The calculation does not observe charging, cancelled travel or household expenditure.

### What resistance changes

At a fresh range of 482.8032 km, resistance changes single-charge coverage for at least one day in 23 of 1,435 states in A and 294 of 3,580 states overall. The latter involve 97 distinct vehicle-days. At 70% to below 80% retention, 156 of 658 states change coverage but the difference between the two peak increases is only 0.0160 percentage points. These counts describe the measured states. They do not estimate how often batteries reach each state in use.

Across starting ranges of 200–400 miles, the maximum within-state difference is 0.0453 percentage points in A and 0.2241 overall. This sweep varies the starting range. For a fixed starting range, subtracting two peaks can give a different result from maximising the paired difference. See [capacity bands and sensitivity checks](analysis/README.md#capacity-bands-and-sensitivity-checks).

## Consumption and range

The nominal 300 miles is a comparison imposed on a generic vehicle. The measured city and highway intensities come from a 2020 Model 3 Long Range AWD and a 2020 Bolt EV. The 2022 Model 3 RWD contributes engineering parameters. Both measured means are divided by the **same generic simulated terminal mean**. US06 is withheld from this calculation. See [calibration and scenario definitions](analysis/README.md#calibration-and-scenario-definitions).

The **rating-calibrated FASTSim model** uses public fuel economy ratings and measured Chevrolet Bolt consumption to set average energy use for a mix of 55% city and 45% highway driving. FASTSim determines the relative consumption on each cycle. This calculation requires no consumption measurement from the target vehicle.

The **US06-conditioned model** uses a measurement from the same vehicle on the US06 driving cycle. It rescales average energy use by the ratio of measured to simulated US06 consumption and allocates that average between city and highway driving using inverse miles per gallon equivalent (MPGe) ratings. The common calibration factor cancels in the ratio adjustment. City and highway measurements are withheld from the calculation and used for evaluation. US06 carries no weight in the range calculation.

### What the comparison shows

Across four vehicles and eight city and highway observations, mean absolute consumption error fell from 5.99 to 3.24 Wh/km when the US06 measurement and rating profile were used together. With the same pack energy for all four cars at the shortest range in window A, the mean absolute gap in the estimated risk increase fell from 0.02768 to 0.01318 percentage points. Much of the reduction came from the Tesla Model S. In a separate test on a 2012 Nissan Leaf, mean absolute consumption error rose from 6.14 to 7.26 Wh/km.

The central 95% interval for the paired change in the risk gap was −0.04726 to +0.00541 percentage points. It includes zero. The models were compared after inspecting earlier errors. The findings are exploratory and describe transfer across driving cycles for vehicles with a US06 measurement. Accuracy for an unmeasured vehicle remains uncertain.

The peak also depends on which states enter the comparison. Removing the observation at 33.23% retention reduces the nominal peak increase from 4.006 to 1.475 percentage points. The common fit gives a four-car mean absolute peak gap of 0.3448 points across all states and 0.0998 without that observation. The driving survey contains no observed charging outcomes against which to validate either estimate.

### How much depends on the battery and travel assumptions?

When each car has its own measured DC discharge budget, the mean absolute peak gap in A changes from 0.1248 to 0.1307 percentage points with the US06 measurement. Across all states it falls from 0.4861 to 0.4261. The ordering of the two rules depends on both the pack and the states compared.

At fixed capacity, allocating half or all of the fresh storage loss to changing resistance affects 196 or 379 of 3,580 states. The reference count is 294. At the fitted starting range, 42 of the 155 affected states also occur in the nominal set. The denominator counts laboratory observations.

Previously uncovered days account for 74.70% of the added excess distance at the shortest range in the 70% to below 80% band. Their share falls to 42.16% at the minimum among matched pairs and rises to 57.13% when the cell setting that minimum is omitted. Expenditure is unobserved. See the [methods and output files](analysis/README.md#discharge-energy-and-classification-sensitivity).

### Which discharges have resistance measurements?

Of 3,999 eligible check-ups, 3,571 supply 3,580 pairs. Below 50% capacity retention only three of 16 check-ups have a match. For the others the final pulse precedes the discharge. After omission of the cell setting the shortest joint range, including unmatched discharges raises the capacity-only peak from 1.460 to 3.710 percentage points and the discharge-energy peak from 2.144 to 5.541. At 70% to below 80% the corresponding estimates remain 0.638 and 0.665 with either sample. These comparisons do not assign resistance to unmatched discharges.

### Do the same travel days cross the limit?

With the Model S discharge budget in window A, measured consumption and the common fit each identify 16 new days. Only one day is shared. The risk gap is 0.0161 percentage points, while the classifications differ on 0.4306% of weighted days. Moving from panel D to E changes four-car mean disagreement by +0.0078 percentage points (paired 95% interval −0.0530 to 0.0709). Neither scenario observes charging behaviour. See [selection, agreement and paired uncertainty](analysis/README.md#discharge-selection-and-agreement-on-travel-days).


## Reproducing the analysis

Use 64-bit Python 3.12. Obtain the [seven external inputs](analysis/README.md#external-inputs) and place them together outside the repository. In a POSIX shell, start in the repository root and replace `/absolute/path/to/inputs` with the directory containing those files.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python reproduce.py /absolute/path/to/inputs
```

Keep Python assertions enabled. The entry point checks the external files, reconstructs the cell pairs, runs FASTSim, estimates survey contrasts, compares vehicle predictions, applies the travel screens, verifies the tables and generates the figures. The bounds of window A are fixed historical inputs. The code also evaluates all 3,580 states and capacity bands without any resistance restriction.

### Checking the travel records

Run the command above from the repository root. The following outputs are under `analysis/results/`. No respondent identifiers are written by the screening script.

| File | What to check |
| --- | --- |
| band_resistance.csv | States changing coverage, distinct days, within-state differences and differences between peaks at fixed initial ranges. |
| band_sweep.csv | Maximum paired difference over all starting ranges from 200 to 400 miles in each set of battery states. |
| band_travel.csv | Extreme-state exclusions, prior shortfalls and days over twice the aged range. |
| band_vehicle.csv | Absolute gaps against measurement-based scenarios for four models and after excluding the Model S. |
| calibration_inputs.csv | Measurement and parameter vehicles, shared terminal denominator, fitted multipliers and withheld US06 values. |
| shortfall.csv | Fresh and aged limits, vehicle classes, energy fractions and decomposition of added distance. Select band=window and domain=all for the reference comparison. |
| shortfall_bootstrap.csv | Household bootstrap intervals for the components and the share due to existing shortfalls in window A. |
| samples.csv | Unweighted counts, weighted increases and within-day fitted minus nominal differences. The reference uses 6,943 vehicle-days. The combined screen retains 6,841. |
| primary.csv and screen_groups.csv | Largest absolute contrast with its sign across the 1,435 states, and all eight pointwise estimates at the shortest nominal range. Figure 3 uses the latter. |
| screen_families.csv | Holm results within each family. Separate rows are sensitivity analyses, with no joint adjustment across screens. |
| screen_influence.csv and screen_bootstrap.csv | Leave-one-household-out estimates, household maxima and paired percentile intervals over 5,000 draws within strata. |
| domains.csv | Removal of the resistance restriction and alternative capacity boundaries on both scales. |
| distance.csv and cycles.csv | Rounding daily totals and changing the duty-cycle weights while retaining the original nominal multiplier. |
| power_balance.csv | Additional fixed open-circuit voltage calculation with current determined by terminal power and effective resistance. |
| screen_transfer.csv | Propagation of vehicle-level predictions to the screened travel sample. The separate DOE vehicle is excluded from the four-car mean. |

The [survey codebook](https://nhts.ornl.gov/media/2022/doc/codebook.pdf) identifies local times. The survey day starts at 04:00. A positive time intersection between two different drivers of the same household vehicle flags that day. An exact match additionally requires identical starts, ends, positive mileage and purpose codes at both ends. A reporting conflict cannot establish the true mileage. The reference keeps the original reports. The combined sensitivity excludes all flagged days and days with a missing or non-positive trip duration or implied trip speed above 200 km/h. Each screen recalculates its denominator. The business-use flag applies to the vehicle and does not identify the purpose of a particular journey.

At the nominal limits in A, 17 additional days cross in the reference sample and 14 in the combined screen. At the fitted limits, 13 cross in each. The paired difference changes sign and its interval includes zero in both samples. The identity of the group with the largest contrast depends on the screen. No primary contrast survives Holm adjustment in any of the eight sample definitions.

### Finding an estimate

Paths below are relative to the repository root. Coverage includes equality at the range limit. Risk in percent equals 100 minus coverage in percent. An increase is a difference in percentage points (pp).

| Article location | Output | Interpretation |
| --- | --- | --- |
| Sections 3.2 and 4.2 | `results/methods/selection.csv` and `results/findings/capacity_bands.csv` | Compare inclusion in window A with the wider sample. Bands overlap with A. Repeated measurements of a cell are retained. |
| Sections 4.1 and 4.3 | `results/findings/excess_km.csv` and `paired_change_pp.csv` in that folder | Conditional means use only the indicated days. The change compares fitted and nominal increases on the same 6,943 days, with household clustering within strata. |
| Table 2 | `analysis/results/band_travel.csv` and `results/findings/capacity_bands.csv` | [Match capacity bands, risk and the share of added distance on days already beyond range](analysis/README.md#reconstructing-table-2). |
| Table 3 and Table S6 | `results/findings/table_3.csv` and `results/methods/groups.csv` | Table 3 reports risk. The methods file reports coverage and includes the exploratory income and age groups. |
| Sections 4.5 and 4.6 | `results/methods/holm_by_family.csv` | Filter on nominal, window_A, full for 11,480 original tests. The holm_p column of `analysis/results/all_pairs.csv` instead covers 28,640 tests. Distinct estimable tests are exploratory. |
| Section 4.3 and Table S2 | `results/findings/transfer_checks.csv` and the paired files below | Compare like cycles. The four-model, eight-outcome comparison excludes US06 from scoring. The 2012 Leaf is separate. |

The paired estimate in `paired_change_pp.csv` compares two generic range scales. The resampling interval below concerns a different quantity, the change in a mean absolute prediction gap across four cars.

## Reading the results

The main results are written to `analysis/results/` and the figures to `analysis/fig/`. The paired comparison writes three files to `results/`.

| Output | Contents |
| --- | --- |
| `paired_detail.csv` | Consumption errors, ranges and risk estimates for 6,943 active vehicle-days and, separately, the longest active vehicle distance in each of 5,436 households. |
| `paired_summary.csv` | Mean absolute gaps at the shortest range in window A and across 1,435 equally weighted battery states. Each car receives equal weight. The table also reports results when each car is omitted and for the separate 2012 Leaf test. |
| `paired_resampling.csv` | Percentiles from 5,000 paired draws of households with replacement within survey strata. All vehicle-days of each sampled household remain together. |

For each draw, the paired change equals the four-vehicle mean absolute gap under US06 conditioning minus the corresponding gap under the rating-calibrated model. The interval reflects travel-sample variation only. Vehicles, battery states, model selection and consumption inputs remain fixed. The battery states form a sensitivity grid. Counts of classification changes can include the same vehicle-day under several vehicle scenarios.

### Method labels in the output files

| Value in the `rule` column | Calculation |
| --- | --- |
| `rating_fastsim` | Rating-calibrated average with the simulated city and highway profile. |
| `profile` | Same average with the inverse-MPGe profile. |
| `US06_only` | US06 adjustment with the simulated profile. |
| `US06_profile` | US06 adjustment with the inverse-MPGe profile. |
| `phase1`, `phase2` | The same adjustment using each of the two AAA US06 phases separately. |
| `equal_pool` | Equal weights on the two estimates with the inverse-MPGe profile, one with and one without US06 conditioning. |

The inverse-MPGe profile assumes that relative ratings transfer to battery-terminal energy use despite differences in measurement boundaries and adjustments. The equal-weight comparison was added after examining the separate US Department of Energy test. No weight was fitted to survey outcomes.

For the common battery pack, fresh range in kilometres equals 618.50 km multiplied by the weighted mean of 103.08 and 122.69 Wh/km and divided by the corresponding city and highway mean for the vehicle under study. Both means use the same 55% and 45% weights. The [methods and data guide](analysis/README.md) documents the measurement sources, sample construction and additional sensitivity tests.
