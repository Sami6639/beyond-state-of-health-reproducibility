# Electric Vehicle Battery Ageing and Household Mobility Risk

The main analysis reconstructs electric vehicle range from public cell measurements and driving cycles, then compares range with survey travel distances. The scripts reanalyse recorded laboratory measurements. For the paired comparison of consumption estimates, see the [replication guide](../README.md).

## Run

Use a 64-bit Python 3.12 environment and the `analysis` directory as your working directory. The example is for a POSIX shell. Use a fresh checkout and leave Python assertions enabled.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python ../reproduce.py /absolute/path/to/input
```

The analysis runs offline once the packages and seven input files are present. Store inputs outside the repository. The scripts verify byte-level SHA-256 fingerprints. Use the specified vintages if a data provider replaces a file. Analysis results and figures are overwritten locally on each run. Do not commit source archives, survey microdata or local output files.

## External inputs

1. Luh and Blank, KIT [version 2 result data](https://doi.org/10.35097/1969), CC BY 4.0. Extract the two original inner archives `cell_eocv2.zip` and `cell_plsv2.zip` from the deposit and leave those ZIP files intact. The pipeline filters check-ups and pulse blocks, aligns same-cell observations and constructs new ratios and profiles. See extract.py for checksums.
2. FHWA [2022 National Household Travel Survey](https://nhts.ornl.gov/downloads), national public CSV archive v2.1. Save the unchanged ZIP as `survey.zip`. The hash is in travel.py.
3. EPA [US06](https://www.epa.gov/system/files/other-files/2025-03/us06col.txt). Save the unchanged bytes as `us06.txt`. UDDS and HWFET come from FASTSim 3.0.6.
4. EPA [2012](https://www.epa.gov/sites/default/files/2016-07/12tstcar.csv), [2017](https://www.epa.gov/sites/default/files/2018-06/17tstcar-2018-05-30.xlsx) and [2018](https://www.epa.gov/sites/default/files/2018-10/18tstcar-2018-10-24.xlsx) test car files. Retain the original filenames. See road.py for the matching IDs and hashes.

## Small numerical inputs

The file data/aaa.csv transcribes the 75 °F observations in [AAA Electric Vehicle Range Testing](https://www.aaa.com/AAA/common/AAR/files/AAA-Electric-Vehicle-Range-Testing-Report.pdf), February 2019, Appendix 11, figures 69, 72, 75, 78 and 81. U, H and A denote UDDS, HWFET and US06 phase readings in DC kWh/mi. Adjusted totals are a separate sensitivity. The Bolt is a comparison vehicle. It is excluded from the four target models. Calibration uses city and highway terminal measurements from Khan and Sutharssan, Table 2, https://doi.org/10.1016/j.rineng.2026.113181. Pack energy and the 300-mile scenario follow the 2024 Transportation Annual Technology Baseline, https://doi.org/10.25984/2522731.

## Outputs and interpretation

- cells.py and extract.py rebuild 3,580 pairs in 228 cells, including 1,435 pairs in comparison window A. vehicle.py writes simulation.csv and states.csv. The engineering mix is 55% city and 45% highway. US06 has zero range weight.
- external.py reports signed and absolute errors. road.py uses seven unique EPA weight and road-load combinations on three cycles. The three Leaf combinations receive equal weight. It projects target force onto constant and squared-speed terms with distance weights, then checks integrated road work. The Bolt ratio uses one external reference per cycle. No target-car consumption enters this comparison. The conditional calculation predicts each held-out cycle using the other two measured ratios for that same car. This tests a different information set. Results are descriptive across four cars. The tests cannot validate aged packs.
- travel.py estimates coverage for 6,943 active vehicle-days, including paired household uncertainty, 5,000 resamples, duration screens, the 28,640 comparisons and alternative Holm families. No household identifiers are written to these results. dynamic.py applies simulated power traces to complete pulse profiles. robust.py runs the component and delivered-energy sensitivities, fixed ranges and model-specific stress scenarios. In the latter, a common energy budget isolates changes to the scale. The implied ranges are not predictions for the actual vehicles.
- The root entry point runs sensitivity.py after the conditional analysis. It then runs figures.py to create three figures as PNG and PDF files. Running run.py alone builds only the core calculations. run.py checks key numerical results, including the nominal count of 17 additional vehicle-days, the time-resolved classification counts and the four-model errors. See results/sensitivity.csv, two_scales.csv, road.csv, conditional_metrics.csv, range_stress.csv, dynamic.csv, energy.csv and holm.csv. Text layout can vary with installed fonts.

The scripts reproduce the numerical analyses described above. The original fit used to define the historical selection bounds is not re-estimated. Those bounds and the published vehicle and pack specifications are explicit inputs. The external model checks are post hoc sensitivity tests.

## Validation against measured vehicle consumption

`validation.py` evaluates a post hoc calibration based on public fuel economy ratings. After inspecting errors for the four AAA targets, we added the city and highway MPGe ratings from the US government for each car and the Bolt. Each row of `data/ratings.csv` identifies a [FuelEconomy.gov](https://www.fueleconomy.gov/) record by its numeric vehicle ID. The URL pattern is `https://www.fueleconomy.gov/feg/Find.do?action=sbs&id=ID`, with `ID` replaced by that number. See results/rating_sources.csv. The published ratings have a different energy boundary from laboratory DC discharge. They enter only as ratios, with a common conversion across vehicles assumed within each cycle.

1. For city and highway separately, multiply the Bolt's mean measured terminal consumption by the ratio of Bolt to target MPGe. Weight the resulting intensities by 0.55 and 0.45. Apply one scalar to the target's three FASTSim predictions so its city and highway mix equals that reference level. This step assigns the mixed level by construction. FASTSim determines the profile across cycles. No AAA measurement from the target and no US06 observation enter that scalar.
2. Inspect validation_detail.csv and validation_metrics.csv. Comparators include the original fit, the Bolt alone, direct rating ratios (combined rating for US06), scaling the Bolt triplet with only the combined rating, and scaling a generic simulated profile. These are exploratory comparisons. Repeated cycles on a car are dependent. This is not an untouched test set.
3. transfer.py evaluates the unchanged rule on a separate 2012 Leaf record at 72 °F. The [DOE 2012 report](https://www1.eere.energy.gov/vehiclesandfuels/pdfs/program/2012_vsst_report.pdf#page=107), Figure 6, gives 194, 228 and 334 DC Wh/mi. The three AC values are excluded. The test uses [vehicle 32154](https://www.fueleconomy.gov/feg/Find.do?action=sbs&id=32154) and the EPA 2012 file 12tstcar.csv (test ID KLC221). The output is doe2012.csv. A single additional model year cannot establish fleet accuracy.
4. exposure.csv compares predicted and measurement-based scenarios with the same pack and ageing ratios. They are not observed household outcomes. envelope.csv enumerates every change in the weighted peak as fresh range varies, including coincident entries and exits. resistance_bound.csv uses the same principle to bound the additional effect of resistance. The bounds in these two files condition on the survey, the 1,435 states in window A, fixed proportional loss and no daytime charging. They are not confidence intervals.


## Calibration and scenario definitions

The vehicle in vehicle.py combines inputs from the 2020 Bolt EV and 2022 Model 3 RWD. The terminal observations in [Khan and Sutharssan, Table 2 and data availability statement](https://doi.org/10.1016/j.rineng.2026.113181) are for a 2020 Bolt EV and a 2020 Model 3 Long Range AWD. Use 55% UDDS and 45% HWFET. The measured means of 112.385 and 111.430 Wh/km share the same simulated denominator of 92.62887 Wh/km. Their mean ratio scales the generic vehicle. The vehicle comparison is a transfer check across specifications. Neither measured US06 value enters the fit. The later same-car US06 rule is exploratory.

The nominal multiplier sets 300 miles by construction. The raw and fitted laboratory scales imply 747.22 and 618.50 km. Two illustrative reporting scenarios apply the factor 0.70 separately to those distances following the convention in section 5.1.1 of the [AAA report](https://www.aaa.com/AAA/common/AAR/files/AAA-Electric-Vehicle-Range-Testing-Report.pdf). They make no claim about the original ATB rating procedure. The nominal scale never receives that adjustment. Results for nominal, fit, adjusted_raw and adjusted_fit are checked against two_scales.csv across all six state sets.

## Distance beyond range

The root command calls shortfall.py through sensitivity.py. Use sample=reference or screened, then select the band, domain and scenario. For each band the shortest joint range divided by nominal fresh range is held fixed across scales. The sensitivity to usable pack energy keeps both fresh and aged intensities fixed. The nominal row uses 90%. The usable_85 and usable_95 rows scale both limits by 85/90 and 95/90. These are exploratory scenarios. The vehicle file defines pickup trucks by VEHTYPE=4, cars by VEHTYPE=1, cars/vans/SUVs by codes 1 to 3 and battery electric vehicles by VEHFUEL=5. Recompute weights within each subset. These checks are separate from the eight survey screens.

For distance D and fresh and aged limits F and A, the additional distance beyond range is max(D−A,0) − max(D−F,0). A newly affected day contributes D−A when A < D ≤ F. A day with D > F contributes F−A. Each component uses the weight of **all** days in its domain as denominator. Divide the weighted prior component by the weighted total to obtain prior_share_pct. The script tests the identity and the equality conventions at both limits. change_pp is a frequency difference in percentage points. low95 and high95 are pointwise design-based limits for change_pp. With no new events these limits are blank.

For each travel sample, draw households with replacement within strata 5,000 times (seed 9557776). Keep all active vehicles and survey weights. Use identical draws across the two consumption scales and all components. Report percentile limits for the additional km per day and the prior share. Intervals condition on the observed battery states and fixed calibration. Neither scale measures realised household costs.


## Capacity bands and sensitivity checks

The root entry point passes the paired vehicle results to `sensitivity.py`. This calls `bands.py` with the same two travel samples used for the shortfall analysis. All four output files are in `analysis/results`. The label `reference` selects all 6,943 vehicle-days and `screened` selects 6,841 after removing reported driver overlaps, missing or non-positive durations and implied speeds above 200 km/h.

The four disjoint bands use retention cut-offs of 70%, 80% and 82.54%, with ties assigned to the higher band. A and the subset from 60% to below 70% overlap other rows. Use `drop_min` to exclude just the lowest observation and `drop_cell` to exclude its entire cell. These checks leave the other states, weights and travel records intact.

- `band_resistance.csv` compares the range based on capacity alone with the joint range at fixed capacity. Days longer than the joint range and at most as long as the capacity-only range change classification. Each such state enters the changed count once. The distinct day count takes the union across states. The peak difference subtracts separately maximised increases. The maximum gap compares both estimates at the same state before maximising.
- `band_sweep.csv` applies the entry and exit method in Section S5 separately to every measured pair. The upper bound is conditional on these travel records and the proportional loss model. It is not a confidence limit.
- `band_travel.csv` reports peak increases at the minimum joint range within each set. At that range, a vehicle-day above twice the range exceeds the energy available from the starting charge and one full recharge. Distances alone cannot establish how many stops a driver made.
- `band_vehicle.csv` compares the common fit, the rating-based model and the rule using measured US06 consumption with each car's measured city and highway mix. For a fixed pack, each car's starting range scales by the same set of aged-to-fresh ratios. Average absolute peak gaps give each car equal weight. Mean state errors give each car and state equal weight. Switches count vehicle-day disagreements summed across cars. A day can recur across models. The four-car comparison excludes the separate DOE Leaf. The conditional comparison uses information from the target vehicle and was developed after inspection of the errors.

## Reconstructing Table 2

Use the 6,943 active vehicle-days in the reference sample. Read the nominal medians and pointwise peak intervals from `results/findings/capacity_bands.csv`. In `analysis/results/band_travel.csv`, select `sample=reference` and `fresh_km=482.8032`. Each row uses the shortest joint range within that set. The prior share is `prior_added_km_share_pct`. The numerator sums the survey-weighted increase in distance beyond range for days already above 482.8032 km. The denominator sums that increase for all active days. The fresh row has no added distance and its share is undefined. Counts are unweighted. Each state has equal weight in the median. The comparison window overlaps the highest band.

| Travel file band | Capacity file band | Minimum km | New days | Prior share (%) |
| --- | --- | ---: | ---: | ---: |
| `all` | `all` | 159.65 | 286 | 42.16 |
| `82.54-100` | `82.54_to_100` | 398.33 | 17 | 85.55 |
| `80-82.54` | `80_to_below_82.54` | 385.99 | 21 | 83.86 |
| `70-80` | `70_to_below_80` | 337.49 | 46 | 74.70 |
| `below70` | `below_70` | 159.65 | 286 | 42.16 |
| `A` | `A` | 398.43 | 17 | 85.56 |

For fitted peaks select `fresh_km=618.50` and check the peak interval against `analysis/results/shortfall.csv` with `domain=all`, `sample=reference` and `scenario=fit`. This last file calls A `window`. The prior share in Table 2 always uses the nominal starting range. The pointwise household intervals for the selected shares appear in `analysis/results/pack_intervals.csv`. Section S6 of the supplement gives the weighting procedure. The shares concern distance. Charging stops, expenditures and resale losses are unobserved.

## Discharge energy and classification sensitivity

`sensitivity.py` calls `pack_sensitivity.py`. It uses the same survey days, weights and joint range ratios. The input `data/aaa_discharge.csv` transcribes total DC discharge at 75 °F from Appendix 11 of the [AAA report](https://www.aaa.com/AAA/common/AAR/files/AAA-Electric-Vehicle-Range-Testing-Report.pdf), figures 69, 75, 78 and 81. Match each model to its figure. Keep the Bolt as a reference only. These four values are separate from grid recharge energy and from adjusted range ratings.

- `pack_detail.csv` retains the common pack comparison and repeats it with each car's measured DC discharge in Wh divided by its measured or predicted 55/45 battery-terminal intensity in Wh/km. No 0.70 adjustment is used. A common *intensity* now gives different starting ranges. Multiply each range by the minimum joint ageing ratio in the stated subset. Subtract the weighted shares of days newly beyond range between the two scenarios for the same car, then take the absolute value.
- `pack_gaps.csv` averages these absolute differences over the four models. The three rules use the common fitted intensity, Table S2 panel D or panel E. The last rule requires each vehicle’s measured US06 intensity. The script verifies all 24 fixed-pack means against `band_vehicle.csv`.
- `pack_intervals.csv` gives pointwise 2.5th and 97.5th percentiles from 5,000 paired household draws within strata (seed 9557776). Each draw recalculates panel E minus D in mean absolute peak gaps in percentage points using the car-specific DC budgets. The same draws give the percentage of added excess distance attributable to previously uncovered days under the nominal 300-mile scenario. The point shares are in `band_travel.csv`. The four models and laboratory observations remain fixed.
- `resistance_sensitivity.csv` changes one input at a time. The reference allocates 0.75 of fresh internal loss to the changing resistance, midway between the half and full allocation scenarios. This is a modelling choice. The other rows use 1 s pulses, a fitted starting range, rounding of daily totals to whole km or miles, or a uniform ±1% change in distance. The last two shifts are hypothetical. The [2022 survey definitions](https://nhts.ornl.gov/media/2022/doc/2022%20NextGen%20NHTS%20Derived%20Variables-PubUseV2.1.pdf) describe VMT_MILE. Compare the identity of affected states with the nominal set within each band and travel sample. A state counts once if at least one day changes coverage. A day counts once across states. The last column subtracts the capacity-only peak from the joint peak.

These comparisons describe model sensitivity. They cannot validate a particular aged battery pack or establish the number or cost of charging stops in a household.

## Discharge selection and agreement on travel days

The root command runs `matching.py` through `sensitivity.py` after the discharge budget comparison. It uses the same 6,943 active vehicle-days and repeats the calculations on the 6,841 screened days. All five outputs are under `analysis/results`.

- `checkup_selection.csv` counts distinct eligible discharges by capacity ratio before window A. `matched` counts discharges used at least once. `no_temp_limit` drops only the 24.5–25.5 °C cut, retaining the room flag. `no_later_pulse` counts checks strictly after the last archived pulse of any type in that cell. The exploratory cut at 50% examines measurement availability.
- `terminal_checks.csv` reports the 16 discharges below 50%. A positive time difference means that the discharge came after the final pulse. The archive cannot establish why the series ended.
- `checkup_peaks.csv` compares the distinct discharges with a match against all eligible discharges. Each discharge enters once. Multiply 482.8032 km by the capacity or discharged Wh ratio to its first same-cell measurement. Select the minimum separately in each set and use capacity to define the band throughout. Neither method imputes resistance. The omitted cell is the one that sets the minimum joint range. The prior share divides added excess distance on days already beyond fresh range by the total added excess distance, using survey weights.
- `crossing_agreement.csv` uses the starting ranges from `pack_detail.csv` and the minimum aged-to-fresh range ratio within each matched subset. New days lie strictly above aged range and at or below fresh range. Missed days occur only under measured consumption, extra days only under prediction. The sum of their weighted percentages gives disagreement. The absolute difference gives the aggregate gap. Both use all days within the sample as denominator. These are model comparisons on the same itineraries. No observed charging labels are available.
- `matching_intervals.csv` uses 5,000 household draws within strata, seed 9557776. In every draw keep all vehicles of each sampled household and pair scenarios. For each proxy, subtract the matched peak from the all-check peak across all capacity levels, before and after cell exclusion. For the last contrast, average disagreement over the four cars using their individual discharge budgets in window A and subtract the panel D mean from the panel E mean. The central 95% intervals condition on the laboratory records and fitted rules. They cover survey variation only.

Regression checks verify the original pulse keys, 3,571 matched checks, 16 low-capacity discharges and agreement between the absolute signed error and the gap in every car scenario. The calculations rely on the same seven external inputs as the other analyses.
