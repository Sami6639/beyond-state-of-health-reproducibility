# Electric Vehicle Battery Ageing and Household Mobility Risk

This repository provides the code and data sources for estimating how battery ageing changes the share of active vehicle-days with travel distances that exceed an electric vehicle’s single-charge range. The [main analysis](analysis/README.md) links battery measurements to travel distances. The [paired comparison](conditional.py) examines how errors in vehicle energy consumption affect the estimated increase in mobility risk.

## Interpretation

A vehicle-day contributes to the increase in risk when its distance exceeds the aged battery’s range but falls within the fresh battery’s range. The comparison holds the battery pack and ageing states fixed and changes the consumption estimate. The resulting gap, expressed in percentage points, measures how far the modelled increase in risk differs from the estimate based on laboratory consumption. The survey records travel distances. It does not establish whether a household actually stopped to charge.

### How the estimates differ

The **rating-calibrated FASTSim model** uses public fuel economy ratings and measured Chevrolet Bolt consumption to set average energy use for a mix of 55% city and 45% highway driving. FASTSim determines the relative consumption on each cycle. This calculation requires no consumption measurement from the target vehicle.

The **US06-conditioned model** uses a measurement from the same vehicle on the US06 driving cycle. It rescales average energy use by the ratio of measured to simulated US06 consumption and allocates that average between city and highway driving using inverse miles per gallon equivalent (MPGe) ratings. The common calibration factor cancels in the ratio adjustment. City and highway measurements are withheld from the calculation and used for evaluation. US06 carries no weight in the range calculation.

### What the comparison shows

Across four vehicles and eight city and highway observations, mean absolute consumption error fell from 5.99 to 3.24 Wh/km when the US06 measurement and rating profile were used together. At the shortest range in the primary set, the mean absolute gap in the estimated risk increase fell from 0.02768 to 0.01318 percentage points. Much of the reduction came from the Tesla Model S. In a separate test on a 2012 Nissan Leaf, mean absolute consumption error rose from 6.14 to 7.26 Wh/km.

The central 95% interval for the paired change in the risk gap was −0.04726 to +0.00541 percentage points. It includes zero. The models were compared after inspecting earlier errors. The findings are exploratory and describe transfer across driving cycles for vehicles with a US06 measurement. Accuracy for an unmeasured vehicle remains uncertain.

## Reproducing the analysis

Use 64-bit Python 3.12. Obtain the [seven external inputs](analysis/README.md#external-inputs) and place them together outside the repository. In a POSIX shell, start in the repository root and replace `/absolute/path/to/inputs` with the directory containing those files.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python reproduce.py /absolute/path/to/inputs
```

Keep Python assertions enabled. The entry point runs four stages in order. The first checks the seven input hashes, reconstructs the cell observations, runs FASTSim and calculates travel estimates. The second compares predictions with and without the additional cycle. The last two independently reconstruct survey quantities and check numerical results against the study. All stages use the same inputs. The limits of window A are historical design inputs. The code reapplies them to the measured pairs and evaluates exclusions and wider bands. It does not refit the historical curves.

### Finding an estimate

Paths below are relative to the repository root. Coverage includes equality at the range limit. Risk in percent equals 100 minus coverage in percent. An increase is a difference in percentage points (pp).

| Article location | Output | Interpretation |
| --- | --- | --- |
| Sections 3.2 and 4.2 | `results/methods/selection.csv` and `results/findings/capacity_bands.csv` | Compare inclusion in window A with the wider sample. Bands overlap with A. Repeated measurements of a cell are retained. |
| Sections 4.1 and 4.3 | `results/findings/excess_km.csv` and `paired_change_pp.csv` in that folder | Conditional means use only the indicated days. The change compares fitted and nominal increases on the same 6,943 days, with household clustering within strata. |
| Table 3 and Table S6 | `results/findings/table_3.csv` and `results/methods/groups.csv` | Table 3 reports risk. The methods file reports coverage and includes the exploratory income and age groups. |
| Sections 4.5 and 4.6 | `results/methods/holm_by_family.csv` | Filter on nominal, window_A, full for 11,480 primary tests. The holm_p column of `analysis/results/all_pairs.csv` instead covers 28,640 tests. Distinct estimable tests are exploratory. |
| Section 4.3 and Table S2 | `results/findings/transfer_checks.csv` and the paired files below | Compare like cycles. The four-model, eight-outcome comparison excludes US06 from scoring. The 2012 Leaf is separate. |

The paired estimate in `paired_change_pp.csv` compares two generic range scales. The resampling interval below concerns a different quantity, the change in a mean absolute prediction gap across four cars.

## Reading the results

The main results are written to `analysis/results/` and the figures to `analysis/fig/`. The paired comparison writes three files to `results/`.

| Output | Contents |
| --- | --- |
| `paired_detail.csv` | Consumption errors, ranges and risk estimates for 6,943 active vehicle-days and, separately, the longest active vehicle distance in each of 5,436 households. |
| `paired_summary.csv` | Mean absolute gaps at the shortest primary range and across 1,435 equally weighted battery states. Each car receives equal weight. The table also reports results when each car is omitted and for the separate 2012 Leaf test. |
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
