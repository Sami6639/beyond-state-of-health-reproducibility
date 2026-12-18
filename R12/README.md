# Electric Vehicle Battery Ageing and Household Mobility Risk

This R12 replication starts from public cell test records, survey trips and driving cycles. It calculates its own ranges and needs no archived output or code from the main branch. It repeats computations on recorded laboratory measurements. It does not perform new physical experiments.

## Run

Use a 64-bit Python 3.12 environment and the R12 directory as your working directory. The example is for a POSIX shell. Use a fresh checkout and leave Python assertions enabled.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py /absolute/path/to/input
```

The analysis runs offline once the packages and six input files are present. Store inputs outside the repository. The scripts verify byte-level SHA-256 fingerprints. Use the specified vintages if a data provider replaces a file. Analysis results and figures are overwritten locally on each run. Do not commit source archives, survey microdata or local output files.

## External inputs

1. Luh and Blank, KIT [version 2 result data](https://doi.org/10.35097/1969), CC BY 4.0. Extract the two original inner archives `cell_eocv2.zip` and `cell_plsv2.zip` from the deposit and leave those ZIP files intact. The pipeline filters check-ups and pulse blocks, aligns same-cell observations and constructs new ratios and profiles. See extract.py for checksums.
2. FHWA [2022 National Household Travel Survey](https://nhts.ornl.gov/downloads), national public CSV archive v2.1. Save the unchanged ZIP as `survey.zip`. The hash is in travel.py.
3. EPA [US06](https://www.epa.gov/system/files/other-files/2025-03/us06col.txt). Save the unchanged bytes as `us06.txt`. UDDS and HWFET come from FASTSim 3.0.6.
4. EPA [2017](https://www.epa.gov/sites/default/files/2018-06/17tstcar-2018-05-30.xlsx) and [2018](https://www.epa.gov/sites/default/files/2018-10/18tstcar-2018-10-24.xlsx) test car spreadsheets. Retain the original filenames. See road.py for the matching IDs and hashes.

## Small numerical inputs

The file data/aaa.csv transcribes the 75 °F observations in [AAA Electric Vehicle Range Testing](https://www.aaa.com/AAA/common/AAR/files/AAA-Electric-Vehicle-Range-Testing-Report.pdf), February 2019, Appendix 11, figures 69, 72, 75, 78 and 81. U, H and A denote UDDS, HWFET and US06 phase readings in DC kWh/mi. Adjusted totals are a separate sensitivity. The Bolt is a comparison vehicle. It is excluded from the four target models. Calibration uses city and highway terminal measurements from Khan and Sutharssan, Table 2, https://doi.org/10.1016/j.rineng.2026.113181. Pack energy and the 300-mile scenario follow the 2024 Transportation Annual Technology Baseline, https://doi.org/10.25984/2522731.

## Outputs and interpretation

- cells.py and extract.py rebuild 3,580 pairs in 228 cells, including 1,435 primary pairs. vehicle.py writes simulation.csv and states.csv. The engineering mix is 55% city and 45% highway. US06 has zero range weight.
- external.py reports signed and absolute errors. road.py uses seven unique EPA weight and road-load combinations on three cycles. The three Leaf combinations receive equal weight. It projects target force onto constant and squared-speed terms with distance weights, then checks integrated road work. The Bolt ratio uses one external reference per cycle. No target-car consumption enters this comparison. The conditional calculation predicts each held-out cycle using the other two measured ratios for that same car. This tests a different information set. Results are descriptive across four cars. The tests cannot validate aged packs.
- travel.py estimates coverage for 6,943 active vehicle-days, including paired household uncertainty, 5,000 resamples, duration screens, the 28,640 comparisons and alternative Holm families. No household identifiers are written to these results. dynamic.py applies simulated power traces to complete pulse profiles. robust.py runs the component and delivered-energy sensitivities, fixed ranges and model-specific stress scenarios. In the latter, a common energy budget isolates changes to the scale. The implied ranges are not predictions for the actual vehicles.
- figures.py creates three figures as PNG and PDF. run.py checks key numerical results, including the nominal count of 17 additional vehicle-days, the time-resolved classification counts and the four-model errors. See results/sensitivity.csv, two_scales.csv, road.csv, conditional_metrics.csv, range_stress.csv, dynamic.csv, energy.csv and holm.csv. Text layout can vary with installed fonts.

The scripts reproduce the numerical analyses described above. The original fit used to define the historical selection bounds is not re-estimated. Those bounds and the published vehicle and pack specifications are explicit inputs. The external model checks are post hoc sensitivity tests.
