# Electric Vehicle Battery Ageing and Household Mobility Risk

Replication materials for the article. The [main analysis](../R13/README.md) and the conditional consumption tests below use the same input files. Manuscript revision R15 retains the numerical results from R14.

## Consumption error and household mobility risk

This exploratory extension keeps the original [R13 analysis](../R13/README.md) intact. From the repository root install the packages and obtain the seven files listed there. Run

```sh
python R13/run.py /path/to/inputs
python R14/conditional.py /path/to/inputs
```

The second command checks the input survey and reads R13 outputs and small data files. It writes three CSVs under R14/results. No new external data are required. The measurements and ratings come from the same AAA, DOE and US government sources documented in R13. All model choices followed inspection of earlier errors. Only city and highway are scored here. These eight means come from four cars. The 2012 Leaf from DOE is evaluated separately.

## Interpretation

* R13 uses public MPGe and a reference Bolt for the 55/45 level and FASTSim for the cycle profile. The profile alternative apportions the same level in proportion to inverse city and highway MPGe, normalized to preserve the weighted mean. Different energy boundaries and adjustments make this a working assumption.
* US06_only rescales the simulated city and highway intensities by the measured to simulated US06 ratio for the same car. US06_profile uses that rescaled 55/45 mean with the inverse-MPGe profile. The R13 scale cancels algebraically. This estimates transfer between cycles on a measured car, with both target outcomes withheld from the calculation. It is not a blind prediction for an unmeasured vehicle. US06 never enters the range mix as a driving weight.
* phase1 and phase2 substitute each of the two AAA US06 phases separately. equal_pool averages the two estimates of the mixed level using the inverse-MPGe profile. The equal-weight comparison was added after checking DOE transfer. No weight was fitted to a survey outcome.
* paired_detail.csv compares common-pack exposure under measured and predicted inputs for 6,943 vehicle-days and for the longest active vehicle distance in each of 5,436 households. The fixed scale is 618.50 km times the weighted terminal intensity of 103.08 and 122.69 Wh/km, divided by the alternative intensity. A new shortfall occurs above the aged threshold and at or below the fresh threshold. Risk gaps are percentage points. Exposure is a scenario calculation. The study does not observe household charging behaviour.
* paired_summary.csv reports mean absolute gaps across equally weighted cars at the shortest primary range and across all 1,435 equally weighted primary states. The latter are a sensitivity grid. Vehicle omissions are diagnostics. Switches sum disagreements over car scenarios and may count a day multiple times.
* paired_resampling.csv summarises 5,000 paired draws of households with replacement within survey strata, with all vehicle-days retained for each drawn household. Each draw recomputes the four-car mean absolute peak gap for US06_profile minus R13. The percentiles describe travel-sample variation only. Vehicles, cell states, model selection and consumption are fixed. The interval includes zero.
