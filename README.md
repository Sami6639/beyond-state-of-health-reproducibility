# Beyond State of Health - Reproducibility and Data Verification

This repository supports verification of the study:

**Beyond State of Health: Distributional Mobility Serviceability Across Joint Capacity-Resistance Battery States in Electric Vehicles**

## Study verification scope

The primary analysis evaluates 1,435 admissible joint battery states against 6,943 survey-weighted active household-vehicle days using a representative 300-mile BEV architecture.

This repository contains preprocessing and analysis code, reviewer robustness scripts, compact machine-readable results, provenance metadata, and source-file checksums.

## External data sources

1. Luh and Blank battery ageing dataset V2 - DOI: https://doi.org/10.35097/1969
2. 2022 NextGen National Household Travel Survey V2.1 - U.S. Federal Highway Administration
3. NREL Transportation Annual Technology Baseline
4. U.S. DOE Alternative Fuels Data Center - plausibility benchmark only

Large third-party raw datasets are intentionally not redistributed.

## Primary reported result

For the 300-mile primary specification, weighted mobility serviceability decreases from approximately 99.28% to 99.05%, a maximum degradation-related loss of approximately 0.223 percentage points.

See DATA_AVAILABILITY.md, REPRODUCIBILITY.md and CHECKSUMS.txt for verification details.
