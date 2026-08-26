# Reproducibility Workflow

1. Download the Luh and Blank V2 dataset and 2022 NextGen NHTS V2.1 from official sources.
2. Run the preprocessing scripts in src/preprocessing.
3. Compare local source and processed files with CHECKSUMS.txt.
4. Run src/analysis/run_main_serviceability_analysis_FINAL.py.
5. Run the targeted stress tests in src/reviewer.
6. Compare reproduced values with the compact files in results.

The 300-mile case is primary. The 200- and 400-mile cases are controlled range-anchor stress tests, not independently engineered vehicle architectures.
