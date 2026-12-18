"""Run with Python 3.12. Supply a local input folder as the sole argument."""

import os, sys, subprocess
from pathlib import Path
import pandas as pd
import numpy as np

raw = Path(sys.argv[1]).resolve()
os.chdir(Path(__file__).resolve().parent)
out = Path("results")
out.mkdir(exist_ok=True)
os.environ["MPLBACKEND"] = "Agg"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def run(name, *args):
    print("Running", name, flush=True)
    subprocess.run([sys.executable, name + ".py", *args], check=True)


run("extract", raw, out)
run("vehicle", raw)
run("external")
run("road", raw)
# robust imports dynamic, which runs the survey reconstruction in travel first.
run("robust", raw / "survey.zip", raw)
run("figures", raw / "survey.zip")


def check(name, field, values):
    y = pd.read_csv(out / (name + ".csv"))[field].values
    np.testing.assert_allclose(y, values, rtol=0, atol=0.000005)


check("dynamic", "changed", [15, 81, 0, 3, 8, 43, 9, 106, 10, 114, 15, 120])
check("holm", "rejections", [0, 0, 0, 0, 0, 2, 0, 0, 0, 0])
check("range_stress", "events", [38, 17, 13, 13, 11, 14, 16])
check("energy", "max_km", [0.27376, 1.54781, 1.43495, 1.54781])
assert len(pd.read_csv(out / "all_pairs.csv")) == 28640
assert (
    abs(
        pd.read_csv(out / "road_metrics.csv", index_col=0).loc["road_mean", "mae"]
        - 10.44865
    )
    < 1e-5
)
assert (
    abs(
        pd.read_csv(out / "conditional_metrics.csv", index_col=0).loc["mean", "mae"]
        - 6.55399
    )
    < 1e-5
)
check("energy", "Wh_peak_pp", [0.22337, 0.66544, 4.48261, 4.48261])
run("validation", raw / "survey.zip")
run("transfer",raw)
print("All regression checks passed.")
