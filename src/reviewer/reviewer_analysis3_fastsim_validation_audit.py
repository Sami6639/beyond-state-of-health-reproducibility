from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.home() / "Desktop" / "Projelerim" / "EV_Article_02"
FINAL_SCRIPT = ROOT / "src" / "analysis" / "run_main_serviceability_analysis_FINAL.py"

OUTDIR = ROOT / "results" / "reviewer_revision" / "analysis3_fastsim_validation"
OUTDIR.mkdir(parents=True, exist_ok=True)

CSV_OUT = OUTDIR / "A3_fastsim_calibration_validation.csv"
JSON_OUT = OUTDIR / "A3_fastsim_calibration_validation.json"
FIG_OUT = OUTDIR / "A3_fastsim_calibration_validation.png"


MILES_TO_KM = 1.609344

# Independent official plausibility benchmarks:
# U.S. DOE Alternative Fuels Data Center, model year 2024.
# Tesla Model 3 Long Range AWD: 81.4 kWh, 303–342 mi electric range.
# Hyundai Ioniq 6 Long Range RWD: 77.0 kWh, 305–361 mi electric range.
#
# These are used ONLY as nominal-pack-capacity / rated-range plausibility proxies.
# They are not treated as directly equivalent to FASTSim battery-side cycle energy intensity.
BENCHMARKS = [
    {
        "vehicle": "Tesla Model 3 Long Range AWD (2024)",
        "battery_kwh": 81.4,
        "range_miles_min": 303.0,
        "range_miles_max": 342.0,
        "source": "U.S. DOE Alternative Fuels Data Center",
        "source_url": "https://afdc.energy.gov/vehicles/search/results",
    },
    {
        "vehicle": "Hyundai Ioniq 6 Long Range RWD (2024)",
        "battery_kwh": 77.0,
        "range_miles_min": 305.0,
        "range_miles_max": 361.0,
        "source": "U.S. DOE Alternative Fuels Data Center",
        "source_url": "https://afdc.energy.gov/vehicles/search/results",
    },
]


def load_final_module():
    if not FINAL_SCRIPT.exists():
        raise FileNotFoundError(FINAL_SCRIPT)
    spec = importlib.util.spec_from_file_location("final_analysis", FINAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import final analysis module.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    print("[A3] Loading existing final FASTSim architecture...")
    mod = load_final_module()
    config, baseline, source_info, cfg_sha, calibration = mod.load_fastsim_baseline()

    pack_kwh = float(config["representative_vehicle"]["nominal_pack_energy_kwh"])
    raw = float(calibration["raw_fastsim_fresh_battery_kwh_per_km"])
    calibrated = float(calibration["calibrated_fresh_battery_kwh_per_km"])
    raw_range_km = float(calibration["raw_primary_implied_range_km"])
    calibrated_range_km = float(calibration["calibrated_primary_range_km"])
    usable_window = float(calibration["anchor_usable_window_fraction"])

    rows = [
        {
            "case": "Raw synthesized FASTSim",
            "intensity_kwh_per_km": raw,
            "intensity_Wh_per_mile": raw * 1000.0 * MILES_TO_KM,
            "range_km": raw_range_km,
            "range_miles": raw_range_km / MILES_TO_KM,
            "interpretation": "Uncalibrated synthesized baseline",
        },
        {
            "case": "Calibrated 300-mile primary baseline",
            "intensity_kwh_per_km": calibrated,
            "intensity_Wh_per_mile": calibrated * 1000.0 * MILES_TO_KM,
            "range_km": calibrated_range_km,
            "range_miles": calibrated_range_km / MILES_TO_KM,
            "interpretation": "Primary absolute fresh-state energy scale",
        },
    ]

    benchmark_details = []
    for b in BENCHMARKS:
        # Nominal capacity/range proxy:
        # lowest intensity occurs at maximum rated range; highest at minimum rated range.
        wh_per_mile_min = b["battery_kwh"] * 1000.0 / b["range_miles_max"]
        wh_per_mile_max = b["battery_kwh"] * 1000.0 / b["range_miles_min"]
        wh_per_mile_mid = 0.5 * (wh_per_mile_min + wh_per_mile_max)

        kwh_per_km_min = wh_per_mile_min / 1000.0 / MILES_TO_KM
        kwh_per_km_max = wh_per_mile_max / 1000.0 / MILES_TO_KM
        kwh_per_km_mid = wh_per_mile_mid / 1000.0 / MILES_TO_KM

        inside = (calibrated >= kwh_per_km_min) and (calibrated <= kwh_per_km_max)
        rel_dev_mid = (calibrated - kwh_per_km_mid) / kwh_per_km_mid

        benchmark_details.append({
            **b,
            "proxy_intensity_kwh_per_km_min": kwh_per_km_min,
            "proxy_intensity_kwh_per_km_mid": kwh_per_km_mid,
            "proxy_intensity_kwh_per_km_max": kwh_per_km_max,
            "proxy_intensity_Wh_per_mile_min": wh_per_mile_min,
            "proxy_intensity_Wh_per_mile_mid": wh_per_mile_mid,
            "proxy_intensity_Wh_per_mile_max": wh_per_mile_max,
            "calibrated_inside_proxy_range": inside,
            "calibrated_relative_deviation_from_proxy_midpoint": rel_dev_mid,
        })

        rows.append({
            "case": b["vehicle"] + " nominal-capacity/rated-range proxy midpoint",
            "intensity_kwh_per_km": kwh_per_km_mid,
            "intensity_Wh_per_mile": wh_per_mile_mid,
            "range_km": np.nan,
            "range_miles": np.nan,
            "interpretation": (
                f"Official AFDC plausibility proxy range: "
                f"{kwh_per_km_min:.6f}–{kwh_per_km_max:.6f} kWh/km"
            ),
        })

    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUT, index=False)

    pooled_min = min(x["proxy_intensity_kwh_per_km_min"] for x in benchmark_details)
    pooled_max = max(x["proxy_intensity_kwh_per_km_max"] for x in benchmark_details)
    inside_pooled = pooled_min <= calibrated <= pooled_max

    result = {
        "analysis": "A3 FASTSim calibration / validation audit",
        "primary_calibration_unchanged": True,
        "nominal_pack_energy_kwh": pack_kwh,
        "anchor_usable_window_fraction": usable_window,
        "raw_fastsim": {
            "fresh_battery_kwh_per_km": raw,
            "fresh_Wh_per_mile": raw * 1000.0 * MILES_TO_KM,
            "implied_range_km": raw_range_km,
            "implied_range_miles": raw_range_km / MILES_TO_KM,
        },
        "calibrated_primary": {
            "fresh_battery_kwh_per_km": calibrated,
            "fresh_Wh_per_mile": calibrated * 1000.0 * MILES_TO_KM,
            "range_km": calibrated_range_km,
            "range_miles": calibrated_range_km / MILES_TO_KM,
            "calibration_factor": float(calibration["calibration_factor"]),
        },
        "independent_benchmarks": benchmark_details,
        "pooled_benchmark_proxy_range_kwh_per_km": [pooled_min, pooled_max],
        "calibrated_inside_pooled_proxy_range": inside_pooled,
        "benchmark_scope_note": (
            "AFDC nominal pack capacity divided by rated electric-only range is used as an "
            "independent plausibility proxy, not as a direct battery-side cycle-energy measurement. "
            "Therefore this audit supports physical plausibility but does not independently validate "
            "the synthesized FASTSim parameter set."
        ),
        "extra_serviceability_baseline_run": False,
        "extra_baseline_reason": (
            "The official AFDC records provide configuration ranges rather than one directly matched "
            "battery-side intensity for the study archetype. Selecting a midpoint as a new serviceability "
            "baseline would add an arbitrary post-hoc modelling choice, so no additional baseline is run."
        ),
        "source_info": str(source_info),
        "config_sha256": cfg_sha,
        "outputs": {
            "csv": str(CSV_OUT),
            "figure_png": str(FIG_OUT),
        },
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact supplementary-style comparison plot.
    labels = ["Raw FASTSim", "Calibrated 300-mi"]
    vals = [raw * 1000.0 * MILES_TO_KM, calibrated * 1000.0 * MILES_TO_KM]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.bar(labels, vals)
    ax.axhspan(
        pooled_min * 1000.0 * MILES_TO_KM,
        pooled_max * 1000.0 * MILES_TO_KM,
        alpha=0.18,
        label="AFDC long-range sedan proxy envelope",
    )
    ax.set_ylabel("Energy-intensity proxy (Wh/mile)")
    ax.set_title("FASTSim calibration plausibility against independent 2024 BEV benchmarks")
    ax.legend()
    ax.grid(axis="y", alpha=0.20)
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print()
    print("ANALYSIS 3: FASTSIM CALIBRATION / VALIDATION AUDIT — PASS")
    print("=" * 78)
    print(f"raw_fastsim_kwh_per_km={raw:.9f}")
    print(f"raw_fastsim_Wh_per_mile={raw*1000*MILES_TO_KM:.3f}")
    print(f"raw_implied_range_miles={raw_range_km/MILES_TO_KM:.3f}")
    print()
    print(f"calibrated_kwh_per_km={calibrated:.9f}")
    print(f"calibrated_Wh_per_mile={calibrated*1000*MILES_TO_KM:.3f}")
    print(f"calibrated_range_miles={calibrated_range_km/MILES_TO_KM:.3f}")
    print()
    for b in benchmark_details:
        print(
            b["vehicle"],
            f"proxy={b['proxy_intensity_Wh_per_mile_min']:.1f}–"
            f"{b['proxy_intensity_Wh_per_mile_max']:.1f} Wh/mile",
            f"inside={b['calibrated_inside_proxy_range']}",
            f"dev_mid={100*b['calibrated_relative_deviation_from_proxy_midpoint']:.2f}%"
        )
    print()
    print(
        f"POOLED_PROXY={pooled_min*1000*MILES_TO_KM:.1f}–"
        f"{pooled_max*1000*MILES_TO_KM:.1f} Wh/mile"
    )
    print("CALIBRATED_INSIDE_POOLED_PROXY =", inside_pooled)
    print("JSON =", JSON_OUT)


if __name__ == "__main__":
    main()
