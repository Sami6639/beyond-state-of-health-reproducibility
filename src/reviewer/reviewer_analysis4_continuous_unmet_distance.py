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
NHTS_PATH = ROOT / "data" / "processed" / "nhts_vehicle_day.csv"
BATTERY_PATH = ROOT / "data" / "processed" / "luh_v2_joint_states.csv"

OUTDIR = ROOT / "results" / "reviewer_revision" / "analysis4_continuous_unmet_distance"
OUTDIR.mkdir(parents=True, exist_ok=True)

STATE_CSV = OUTDIR / "A4_state_level_unmet_distance.csv"
SUMMARY_CSV = OUTDIR / "A4_key_state_summary.csv"
JSON_OUT = OUTDIR / "A4_continuous_unmet_distance.json"
FIG_OUT = OUTDIR / "A4_unmet_distance_severity.png"


def load_final_module():
    if not FINAL_SCRIPT.exists():
        raise FileNotFoundError(FINAL_SCRIPT)
    spec = importlib.util.spec_from_file_location("final_analysis", FINAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import final analysis module.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def weighted_metrics(distance: np.ndarray, weight: np.ndarray, range_km: float) -> dict:
    unmet = np.maximum(distance - range_km, 0.0)
    total_w = float(weight.sum())
    fail = unmet > 0
    fail_w = float(weight[fail].sum())

    mean_all = float(np.sum(weight * unmet) / total_w)
    cond_mean = (
        float(np.sum(weight[fail] * unmet[fail]) / fail_w)
        if fail_w > 0 else 0.0
    )
    fail_share = fail_w / total_w

    # Conditional weighted quantiles among unserviceable vehicle-days.
    cond_q50 = cond_q90 = cond_q95 = cond_max = 0.0
    if fail_w > 0:
        x = unmet[fail]
        w = weight[fail]
        order = np.argsort(x, kind="mergesort")
        x = x[order]
        w = w[order]
        cw = np.cumsum(w) / w.sum()
        def wq(q):
            return float(x[min(np.searchsorted(cw, q, side="left"), len(x)-1)])
        cond_q50 = wq(0.50)
        cond_q90 = wq(0.90)
        cond_q95 = wq(0.95)
        cond_max = float(x.max())

    return {
        "range_km": float(range_km),
        "weighted_unserviceable_share": float(fail_share),
        "weighted_unserviceable_percent": float(100.0 * fail_share),
        "weighted_mean_unmet_km_all_vehicle_days": mean_all,
        "weighted_mean_unmet_km_unserviceable_only": cond_mean,
        "weighted_median_unmet_km_unserviceable_only": cond_q50,
        "weighted_p90_unmet_km_unserviceable_only": cond_q90,
        "weighted_p95_unmet_km_unserviceable_only": cond_q95,
        "max_observed_unmet_km_unserviceable_only": cond_max,
    }


def main():
    print("[A4] Loading frozen inputs and primary state ranges...")
    mod = load_final_module()
    nhts = pd.read_csv(NHTS_PATH)
    battery = pd.read_csv(BATTERY_PATH)
    mod.validate_inputs(nhts, battery)

    selected, _ = mod.apply_validated_state_envelope(battery)
    config, baseline, _, _, calibration = mod.load_fastsim_baseline()
    _, primary = mod.build_state_table(selected, config, baseline, calibration)

    distance = pd.to_numeric(nhts["daily_distance_km"], errors="raise").to_numpy(float)
    weight = pd.to_numeric(nhts["WTHHFIN"], errors="raise").to_numpy(float)

    if np.any(~np.isfinite(distance)) or np.any(distance < 0):
        raise RuntimeError("Invalid daily distances.")
    if np.any(~np.isfinite(weight)) or np.any(weight <= 0):
        raise RuntimeError("Invalid survey weights.")

    fresh_range = float(primary["fresh_reference_range_km"].iloc[0])

    print("[A4] Computing continuous unmet-distance severity over all 1,435 states...")
    records = []
    for _, row in primary.iterrows():
        m = weighted_metrics(distance, weight, float(row["technical_range_km"]))
        records.append({
            "state_id": row["state_id"],
            "cell_key": row["cell_key"],
            "capacity_retention": float(row["capacity_retention"]),
            "relative_resistance": float(row["relative_resistance"]),
            **m,
        })

    states = pd.DataFrame(records)
    states.to_csv(STATE_CSV, index=False)

    fresh = weighted_metrics(distance, weight, fresh_range)
    min_idx = states["range_km"].idxmin()
    worst = states.loc[min_idx].to_dict()

    # Also identify the state with largest weighted mean unmet distance;
    # monotonicity should make this the minimum-range state.
    sev_idx = states["weighted_mean_unmet_km_all_vehicle_days"].idxmax()
    sev = states.loc[sev_idx].to_dict()

    if states.loc[min_idx, "state_id"] != states.loc[sev_idx, "state_id"]:
        raise RuntimeError("Severity maximum is not aligned with minimum range.")

    summary = pd.DataFrame([
        {
            "case": "Fresh reference",
            **fresh
        },
        {
            "case": "Minimum primary range",
            "state_id": worst["state_id"],
            "capacity_retention": worst["capacity_retention"],
            "relative_resistance": worst["relative_resistance"],
            "range_km": worst["range_km"],
            "weighted_unserviceable_share": worst["weighted_unserviceable_share"],
            "weighted_unserviceable_percent": worst["weighted_unserviceable_percent"],
            "weighted_mean_unmet_km_all_vehicle_days": worst["weighted_mean_unmet_km_all_vehicle_days"],
            "weighted_mean_unmet_km_unserviceable_only": worst["weighted_mean_unmet_km_unserviceable_only"],
            "weighted_median_unmet_km_unserviceable_only": worst["weighted_median_unmet_km_unserviceable_only"],
            "weighted_p90_unmet_km_unserviceable_only": worst["weighted_p90_unmet_km_unserviceable_only"],
            "weighted_p95_unmet_km_unserviceable_only": worst["weighted_p95_unmet_km_unserviceable_only"],
            "max_observed_unmet_km_unserviceable_only": worst["max_observed_unmet_km_unserviceable_only"],
        },
    ])
    summary.to_csv(SUMMARY_CSV, index=False)

    # Figure: frequency vs conditional severity over states.
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(
        states["weighted_unserviceable_percent"],
        states["weighted_mean_unmet_km_unserviceable_only"],
        s=15, alpha=0.55
    )
    ax.scatter(
        [fresh["weighted_unserviceable_percent"]],
        [fresh["weighted_mean_unmet_km_unserviceable_only"]],
        s=55, marker="x", label="Fresh reference"
    )
    ax.scatter(
        [worst["weighted_unserviceable_percent"]],
        [worst["weighted_mean_unmet_km_unserviceable_only"]],
        s=55, marker="o", label="Minimum primary range"
    )
    ax.set_xlabel("Weighted unserviceable vehicle-days (%)")
    ax.set_ylabel("Mean unmet distance among unserviceable days (km)")
    ax.set_title("Frequency and severity of single-charge range exceedance")
    ax.legend()
    ax.grid(alpha=0.20)
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    result = {
        "analysis": "A4 Continuous unmet-distance outcome",
        "primary_binary_outcome_unchanged": True,
        "definition": "U_d,s = max(D_d - R_s, 0)",
        "states": int(len(states)),
        "vehicle_days": int(len(nhts)),
        "fresh_reference": fresh,
        "minimum_primary_range_state": worst,
        "interpretation_note": (
            "The weighted mean over all vehicle-days combines frequency and severity. "
            "The conditional mean describes severity only among vehicle-days that exceed available range."
        ),
        "outputs": {
            "state_csv": str(STATE_CSV),
            "summary_csv": str(SUMMARY_CSV),
            "figure_png": str(FIG_OUT),
        }
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("ANALYSIS 4: CONTINUOUS UNMET-DISTANCE OUTCOME — PASS")
    print("=" * 78)
    print(f"states={len(states)}")
    print(f"vehicle_days={len(nhts)}")
    print()
    print("FRESH REFERENCE")
    print(f"range_km={fresh['range_km']:.6f}")
    print(f"unserviceable_percent={fresh['weighted_unserviceable_percent']:.6f}")
    print(f"mean_unmet_all_km={fresh['weighted_mean_unmet_km_all_vehicle_days']:.6f}")
    print(f"mean_unmet_unserviceable_only_km={fresh['weighted_mean_unmet_km_unserviceable_only']:.6f}")
    print(f"median_unmet_unserviceable_only_km={fresh['weighted_median_unmet_km_unserviceable_only']:.6f}")
    print(f"p95_unmet_unserviceable_only_km={fresh['weighted_p95_unmet_km_unserviceable_only']:.6f}")
    print()
    print("MINIMUM PRIMARY RANGE")
    print(f"state_id={worst['state_id']}")
    print(f"range_km={worst['range_km']:.6f}")
    print(f"unserviceable_percent={worst['weighted_unserviceable_percent']:.6f}")
    print(f"mean_unmet_all_km={worst['weighted_mean_unmet_km_all_vehicle_days']:.6f}")
    print(f"mean_unmet_unserviceable_only_km={worst['weighted_mean_unmet_km_unserviceable_only']:.6f}")
    print(f"median_unmet_unserviceable_only_km={worst['weighted_median_unmet_km_unserviceable_only']:.6f}")
    print(f"p95_unmet_unserviceable_only_km={worst['weighted_p95_unmet_km_unserviceable_only']:.6f}")
    print()
    print("JSON =", JSON_OUT)


if __name__ == "__main__":
    main()
