from __future__ import annotations

import importlib.util
import json
import math
import zipfile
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

OUTDIR = ROOT / "results" / "reviewer_revision" / "analysis1_capacity_only_vs_joint"
OUTDIR.mkdir(parents=True, exist_ok=True)

STATE_CSV = OUTDIR / "A1_state_level_capacity_only_vs_joint.csv"
GROUP_CSV = OUTDIR / "A1_group_state_serviceability_deltas.csv"
SUMMARY_CSV = OUTDIR / "A1_group_summary.csv"
SUBGROUP_MAX_CSV = OUTDIR / "A1_subgroup_maxima.csv"
BAND_CSV = OUTDIR / "A1_comparable_capacity_bands.csv"
SUMMARY_JSON = OUTDIR / "A1_summary.json"
FIG_PNG = OUTDIR / "A1_population_marginal_resistance_serviceability.png"
BUNDLE_ZIP = ROOT / "results" / "reviewer_revision" / "analysis1_capacity_only_vs_joint_bundle.zip"


def load_final_module():
    if not FINAL_SCRIPT.exists():
        raise FileNotFoundError(f"Final analysis module not found: {FINAL_SCRIPT}")
    spec = importlib.util.spec_from_file_location("final_analysis", FINAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import final analysis module.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quantile_summary(x: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(x, errors="coerce").dropna()
    if s.empty:
        return {
            "n": 0, "mean": math.nan, "median": math.nan,
            "min": math.nan, "max": math.nan,
            "p05": math.nan, "p95": math.nan,
            "max_abs": math.nan,
        }
    return {
        "n": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "min": float(s.min()),
        "max": float(s.max()),
        "p05": float(s.quantile(0.05)),
        "p95": float(s.quantile(0.95)),
        "max_abs": float(s.abs().max()),
    }


def rank_corr(x: pd.Series, y: pd.Series) -> float | None:
    z = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(z) < 3 or z["x"].nunique() < 2 or z["y"].nunique() < 2:
        return None
    rx = z["x"].rank(method="average").to_numpy(float)
    ry = z["y"].rank(method="average").to_numpy(float)
    c = np.corrcoef(rx, ry)[0, 1]
    return None if not np.isfinite(c) else float(c)


def main():
    print("[A1] Loading existing final-analysis architecture...")
    mod = load_final_module()

    if not NHTS_PATH.exists():
        raise FileNotFoundError(NHTS_PATH)
    if not BATTERY_PATH.exists():
        raise FileNotFoundError(BATTERY_PATH)

    nhts = pd.read_csv(NHTS_PATH)
    battery = pd.read_csv(BATTERY_PATH)

    print("[A1] Validating frozen inputs...")
    mod.validate_inputs(nhts, battery)

    selected, _audit = mod.apply_validated_state_envelope(battery)
    config, baseline, _source_info, _cfg_sha, calibration = mod.load_fastsim_baseline()

    print("[A1] Reconstructing primary joint capacity+resistance states...")
    _all_ranges, joint = mod.build_state_table(selected, config, baseline, calibration)
    joint = joint.reset_index(drop=True)

    if not joint["spec_id"].eq(mod.PRIMARY_SPEC_ID).all():
        raise RuntimeError("Primary range table contains unexpected specification.")

    pack_kwh = float(config["representative_vehicle"]["nominal_pack_energy_kwh"])
    fresh_intensity = float(calibration["calibrated_fresh_battery_kwh_per_km"])
    usable_window = float(mod.PRIMARY_USABLE_WINDOW_FRACTION)
    fresh_range = pack_kwh * usable_window / fresh_intensity

    cap = pd.to_numeric(joint["capacity_retention"], errors="raise").to_numpy(float)
    rel = pd.to_numeric(joint["relative_resistance"], errors="raise").to_numpy(float)
    joint_range = pd.to_numeric(joint["technical_range_km"], errors="raise").to_numpy(float)

    # Capacity-only counterfactual: identical capacity retention, fresh relative resistance r=1.
    capacity_only_range = pack_kwh * usable_window * cap / fresh_intensity
    delta_range = joint_range - capacity_only_range

    state = joint[
        ["state_id", "cell_key", "capacity_retention", "relative_resistance"]
    ].copy()
    state["fresh_reference_range_km"] = fresh_range
    state["capacity_only_range_km"] = capacity_only_range
    state["joint_capacity_resistance_range_km"] = joint_range
    state["delta_range_resistance_km"] = delta_range
    state.to_csv(STATE_CSV, index=False)

    print("[A1] Computing survey-weighted serviceability for overall + prespecified subgroups...")
    global_psu_ids, global_strata, psu_index = mod.build_global_design(nhts)
    overall_mask = np.ones(len(nhts), dtype=bool)

    group_frames = []

    for family, level, col, value in mod.GROUP_SPECS:
        if col is None:
            mask = overall_mask
        else:
            mask = nhts[col].astype("string").eq(value).fillna(False).to_numpy(bool)

        q = mod.domain_curve(
            nhts, mask, capacity_only_range, fresh_range,
            global_psu_ids, global_strata, psu_index
        )
        qr = mod.domain_curve(
            nhts, mask, joint_range, fresh_range,
            global_psu_ids, global_strata, psu_index
        )

        if abs(float(q["fresh_serviceability"]) - float(qr["fresh_serviceability"])) > 1e-12:
            raise RuntimeError("Fresh serviceability mismatch between counterfactuals.")

        g = state[
            ["state_id", "cell_key", "capacity_retention", "relative_resistance",
             "capacity_only_range_km", "joint_capacity_resistance_range_km",
             "delta_range_resistance_km"]
        ].copy()
        g["group_family"] = family
        g["group_level"] = level
        g["fresh_serviceability"] = float(q["fresh_serviceability"])
        g["capacity_only_serviceability"] = q["serviceability"]
        g["joint_serviceability"] = qr["serviceability"]
        g["delta_serviceability_resistance"] = (
            g["joint_serviceability"] - g["capacity_only_serviceability"]
        )
        g["delta_serviceability_resistance_pp"] = (
            100.0 * g["delta_serviceability_resistance"]
        )
        group_frames.append(g)

    group = pd.concat(group_frames, ignore_index=True)
    group.to_csv(GROUP_CSV, index=False)

    # Group-level distribution summaries.
    summary_rows = []
    for (family, level), g in group.groupby(["group_family", "group_level"], sort=False):
        sr = quantile_summary(g["delta_range_resistance_km"])
        ss = quantile_summary(g["delta_serviceability_resistance_pp"])
        summary_rows.append({
            "group_family": family,
            "group_level": level,
            "states": ss["n"],
            "delta_range_mean_km": sr["mean"],
            "delta_range_median_km": sr["median"],
            "delta_range_min_km": sr["min"],
            "delta_range_max_km": sr["max"],
            "delta_range_p05_km": sr["p05"],
            "delta_range_p95_km": sr["p95"],
            "delta_range_max_abs_km": sr["max_abs"],
            "delta_serviceability_mean_pp": ss["mean"],
            "delta_serviceability_median_pp": ss["median"],
            "delta_serviceability_min_pp": ss["min"],
            "delta_serviceability_max_pp": ss["max"],
            "delta_serviceability_p05_pp": ss["p05"],
            "delta_serviceability_p95_pp": ss["p95"],
            "delta_serviceability_max_abs_pp": ss["max_abs"],
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_CSV, index=False)

    # Most adverse state per subgroup (joint minus capacity-only).
    max_rows = []
    for (family, level), g in group.groupby(["group_family", "group_level"], sort=False):
        idx = g["delta_serviceability_resistance_pp"].idxmin()
        r = g.loc[idx]
        max_rows.append({
            "group_family": family,
            "group_level": level,
            "state_id": r["state_id"],
            "cell_key": r["cell_key"],
            "capacity_retention": float(r["capacity_retention"]),
            "relative_resistance": float(r["relative_resistance"]),
            "capacity_only_range_km": float(r["capacity_only_range_km"]),
            "joint_range_km": float(r["joint_capacity_resistance_range_km"]),
            "delta_range_resistance_km": float(r["delta_range_resistance_km"]),
            "capacity_only_serviceability": float(r["capacity_only_serviceability"]),
            "joint_serviceability": float(r["joint_serviceability"]),
            "most_negative_delta_serviceability_pp": float(r["delta_serviceability_resistance_pp"]),
            "maximum_absolute_delta_serviceability_pp": float(
                g["delta_serviceability_resistance_pp"].abs().max()
            ),
        })
    subgroup_max = pd.DataFrame(max_rows)
    subgroup_max.to_csv(SUBGROUP_MAX_CSV, index=False)

    # Comparable-capacity-band audit: fixed 2.5 percentage-point bands,
    # defined independently of serviceability outcomes.
    pop = group.loc[
        group["group_family"].eq("overall") & group["group_level"].eq("all")
    ].copy()

    edges = np.array([0.825, 0.850, 0.875, 0.900, 0.925, 0.950, 0.975, 1.000001])
    labels = [
        "0.825-<0.850", "0.850-<0.875", "0.875-<0.900",
        "0.900-<0.925", "0.925-<0.950", "0.950-<0.975", "0.975-1.000"
    ]
    pop["capacity_band"] = pd.cut(
        pop["capacity_retention"],
        bins=edges,
        labels=labels,
        right=False,
        include_lowest=True
    )

    band_rows = []
    for band, g in pop.groupby("capacity_band", observed=False):
        if g.empty:
            continue
        band_rows.append({
            "capacity_band": str(band),
            "states": int(len(g)),
            "capacity_min": float(g["capacity_retention"].min()),
            "capacity_max": float(g["capacity_retention"].max()),
            "resistance_min": float(g["relative_resistance"].min()),
            "resistance_max": float(g["relative_resistance"].max()),
            "resistance_median": float(g["relative_resistance"].median()),
            "delta_range_median_km": float(g["delta_range_resistance_km"].median()),
            "delta_range_min_km": float(g["delta_range_resistance_km"].min()),
            "delta_serviceability_median_pp": float(
                g["delta_serviceability_resistance_pp"].median()
            ),
            "delta_serviceability_min_pp": float(
                g["delta_serviceability_resistance_pp"].min()
            ),
            "delta_serviceability_max_pp": float(
                g["delta_serviceability_resistance_pp"].max()
            ),
            "spearman_resistance_vs_delta_serviceability": rank_corr(
                g["relative_resistance"], g["delta_serviceability_resistance_pp"]
            ),
        })
    bands = pd.DataFrame(band_rows)
    bands.to_csv(BAND_CSV, index=False)

    # Compact supplementary-style diagnostic figure for population effect.
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(
        pop["capacity_retention"].to_numpy(float),
        pop["delta_serviceability_resistance_pp"].to_numpy(float),
        s=13,
        alpha=0.55
    )
    ax.axhline(0.0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Capacity retention")
    ax.set_ylabel("Joint minus capacity-only serviceability (percentage points)")
    ax.set_title("Marginal resistance contribution to population mobility serviceability")
    ax.grid(alpha=0.20)
    fig.tight_layout()
    fig.savefig(FIG_PNG, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    pop_summary = summary.loc[
        summary["group_family"].eq("overall") & summary["group_level"].eq("all")
    ].iloc[0].to_dict()

    nonoverall = subgroup_max.loc[~subgroup_max["group_family"].eq("overall")]
    worst_idx = nonoverall["most_negative_delta_serviceability_pp"].idxmin()
    worst = nonoverall.loc[worst_idx].to_dict()

    result = {
        "analysis": "A1 Capacity-only vs joint capacity+resistance",
        "primary_specification_unchanged": True,
        "capacity_only_definition": "Observed capacity retention retained; relative resistance fixed to fresh level r=1.",
        "joint_definition": "Observed capacity retention and observed primary 10-ms relative resistance used together.",
        "states": int(len(state)),
        "vehicle_days": int(len(nhts)),
        "fresh_reference_range_km": float(fresh_range),
        "population_delta_range_km": quantile_summary(pop["delta_range_resistance_km"]),
        "population_delta_serviceability_pp": quantile_summary(
            pop["delta_serviceability_resistance_pp"]
        ),
        "largest_subgroup_marginal_resistance_effect": worst,
        "comparable_capacity_bands": {
            "definition": "Fixed 0.025-wide capacity-retention bands, specified independently of serviceability outcomes.",
            "rows": int(len(bands)),
        },
        "outputs": {
            "state_csv": str(STATE_CSV),
            "group_csv": str(GROUP_CSV),
            "summary_csv": str(SUMMARY_CSV),
            "subgroup_max_csv": str(SUBGROUP_MAX_CSV),
            "capacity_band_csv": str(BAND_CSV),
            "figure_png": str(FIG_PNG),
        },
        "interpretation_rule": (
            "No decision-relevance threshold is imposed by this script. "
            "Magnitude and pattern must be interpreted after inspecting the computed results."
        ),
    }
    SUMMARY_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [STATE_CSV, GROUP_CSV, SUMMARY_CSV, SUBGROUP_MAX_CSV, BAND_CSV, SUMMARY_JSON, FIG_PNG]:
            z.write(p, arcname=p.name)

    print()
    print("ANALYSIS 1: CAPACITY-ONLY VS JOINT CAPACITY+RESISTANCE — PASS")
    print("=" * 78)
    print(f"states={len(state)}")
    print(f"vehicle_days={len(nhts)}")
    print(f"fresh_reference_range_km={fresh_range:.6f}")
    print()
    print("POPULATION: joint - capacity-only")
    print(
        f"delta_range_km: median={pop_summary['delta_range_median_km']:.6f} "
        f"mean={pop_summary['delta_range_mean_km']:.6f} "
        f"min={pop_summary['delta_range_min_km']:.6f} "
        f"max={pop_summary['delta_range_max_km']:.6f}"
    )
    print(
        f"delta_serviceability_pp: median={pop_summary['delta_serviceability_median_pp']:.9f} "
        f"mean={pop_summary['delta_serviceability_mean_pp']:.9f} "
        f"min={pop_summary['delta_serviceability_min_pp']:.9f} "
        f"max={pop_summary['delta_serviceability_max_pp']:.9f} "
        f"max_abs={pop_summary['delta_serviceability_max_abs_pp']:.9f}"
    )
    print()
    print("LARGEST SUBGROUP MARGINAL RESISTANCE EFFECT")
    print(
        f"{worst['group_family']} / {worst['group_level']}: "
        f"{worst['most_negative_delta_serviceability_pp']:.9f} pp"
    )
    print()
    print("BUNDLE =", BUNDLE_ZIP)


if __name__ == "__main__":
    main()
