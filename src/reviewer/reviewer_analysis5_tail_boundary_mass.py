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

OUTDIR = ROOT / "results" / "reviewer_revision" / "analysis5_tail_boundary_mass"
OUTDIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = OUTDIR / "A5_boundary_mass_by_group.csv"
CURVE_CSV = OUTDIR / "A5_weighted_upper_tail_curves.csv"
JSON_OUT = OUTDIR / "A5_tail_boundary_mass.json"
FIG_OUT = OUTDIR / "A5_weighted_travel_demand_upper_tail.png"


def load_final_module():
    if not FINAL_SCRIPT.exists():
        raise FileNotFoundError(FINAL_SCRIPT)
    spec = importlib.util.spec_from_file_location("final_analysis", FINAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import final analysis module.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def weighted_share_between(distance, weight, lower, upper):
    m = (distance > lower) & (distance <= upper)
    return float(weight[m].sum() / weight.sum())


def weighted_serviceability(distance, weight, threshold):
    return float(weight[distance <= threshold].sum() / weight.sum())


def weighted_survival_curve(distance, weight, grid):
    order = np.argsort(distance, kind="mergesort")
    d = distance[order]
    w = weight[order]
    cw = np.cumsum(w)
    total = float(w.sum())
    pos = np.searchsorted(d, grid, side="right") - 1
    served = np.where(pos >= 0, cw[np.maximum(pos, 0)], 0.0)
    return 1.0 - served / total


def main():
    print("[A5] Loading frozen inputs and primary range domain...")
    mod = load_final_module()
    nhts = pd.read_csv(NHTS_PATH)
    battery = pd.read_csv(BATTERY_PATH)
    mod.validate_inputs(nhts, battery)

    selected, _ = mod.apply_validated_state_envelope(battery)
    config, baseline, _, _, calibration = mod.load_fastsim_baseline()
    _, primary = mod.build_state_table(selected, config, baseline, calibration)

    fresh_range = float(primary["fresh_reference_range_km"].iloc[0])
    min_range = float(primary["technical_range_km"].min())
    range_reduction = fresh_range - min_range

    print(f"[A5] fresh_range_km={fresh_range:.6f}")
    print(f"[A5] min_primary_range_km={min_range:.6f}")
    print(f"[A5] range_reduction_km={range_reduction:.6f}")

    rows = []
    curve_rows = []

    # Upper-tail plotting window: broad enough to show the mass around both boundaries
    # while retaining visibility of the serviceability-relevant tail.
    grid = np.linspace(max(0.0, min_range - 100.0), fresh_range + 150.0, 450)

    for family, level, col, value in mod.GROUP_SPECS:
        if col is None:
            sub = nhts.copy()
        else:
            sub = nhts.loc[
                nhts[col].astype("string").eq(value).fillna(False)
            ].copy()

        if sub.empty:
            raise RuntimeError(f"Empty subgroup: {family}/{level}")

        d = pd.to_numeric(sub["daily_distance_km"], errors="raise").to_numpy(float)
        w = pd.to_numeric(sub["WTHHFIN"], errors="raise").to_numpy(float)

        fresh_s = weighted_serviceability(d, w, fresh_range)
        min_s = weighted_serviceability(d, w, min_range)
        max_loss = fresh_s - min_s
        boundary_mass = weighted_share_between(d, w, min_range, fresh_range)

        # This identity should hold exactly up to floating precision:
        # S(R0)-S(Rmin) = P(Rmin < D <= R0)
        identity_error = boundary_mass - max_loss

        rows.append({
            "group_family": family,
            "group_level": level,
            "n_raw": int(len(sub)),
            "fresh_range_km": fresh_range,
            "min_primary_range_km": min_range,
            "range_reduction_km": range_reduction,
            "fresh_serviceability": fresh_s,
            "minimum_range_serviceability": min_s,
            "fresh_referenced_loss": max_loss,
            "fresh_referenced_loss_pp": 100.0 * max_loss,
            "boundary_mass_probability": boundary_mass,
            "boundary_mass_pp": 100.0 * boundary_mass,
            "identity_error": identity_error,
            "weighted_tail_above_min_range_percent": 100.0 * (1.0 - min_s),
            "weighted_tail_above_fresh_range_percent": 100.0 * (1.0 - fresh_s),
        })

        surv = weighted_survival_curve(d, w, grid)
        curve_rows.extend(
            {
                "group_family": family,
                "group_level": level,
                "distance_threshold_km": float(x),
                "weighted_share_above_threshold": float(y),
                "weighted_share_above_threshold_percent": float(100.0 * y),
            }
            for x, y in zip(grid, surv)
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_CSV, index=False)
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(CURVE_CSV, index=False)

    max_abs_identity_error = float(summary["identity_error"].abs().max())
    if max_abs_identity_error > 1e-10:
        raise RuntimeError(
            f"Boundary-mass identity failed: max error={max_abs_identity_error}"
        )

    overall = summary.loc[
        summary["group_family"].eq("overall")
        & summary["group_level"].eq("all")
    ].iloc[0]

    # Strong upper-tail figure: population + all prespecified subgroups.
    fig, ax = plt.subplots(figsize=(9.0, 5.7))
    for (family, level), g in curves.groupby(
        ["group_family", "group_level"], sort=False
    ):
        label = "Overall" if family == "overall" else level.replace("_", " ")
        ax.plot(
            g["distance_threshold_km"],
            g["weighted_share_above_threshold_percent"],
            linewidth=1.2,
            alpha=0.72,
            label=label,
        )

    ax.axvline(min_range, linestyle="--", linewidth=1.1, label="Minimum primary range")
    ax.axvline(fresh_range, linestyle=":", linewidth=1.1, label="Fresh reference range")
    ax.set_xlabel("Daily vehicle distance threshold (km)")
    ax.set_ylabel("Weighted vehicle-days above threshold (%)")
    ax.set_title("Weighted upper tail of daily travel demand around the serviceability boundary")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    result = {
        "analysis": "A5 Weighted travel-demand tail / boundary-mass analysis",
        "fresh_reference_range_km": fresh_range,
        "minimum_primary_range_km": min_range,
        "range_reduction_km": range_reduction,
        "population": {
            "fresh_serviceability_percent": 100.0 * float(overall["fresh_serviceability"]),
            "minimum_serviceability_percent": 100.0 * float(overall["minimum_range_serviceability"]),
            "fresh_referenced_loss_pp": float(overall["fresh_referenced_loss_pp"]),
            "boundary_mass_pp": float(overall["boundary_mass_pp"]),
            "tail_above_min_range_percent": float(overall["weighted_tail_above_min_range_percent"]),
            "tail_above_fresh_range_percent": float(overall["weighted_tail_above_fresh_range_percent"]),
        },
        "mechanism_identity": (
            "For every group, P(R_min < D <= R_0) equals "
            "S_g(R_0)-S_g(R_min) up to numerical precision."
        ),
        "max_absolute_identity_error": max_abs_identity_error,
        "outputs": {
            "summary_csv": str(SUMMARY_CSV),
            "curve_csv": str(CURVE_CSV),
            "figure_png": str(FIG_OUT),
        },
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("ANALYSIS 5: WEIGHTED TRAVEL-DEMAND TAIL / BOUNDARY MASS — PASS")
    print("=" * 78)
    print(f"fresh_range_km={fresh_range:.6f}")
    print(f"min_primary_range_km={min_range:.6f}")
    print(f"range_reduction_km={range_reduction:.6f}")
    print()
    print("POPULATION")
    print(f"fresh_serviceability_percent={100*overall['fresh_serviceability']:.6f}")
    print(f"minimum_serviceability_percent={100*overall['minimum_range_serviceability']:.6f}")
    print(f"fresh_referenced_loss_pp={overall['fresh_referenced_loss_pp']:.9f}")
    print(f"boundary_mass_pp={overall['boundary_mass_pp']:.9f}")
    print(f"tail_above_min_range_percent={overall['weighted_tail_above_min_range_percent']:.6f}")
    print(f"tail_above_fresh_range_percent={overall['weighted_tail_above_fresh_range_percent']:.6f}")
    print()
    print(f"identity_max_abs_error={max_abs_identity_error:.12g}")
    print("JSON =", JSON_OUT)


if __name__ == "__main__":
    main()
