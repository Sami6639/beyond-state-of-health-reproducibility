from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.home() / "Desktop" / "Projelerim" / "EV_Article_02"
FINAL_SCRIPT = ROOT / "src" / "analysis" / "run_main_serviceability_analysis_FINAL.py"
NHTS_PATH = ROOT / "data" / "processed" / "nhts_vehicle_day.csv"
BATTERY_PATH = ROOT / "data" / "processed" / "luh_v2_joint_states.csv"

OUTDIR = ROOT / "results" / "reviewer_revision" / "analysis6_range_robustness"
OUTDIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = OUTDIR / "A6_200_300_400_range_robustness.csv"
DETAIL_CSV = OUTDIR / "A6_group_state_range_robustness.csv"
JSON_OUT = OUTDIR / "A6_200_300_400_range_robustness.json"

TARGET_MILES = [200.0, 300.0, 400.0]
PRIMARY_MILES = 300.0
MILES_TO_KM = 1.609344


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
    print("[A6] Loading frozen inputs and primary 300-mile state ranges...")
    mod = load_final_module()

    nhts = pd.read_csv(NHTS_PATH)
    battery = pd.read_csv(BATTERY_PATH)
    mod.validate_inputs(nhts, battery)

    selected, _ = mod.apply_validated_state_envelope(battery)
    config, baseline, _, _, calibration = mod.load_fastsim_baseline()
    _, primary = mod.build_state_table(selected, config, baseline, calibration)
    primary = primary.reset_index(drop=True)

    base_fresh_range = float(primary["fresh_reference_range_km"].iloc[0])
    base_ranges = pd.to_numeric(primary["technical_range_km"], errors="raise").to_numpy(float)

    if abs(base_fresh_range / MILES_TO_KM - PRIMARY_MILES) > 1e-6:
        raise RuntimeError("Primary fresh range is not 300 miles.")

    global_psu_ids, global_strata, psu_index = mod.build_global_design(nhts)
    overall_mask = np.ones(len(nhts), dtype=bool)

    all_records = []
    scenario_summaries = []

    for target_miles in TARGET_MILES:
        scale = target_miles / PRIMARY_MILES
        fresh_range = base_fresh_range * scale
        ranges = base_ranges * scale

        print(f"[A6] Scenario {target_miles:.0f} miles: scale={scale:.6f}")

        pop = mod.domain_curve(
            nhts, overall_mask, ranges, fresh_range,
            global_psu_ids, global_strata, psu_index
        )
        pop_loss_infl = pop["loss_influence"]

        scenario_rows = []

        for family, level, col, value in mod.GROUP_SPECS:
            if col is None:
                mask = overall_mask
                curve = pop
            else:
                mask = nhts[col].astype("string").eq(value).fillna(False).to_numpy(bool)
                curve = mod.domain_curve(
                    nhts, mask, ranges, fresh_range,
                    global_psu_ids, global_strata, psu_index
                )

            support_pass = bool(curve["n_raw"] >= 30 and curve["n_eff"] >= 30.0)

            s = curve["serviceability"]
            l = curve["loss"]

            if family == "overall":
                c = np.zeros_like(l)
                se_c = np.zeros_like(l)
            else:
                c = l - pop["loss"]
                c_infl = curve["loss_influence"] - pop_loss_infl
                var_c, _ = mod.influence_variance(c_infl, global_strata)
                se_c = np.sqrt(np.maximum(var_c, 0.0))

            c_lo, c_hi = mod.ci_bounds(c, se_c, -1.0, 1.0)
            ci_width = c_hi - c_lo
            eligible = (
                support_pass
                & (ci_width <= 0.30)
                & (family != "overall")
            )

            frame = pd.DataFrame({
                "target_range_miles": target_miles,
                "scale_from_300": scale,
                "state_id": primary["state_id"],
                "cell_key": primary["cell_key"],
                "capacity_retention": primary["capacity_retention"],
                "relative_resistance": primary["relative_resistance"],
                "fresh_reference_range_km": fresh_range,
                "technical_range_km": ranges,
                "group_family": family,
                "group_level": level,
                "fresh_serviceability": float(curve["fresh_serviceability"]),
                "serviceability": s,
                "degradation_loss": l,
                "concealment_contrast": c,
                "concealment_ci_low": c_lo,
                "concealment_ci_high": c_hi,
                "concealment_ci_width": ci_width,
                "support_pass": support_pass,
                "headline_eligible_concealment": eligible,
            })
            scenario_rows.append(frame)

        scenario_df = pd.concat(scenario_rows, ignore_index=True)
        all_records.append(scenario_df)

        overall = scenario_df.loc[
            (scenario_df["group_family"] == "overall")
            & (scenario_df["group_level"] == "all")
        ]

        subgroup = scenario_df.loc[scenario_df["group_family"] != "overall"].copy()

        overall_fresh = float(overall["fresh_serviceability"].iloc[0])
        overall_min = float(overall["serviceability"].min())
        overall_max_loss = float(overall["degradation_loss"].max())

        idx_sub_loss = subgroup["degradation_loss"].idxmax()
        sub_loss_row = subgroup.loc[idx_sub_loss]

        eligible = subgroup.loc[subgroup["headline_eligible_concealment"]].copy()
        if eligible.empty:
            largest_concealment = None
            concealment_info = {
                "group_family": None,
                "group_level": None,
                "state_id": None,
                "concealment_contrast": None,
                "concealment_ci_low": None,
                "concealment_ci_high": None,
            }
        else:
            idx_con = eligible["concealment_contrast"].abs().idxmax()
            con_row = eligible.loc[idx_con]
            largest_concealment = float(con_row["concealment_contrast"])
            concealment_info = {
                "group_family": con_row["group_family"],
                "group_level": con_row["group_level"],
                "state_id": con_row["state_id"],
                "concealment_contrast": float(con_row["concealment_contrast"]),
                "concealment_ci_low": float(con_row["concealment_ci_low"]),
                "concealment_ci_high": float(con_row["concealment_ci_high"]),
            }

        scenario_summaries.append({
            "target_range_miles": target_miles,
            "target_range_km": fresh_range,
            "scale_from_300": scale,
            "fresh_serviceability_percent": 100.0 * overall_fresh,
            "minimum_serviceability_percent": 100.0 * overall_min,
            "maximum_population_degradation_loss_pp": 100.0 * overall_max_loss,
            "largest_subgroup_degradation_loss_pp": 100.0 * float(sub_loss_row["degradation_loss"]),
            "largest_subgroup_loss_family": sub_loss_row["group_family"],
            "largest_subgroup_loss_level": sub_loss_row["group_level"],
            "largest_subgroup_loss_state_id": sub_loss_row["state_id"],
            "largest_abs_eligible_concealment_pp": (
                None if largest_concealment is None
                else 100.0 * abs(largest_concealment)
            ),
            "largest_eligible_concealment_signed_pp": (
                None if largest_concealment is None
                else 100.0 * largest_concealment
            ),
            "largest_concealment_family": concealment_info["group_family"],
            "largest_concealment_level": concealment_info["group_level"],
            "largest_concealment_state_id": concealment_info["state_id"],
            "largest_concealment_ci_low_pp": (
                None if concealment_info["concealment_ci_low"] is None
                else 100.0 * concealment_info["concealment_ci_low"]
            ),
            "largest_concealment_ci_high_pp": (
                None if concealment_info["concealment_ci_high"] is None
                else 100.0 * concealment_info["concealment_ci_high"]
            ),
        })

    detail = pd.concat(all_records, ignore_index=True)
    detail.to_csv(DETAIL_CSV, index=False)

    summary = pd.DataFrame(scenario_summaries)
    summary.to_csv(SUMMARY_CSV, index=False)

    # Hard validation: 300-mile scenario must reproduce the current primary headline.
    row300 = summary.loc[summary["target_range_miles"].eq(300.0)].iloc[0]
    if abs(row300["fresh_serviceability_percent"] - 99.277109) > 0.01:
        raise RuntimeError("300-mile fresh serviceability does not reproduce the primary result.")
    if abs(row300["maximum_population_degradation_loss_pp"] - 0.223369581) > 0.01:
        raise RuntimeError("300-mile maximum population loss does not reproduce the primary result.")

    result = {
        "analysis": "A6 200/300/400-mile nominal-range robustness",
        "primary_300_mile_specification_unchanged": True,
        "scenario_definition": (
            "The existing calibrated 300-mile fresh and state-conditioned ranges are multiplied "
            "by target_range/300. This preserves the observed battery-state degradation pattern "
            "and all survey/subgroup definitions while shifting only the absolute nominal range scale. "
            "The 200- and 400-mile cases are therefore controlled range-anchor robustness scenarios, "
            "not independently engineered vehicle architectures."
        ),
        "rows": scenario_summaries,
        "outputs": {
            "summary_csv": str(SUMMARY_CSV),
            "detail_csv": str(DETAIL_CSV),
        },
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("ANALYSIS 6: 200 / 300 / 400-MILE RANGE ROBUSTNESS — PASS")
    print("=" * 92)
    for r in scenario_summaries:
        print(
            f"{r['target_range_miles']:.0f} mi | "
            f"fresh={r['fresh_serviceability_percent']:.6f}% | "
            f"min={r['minimum_serviceability_percent']:.6f}% | "
            f"pop_loss={r['maximum_population_degradation_loss_pp']:.6f} pp | "
            f"max_subgroup_loss={r['largest_subgroup_degradation_loss_pp']:.6f} pp | "
            f"max_abs_concealment={r['largest_abs_eligible_concealment_pp']:.6f} pp"
        )
        print(
            f"         subgroup_loss={r['largest_subgroup_loss_family']}/"
            f"{r['largest_subgroup_loss_level']} | "
            f"concealment={r['largest_concealment_family']}/"
            f"{r['largest_concealment_level']}"
        )
    print()
    print("JSON =", JSON_OUT)


if __name__ == "__main__":
    main()
