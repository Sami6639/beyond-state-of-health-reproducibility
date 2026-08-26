from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OLD_ROOT = Path.home() / "Desktop" / "Projelerim" / "EV_Battery_Carbon_Footprint"

NHTS_PATH = PROJECT_ROOT / "data" / "processed" / "nhts_vehicle_day.csv"
BATTERY_PATH = PROJECT_ROOT / "data" / "processed" / "luh_v2_joint_states.csv"

OLD_P13_PATH = OLD_ROOT / "src" / "vehicle_energy" / "p13_pipeline.py"
OLD_P13_CONFIG = OLD_ROOT / "src" / "vehicle_energy" / "p13_config.yaml"

PRIMARY_SPEC_ID = "PRIMARY_R10_SHARE075_WINDOW090"

# Change-control constants.
# The primary state envelope is inherited from the pre-existing validated
# reference architecture and was not selected from EV_Article_02 outcomes.
VALIDATED_CAPACITY_RETENTION_MIN = 0.8254
VALIDATED_CAPACITY_RETENTION_MAX = 1.0
VALIDATED_R10_REL_MIN = 1.0
VALIDATED_R10_REL_MAX = 1.1238

TARGET_ARCHETYPE_RANGE_MILES = 300.0
MILES_TO_KM = 1.609344
TARGET_ARCHETYPE_RANGE_KM = TARGET_ARCHETYPE_RANGE_MILES * MILES_TO_KM
PRIMARY_USABLE_WINDOW_FRACTION = 0.90

GROUP_SPECS = [
    ("overall", "all", None, None),
    ("urban_rural", "urban", "urban_rural", "urban"),
    ("urban_rural", "rural", "urban_rural", "rural"),
    ("vehicle_availability", "vehicle_deficit", "vehicle_availability_context", "vehicle_deficit"),
    ("vehicle_availability", "vehicle_driver_parity", "vehicle_availability_context", "vehicle_driver_parity"),
    ("vehicle_availability", "vehicle_surplus", "vehicle_availability_context", "vehicle_surplus"),
    ("lifecycle", "no_children_non_retired", "lifecycle_context", "no_children_non_retired"),
    ("lifecycle", "household_with_children", "lifecycle_context", "household_with_children"),
    ("lifecycle", "retired_no_children", "lifecycle_context", "retired_no_children"),
]


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def load_old_p13():
    if not OLD_P13_PATH.exists():
        raise FileNotFoundError(f"Validated P13 pipeline not found: {OLD_P13_PATH}")
    spec = importlib.util.spec_from_file_location("validated_p13_pipeline", OLD_P13_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load validated P13 pipeline.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_inputs(nhts: pd.DataFrame, battery: pd.DataFrame) -> dict[str, Any]:
    required_nhts = {
        "HOUSEID", "VEHID", "WTHHFIN", "STRATUMID", "daily_distance_km",
        "urban_rural", "vehicle_availability_context", "lifecycle_context",
    }
    required_bat = {
        "cell_key", "timestamp_s", "sd_block_id",
        "reconstructed_capacity_retention", "r10_rel", "r1s_rel",
        "soc_nom", "t_avg_degC",
    }
    missing_n = sorted(required_nhts.difference(nhts.columns))
    missing_b = sorted(required_bat.difference(battery.columns))
    if missing_n:
        raise RuntimeError(f"NHTS input missing columns: {missing_n}")
    if missing_b:
        raise RuntimeError(f"Battery input missing columns: {missing_b}")

    checks = {
        "nhts_rows": int(len(nhts)),
        "nhts_duplicate_house_vehicle": int(nhts.duplicated(["HOUSEID", "VEHID"]).sum()),
        "nhts_bad_weight": int((nhts["WTHHFIN"].isna() | (nhts["WTHHFIN"] <= 0)).sum()),
        "nhts_bad_distance": int((nhts["daily_distance_km"].isna() | (nhts["daily_distance_km"] < 0)).sum()),
        "battery_rows": int(len(battery)),
        "battery_duplicate_state": int(battery.duplicated(["cell_key", "timestamp_s", "sd_block_id"]).sum()),
        "battery_missing_capacity": int(battery["reconstructed_capacity_retention"].isna().sum()),
        "battery_missing_r10": int(battery["r10_rel"].isna().sum()),
        "battery_missing_r1s": int(battery["r1s_rel"].isna().sum()),
        "battery_soc_values": sorted(pd.to_numeric(battery["soc_nom"], errors="coerce").dropna().unique().tolist()),
        "battery_temp_min_c": float(battery["t_avg_degC"].min()),
        "battery_temp_max_c": float(battery["t_avg_degC"].max()),
    }

    hard_fail = [
        checks["nhts_duplicate_house_vehicle"],
        checks["nhts_bad_weight"],
        checks["nhts_bad_distance"],
        checks["battery_duplicate_state"],
        checks["battery_missing_capacity"],
        checks["battery_missing_r10"],
        checks["battery_missing_r1s"],
    ]
    if any(int(x) != 0 for x in hard_fail):
        raise RuntimeError(f"Input integrity hard gate failed: {checks}")
    if checks["battery_soc_values"] != [50]:
        raise RuntimeError(f"Battery SOC gate failed: {checks['battery_soc_values']}")
    if checks["battery_temp_min_c"] < 24.5 - 1e-9 or checks["battery_temp_max_c"] > 25.5 + 1e-9:
        raise RuntimeError("Battery temperature gate failed.")

    cap = pd.to_numeric(battery["reconstructed_capacity_retention"], errors="coerce")
    if (cap <= 0).any() or (cap > 1.000001).any():
        raise RuntimeError("Capacity-retention admissibility gate failed.")

    # HOUSEID must map to a single stratum in the analytical sample.
    psu_strata = nhts.groupby("HOUSEID")["STRATUMID"].nunique(dropna=False)
    if (psu_strata != 1).any():
        raise RuntimeError("HOUSEID maps to more than one STRATUMID.")

    return checks



def apply_validated_state_envelope(
    battery: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cap = pd.to_numeric(
        battery["reconstructed_capacity_retention"], errors="coerce"
    )
    r10 = pd.to_numeric(battery["r10_rel"], errors="coerce")

    primary_mask = (
        cap.between(
            VALIDATED_CAPACITY_RETENTION_MIN,
            VALIDATED_CAPACITY_RETENTION_MAX,
            inclusive="both",
        )
        & r10.between(
            VALIDATED_R10_REL_MIN,
            VALIDATED_R10_REL_MAX,
            inclusive="both",
        )
    )

    selected = battery.loc[primary_mask].copy().reset_index(drop=True)
    excluded = battery.loc[~primary_mask].copy().reset_index(drop=True)

    if selected.empty:
        raise RuntimeError("Validated primary battery-state envelope is empty.")

    if selected["r1s_rel"].isna().any():
        raise RuntimeError("Primary matched rows are missing the 1-s sensitivity state.")

    audit = pd.DataFrame(
        [
            {
                "domain": "raw_v2_joint_states",
                "states": int(len(battery)),
                "capacity_min": float(cap.min()),
                "capacity_max": float(cap.max()),
                "r10_min": float(r10.min()),
                "r10_max": float(r10.max()),
            },
            {
                "domain": "validated_primary_envelope",
                "states": int(len(selected)),
                "capacity_min": float(
                    selected["reconstructed_capacity_retention"].min()
                ),
                "capacity_max": float(
                    selected["reconstructed_capacity_retention"].max()
                ),
                "r10_min": float(selected["r10_rel"].min()),
                "r10_max": float(selected["r10_rel"].max()),
            },
            {
                "domain": "outside_primary_envelope",
                "states": int(len(excluded)),
                "capacity_min": (
                    None
                    if excluded.empty
                    else float(excluded["reconstructed_capacity_retention"].min())
                ),
                "capacity_max": (
                    None
                    if excluded.empty
                    else float(excluded["reconstructed_capacity_retention"].max())
                ),
                "r10_min": (
                    None if excluded.empty else float(excluded["r10_rel"].min())
                ),
                "r10_max": (
                    None if excluded.empty else float(excluded["r10_rel"].max())
                ),
            },
        ]
    )
    return selected, audit



def load_fastsim_baseline() -> tuple[
    dict[str, Any], pd.DataFrame, dict[str, Any], str, dict[str, float]
]:
    p13 = load_old_p13()
    config = p13.load_config()
    source_info = p13.validate_atb_source(config)
    _, baseline = p13.run_fresh_fastsim(config)

    combined = baseline.loc[baseline["drive_cycle"].eq("COMBINED_55_45")]
    if len(combined) != 1:
        raise RuntimeError("Validated P13 combined baseline is not unique.")

    row = combined.iloc[0]
    raw_fresh_intensity = float(row["fresh_battery_side_kwh_per_km"])
    raw_storage_loss = float(row["fresh_storage_loss_kwh_per_km"])
    pack_kwh = float(config["representative_vehicle"]["nominal_pack_energy_kwh"])

    required_primary_intensity = (
        pack_kwh
        * PRIMARY_USABLE_WINDOW_FRACTION
        / TARGET_ARCHETYPE_RANGE_KM
    )
    calibration_factor = required_primary_intensity / raw_fresh_intensity

    if not (
        raw_fresh_intensity > 0
        and raw_storage_loss >= 0
        and required_primary_intensity > 0
        and calibration_factor > 0
    ):
        raise RuntimeError("Fresh baseline calibration contains invalid values.")

    calibration = {
        "target_range_miles": TARGET_ARCHETYPE_RANGE_MILES,
        "target_range_km": TARGET_ARCHETYPE_RANGE_KM,
        "anchor_usable_window_fraction": PRIMARY_USABLE_WINDOW_FRACTION,
        "raw_fastsim_fresh_battery_kwh_per_km": raw_fresh_intensity,
        "raw_fastsim_storage_loss_kwh_per_km": raw_storage_loss,
        "calibration_factor": calibration_factor,
        "calibrated_fresh_battery_kwh_per_km": required_primary_intensity,
        "calibrated_storage_loss_kwh_per_km": (
            raw_storage_loss * calibration_factor
        ),
        "raw_primary_implied_range_km": (
            pack_kwh
            * PRIMARY_USABLE_WINDOW_FRACTION
            / raw_fresh_intensity
        ),
        "calibrated_primary_range_km": TARGET_ARCHETYPE_RANGE_KM,
    }

    cfg_sha = sha256_file(OLD_P13_CONFIG)
    return config, baseline, source_info, cfg_sha, calibration


def build_state_table(
    battery: pd.DataFrame,
    config: dict[str, Any],
    baseline: pd.DataFrame,
    calibration: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    states = battery.copy().reset_index(drop=True)
    states["state_id"] = [f"LUH_V2_{i:05d}" for i in range(len(states))]

    combined = baseline.loc[baseline["drive_cycle"].eq("COMBINED_55_45")].iloc[0]
    raw_fresh_intensity = float(combined["fresh_battery_side_kwh_per_km"])
    raw_fresh_loss_intensity = float(combined["fresh_storage_loss_kwh_per_km"])
    fresh_intensity = float(calibration["calibrated_fresh_battery_kwh_per_km"])
    fresh_loss_intensity = float(calibration["calibrated_storage_loss_kwh_per_km"])
    pack_kwh = float(config["representative_vehicle"]["nominal_pack_energy_kwh"])

    if not (fresh_intensity > 0 and fresh_loss_intensity >= 0 and pack_kwh > 0):
        raise RuntimeError("Invalid validated FASTSim baseline.")

    specs = [
        {
            "spec_id": PRIMARY_SPEC_ID,
            "role": "primary",
            "resistance_field": "r10_rel",
            "resistance_timescale": "10 ms",
            "cell_resistance_share": 0.75,
            "usable_window_fraction": 0.90,
        },
        {
            "spec_id": "ALT_R1S_SHARE075_WINDOW090",
            "role": "prespecified_resistance_sensitivity",
            "resistance_field": "r1s_rel",
            "resistance_timescale": "1 s",
            "cell_resistance_share": 0.75,
            "usable_window_fraction": 0.90,
        },
        {
            "spec_id": "SENS_R10_SHARE050_WINDOW090",
            "role": "loss_share_sensitivity",
            "resistance_field": "r10_rel",
            "resistance_timescale": "10 ms",
            "cell_resistance_share": 0.50,
            "usable_window_fraction": 0.90,
        },
        {
            "spec_id": "SENS_R10_SHARE100_WINDOW090",
            "role": "loss_share_sensitivity",
            "resistance_field": "r10_rel",
            "resistance_timescale": "10 ms",
            "cell_resistance_share": 1.00,
            "usable_window_fraction": 0.90,
        },
        {
            "spec_id": "SENS_R10_SHARE075_WINDOW085",
            "role": "usable_window_sensitivity",
            "resistance_field": "r10_rel",
            "resistance_timescale": "10 ms",
            "cell_resistance_share": 0.75,
            "usable_window_fraction": 0.85,
        },
        {
            "spec_id": "SENS_R10_SHARE075_WINDOW095",
            "role": "usable_window_sensitivity",
            "resistance_field": "r10_rel",
            "resistance_timescale": "10 ms",
            "cell_resistance_share": 0.75,
            "usable_window_fraction": 0.95,
        },
    ]

    out = []
    for spec in specs:
        rel = pd.to_numeric(states[spec["resistance_field"]], errors="raise").to_numpy(float)
        cap = pd.to_numeric(states["reconstructed_capacity_retention"], errors="raise").to_numpy(float)

        # Exact validated P13 implementation equivalent:
        # fresh storage-loss intensity * cell share * max(R_rel - 1, 0)
        incremental = (
            fresh_loss_intensity
            * float(spec["cell_resistance_share"])
            * np.maximum(rel - 1.0, 0.0)
        )
        aged_intensity = fresh_intensity + incremental
        usable_kwh = (
            pack_kwh
            * float(spec["usable_window_fraction"])
            * cap
        )
        technical_range = usable_kwh / aged_intensity
        fresh_range = (
            pack_kwh
            * float(spec["usable_window_fraction"])
            / fresh_intensity
        )

        if np.any(~np.isfinite(technical_range)) or np.any(technical_range <= 0):
            raise RuntimeError(f"Invalid technical range in {spec['spec_id']}")
        if np.any(technical_range > fresh_range + 1e-8):
            raise RuntimeError(f"Aged range exceeds fresh reference in {spec['spec_id']}")

        frame = pd.DataFrame(
            {
                "spec_id": spec["spec_id"],
                "spec_role": spec["role"],
                "state_id": states["state_id"],
                "cell_key": states["cell_key"],
                "timestamp_s": states["timestamp_s"],
                "sd_block_id": states["sd_block_id"],
                "capacity_retention": cap,
                "relative_resistance": rel,
                "resistance_timescale": spec["resistance_timescale"],
                "cell_resistance_share": float(spec["cell_resistance_share"]),
                "usable_window_fraction": float(spec["usable_window_fraction"]),
                "raw_fastsim_fresh_battery_kwh_per_km": raw_fresh_intensity,
                "raw_fastsim_storage_loss_kwh_per_km": raw_fresh_loss_intensity,
                "fresh_intensity_calibration_factor": float(calibration["calibration_factor"]),
                "fresh_battery_side_kwh_per_km": fresh_intensity,
                "fresh_storage_loss_kwh_per_km": fresh_loss_intensity,
                "incremental_battery_side_kwh_per_km": incremental,
                "aged_battery_side_kwh_per_km": aged_intensity,
                "usable_battery_energy_kwh": usable_kwh,
                "technical_range_km": technical_range,
                "fresh_reference_range_km": fresh_range,
            }
        )
        out.append(frame)

    all_ranges = pd.concat(out, ignore_index=True)
    primary = all_ranges.loc[all_ranges["spec_id"].eq(PRIMARY_SPEC_ID)].reset_index(drop=True)
    return all_ranges, primary


def build_global_design(nhts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    # Stable PSU order.
    psu_table = (
        nhts[["HOUSEID", "STRATUMID"]]
        .drop_duplicates()
        .sort_values(["STRATUMID", "HOUSEID"], kind="mergesort")
        .reset_index(drop=True)
    )
    psu_ids = psu_table["HOUSEID"].to_numpy()
    strata = psu_table["STRATUMID"].to_numpy()
    psu_index = {int(psu): i for i, psu in enumerate(psu_ids)}
    return psu_ids, strata, psu_index


def influence_variance(influence: np.ndarray, strata: np.ndarray) -> tuple[np.ndarray, int]:
    # influence shape: n_psu x n_estimates
    var = np.zeros(influence.shape[1], dtype=float)
    singleton = 0
    for h in pd.unique(strata):
        idx = np.flatnonzero(strata == h)
        nh = len(idx)
        if nh <= 1:
            singleton += 1
            continue
        x = influence[idx, :]
        centered = x - x.mean(axis=0, keepdims=True)
        var += (nh / (nh - 1.0)) * np.square(centered).sum(axis=0)
    return var, singleton


def domain_curve(
    nhts: pd.DataFrame,
    mask: np.ndarray,
    ranges: np.ndarray,
    fresh_range: float,
    global_psu_ids: np.ndarray,
    global_strata: np.ndarray,
    psu_index: dict[int, int],
) -> dict[str, Any]:
    sub = nhts.loc[mask, ["HOUSEID", "daily_distance_km", "WTHHFIN"]].copy()
    if sub.empty:
        raise RuntimeError("Empty survey domain.")

    m = len(ranges)
    n_psu = len(global_psu_ids)
    A = np.zeros((n_psu, m + 1), dtype=float)
    B = np.zeros(n_psu, dtype=float)

    all_thresholds = np.concatenate([ranges.astype(float), np.array([float(fresh_range)])])

    for psu, g in sub.groupby("HOUSEID", sort=False):
        row = psu_index[int(psu)]
        dist = g["daily_distance_km"].to_numpy(float)
        wt = g["WTHHFIN"].to_numpy(float)
        order = np.argsort(dist, kind="mergesort")
        dist = dist[order]
        wt = wt[order]
        cumw = np.cumsum(wt)
        pos = np.searchsorted(dist, all_thresholds, side="right") - 1
        A[row, :] = np.where(pos >= 0, cumw[np.maximum(pos, 0)], 0.0)
        B[row] = wt.sum()

    W = float(B.sum())
    if not W > 0:
        raise RuntimeError("Domain has nonpositive total weight.")

    p_all = A.sum(axis=0) / W
    influence_all = (A - B[:, None] * p_all[None, :]) / W

    p = p_all[:-1]
    fresh_p = float(p_all[-1])
    infl = influence_all[:, :-1]
    fresh_infl = influence_all[:, -1]

    var_p, singleton = influence_variance(infl, global_strata)
    se_p = np.sqrt(np.maximum(var_p, 0.0))

    loss = fresh_p - p
    loss_infl = fresh_infl[:, None] - infl
    var_loss, singleton_loss = influence_variance(loss_infl, global_strata)
    se_loss = np.sqrt(np.maximum(var_loss, 0.0))

    weights = sub["WTHHFIN"].to_numpy(float)
    n_raw = int(len(sub))
    n_eff = float((weights.sum() ** 2) / np.square(weights).sum())

    return {
        "serviceability": p,
        "serviceability_se": se_p,
        "fresh_serviceability": fresh_p,
        "loss": loss,
        "loss_se": se_loss,
        "loss_influence": loss_infl,
        "n_raw": n_raw,
        "n_eff": n_eff,
        "singleton_strata": max(singleton, singleton_loss),
        "weight_sum": W,
    }


def ci_bounds(est: np.ndarray, se: np.ndarray, lower_clip: float, upper_clip: float) -> tuple[np.ndarray, np.ndarray]:
    lo = np.maximum(lower_clip, est - 1.96 * se)
    hi = np.minimum(upper_clip, est + 1.96 * se)
    return lo, hi


def build_primary_serviceability(
    nhts: pd.DataFrame,
    primary_ranges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranges = primary_ranges["technical_range_km"].to_numpy(float)
    fresh_range = float(primary_ranges["fresh_reference_range_km"].iloc[0])

    global_psu_ids, global_strata, psu_index = build_global_design(nhts)
    overall_mask = np.ones(len(nhts), dtype=bool)
    pop = domain_curve(
        nhts, overall_mask, ranges, fresh_range,
        global_psu_ids, global_strata, psu_index,
    )
    pop_loss_infl = pop["loss_influence"]

    records: list[pd.DataFrame] = []
    supports: list[dict[str, Any]] = []

    state_cols = primary_ranges[
        ["state_id", "cell_key", "capacity_retention", "relative_resistance", "technical_range_km"]
    ].reset_index(drop=True)

    for family, level, col, value in GROUP_SPECS:
        if col is None:
            mask = overall_mask
            curve = pop
        else:
            mask = nhts[col].astype("string").eq(value).fillna(False).to_numpy(bool)
            curve = domain_curve(
                nhts, mask, ranges, fresh_range,
                global_psu_ids, global_strata, psu_index,
            )

        support_pass = bool(curve["n_raw"] >= 30 and curve["n_eff"] >= 30.0)

        s = curve["serviceability"]
        se_s = curve["serviceability_se"]
        l = curve["loss"]
        se_l = curve["loss_se"]

        if col is None:
            c = np.zeros_like(l)
            se_c = np.zeros_like(l)
        else:
            c = l - pop["loss"]
            c_infl = curve["loss_influence"] - pop_loss_infl
            var_c, singleton_c = influence_variance(c_infl, global_strata)
            se_c = np.sqrt(np.maximum(var_c, 0.0))
            curve["singleton_strata"] = max(curve["singleton_strata"], singleton_c)

        s_lo, s_hi = ci_bounds(s, se_s, 0.0, 1.0)
        l_lo, l_hi = ci_bounds(l, se_l, 0.0, 1.0)
        c_lo, c_hi = ci_bounds(c, se_c, -1.0, 1.0)

        out = state_cols.copy()
        out["group_family"] = family
        out["group_level"] = level
        out["fresh_reference_range_km"] = fresh_range
        out["fresh_serviceability"] = float(curve["fresh_serviceability"])
        out["serviceability"] = s
        out["serviceability_se"] = se_s
        out["serviceability_ci_low"] = s_lo
        out["serviceability_ci_high"] = s_hi
        out["degradation_loss"] = l
        out["degradation_loss_se"] = se_l
        out["degradation_loss_ci_low"] = l_lo
        out["degradation_loss_ci_high"] = l_hi
        out["concealment_contrast"] = c
        out["concealment_se"] = se_c
        out["concealment_ci_low"] = c_lo
        out["concealment_ci_high"] = c_hi
        out["support_pass"] = support_pass
        out["concealment_ci_width"] = c_hi - c_lo
        out["low_precision_concealment"] = (c_hi - c_lo) > 0.30
        out["headline_eligible_concealment"] = (
            support_pass
            & ((c_hi - c_lo) <= 0.30)
            & (family != "overall")
        )
        out["concealment_ci_excludes_zero"] = (c_lo > 0) | (c_hi < 0)
        records.append(out)

        supports.append(
            {
                "group_family": family,
                "group_level": level,
                "n_raw": curve["n_raw"],
                "n_eff_kish": curve["n_eff"],
                "weight_sum": curve["weight_sum"],
                "singleton_strata": curve["singleton_strata"],
                "support_pass": support_pass,
                "fresh_serviceability": curve["fresh_serviceability"],
            }
        )

    result = pd.concat(records, ignore_index=True)
    support = pd.DataFrame(supports)
    return result, support


def weighted_cdf_point(
    distance: np.ndarray,
    weight: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    order = np.argsort(distance, kind="mergesort")
    d = distance[order]
    w = weight[order]
    cumw = np.cumsum(w)
    pos = np.searchsorted(d, thresholds, side="right") - 1
    served = np.where(pos >= 0, cumw[np.maximum(pos, 0)], 0.0)
    return served / float(w.sum())


def build_sensitivity_serviceability(
    nhts: pd.DataFrame,
    all_ranges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[pd.DataFrame] = []

    for spec_id, sr in all_ranges.groupby("spec_id", sort=False):
        sr = sr.reset_index(drop=True)
        ranges = sr["technical_range_km"].to_numpy(float)
        fresh_range = float(sr["fresh_reference_range_km"].iloc[0])

        overall = nhts
        pop_s = weighted_cdf_point(
            overall["daily_distance_km"].to_numpy(float),
            overall["WTHHFIN"].to_numpy(float),
            ranges,
        )
        pop_fresh = float(weighted_cdf_point(
            overall["daily_distance_km"].to_numpy(float),
            overall["WTHHFIN"].to_numpy(float),
            np.array([fresh_range]),
        )[0])
        pop_loss = pop_fresh - pop_s

        state_cols = sr[
            ["state_id", "cell_key", "capacity_retention", "relative_resistance", "technical_range_km"]
        ].copy()

        for family, level, col, value in GROUP_SPECS:
            if col is None:
                sub = overall
                s = pop_s
                fresh_s = pop_fresh
                loss = pop_loss
                c = np.zeros_like(loss)
            else:
                sub = nhts.loc[nhts[col].astype("string").eq(value).fillna(False)]
                if sub.empty:
                    continue
                s = weighted_cdf_point(
                    sub["daily_distance_km"].to_numpy(float),
                    sub["WTHHFIN"].to_numpy(float),
                    ranges,
                )
                fresh_s = float(weighted_cdf_point(
                    sub["daily_distance_km"].to_numpy(float),
                    sub["WTHHFIN"].to_numpy(float),
                    np.array([fresh_range]),
                )[0])
                loss = fresh_s - s
                c = loss - pop_loss

            out = state_cols.copy()
            out["spec_id"] = spec_id
            out["group_family"] = family
            out["group_level"] = level
            out["fresh_reference_range_km"] = fresh_range
            out["fresh_serviceability"] = fresh_s
            out["serviceability"] = s
            out["degradation_loss"] = loss
            out["concealment_contrast"] = c
            records.append(out)

    full = pd.concat(records, ignore_index=True)

    summary = (
        full.groupby(["spec_id", "group_family", "group_level"], as_index=False)
        .agg(
            fresh_serviceability=("fresh_serviceability", "first"),
            minimum_serviceability=("serviceability", "min"),
            maximum_degradation_loss=("degradation_loss", "max"),
            maximum_positive_concealment=("concealment_contrast", "max"),
            minimum_concealment=("concealment_contrast", "min"),
            maximum_absolute_concealment=("concealment_contrast", lambda x: float(np.max(np.abs(x)))),
            states=("state_id", "nunique"),
        )
    )
    return full, summary


def build_summary(
    config: dict[str, Any],
    baseline: pd.DataFrame,
    source_info: dict[str, Any],
    input_checks: dict[str, Any],
    calibration: dict[str, float],
    state_audit: pd.DataFrame,
    all_ranges: pd.DataFrame,
    primary_results: pd.DataFrame,
    support: pd.DataFrame,
    sensitivity_summary: pd.DataFrame,
) -> dict[str, Any]:
    primary_range = all_ranges.loc[all_ranges["spec_id"].eq(PRIMARY_SPEC_ID)]
    pop = primary_results.loc[
        primary_results["group_family"].eq("overall")
        & primary_results["group_level"].eq("all")
    ]

    subgroup = primary_results.loc[primary_results["group_family"].ne("overall")].copy()
    eligible = subgroup.loc[subgroup["headline_eligible_concealment"]].copy()

    if eligible.empty:
        max_row = None
        sig_count = 0
    else:
        max_idx = eligible["concealment_contrast"].abs().idxmax()
        row = eligible.loc[max_idx]
        max_row = {
            "state_id": row["state_id"],
            "group_family": row["group_family"],
            "group_level": row["group_level"],
            "concealment_contrast": float(row["concealment_contrast"]),
            "ci_low": float(row["concealment_ci_low"]),
            "ci_high": float(row["concealment_ci_high"]),
            "capacity_retention": float(row["capacity_retention"]),
            "relative_resistance": float(row["relative_resistance"]),
            "technical_range_km": float(row["technical_range_km"]),
        }
        sig_count = int(eligible["concealment_ci_excludes_zero"].sum())

    combined = baseline.loc[baseline["drive_cycle"].eq("COMBINED_55_45")].iloc[0]

    return {
        "analysis_status": "FINAL MAIN ANALYSIS AFTER DOCUMENTED CHANGE CONTROL",
        "locked_primary_rq": (
            "Across empirically admissible joint battery-health states, how does mobility "
            "serviceability vary across heterogeneous U.S. travel-demand strata, and under "
            "what conditions do population-average serviceability measures conceal materially "
            "different subgroup outcomes?"
        ),
        "input_integrity": input_checks,
        "fastsim": {
            "version": "3.0.6",
            "atb_source_validation": source_info,
            "nominal_pack_energy_kwh": float(config["representative_vehicle"]["nominal_pack_energy_kwh"]),
            "raw_combined_fresh_battery_side_kwh_per_km": float(combined["fresh_battery_side_kwh_per_km"]),
            "raw_combined_fresh_storage_loss_kwh_per_km": float(combined["fresh_storage_loss_kwh_per_km"]),
            "fresh_baseline_calibration": calibration,
        },
        "state_admissibility": state_audit.to_dict(orient="records"),
        "primary_specification": {
            "spec_id": PRIMARY_SPEC_ID,
            "resistance_timescale": "10 ms",
            "cell_resistance_share": 0.75,
            "usable_window_fraction": 0.90,
            "fresh_reference_range_km": float(primary_range["fresh_reference_range_km"].iloc[0]),
            "minimum_state_range_km": float(primary_range["technical_range_km"].min()),
            "maximum_state_range_km": float(primary_range["technical_range_km"].max()),
            "states": int(primary_range["state_id"].nunique()),
        },
        "population_primary": {
            "fresh_serviceability": float(pop["fresh_serviceability"].iloc[0]),
            "minimum_serviceability_across_states": float(pop["serviceability"].min()),
            "maximum_degradation_loss_across_states": float(pop["degradation_loss"].max()),
        },
        "group_support": support.to_dict(orient="records"),
        "headline_eligible_subgroup_state_estimates": int(eligible.shape[0]),
        "headline_eligible_concealment_ci_excludes_zero_count": sig_count,
        "largest_absolute_eligible_concealment": max_row,
        "sensitivity_summary": sensitivity_summary.to_dict(orient="records"),
        "interpretation_rules": [
            "No normative equity claim is authorized.",
            "No full engineering-feasibility claim is authorized.",
            "No binary practical materiality threshold is imposed.",
            "Null/boundary subgroup results are retained.",
            "1-s resistance is sensitivity only; 10-ms remains primary.",
        ],
    }


def dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def yaml_bytes(obj: Any) -> bytes:
    return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True).encode("utf-8")


def make_bundle(files: dict[str, bytes]) -> bytes:
    manifest = {
        name: {
            "sha256": sha256_bytes(data),
            "bytes": len(data),
        }
        for name, data in sorted(files.items())
    }
    files = dict(files)
    files["analysis_manifest.json"] = json_bytes(manifest)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="EV_Article_02 locked main serviceability analysis.")
    parser.add_argument("--bundle", action="store_true", help="Emit a ZIP bundle to stdout.")
    args = parser.parse_args()

    if not args.bundle:
        raise SystemExit("Use --bundle and redirect stdout to a .zip file.")

    eprint("[1/7] Loading frozen inputs...")
    nhts = pd.read_csv(NHTS_PATH, low_memory=False)
    battery = pd.read_csv(BATTERY_PATH, low_memory=False)
    input_checks = validate_inputs(nhts, battery)

    eprint("[2/8] Applying pre-existing validated primary state envelope...")
    battery_primary, state_audit = apply_validated_state_envelope(battery)

    eprint("[3/8] Running FASTSim baseline + 300-mile plausibility calibration...")
    config, baseline, source_info, p13_config_sha, calibration = load_fastsim_baseline()

    eprint("[4/8] Translating validated battery states to calibrated range...")
    all_ranges, primary_ranges = build_state_table(
        battery_primary, config, baseline, calibration
    )

    eprint("[5/8] Computing primary survey-weighted serviceability + Taylor CIs...")
    primary_results, support = build_primary_serviceability(nhts, primary_ranges)

    eprint("[6/8] Computing prespecified sensitivity point estimates...")
    sensitivity, sensitivity_summary = build_sensitivity_serviceability(nhts, all_ranges)

    eprint("[7/8] Building summary and provenance...")
    summary = build_summary(
        config, baseline, source_info, input_checks,
        calibration, state_audit,
        all_ranges, primary_results, support, sensitivity_summary,
    )

    provenance = {
        "project": "EV_Article_02",
        "analysis_stage": "main_state_conditioned_mobility_serviceability",
        "scientific_design_source": "docs/IMPLEMENTATION_SPEC.md",
        "manuscript_gate_source": "docs/MANUSCRIPT_PUBLICATION_GATES.md",
        "inputs": {
            "nhts_vehicle_day_csv": {
                "path": str(NHTS_PATH),
                "sha256": sha256_file(NHTS_PATH),
            },
            "luh_v2_joint_states_csv": {
                "path": str(BATTERY_PATH),
                "sha256": sha256_file(BATTERY_PATH),
                "source_doi": "10.35097/1969",
            },
            "validated_p13_pipeline": {
                "path": str(OLD_P13_PATH),
                "sha256": sha256_file(OLD_P13_PATH),
            },
            "validated_p13_config": {
                "path": str(OLD_P13_CONFIG),
                "sha256": p13_config_sha,
            },
        },
        "change_control": {
            "trigger_1": "Raw synthesized FASTSim baseline implied 747.2249 km fresh range at the locked 0.90 usable window, inconsistent with the locked 300-mile ATB archetype.",
            "revision_1": "Anchor fresh battery-side intensity to the locked 300-mile archetype at the pre-specified 0.90 usable window; scale FASTSim fresh storage-loss intensity by the same factor to preserve its fractional loss decomposition.",
            "trigger_2": "Initial implementation passed all raw V2 joint states into the headline analysis, including states outside the pre-existing validated primary physical envelope.",
            "revision_2": "Use the pre-existing validated reference envelope (capacity retention 0.8254-1.0000 and R10/R10_0 1.0000-1.1238) for headline states; use the same matched rows for the 1-s sensitivity.",
            "rq_changed": False,
            "groups_changed": False,
            "survey_design_changed": False,
            "outcome_changed": False,
        },
        "state_admissibility": {
            "rule": "pre-existing validated reference envelope",
            "capacity_retention": [VALIDATED_CAPACITY_RETENTION_MIN, VALIDATED_CAPACITY_RETENTION_MAX],
            "r10_rel": [VALIDATED_R10_REL_MIN, VALIDATED_R10_REL_MAX],
        },
        "fresh_baseline_calibration": calibration,
        "primary_physics": {
            "fastsim_version": "3.0.6",
            "drive_cycle_combination": "UDDS/HWFET 55/45",
            "resistance_translation": (
                "calibrated FASTSim storage-loss intensity * cell resistance share "
                "* max(relative resistance - 1, 0)"
            ),
            "capacity_translation": (
                "nominal pack energy * usable-window fraction * reconstructed same-cell capacity retention"
            ),
            "primary_resistance": "R10/R10_0 at 10 ms",
            "alternative_resistance": "R1s/R1s_0 at 1 s",
            "primary_cell_resistance_share": 0.75,
            "primary_usable_window_fraction": 0.90,
            "direct_resistance_to_energy_proportionality": "FORBIDDEN",
            "degradation_trajectory": "NONE",
            "calendar_time_assignment": "NONE",
        },
        "survey": {
            "unit": "unique active HOUSEID x VEHID observed travel day",
            "weight": "WTHHFIN",
            "strata": "STRATUMID",
            "psu": "HOUSEID",
            "variance": "Taylor linearization with PSU centering within strata",
            "effective_n": "Kish weight-only diagnostic",
            "support_gate": "n_raw >= 30 and n_eff >= 30",
            "low_precision_gate": "concealment 95% CI width > 0.30",
        },
        "sensitivity_specifications": sorted(all_ranges["spec_id"].unique().tolist()),
        "hard_boundaries": [
            "range/energy serviceability only",
            "no aged-state power feasibility",
            "no causal or normative equity claim",
            "no post-result subgroup redefinition",
            "no post-result practical threshold",
        ],
    }

    files = {
        "vehicle_fastsim_baseline_raw.csv": dataframe_csv_bytes(baseline),
        "fastsim_baseline_calibration.json": json_bytes(calibration),
        "state_admissibility_audit.csv": dataframe_csv_bytes(state_audit),
        "state_range_all_specs.csv": dataframe_csv_bytes(all_ranges),
        "primary_serviceability_with_ci.csv": dataframe_csv_bytes(primary_results),
        "group_support.csv": dataframe_csv_bytes(support),
        "sensitivity_serviceability_point_estimates.csv": dataframe_csv_bytes(sensitivity),
        "sensitivity_summary.csv": dataframe_csv_bytes(sensitivity_summary),
        "summary.json": json_bytes(summary),
        "analysis_provenance.yaml": yaml_bytes(provenance),
    }

    eprint("[8/8] Emitting final result bundle...")
    bundle = make_bundle(files)
    sys.stdout.buffer.write(bundle)
    sys.stdout.buffer.flush()

    eprint("FINAL MAIN ANALYSIS: PASS")
    eprint(f"raw_battery_states={len(battery)}")
    eprint(f"primary_admissible_states={primary_ranges['state_id'].nunique()}")
    eprint(f"vehicle_days={len(nhts)}")
    eprint(f"bundle_bytes={len(bundle)}")
    eprint("Next: extract bundle, freeze results, then generate publication figures to project + Desktop PNG folders.")


if __name__ == "__main__":
    main()
