from __future__ import annotations


import re

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_DOI = "10.35097/1969"
REFERENCE_TEMPERATURE_C = 25.0
TEMPERATURE_TOLERANCE_C = 0.5
REPORTING_SOC_PERCENT = 50
R_MIN_MOHM = 1.0
R_MAX_MOHM = 1000.0

CAPACITY_COLUMNS = [
    "timestamp_s",
    "sd_block_id",
    "cyc_condition",
    "cyc_charged",
    "age_type",
    "age_temp",
    "age_soc",
    "age_chg_rate",
    "age_dischg_rate",
    "age_profile",
    "cap_aged_est_Ah",
    "soh_cap",
    "delta_e_dischg_Wh",
    "delta_q_dischg_Ah",
    "num_cycles_op",
    "num_cycles_checkup",
    "total_q_chg_sum_Ah",
    "total_q_dischg_sum_Ah",
]

RESISTANCE_COLUMNS = [
    "timestamp_s",
    "sd_block_id",
    "cyc_charged",
    "is_rt",
    "soc_nom",
    "age_type",
    "age_temp",
    "age_soc",
    "age_chg_rate",
    "age_dischg_rate",
    "age_profile",
    "t_avg_degC",
    "r_ref_10ms_mOhm",
    "r_ref_1s_mOhm",
]

CONDITION_FIELDS = [
    "age_type",
    "age_temp",
    "age_soc",
    "age_chg_rate",
    "age_dischg_rate",
    "age_profile",
]


def cell_key_from_name(name: str) -> str:
    base = Path(name).name
    return re.sub(r"^(?:cell_(?:eocv2|plsv2)_)?|\.csv$", "", base)


def read_zip_csv(zip_path: Path, columns: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(n for n in archive.namelist() if n.lower().endswith(".csv"))
        if not members:
            raise RuntimeError(f"No CSV members in {zip_path.name}")
        for name in members:
            # V2 result files are semicolon-delimited. Empty files are allowed.
            frame = pd.read_csv(
                archive.open(name),
                sep=";",
                usecols=columns,
                low_memory=False,
            )
            if frame.empty:
                continue
            frame["source_filename"] = Path(name).name
            frames.append(frame)

    if not frames:
        raise RuntimeError(f"No non-empty CSV data in {zip_path.name}")
    return pd.concat(frames, ignore_index=True)


def add_condition_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    signature = (
        out[CONDITION_FIELDS].astype("string").fillna("<NA>").agg("|".join, axis=1)
    )
    levels = {value: i + 1 for i, value in enumerate(sorted(signature.unique()))}
    out["condition_signature"] = signature
    out["condition_id"] = signature.map(levels).astype("int64")
    return out


def build_capacity(dataset_root: Path) -> pd.DataFrame:
    raw = read_zip_csv(dataset_root / "cell_eocv2.zip", CAPACITY_COLUMNS)

    numeric_cols = [
        "timestamp_s",
        "sd_block_id",
        "cyc_condition",
        "cyc_charged",
        "cap_aged_est_Ah",
        "soh_cap",
        "delta_e_dischg_Wh",
        "num_cycles_op",
        "num_cycles_checkup",
        "total_q_chg_sum_Ah",
        "total_q_dischg_sum_Ah",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    eligible = raw.loc[
        raw["cyc_condition"].eq(2)
        & raw["cyc_charged"].eq(0)
        & np.isfinite(raw["cap_aged_est_Ah"])
        & np.isfinite(raw["soh_cap"])
    ].copy()

    eligible["cell_key"] = eligible["source_filename"].map(cell_key_from_name)
    eligible = add_condition_id(eligible)
    eligible = eligible.sort_values(
        ["cell_key", "timestamp_s", "sd_block_id"], kind="mergesort"
    ).reset_index(drop=True)

    if eligible.duplicated(["cell_key", "num_cycles_checkup"]).any():
        raise RuntimeError("Capacity check-up grain is not unique.")

    baseline_capacity = eligible.groupby("cell_key", sort=False)[
        "cap_aged_est_Ah"
    ].first()
    baseline_time = eligible.groupby("cell_key", sort=False)["timestamp_s"].first()

    eligible["capacity_baseline_ah"] = eligible["cell_key"].map(baseline_capacity)
    eligible["reconstructed_capacity_retention"] = (
        eligible["cap_aged_est_Ah"] / eligible["capacity_baseline_ah"]
    )
    eligible["baseline_capacity_timestamp_s"] = eligible["cell_key"].map(baseline_time)
    eligible["capacity_elapsed_days"] = (
        eligible["timestamp_s"] - eligible["baseline_capacity_timestamp_s"]
    ) / 86400.0

    eligible["source_capacity_soh_percent"] = eligible["soh_cap"]
    eligible["fitted_capacity_ah"] = eligible["cap_aged_est_Ah"]
    eligible["measured_energy_wh"] = -eligible["delta_e_dischg_Wh"]

    return eligible


def build_resistance(dataset_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = read_zip_csv(dataset_root / "cell_plsv2.zip", RESISTANCE_COLUMNS)

    numeric_cols = [
        "timestamp_s",
        "sd_block_id",
        "cyc_charged",
        "is_rt",
        "soc_nom",
        "t_avg_degC",
        "r_ref_10ms_mOhm",
        "r_ref_1s_mOhm",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    static = [c for c in RESISTANCE_COLUMNS if c != "timestamp_s"]
    grain = ["source_filename", "sd_block_id"]

    nonconstant = raw.groupby(grain, sort=False)[static].nunique(dropna=False).gt(1)
    if nonconstant.any(axis=None):
        bad = int(nonconstant.any(axis=1).sum())
        raise RuntimeError(f"{bad} pulse blocks have nonconstant state fields.")

    first = raw.groupby(grain, as_index=False, sort=False).agg(
        timestamp_s=("timestamp_s", "min"),
        **{column: (column, "first") for column in static},
        waveform_rows=("timestamp_s", "size"),
    )

    if not first["waveform_rows"].eq(61).all():
        bad = int((~first["waveform_rows"].eq(61)).sum())
        raise RuntimeError(f"Unexpected pulse waveform length in {bad} blocks.")

    eligible = first.loc[
        first["is_rt"].eq(1)
        & first["t_avg_degC"].between(
            REFERENCE_TEMPERATURE_C - TEMPERATURE_TOLERANCE_C,
            REFERENCE_TEMPERATURE_C + TEMPERATURE_TOLERANCE_C,
        )
        & first["soc_nom"].eq(REPORTING_SOC_PERCENT)
        & first["r_ref_10ms_mOhm"].between(R_MIN_MOHM, R_MAX_MOHM)
        & first["r_ref_1s_mOhm"].between(R_MIN_MOHM, R_MAX_MOHM)
    ].copy()

    eligible["cell_key"] = eligible["source_filename"].map(cell_key_from_name)
    eligible = add_condition_id(eligible)
    eligible = eligible.sort_values(
        ["cell_key", "soc_nom", "timestamp_s", "sd_block_id"], kind="mergesort"
    ).reset_index(drop=True)

    keys = ["cell_key", "soc_nom"]
    baseline = eligible.drop_duplicates(keys, keep="first")[
        keys + ["timestamp_s", "r_ref_10ms_mOhm", "r_ref_1s_mOhm"]
    ].rename(
        columns={
            "timestamp_s": "baseline_resistance_timestamp_s",
            "r_ref_10ms_mOhm": "baseline_r10_mohm",
            "r_ref_1s_mOhm": "baseline_r1s_mohm",
        }
    )

    expected = eligible["cell_key"].nunique()
    if len(baseline) != expected:
        raise RuntimeError(
            f"Incomplete 50% SOC resistance baseline: {len(baseline)} != {expected}"
        )

    eligible = eligible.merge(baseline, on=keys, how="left", validate="many_to_one")
    eligible["r10_rel"] = eligible["r_ref_10ms_mOhm"] / eligible["baseline_r10_mohm"]
    eligible["r1s_rel"] = eligible["r_ref_1s_mOhm"] / eligible["baseline_r1s_mohm"]
    eligible["resistance_10ms_ohm"] = eligible["r_ref_10ms_mOhm"] / 1000.0
    eligible["resistance_1s_ohm"] = eligible["r_ref_1s_mOhm"] / 1000.0
    eligible["resistance_elapsed_days"] = (
        eligible["timestamp_s"] - eligible["baseline_resistance_timestamp_s"]
    ) / 86400.0

    first["cell_key"] = first["source_filename"].map(cell_key_from_name)
    return eligible, first


def attach_capacity_context(
    resistance: pd.DataFrame,
    capacity: pd.DataFrame,
) -> pd.DataFrame:
    right = capacity[
        [
            "cell_key",
            "timestamp_s",
            "source_capacity_soh_percent",
            "reconstructed_capacity_retention",
            "fitted_capacity_ah",
            "capacity_baseline_ah",
            "measured_energy_wh",
            "num_cycles_op",
            "num_cycles_checkup",
            "total_q_chg_sum_Ah",
            "total_q_dischg_sum_Ah",
        ]
    ].rename(columns={"timestamp_s": "capacity_context_timestamp_s"})

    pieces: list[pd.DataFrame] = []
    for cell_key, left_cell in resistance.groupby("cell_key", sort=True):
        right_cell = right.loc[right["cell_key"].eq(cell_key)].sort_values(
            "capacity_context_timestamp_s"
        )
        if right_cell.empty:
            continue

        merged = pd.merge_asof(
            left_cell.sort_values("timestamp_s"),
            right_cell.drop(columns="cell_key"),
            left_on="timestamp_s",
            right_on="capacity_context_timestamp_s",
            direction="backward",
        )
        pieces.append(merged)

    if not pieces:
        raise RuntimeError("No joint capacity-resistance states were created.")

    joint = pd.concat(pieces, ignore_index=True)
    joint = joint.loc[joint["reconstructed_capacity_retention"].notna()].copy()

    joint["capacity_context_lag_days"] = (
        joint["timestamp_s"] - joint["capacity_context_timestamp_s"]
    ) / 86400.0

    keep = [
        "cell_key",
        "condition_id",
        "condition_signature",
        "timestamp_s",
        "sd_block_id",
        "age_type",
        "age_temp",
        "age_soc",
        "age_chg_rate",
        "age_dischg_rate",
        "age_profile",
        "soc_nom",
        "t_avg_degC",
        "source_capacity_soh_percent",
        "reconstructed_capacity_retention",
        "fitted_capacity_ah",
        "capacity_baseline_ah",
        "measured_energy_wh",
        "capacity_context_timestamp_s",
        "capacity_context_lag_days",
        "r_ref_10ms_mOhm",
        "r_ref_1s_mOhm",
        "baseline_r10_mohm",
        "baseline_r1s_mohm",
        "r10_rel",
        "r1s_rel",
        "resistance_10ms_ohm",
        "resistance_1s_ohm",
        "baseline_resistance_timestamp_s",
        "resistance_elapsed_days",
        "num_cycles_op",
        "num_cycles_checkup",
        "total_q_chg_sum_Ah",
        "total_q_dischg_sum_Ah",
    ]

    joint = joint.reindex(columns=keep)
    joint = joint.sort_values(
        ["cell_key", "timestamp_s", "sd_block_id"], kind="mergesort"
    ).reset_index(drop=True)

    return joint
