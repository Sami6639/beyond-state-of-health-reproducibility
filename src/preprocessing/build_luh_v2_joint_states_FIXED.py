from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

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


def default_dataset_root() -> Path:
    return (
        Path.home()
        / "Desktop"
        / "Projelerim"
        / "EV_Article_02"
        / "data"
        / "raw"
        / "SRC_LUH_2024_V2"
        / "extracted"
        / "10.35097-1969"
        / "data"
        / "dataset"
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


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
        out[CONDITION_FIELDS]
        .astype("string")
        .fillna("<NA>")
        .agg("|".join, axis=1)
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

    baseline_capacity = eligible.groupby("cell_key", sort=False)["cap_aged_est_Ah"].first()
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
    eligible["measured_capacity_ah"] = eligible["cap_aged_est_Ah"]
    eligible["measured_energy_wh"] = -eligible["delta_e_dischg_Wh"]

    return eligible


def build_resistance(dataset_root: Path) -> pd.DataFrame:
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

    return eligible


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
            "measured_capacity_ah",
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
        "measured_capacity_ah",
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


def build(dataset_root: Path) -> pd.DataFrame:
    required = ["cell_eocv2.zip", "cell_plsv2.zip"]
    for name in required:
        if not (dataset_root / name).exists():
            raise FileNotFoundError(dataset_root / name)

    capacity = build_capacity(dataset_root)
    resistance = build_resistance(dataset_root)
    return attach_capacity_context(resistance, capacity)


def integrity_from_frame(joint: pd.DataFrame) -> dict:
    baseline_mask = joint["timestamp_s"].eq(joint["baseline_resistance_timestamp_s"])
    baseline_r10 = joint.loc[baseline_mask, "r10_rel"].to_numpy(float)
    baseline_r1s = joint.loc[baseline_mask, "r1s_rel"].to_numpy(float)

    return {
        "rows": int(len(joint)),
        "unique_cells": int(joint["cell_key"].nunique()),
        "unique_conditions": int(joint["condition_id"].nunique()),
        "duplicate_state_rows": int(
            joint.duplicated(["cell_key", "timestamp_s", "sd_block_id"]).sum()
        ),
        "missing_capacity_retention": int(
            joint["reconstructed_capacity_retention"].isna().sum()
        ),
        "missing_r10_rel": int(joint["r10_rel"].isna().sum()),
        "missing_r1s_rel": int(joint["r1s_rel"].isna().sum()),
        "bad_r10_baseline": int(
            0 if len(baseline_r10) == 0
            else (~np.isclose(baseline_r10, 1.0, atol=1e-12, rtol=0.0)).sum()
        ),
        "bad_r1s_baseline": int(
            0 if len(baseline_r1s) == 0
            else (~np.isclose(baseline_r1s, 1.0, atol=1e-12, rtol=0.0)).sum()
        ),
        "soc_values": sorted(
            pd.to_numeric(joint["soc_nom"], errors="coerce").dropna().unique().tolist()
        ),
        "temperature_min_c": float(joint["t_avg_degC"].min()),
        "temperature_max_c": float(joint["t_avg_degC"].max()),
        "capacity_retention_min": float(joint["reconstructed_capacity_retention"].min()),
        "capacity_retention_max": float(joint["reconstructed_capacity_retention"].max()),
        "r10_rel_min": float(joint["r10_rel"].min()),
        "r10_rel_max": float(joint["r10_rel"].max()),
        "r1s_rel_min": float(joint["r1s_rel"].min()),
        "r1s_rel_max": float(joint["r1s_rel"].max()),
    }


def metadata_payload(dataset_root: Path, persisted_csv: Path) -> dict:
    frame = pd.read_csv(persisted_csv, low_memory=False)
    payload = {
        "source_dataset": "Luh & Blank V2 result data",
        "source_doi": SOURCE_DOI,
        "scientific_role": (
            "primary empirically admissible joint capacity-resistance current-state layer"
        ),
        "source_files": {
            "cell_eocv2.zip": sha256_file(dataset_root / "cell_eocv2.zip"),
            "cell_plsv2.zip": sha256_file(dataset_root / "cell_plsv2.zip"),
        },
        "primary_resistance_timescale": "10 ms",
        "alternative_resistance_timescale": "1 s",
        "reporting_soc_percent": REPORTING_SOC_PERCENT,
        "reference_temperature_c": REFERENCE_TEMPERATURE_C,
        "temperature_tolerance_c": TEMPERATURE_TOLERANCE_C,
        "capacity_rule": {
            "cyc_condition": 2,
            "cyc_charged": 0,
            "same_cell_baseline": "earliest eligible capacity check-up",
        },
        "resistance_rule": {
            "is_rt": 1,
            "soc_nom": REPORTING_SOC_PERCENT,
            "temperature_window_c": [24.5, 25.5],
            "accepted_source_resistance_mohm": [R_MIN_MOHM, R_MAX_MOHM],
            "same_cell_same_soc_baseline": "earliest eligible pulse block",
            "timescales_never_pooled": True,
        },
        "capacity_context_rule": "nearest preceding same-cell capacity check-up",
        "no_degradation_trajectory": True,
        "no_extrapolation": True,
        "output_file": str(persisted_csv),
        "output_sha256": sha256_file(persisted_csv),
        "output_rows": int(len(frame)),
        "output_columns": list(frame.columns),
        "integrity": integrity_from_frame(frame),
        "notes": [
            "cfg.zip is deliberately not used because V2 configuration CSV members are schema-heterogeneous; all required conditioning fields are carried directly by the capacity and pulse-resistance result files.",
            "Source-defined SOH percent and reconstructed same-cell capacity retention are retained separately.",
            "R10/R10_0 is primary; R1s/R1s_0 is the prespecified alternative.",
            "No vehicle-energy, serviceability, carbon, or replacement result is computed here.",
        ],
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the locked Luh V2 joint capacity-resistance state layer."
    )
    parser.add_argument("--mode", choices=["data", "metadata", "check"], required=True)
    parser.add_argument("--dataset-root", type=Path, default=default_dataset_root())
    parser.add_argument("--data-path", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "data":
        joint = build(args.dataset_root)
        joint.to_csv(sys.stdout, index=False, lineterminator="\n")
        return

    if args.data_path is None:
        raise RuntimeError("--data-path is required for metadata/check mode.")
    if not args.data_path.exists():
        raise FileNotFoundError(args.data_path)

    if args.mode == "check":
        frame = pd.read_csv(args.data_path, low_memory=False)
        print(json.dumps(integrity_from_frame(frame), indent=2, sort_keys=True))
        return

    payload = metadata_payload(args.dataset_root, args.data_path)
    yaml.safe_dump(payload, sys.stdout, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
