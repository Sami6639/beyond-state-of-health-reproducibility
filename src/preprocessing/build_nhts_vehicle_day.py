from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import yaml

MILES_TO_KM = 1.609344
VALID_POV_MODES = {1, 2, 3, 4, 6, 7}

TRIP_FILE = "tripv2pub.csv"
VEHICLE_FILE = "vehv2pub.csv"

TRIP_COLS = [
    "HOUSEID",
    "VEHID",
    "VMT_MILE",
    "DRVR_FLG",
    "TRPTRANS",
]

VEHICLE_COLS = [
    "HOUSEID",
    "VEHID",
    "WTHHFIN",
    "STRATUMID",
    "URBRUR",
    "HHVEHCNT",
    "DRVRCNT",
    "LIF_CYC",
    "HHFAMINC",
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_csv_from_zip(zf: zipfile.ZipFile, member: str, usecols: list[str]) -> pd.DataFrame:
    names = set(pd.read_csv(zf.open(member), nrows=0).columns)
    missing = [c for c in usecols if c not in names]
    if missing:
        raise RuntimeError(f"{member}: required columns missing: {missing}")
    return pd.read_csv(zf.open(member), usecols=usecols, low_memory=False)


def build_vehicle_day(source_zip: Path) -> tuple[pd.DataFrame, dict]:
    if not source_zip.exists():
        raise FileNotFoundError(source_zip)

    with zipfile.ZipFile(source_zip) as zf:
        members = set(zf.namelist())
        for required in (TRIP_FILE, VEHICLE_FILE):
            if required not in members:
                raise RuntimeError(f"ZIP member missing: {required}")

        trips = read_csv_from_zip(zf, TRIP_FILE, TRIP_COLS)
        vehicles = read_csv_from_zip(zf, VEHICLE_FILE, VEHICLE_COLS)

    trips = numeric(trips, TRIP_COLS)
    vehicles = numeric(vehicles, VEHICLE_COLS)

    raw_trip_rows = len(trips)
    raw_vehicle_rows = len(vehicles)

    # Locked personally-driven travel definition:
    # household member is driver, valid privately operated vehicle mode,
    # and VMT_MILE is a valid non-negative derived value.
    valid_trip = (
        trips["HOUSEID"].notna()
        & trips["VEHID"].notna()
        & (trips["HOUSEID"] > 0)
        & (trips["VEHID"] > 0)
        & (trips["DRVR_FLG"] == 1)
        & trips["TRPTRANS"].isin(VALID_POV_MODES)
        & trips["VMT_MILE"].notna()
        & (trips["VMT_MILE"] >= 0)
    )
    t = trips.loc[valid_trip].copy()

    if t.empty:
        raise RuntimeError("No valid personally-driven household-vehicle trips remain.")

    # One row per observed active household vehicle on the survey day.
    day = (
        t.groupby(["HOUSEID", "VEHID"], as_index=False, sort=True)
        .agg(
            daily_vmt_miles=("VMT_MILE", "sum"),
            valid_trip_count=("VMT_MILE", "size"),
        )
    )
    day["daily_distance_km"] = day["daily_vmt_miles"] * MILES_TO_KM

    # Vehicle file must be unique at HOUSEID x VEHID.
    key_dups = vehicles.duplicated(["HOUSEID", "VEHID"], keep=False)
    if key_dups.any():
        examples = (
            vehicles.loc[key_dups, ["HOUSEID", "VEHID"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise RuntimeError(f"vehv2pub is not unique on HOUSEID x VEHID. Examples: {examples}")

    v = vehicles[
        vehicles["HOUSEID"].notna()
        & vehicles["VEHID"].notna()
        & (vehicles["HOUSEID"] > 0)
        & (vehicles["VEHID"] > 0)
    ].copy()

    merged = day.merge(
        v,
        on=["HOUSEID", "VEHID"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        raise RuntimeError(
            f"{unmatched} aggregated household vehicles did not match vehv2pub. STOP."
        )
    merged = merged.drop(columns="_merge")

    # The final estimand is vehicle-level; WTHHFIN is attached once per unique vehicle-day.
    if merged["WTHHFIN"].isna().any() or (merged["WTHHFIN"] <= 0).any():
        bad = int((merged["WTHHFIN"].isna() | (merged["WTHHFIN"] <= 0)).sum())
        raise RuntimeError(f"{bad} analytical vehicle-days have invalid WTHHFIN. STOP.")

    # P05/P06 lock: households with no drivers are not primary-eligible.
    no_driver = merged["DRVRCNT"].isna() | (merged["DRVRCNT"] <= 0)
    no_driver_count = int(no_driver.sum())
    primary = merged.loc[~no_driver].copy()

    # Non-tautological subgroup derivations.
    primary["vehicle_availability_delta"] = primary["HHVEHCNT"] - primary["DRVRCNT"]
    primary["vehicle_availability_context"] = pd.Series(pd.NA, index=primary.index, dtype="string")
    primary.loc[primary["vehicle_availability_delta"] < 0, "vehicle_availability_context"] = "vehicle_deficit"
    primary.loc[primary["vehicle_availability_delta"] == 0, "vehicle_availability_context"] = "vehicle_driver_parity"
    primary.loc[primary["vehicle_availability_delta"] > 0, "vehicle_availability_context"] = "vehicle_surplus"

    primary["urban_rural"] = pd.Series(pd.NA, index=primary.index, dtype="string")
    primary.loc[primary["URBRUR"] == 1, "urban_rural"] = "urban"
    primary.loc[primary["URBRUR"] == 2, "urban_rural"] = "rural"

    primary["lifecycle_context"] = pd.Series(pd.NA, index=primary.index, dtype="string")
    primary.loc[primary["LIF_CYC"].isin([1, 2]), "lifecycle_context"] = "no_children_non_retired"
    primary.loc[primary["LIF_CYC"].isin([3, 4, 5, 6, 7, 8]), "lifecycle_context"] = "household_with_children"
    primary.loc[primary["LIF_CYC"].isin([9, 10]), "lifecycle_context"] = "retired_no_children"

    # Stable canonical names while retaining original NHTS fields.
    primary["household_id"] = primary["HOUSEID"].astype("int64")
    primary["vehicle_id"] = primary["VEHID"].astype("int64")
    primary["survey_weight"] = primary["WTHHFIN"].astype("float64")
    primary["survey_stratum"] = primary["STRATUMID"]
    primary["survey_psu"] = primary["HOUSEID"]

    # Deterministic output ordering.
    primary = primary.sort_values(["HOUSEID", "VEHID"], kind="mergesort").reset_index(drop=True)

    if primary.duplicated(["HOUSEID", "VEHID"]).any():
        raise RuntimeError("Output uniqueness gate failed on HOUSEID x VEHID.")

    summary = {
        "source_zip": str(source_zip),
        "source_sha256": sha256_file(source_zip),
        "source_dataset": "2022 NextGen National Household Travel Survey V2.1",
        "source_files": [TRIP_FILE, VEHICLE_FILE],
        "raw_trip_rows": int(raw_trip_rows),
        "raw_vehicle_rows": int(raw_vehicle_rows),
        "valid_personally_driven_trip_rows": int(len(t)),
        "aggregated_active_vehicle_days_before_driver_gate": int(len(merged)),
        "excluded_driver_count_zero_or_missing": no_driver_count,
        "final_vehicle_day_rows": int(len(primary)),
        "unique_houseid_vehid": bool(not primary.duplicated(["HOUSEID", "VEHID"]).any()),
        "canonical_distance_unit": "km",
        "miles_to_km": MILES_TO_KM,
        "final_weight": "WTHHFIN",
        "survey_strata": "STRATUMID",
        "survey_psu": "HOUSEID",
        "primary_subgroup_sources": ["URBRUR", "HHVEHCNT", "DRVRCNT", "LIF_CYC"],
        "secondary_subgroup_source": "HHFAMINC",
        "scientific_filtering": [
            "HOUSEID > 0",
            "VEHID > 0",
            "DRVR_FLG == 1",
            "TRPTRANS in {1,2,3,4,6,7}",
            "VMT_MILE >= 0",
            "DRVRCNT > 0 for primary eligibility",
        ],
        "notes": [
            "WTTRDFIN is not used as the final vehicle-level weight.",
            "Trip rows are aggregated before WTHHFIN is attached.",
            "No serviceability outcome or battery-state result is computed by this script.",
        ],
    }
    return primary, summary


def main() -> None:
    home = Path.home()
    default_source = (
        home
        / "Desktop"
        / "Projelerim"
        / "EV_Battery_Carbon_Footprint"
        / "data"
        / "raw"
        / "SRC_NHTS_2022"
        / "csv.zip"
    )

    parser = argparse.ArgumentParser(
        description="Build the locked 2022 NHTS unique household-vehicle travel-day dataset."
    )
    parser.add_argument("--source-zip", type=Path, default=default_source)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/nhts_vehicle_day.parquet"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/metadata/nhts_vehicle_day.yaml"),
    )
    args = parser.parse_args()

    df, meta = build_vehicle_day(args.source_zip)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(args.output, index=False)
    meta["output_file"] = str(args.output)
    meta["output_sha256"] = sha256_file(args.output)
    meta["output_columns"] = list(df.columns)

    with args.metadata.open("w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False, allow_unicode=True)

    print("NHTS VEHICLE-DAY PREPROCESSING: PASS")
    print(f"rows={len(df)}")
    print(f"output={args.output}")
    print(f"metadata={args.metadata}")
    print(f"source_sha256={meta['source_sha256']}")
    print(f"output_sha256={meta['output_sha256']}")


if __name__ == "__main__":
    main()
