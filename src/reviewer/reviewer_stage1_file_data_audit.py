from pathlib import Path
import json, zipfile, pandas as pd

ROOT = Path.home() / "Desktop" / "Projelerim" / "EV_Article_02"
NHTS = ROOT / "data" / "processed" / "nhts_vehicle_day.csv"
BAT = ROOT / "data" / "processed" / "luh_v2_joint_states.csv"
BUNDLE = ROOT / "results" / "final_main_analysis_bundle.zip"

outdir = ROOT / "results" / "reviewer_revision"
outdir.mkdir(parents=True, exist_ok=True)
outfile = outdir / "stage1_file_data_audit.json"

def read_header(path):
    if not path.exists():
        return None, None
    df = pd.read_csv(path, nrows=5)
    return list(df.columns), df

report = {
    "project_root": str(ROOT),
    "files": {},
    "analysis_feasibility": {}
}

for label, path in [("nhts_vehicle_day", NHTS), ("luh_v2_joint_states", BAT), ("final_bundle", BUNDLE)]:
    report["files"][label] = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None
    }

nhts_cols, _ = read_header(NHTS)
bat_cols, _ = read_header(BAT)

report["files"]["nhts_vehicle_day"]["columns"] = nhts_cols
report["files"]["luh_v2_joint_states"]["columns"] = bat_cols

# Core requirements by requested analysis.
req_a1_bat = {"reconstructed_capacity_retention", "r10_rel"}
req_a4_nhts = {"daily_distance_km", "WTHHFIN"}
req_subgroups = {"urban_rural", "vehicle_availability_context", "lifecycle_context"}

def has(cols, req):
    cols = set(cols or [])
    return sorted(req - cols), sorted(req & cols)

missing, present = has(bat_cols, req_a1_bat)
report["analysis_feasibility"]["A1_capacity_only_vs_joint"] = {
    "status": "FEASIBLE" if not missing else "MISSING_VARIABLES",
    "required_present": present,
    "missing": missing
}

# Matching-lag chronology candidates.
batset = set(bat_cols or [])
candidates = [
    "timestamp_s", "capacity_timestamp_s", "resistance_timestamp_s",
    "capacity_checkup_timestamp_s", "pulse_timestamp_s",
    "cycle_count", "num_cycles", "equivalent_full_cycles",
    "ageing_step", "aging_step", "checkup_index", "capacity_checkup_index",
    "sd_block_id", "source_row"
]
chron = [c for c in candidates if c in batset]
report["analysis_feasibility"]["A2_matching_lag_audit"] = {
    "status": "PARTIAL_NEEDS_CHRONOLOGY_AUDIT",
    "chronology_candidates_present": chron,
    "note": "Exact lag is feasible only if the matched capacity-side chronology can be reconstructed from existing columns or preprocessing/source files."
}

# Bundle audit.
bundle_members = []
if BUNDLE.exists():
    with zipfile.ZipFile(BUNDLE) as z:
        bundle_members = z.namelist()
report["files"]["final_bundle"]["members"] = bundle_members
needed_bundle = {
    "vehicle_fastsim_baseline_raw.csv",
    "fastsim_baseline_calibration.json",
    "state_range_all_specs.csv",
    "primary_serviceability_with_ci.csv",
    "sensitivity_summary.csv",
}
report["analysis_feasibility"]["A3_fastsim_validation_audit"] = {
    "status": "FEASIBLE_INTERNAL; EXTERNAL_BENCHMARK_TO_VERIFY",
    "bundle_members_present": sorted([x for x in needed_bundle if x in bundle_members]),
    "bundle_members_missing": sorted([x for x in needed_bundle if x not in bundle_members]),
}

missing_a4, present_a4 = has(nhts_cols, req_a4_nhts)
report["analysis_feasibility"]["A4_continuous_unmet_distance"] = {
    "status": "FEASIBLE" if not missing_a4 else "MISSING_VARIABLES",
    "required_present": present_a4,
    "missing": missing_a4
}

missing_a5, present_a5 = has(nhts_cols, req_a4_nhts | req_subgroups)
report["analysis_feasibility"]["A5_tail_boundary_mass"] = {
    "status": "FEASIBLE" if not missing_a5 else "MISSING_VARIABLES",
    "required_present": present_a5,
    "missing": missing_a5
}

report["analysis_feasibility"]["A6_200_300_400_range_robustness"] = {
    "status": "FEASIBLE" if (BUNDLE.exists() and not missing_a4) else "CHECK_INPUTS",
    "note": "300-mile remains primary. 200/400-mile are secondary controlled fresh-range anchors using the same architecture."
}

# Print concise audit.
print("STAGE 1 FILE/DATA AUDIT")
print("=" * 72)
for k, v in report["files"].items():
    print(f"{k}: EXISTS={v['exists']}  PATH={v['path']}")
print("-" * 72)
for k, v in report["analysis_feasibility"].items():
    print(f"{k}: {v['status']}")
    if v.get("missing"):
        print("  missing:", ", ".join(v["missing"]))
    if v.get("chronology_candidates_present") is not None:
        print("  chronology candidates:", v["chronology_candidates_present"])
print("=" * 72)

outfile.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("AUDIT_JSON =", outfile)
