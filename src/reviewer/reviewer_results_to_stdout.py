from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "Desktop" / "Projelerim" / "EV_Article_02"
FINAL_SCRIPT = ROOT / "src" / "analysis" / "run_main_serviceability_analysis_FINAL.py"
BUILDER_SCRIPT = ROOT / "src" / "preprocessing" / "build_luh_v2_joint_states_FIXED.py"
NHTS_PATH = ROOT / "data" / "processed" / "nhts_vehicle_day.csv"
BATTERY_PATH = ROOT / "data" / "processed" / "luh_v2_joint_states.csv"

MILES_TO_KM = 1.609344

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def qsummary(a):
    x = np.asarray(a, dtype=float)
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "p05": float(np.quantile(x, 0.05)),
        "p95": float(np.quantile(x, 0.95)),
        "max_abs": float(np.max(np.abs(x))),
    }

def weighted_serviceability(d, w, r):
    return float(w[d <= r].sum() / w.sum())

def weighted_unmet(d, w, r):
    u = np.maximum(d-r, 0.0)
    fail = u > 0
    fw = float(w[fail].sum())
    return {
        "unserviceable_percent": float(100*w[fail].sum()/w.sum()),
        "mean_unmet_all_km": float(np.sum(w*u)/w.sum()),
        "mean_unmet_unserviceable_only_km": float(np.sum(w[fail]*u[fail])/fw) if fw else 0.0,
        "median_unmet_unserviceable_only_km": (
            float(np.median(np.repeat(u[fail], 1))) if fail.any() else 0.0
        ),
    }

def weighted_quantile(x, w, q):
    o = np.argsort(x, kind="mergesort")
    x = x[o]; w = w[o]
    cw = np.cumsum(w) / w.sum()
    return float(x[min(np.searchsorted(cw, q, side="left"), len(x)-1)])

final = load_module(FINAL_SCRIPT, "final_analysis")
builder = load_module(BUILDER_SCRIPT, "luh_builder")

nhts = pd.read_csv(NHTS_PATH)
battery = pd.read_csv(BATTERY_PATH)
final.validate_inputs(nhts, battery)

selected, _ = final.apply_validated_state_envelope(battery)
config, baseline, source_info, cfg_sha, calibration = final.load_fastsim_baseline()
_, primary = final.build_state_table(selected, config, baseline, calibration)
primary = primary.reset_index(drop=True)

d = pd.to_numeric(nhts["daily_distance_km"], errors="raise").to_numpy(float)
w = pd.to_numeric(nhts["WTHHFIN"], errors="raise").to_numpy(float)
fresh_range = float(primary["fresh_reference_range_km"].iloc[0])
joint_range = pd.to_numeric(primary["technical_range_km"], errors="raise").to_numpy(float)

# A1
pack_kwh = float(config["representative_vehicle"]["nominal_pack_energy_kwh"])
fresh_intensity = float(calibration["calibrated_fresh_battery_kwh_per_km"])
window = float(final.PRIMARY_USABLE_WINDOW_FRACTION)
cap = pd.to_numeric(primary["capacity_retention"], errors="raise").to_numpy(float)
capacity_only_range = pack_kwh * window * cap / fresh_intensity
delta_range = joint_range - capacity_only_range

gpsu, gstrata, pidx = final.build_global_design(nhts)
overall_mask = np.ones(len(nhts), dtype=bool)

a1_groups = []
for fam, lev, col, val in final.GROUP_SPECS:
    mask = overall_mask if col is None else nhts[col].astype("string").eq(val).fillna(False).to_numpy(bool)
    q = final.domain_curve(nhts, mask, capacity_only_range, fresh_range, gpsu, gstrata, pidx)
    qr = final.domain_curve(nhts, mask, joint_range, fresh_range, gpsu, gstrata, pidx)
    delta_pp = 100*(qr["serviceability"] - q["serviceability"])
    a1_groups.append({
        "group_family": fam, "group_level": lev,
        "delta_serviceability_pp": qsummary(delta_pp),
        "most_negative_delta_serviceability_pp": float(np.min(delta_pp)),
    })

# A2
joint_persisted = pd.read_csv(BATTERY_PATH, low_memory=False)
if "capacity_context_lag_days" not in joint_persisted.columns:
    root = builder.default_dataset_root()
    cap_df = builder.build_capacity(root)
    res_df = builder.build_resistance(root)
    joint_lag_df = builder.attach_capacity_context(res_df, cap_df)
else:
    joint_lag_df = joint_persisted

cm = pd.to_numeric(joint_lag_df["reconstructed_capacity_retention"], errors="coerce")
rm = pd.to_numeric(joint_lag_df["r10_rel"], errors="coerce")
pmask = cm.between(0.8254,1.0,inclusive="both") & rm.between(1.0,1.1238,inclusive="both")
lags = pd.to_numeric(joint_lag_df.loc[pmask,"capacity_context_lag_days"], errors="raise").to_numpy(float)
q1, med, q3 = np.quantile(lags,[.25,.5,.75])

# A3
raw = float(calibration["raw_fastsim_fresh_battery_kwh_per_km"])
cal = float(calibration["calibrated_fresh_battery_kwh_per_km"])
bench = [
    ("Tesla Model 3 Long Range AWD (2024)",81.4,303.0,342.0),
    ("Hyundai Ioniq 6 Long Range RWD (2024)",77.0,305.0,361.0),
]
brows=[]
for name,bkwh,rmin,rmax in bench:
    lo = bkwh*1000/rmax
    hi = bkwh*1000/rmin
    mid=(lo+hi)/2
    brows.append({
        "vehicle":name,
        "proxy_Wh_per_mile_min":lo,
        "proxy_Wh_per_mile_max":hi,
        "proxy_Wh_per_mile_mid":mid,
        "calibrated_inside": lo <= cal*1000*MILES_TO_KM <= hi,
        "relative_deviation_mid_percent":100*(cal*1000*MILES_TO_KM-mid)/mid
    })

# A4
min_idx = int(np.argmin(joint_range))
min_range = float(joint_range[min_idx])

def unmet_stats(r):
    u=np.maximum(d-r,0)
    fail=u>0
    fw=w[fail]
    out={
        "range_km":float(r),
        "unserviceable_percent":float(100*fw.sum()/w.sum()),
        "mean_unmet_all_km":float(np.sum(w*u)/w.sum()),
        "mean_unmet_unserviceable_only_km":float(np.sum(fw*u[fail])/fw.sum()) if fail.any() else 0.0,
        "median_unmet_unserviceable_only_km":weighted_quantile(u[fail],fw,0.5) if fail.any() else 0.0,
        "p95_unmet_unserviceable_only_km":weighted_quantile(u[fail],fw,0.95) if fail.any() else 0.0,
    }
    return out

# A5
a5_groups=[]
for fam,lev,col,val in final.GROUP_SPECS:
    sub=nhts if col is None else nhts.loc[nhts[col].astype("string").eq(val).fillna(False)]
    sd=pd.to_numeric(sub["daily_distance_km"],errors="raise").to_numpy(float)
    sw=pd.to_numeric(sub["WTHHFIN"],errors="raise").to_numpy(float)
    fs=weighted_serviceability(sd,sw,fresh_range)
    ms=weighted_serviceability(sd,sw,min_range)
    bm=float(sw[(sd>min_range)&(sd<=fresh_range)].sum()/sw.sum())
    a5_groups.append({
        "group_family":fam,"group_level":lev,
        "fresh_serviceability_percent":100*fs,
        "minimum_serviceability_percent":100*ms,
        "loss_pp":100*(fs-ms),
        "boundary_mass_pp":100*bm,
        "tail_above_min_range_percent":100*(1-ms),
        "tail_above_fresh_range_percent":100*(1-fs),
    })

# A6
a6=[]
for miles in [200.0,300.0,400.0]:
    scale=miles/300.0
    fr=fresh_range*scale
    rr=joint_range*scale
    pop=final.domain_curve(nhts,overall_mask,rr,fr,gpsu,gstrata,pidx)
    pop_loss=pop["loss"]
    pop_loss_infl=pop["loss_influence"]
    max_sub_loss=(-1,None,None)
    max_abs_con=(-1,None,None,None,None)
    for fam,lev,col,val in final.GROUP_SPECS:
        if col is None: 
            continue
        mask=nhts[col].astype("string").eq(val).fillna(False).to_numpy(bool)
        cv=final.domain_curve(nhts,mask,rr,fr,gpsu,gstrata,pidx)
        ml=float(np.max(cv["loss"]))
        if ml>max_sub_loss[0]:
            max_sub_loss=(ml,fam,lev)
        con=cv["loss"]-pop_loss
        cinfl=cv["loss_influence"]-pop_loss_infl
        var,_=final.influence_variance(cinfl,gstrata)
        se=np.sqrt(np.maximum(var,0))
        lo,hi=final.ci_bounds(con,se,-1,1)
        eligible=((hi-lo)<=0.30)
        if np.any(eligible):
            idx=np.argmax(np.abs(con[eligible]))
            pos=np.flatnonzero(eligible)[idx]
            valabs=float(abs(con[pos]))
            if valabs>max_abs_con[0]:
                max_abs_con=(valabs,fam,lev,float(lo[pos]),float(hi[pos]))
    a6.append({
        "target_range_miles":miles,
        "fresh_serviceability_percent":100*float(pop["fresh_serviceability"]),
        "minimum_serviceability_percent":100*float(np.min(pop["serviceability"])),
        "max_population_loss_pp":100*float(np.max(pop_loss)),
        "max_subgroup_loss_pp":100*max_sub_loss[0],
        "max_subgroup_loss_family":max_sub_loss[1],
        "max_subgroup_loss_level":max_sub_loss[2],
        "max_abs_eligible_concealment_pp":100*max_abs_con[0],
        "max_concealment_family":max_abs_con[1],
        "max_concealment_level":max_abs_con[2],
        "max_concealment_ci_low_pp":100*max_abs_con[3],
        "max_concealment_ci_high_pp":100*max_abs_con[4],
    })

report={
 "A1_capacity_only_vs_joint":{
   "population_delta_range_km":qsummary(delta_range),
   "groups":a1_groups
 },
 "A2_matching_lag":{
   "n":int(len(lags)),
   "median_days":float(med),
   "q1_days":float(q1),
   "q3_days":float(q3),
   "iqr_days":float(q3-q1),
   "p95_days":float(np.quantile(lags,.95)),
   "max_days":float(np.max(lags)),
   "le_1_day_n":int(np.sum(lags<=1)),
   "le_7_days_n":int(np.sum(lags<=7))
 },
 "A3_fastsim_plausibility":{
   "raw_kwh_per_km":raw,
   "raw_Wh_per_mile":raw*1000*MILES_TO_KM,
   "raw_implied_range_miles":float(calibration["raw_primary_implied_range_km"]/MILES_TO_KM),
   "calibrated_kwh_per_km":cal,
   "calibrated_Wh_per_mile":cal*1000*MILES_TO_KM,
   "calibrated_range_miles":float(calibration["calibrated_primary_range_km"]/MILES_TO_KM),
   "benchmarks":brows
 },
 "A4_continuous_unmet_distance":{
   "fresh":unmet_stats(fresh_range),
   "minimum_primary_range":unmet_stats(min_range)
 },
 "A5_boundary_mass":{
   "fresh_range_km":fresh_range,
   "min_primary_range_km":min_range,
   "range_reduction_km":fresh_range-min_range,
   "groups":a5_groups
 },
 "A6_range_robustness":a6
}

print(json.dumps(report, ensure_ascii=False, indent=2))
