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
JOINT_PATH = ROOT / "data" / "processed" / "luh_v2_joint_states.csv"
BUILDER_PATH = ROOT / "src" / "preprocessing" / "build_luh_v2_joint_states_FIXED.py"

OUTDIR = ROOT / "results" / "reviewer_revision" / "analysis2_matching_lag"
OUTDIR.mkdir(parents=True, exist_ok=True)

DETAIL_CSV = OUTDIR / "A2_matching_lag_primary_states.csv"
SUMMARY_CSV = OUTDIR / "A2_matching_lag_summary.csv"
JSON_OUT = OUTDIR / "A2_matching_lag_audit.json"
FIG_PNG = OUTDIR / "A2_matching_lag_distribution.png"

CAP_MIN = 0.8254
CAP_MAX = 1.0
R10_MIN = 1.0
R10_MAX = 1.1238


def load_builder():
    if not BUILDER_PATH.exists():
        return None
    spec = importlib.util.spec_from_file_location("luh_builder", BUILDER_PATH)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_joint_with_lag():
    if JOINT_PATH.exists():
        j = pd.read_csv(JOINT_PATH, low_memory=False)
        if "capacity_context_lag_days" in j.columns:
            return j, "persisted_luh_v2_joint_states.csv"

    mod = load_builder()
    if mod is None:
        raise RuntimeError(
            "capacity_context_lag_days is absent from the persisted CSV and "
            "build_luh_v2_joint_states_FIXED.py could not be loaded."
        )
    root = mod.default_dataset_root()
    if not root.exists():
        raise FileNotFoundError(f"Raw Luh V2 dataset root not found: {root}")

    cap = mod.build_capacity(root)
    res = mod.build_resistance(root)
    joint = mod.attach_capacity_context(res, cap)
    return joint, "reconstructed_from_existing_raw_source_and_builder"


def stats(s: pd.Series):
    x = pd.to_numeric(s, errors="coerce").dropna().to_numpy(float)
    if len(x) == 0:
        return {}
    q1, med, q3 = np.quantile(x, [0.25, 0.50, 0.75])
    return {
        "n": int(len(x)),
        "min_days": float(np.min(x)),
        "q1_days": float(q1),
        "median_days": float(med),
        "q3_days": float(q3),
        "iqr_days": float(q3 - q1),
        "p95_days": float(np.quantile(x, 0.95)),
        "max_days": float(np.max(x)),
        "mean_days": float(np.mean(x)),
        "same_timestamp_n": int(np.sum(np.isclose(x, 0.0, atol=1e-12))),
        "le_1_day_n": int(np.sum(x <= 1.0)),
        "le_7_days_n": int(np.sum(x <= 7.0)),
        "le_30_days_n": int(np.sum(x <= 30.0)),
    }


def main():
    print("[A2a] Loading joint capacity-resistance states with matching chronology...")
    joint, source = get_joint_with_lag()

    required = {
        "cell_key", "timestamp_s", "capacity_context_timestamp_s",
        "capacity_context_lag_days", "reconstructed_capacity_retention", "r10_rel"
    }
    missing = sorted(required.difference(joint.columns))
    if missing:
        raise RuntimeError(f"Joint-state chronology missing columns: {missing}")

    lag = pd.to_numeric(joint["capacity_context_lag_days"], errors="coerce")
    if lag.isna().any():
        raise RuntimeError("Missing capacity_context_lag_days values.")
    if (lag < -1e-12).any():
        raise RuntimeError("Negative matching lag found; nearest-preceding rule violated.")

    cap = pd.to_numeric(joint["reconstructed_capacity_retention"], errors="coerce")
    r10 = pd.to_numeric(joint["r10_rel"], errors="coerce")
    primary_mask = (
        cap.between(CAP_MIN, CAP_MAX, inclusive="both")
        & r10.between(R10_MIN, R10_MAX, inclusive="both")
    )
    primary = joint.loc[primary_mask].copy().reset_index(drop=True)

    print(f"[A2a] raw_joint_states={len(joint)}")
    print(f"[A2a] primary_states={len(primary)}")

    raw_stats = stats(joint["capacity_context_lag_days"])
    primary_stats = stats(primary["capacity_context_lag_days"])

    # Per-cell diagnostic, useful for detecting concentration in a few cells.
    cell = (
        primary.groupby("cell_key", as_index=False)["capacity_context_lag_days"]
        .agg(["count", "median", "max"])
        .reset_index()
        .rename(columns={
            "count": "states",
            "median": "median_lag_days",
            "max": "max_lag_days",
        })
    )

    detail_cols = [
        c for c in [
            "cell_key", "condition_id", "timestamp_s", "capacity_context_timestamp_s",
            "capacity_context_lag_days", "sd_block_id",
            "reconstructed_capacity_retention", "r10_rel", "r1s_rel",
            "num_cycles_op", "num_cycles_checkup",
            "total_q_chg_sum_Ah", "total_q_dischg_sum_Ah"
        ] if c in primary.columns
    ]
    primary[detail_cols].to_csv(DETAIL_CSV, index=False)

    summary_rows = [
        {"domain": "raw_joint_states", **raw_stats},
        {"domain": "primary_admissible_states", **primary_stats},
    ]
    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)

    # Plot only; no threshold is selected here.
    vals = pd.to_numeric(primary["capacity_context_lag_days"], errors="coerce").dropna().to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.hist(vals, bins=40)
    ax.axvline(primary_stats["median_days"], linestyle="--", linewidth=1.0, label="Median")
    ax.axvline(primary_stats["p95_days"], linestyle=":", linewidth=1.0, label="95th percentile")
    ax.set_xlabel("Resistance-to-preceding-capacity-check-up lag (days)")
    ax.set_ylabel("Number of primary states")
    ax.set_title("Capacity–resistance matching-lag distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.20)
    fig.tight_layout()
    fig.savefig(FIG_PNG, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    result = {
        "analysis": "A2a Capacity-resistance matching-lag audit",
        "source": source,
        "matching_rule": "nearest preceding same-cell capacity check-up",
        "raw_joint_state_stats": raw_stats,
        "primary_state_stats": primary_stats,
        "short_lag_subset_selected": False,
        "reason": (
            "This audit deliberately does not choose a short-lag threshold from the observed outcome. "
            "The reported <=1, <=7, and <=30 day counts are diagnostics only. "
            "A short-lag subset, if scientifically justified, will be defined after inspecting the source chronology."
        ),
        "cell_diagnostics": {
            "cells": int(cell["cell_key"].nunique()) if not cell.empty else 0,
            "largest_cell_max_lag_days": float(cell["max_lag_days"].max()) if not cell.empty else None,
        },
        "outputs": {
            "detail_csv": str(DETAIL_CSV),
            "summary_csv": str(SUMMARY_CSV),
            "figure_png": str(FIG_PNG),
        }
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("ANALYSIS 2A: CAPACITY-RESISTANCE MATCHING-LAG AUDIT — PASS")
    print("=" * 78)
    print("source =", source)
    print("PRIMARY STATES")
    print(f"n={primary_stats['n']}")
    print(f"median_days={primary_stats['median_days']:.6f}")
    print(f"IQR_days={primary_stats['iqr_days']:.6f} "
          f"(Q1={primary_stats['q1_days']:.6f}, Q3={primary_stats['q3_days']:.6f})")
    print(f"p95_days={primary_stats['p95_days']:.6f}")
    print(f"max_days={primary_stats['max_days']:.6f}")
    print(f"same_timestamp_n={primary_stats['same_timestamp_n']}")
    print(f"le_1_day_n={primary_stats['le_1_day_n']}")
    print(f"le_7_days_n={primary_stats['le_7_days_n']}")
    print(f"le_30_days_n={primary_stats['le_30_days_n']}")
    print()
    print("NOTE: No short-lag threshold was selected from these results.")
    print("JSON =", JSON_OUT)


if __name__ == "__main__":
    main()
