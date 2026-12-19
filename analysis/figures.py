"""python figures.py survey.zip. Run from the replication extension directory."""

from pathlib import Path
import sys
import zipfile, pandas as pd, numpy as np

z = zipfile.ZipFile(sys.argv[1])
trip, veh = [pd.read_csv(z.open(n + "v2pub.csv")) for n in ("trip", "veh")]
tt = trip.query(
    "HOUSEID>0 and VEHID>0 and DRVR_FLG==1 and TRPTRANS in [1,2,3,4,6,7] and VMT_MILE>=0"
).copy()
key = ["HOUSEID", "VEHID"]
x = (
    tt.groupby(key)
    .agg(miles=("VMT_MILE", "sum"))
    .reset_index()
    .merge(veh, on=key, validate="1:1")
)
x["km"] = x.miles * 1.609344
x = x.sort_values("km").reset_index(drop=True)
a = pd.read_csv("results/all_pairs.csv")
b = a.drop_duplicates("row_id").sort_values("row_id").copy()
b["capacity_range"] = 482.8032 * b.q
p = b[b.original].copy()
r0 = 482.8032
r = p.range_km.min()
w = x.WTHHFIN / x.WTHHFIN.sum()
assert len(x) == 6943 and len(p) == 1435
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

Path("fig").mkdir(exist_ok=True)
ink = "#172d40"
teal = "#087875"
gold = "#b14a1a"
grid = "#dce5e9"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#8d9da8",
        "axes.titleweight": "bold",
        "axes.titlesize": 10.5,
        "axes.titlepad": 9,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.labelpad": 5,
    }
)
d = x.km.values
c = np.r_[0, w.cumsum()]


def cdf(y):
    return c[np.searchsorted(d, y, side="right")]


df = a[a.range_km == r].set_index("group")
print(df.index, df[["contrast_pp", "se_pp"]].round(4))


def save(n):
    f.savefig(
        "fig/Figure_%s.png" % n,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.07,
        facecolor="white",
    )
    f.savefig(
        "fig/Figure_%s.pdf" % n, bbox_inches="tight", pad_inches=0.07, facecolor="white"
    )
    plt.close(f)


f, (ax, y) = plt.subplots(
    1,
    2,
    figsize=(7.35, 3.2),
    layout="constrained",
    gridspec_kw={"width_ratios": [1, 1.04]},
)
ax.set_title("A   Daily distance", loc="left")
ax.grid(axis="y", color=grid)
bins = np.arange(0, 426, 25)
hist = np.histogram(np.minimum(d, 410), bins, weights=100 * w)[0]
ax.bar(bins[:-1] + 12.5, hist, width=22.5, color=[teal] * 16 + [gold])
ax.set(
    xlim=(0, 427),
    ylim=(0, 54),
    xticks=[0, 100, 200, 300, 412.5],
    xticklabels=["0", "100", "200", "300", "≥400"],
    xlabel="Distance per vehicle-day (km)",
    ylabel="Weighted share (%)",
)
ax.text(
    0.38,
    0.87,
    "Median   26.8 km\n90th     108.4 km\n99th     387.4 km",
    transform=ax.transAxes,
    va="top",
    linespacing=1.6,
)
y.set_title("B   Days beyond range", loc="left")
xd = np.r_[350, d[(d > 350) & (d < 550)], 550]
y.step(xd, 100 * (1 - cdf(xd)), where="post", lw=1.6, color=ink)
y.axvspan(r, r0, color="#fae7d6", alpha=0.87)
for v, col, vertical, align in [(r, gold, 1.16, "left"), (r0, teal, 0.52, "right")]:
    z = 100 * (1 - cdf(v))
    y.plot(v, z, "o", ms=5, color=col)
    y.vlines(v, 0.37, z, ls="--", lw=1, color=col)
    y.annotate(
        f"{v:.1f} km\n{z:.3f}%",
        (v, z),
        xytext=(v, vertical),
        ha=align,
        color=col,
        arrowprops={"arrowstyle": "-", "color": col},
        fontsize=9,
    )
y.set(
    xlim=(350, 550),
    ylim=(0.37, 1.34),
    xlabel="Available range (km)",
    ylabel="Weighted share above range (%)",
    xticks=[350, 400, 450, 500, 550],
)
y.grid(axis="y", color=grid)
save(1)
f, (ax, y) = plt.subplots(1, 2, figsize=(7.35, 3.68), layout="constrained")
for ap, j, z, t, lab in [
    (ax, b, b.range_km, "A   Joint range", "Range (km)"),
    (
        y,
        p,
        1000 * (p.capacity_range - p.range_km),
        "B   Effect of resistance",
        "Range lost at fixed capacity (m)",
    ),
]:
    col = ap.scatter(
        j.q * 100,
        j.r,
        c=z,
        s=7,
        alpha=0.88,
        linewidths=0,
        cmap="viridis" if ap == ax else "inferno_r",
    )
    ap.set(
        xlabel="Capacity retained (%)", ylabel="Relative resistance (10 ms)", title=t
    )
    ap.grid(color=grid, linewidth=0.65)
    cb = f.colorbar(
        col, ax=ap, orientation="horizontal", pad=0.08, shrink=0.98, aspect=30
    )
    cb.set_label(lab)
ax.add_patch(Rectangle((82.54, 1), 17.46, 0.1238, lw=1.4, fill=False, edgecolor=gold))
ax.axvspan(70, 80, color="#d5e2ea", alpha=0.45, zorder=0)
ax.set_xlim(30, 103)
ax.set_xticks([30, 50, 70, 80, 100])
ax.set_ylim(0.84, 2.15)
y.set(xticks=[84, 88, 92, 96, 100], ylim=(0.996, 1.129), xlim=(82, 100.5))
y.set_yticks([1, 1.03, 1.06, 1.09, 1.12])
save(2)
labels = [
    "Rural",
    "Urban",
    "Fewer vehicles than drivers",
    "Equal numbers",
    "More vehicles than drivers",
    "With children",
    "No children, non-retired",
    "No children, retired",
]
names = [
    "rural",
    "urban",
    "vehicle_deficit",
    "vehicle_driver_parity",
    "vehicle_surplus",
    "household_with_children",
    "no_children_non_retired",
    "retired_no_children",
]
audit = pd.read_csv("results/screen_groups.csv").replace(
    {
        "deficit": "vehicle_deficit",
        "surplus": "vehicle_surplus",
        "parity": "vehicle_driver_parity",
        "with_children": "household_with_children",
    }
)
f, ax = plt.subplots(figsize=(7.38, 4.1), layout="constrained")
yy = np.array([8, 7, 5.65, 4.65, 3.65, 2.30, 1.30, 0.30])
ax.axvline(0, ls="--", lw=1.2, color=ink)
for key, marker, color, offset, lab in [
    ("reference", "o", teal, 0.16, "Reference (6,943 days)"),
    ("overlap_plus_duration_speed", "D", gold, -0.16, "Screened (6,841 days)"),
]:
    a = audit.loc[audit["sample"] == key].set_index("group").loc[names]
    if key == "reference":
        np.testing.assert_allclose(a.contrast_pp, df.loc[names].contrast_pp, atol=1e-9)
    ax.errorbar(
        a.contrast_pp,
        yy + offset,
        xerr=1.96 * a.se_pp,
        fmt=marker,
        ms=4.8,
        capsize=2.5,
        lw=1.35,
        color=color,
        label=lab,
    )
ax.set(
    yticks=yy,
    yticklabels=labels,
    xlabel="Group increase minus population increase (percentage points)",
    xlim=(-0.55, 0.77),
    ylim=(-0.32, 8.67),
)
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.45, 1),
    ncol=2,
    frameon=False,
    fontsize=9,
    handlelength=1.5,
)
ax.grid(axis="x", color=grid)
save(3)
