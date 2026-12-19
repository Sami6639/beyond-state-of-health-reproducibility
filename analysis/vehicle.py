import fastsim as f
import numpy as np


def vehicle():
    a, b = [
        f.Vehicle.from_resource(x).to_pydict()
        for x in (
            "2020 Chevrolet Bolt EV thrml.yaml",
            "2022 Tesla Model 3 RWD thrml.yaml",
        )
    ]
    a["mass_kilograms"] = (a["mass_kilograms"] + b["mass_kilograms"]) / 2
    for k in ("drag_coef", "frontal_area_square_meters", "wheel_rr_coef"):
        a["chassis"][k] = (a["chassis"][k] + b["chassis"][k]) / 2
    for k in ("em", "res"):
        a["pt_type"]["BEV"][k]["pwr_out_max_watts"] = (
            a["pt_type"]["BEV"][k]["pwr_out_max_watts"]
            + b["pt_type"]["BEV"][k]["pwr_out_max_watts"]
        ) / 2
    r = a["pt_type"]["BEV"]["res"]
    r["state"]["soc"] = 1.0
    r["energy_capacity_joules"] = 77.413145 * 3600000
    return a


from pathlib import Path
from extract import digest
import pandas as pd
import sys

out = Path(__file__).resolve().parent / "results"


def cycles(raw):
    assert (
        digest(raw / "us06.txt")
        == "84e9d8cc16fcd4ee3c30c3880f333eb25b61352e56f24e453411a7245c725ad2"
    )
    u = np.loadtxt(raw / "us06.txt", skiprows=2)
    assert len(u) == 601
    return [f.Cycle.from_resource(x + ".csv") for x in ["udds", "hwfet"]] + [
        f.Cycle.from_pydict(
            {
                "time_seconds": u[:, 0].tolist(),
                "speed_meters_per_second": (u[:, 1] * 0.44704).tolist(),
            }
        )
    ]


def simulate(a, c):
    sd = f.SimDrive(f.Vehicle.from_pydict(a), c)
    sd.walk()
    v = sd.to_pydict()["veh"]
    vs = v["state"]
    k = v["pt_type"]["BEV"]["res"]
    t = k["state"]
    d = vs["dist_meters"] / 1000
    assert vs["cyc_met_overall"]
    return (
        [d]
        + [
            t["energy_" + s + "_joules"] / 3600 / d
            for s in ["out_chemical", "out_electrical", "loss"]
        ],
        vs,
        k["history"],
    )


def main(raw):
    rows = []
    for n, c in zip(["UDDS", "HWFET", "US06"], cycles(raw)):
        values, vs, h = simulate(vehicle(), c)
        rows.append([n] + values)
        pd.DataFrame({k: h[k] for k in ["pwr_out_electrical_watts", "soc"]}).to_csv(
            out / (n + ".csv"), index=False
        )
    t = pd.DataFrame(rows, columns=["cycle", "km", "chemical", "terminal", "loss"])
    raw0, terminal, loss = np.array([0.55, 0.45]) @ t.iloc[:2, 2:].to_numpy()
    assert np.isclose(raw0, 93.24077636, atol=1e-6, rtol=0)
    # Khan & Sutharssan, Table 2. The measured 2020 AWD is distinct from
    # the 2022 RWD parameter donor. Both fits use ONE generic denominator.
    observed = np.array([[109.0, 114.4, 150.6], [101.9, 125.2, 167.8]])
    mix = observed[:, :2] @ [0.55, 0.45]
    fit = mix / terminal
    pd.DataFrame({
        "measurement": ["2020 Model 3 Long Range AWD", "2020 Bolt EV"],
        "parameter_donor": ["2022 Model 3 RWD", "2020 Bolt EV"],
        "observed_mixed_Wh_km": mix,
        "shared_simulated_terminal_Wh_km": terminal,
        "factor": fit,
        "withheld_US06_Wh_km": observed[:, 2],
        "pooled_US06_Wh_km": t.terminal.iloc[2] * fit.mean(),
    }).to_csv(out / "calibration_inputs.csv", index=False)
    k = 77.413145 * 0.90 * 1000 / 482.8032 / raw0
    t["raw"] = t.terminal
    t["nominal"] = t.raw * k
    t["pooled"] = t.raw * fit.mean()
    t["model3_fit"] = t.raw * fit[0]
    t["bolt_fit"] = t.raw * fit[1]
    t.to_csv(out / "simulation.csv", index=False)
    print(t.to_string(index=False), raw0, terminal, loss, fit, k)
    b = pd.read_csv(out / "battery.csv")
    b["row_id"] = np.arange(1, len(b) + 1)
    b["range_km"] = 482.8032 * b.q / (1 + 0.75 * loss / raw0 * (b.r - 1).clip(lower=0))
    b.to_csv(out / "states.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
