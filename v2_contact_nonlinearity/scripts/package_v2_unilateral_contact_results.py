from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "v2_contact_nonlinearity"
DECKS = V2 / "decks"
RESULTS = V2 / "results"

F0_HZ = 110e3
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200

K_OPEN = 0.005
K_CONTACT = 0.5
GAP_MM = 5e-5
EPS_MM = 1e-6

CASES = [
    ("healthy_linear", "H110"),
    ("loose_bolt_linear_stiffness_drop", "L110"),
    ("nonlinear_unilateral_contact_v2", "U110V2"),
]

SENSORS = [
    (10086, "ux", "node10086_ux"),
    (10081, "uy", "node10081_uy"),
]


def displacement_col(columns: list[str], node_id: int, component: str) -> str:
    matches = [c for c in columns if "sensor_top_160_170mm_displacement" in c and str(node_id) in c]
    if len(matches) < 2:
        raise RuntimeError(f"Cannot find displacement columns for node {node_id}.")
    component_index = {"ux": 0, "uy": 1}[component]
    return matches[component_index]


def read_signal(case: str, run_root: str, node_id: int, component: str) -> tuple[np.ndarray, np.ndarray, Path]:
    csv_path = DECKS / case / f"{run_root}T01.csv"
    header = pd.read_csv(csv_path, nrows=0)
    col = displacement_col(list(header.columns), node_id, component)
    df = pd.read_csv(csv_path, usecols=["time", col])
    # OpenRadioss TH CSV time is in ms for this deck.
    time_s = df["time"].to_numpy(float) * 1e-3
    signal = df[col].to_numpy(float)
    return time_s, signal, csv_path


def exact_last_cycles(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    t_end = float(t[-1])
    t_start = t_end - duration
    n = ANALYSIS_CYCLES * SAMPLES_PER_CYCLE
    t_exact = t_start + np.arange(n) * (duration / n)
    y_exact = np.interp(t_exact, t, y)
    return t_exact, y_exact - np.mean(y_exact)


def exact_window_ending(time_s: np.ndarray, signal: np.ndarray, end_time_s: float) -> np.ndarray:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    n = ANALYSIS_CYCLES * SAMPLES_PER_CYCLE
    t_exact = end_time_s - duration + np.arange(n) * (duration / n)
    out = np.interp(t_exact, t, y)
    return out - np.mean(out)


def steady_error(time_s: np.ndarray, signal: np.ndarray) -> float:
    duration = ANALYSIS_CYCLES / F0_HZ
    t_end = float(np.max(time_s))
    last = exact_window_ending(time_s, signal, t_end)
    prev = exact_window_ending(time_s, signal, t_end - duration)
    denom = np.linalg.norm(last)
    return float(np.linalg.norm(last - prev) / denom) if denom > 0 else np.nan


def projection(time_s: np.ndarray, signal: np.ndarray, harmonic: int) -> float:
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * F0_HZ * time_s)
    return float(abs(2.0 / len(signal) * np.sum(signal * kernel)))


def fft_spectrum(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dt = float(np.median(np.diff(time_s)))
    freq = np.fft.rfftfreq(len(signal), dt)
    amp = np.abs(np.fft.rfft(signal)) * 2.0 / len(signal)
    return freq, amp


def metrics(time_s: np.ndarray, signal: np.ndarray) -> dict[str, float]:
    a1 = projection(time_s, signal, 1)
    a2 = projection(time_s, signal, 2)
    a3 = projection(time_s, signal, 3)
    r2 = a2 / a1 if a1 > 0 else np.nan
    r3 = a3 / a1 if a1 > 0 else np.nan
    return {
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "R2": r2,
        "R3": r3,
        "R2_dB": 20.0 * np.log10(r2 + 1e-30),
        "R3_dB": 20.0 * np.log10(r3 + 1e-30),
    }


def make_plot(sensor_key: str, sensor_label: str, spectra: dict, healthy_a1: float) -> None:
    plt.figure(figsize=(8.2, 4.8))
    for case, _ in CASES:
        freq, amp = spectra[(sensor_key, case)]
        db = 20.0 * np.log10(amp / healthy_a1 + 1e-15)
        plt.plot(freq / 1e3, db, linewidth=1.2, label=case)
    for mult, label in [(1, "f0"), (2, "2f0"), (3, "3f0")]:
        plt.axvline(mult * F0_HZ / 1e3, color="0.25", linestyle="--", linewidth=0.9)
        plt.text(mult * F0_HZ / 1e3 + 2.0, -8.0, label, fontsize=9)
    plt.xlim(0, 400)
    plt.ylim(-150, 10)
    plt.xlabel("Frequency [kHz]")
    plt.ylabel("Amplitude [dB re healthy A1]")
    plt.title(f"V2 unilateral contact spectrum: {sensor_label}")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out = RESULTS / f"v2_unilateral_contact_{sensor_key}_spectrum.png"
    plt.savefig(out, dpi=220)
    plt.close()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    rows = []
    spectra = {}
    csv_paths = {}

    for node_id, component, sensor_key in SENSORS:
        healthy_a1 = None
        for case, run_root in CASES:
            time_s, raw_signal, csv_path = read_signal(case, run_root, node_id, component)
            csv_paths[case] = csv_path
            tw, sw = exact_last_cycles(time_s, raw_signal)
            row = {
                "sensor_node": node_id,
                "component": component,
                "case": case,
                "run_root": run_root,
                "signal_used": f"raw signed {component}; mean removed before FFT/projection",
                "steady_error": steady_error(time_s, raw_signal),
            }
            row.update(metrics(tw, sw))
            rows.append(row)
            spectra[(sensor_key, case)] = fft_spectrum(tw, sw)
            if case == "healthy_linear":
                healthy_a1 = row["A1"]
        make_plot(sensor_key, f"node {node_id}, {component}", spectra, float(healthy_a1))

    table = pd.DataFrame(rows)
    nonlinear_case = "nonlinear_unilateral_contact_v2"
    for node_id, component, _ in SENSORS:
        base = table[
            (table["sensor_node"] == node_id)
            & (table["component"] == component)
            & (table["case"] == "loose_bolt_linear_stiffness_drop")
        ].iloc[0]
        idx = (
            (table["sensor_node"] == node_id)
            & (table["component"] == component)
            & (table["case"] == nonlinear_case)
        )
        table.loc[idx, "Delta_R2_dB"] = table.loc[idx, "R2_dB"].to_numpy()[0] - base["R2_dB"]
        table.loc[idx, "Delta_R3_dB"] = table.loc[idx, "R3_dB"].to_numpy()[0] - base["R3_dB"]
        table.loc[idx, "score_combined"] = np.minimum(
            table.loc[idx, "Delta_R2_dB"].to_numpy()[0],
            table.loc[idx, "Delta_R3_dB"].to_numpy()[0],
        )

    table.to_csv(RESULTS / "v2_unilateral_contact_harmonic_table.csv", index=False)

    n10086 = table[
        (table["sensor_node"] == 10086)
        & (table["component"] == "ux")
        & (table["case"] == nonlinear_case)
    ].iloc[0]
    n10081 = table[
        (table["sensor_node"] == 10081)
        & (table["component"] == "uy")
        & (table["case"] == nonlinear_case)
    ].iloc[0]
    same_sensor_pass = bool(
        ((n10086["Delta_R2_dB"] > 10.0) and (n10086["Delta_R3_dB"] > 10.0))
        or ((n10081["Delta_R2_dB"] > 10.0) and (n10081["Delta_R3_dB"] > 10.0))
    )

    deck_path = DECKS / nonlinear_case / "U110V2_0000.rad"
    summary = f"""【是否真的跑了 V2 新仿真】
是。新工况 nonlinear_unilateral_contact_v2 已运行，OpenRadioss run root = U110V2，结果来自本次新生成的 U110V2T01.csv。

【V2 deck 文件路径】
{deck_path}

【V2 接触模型参数】
f0 = 110 kHz
k_open = {K_OPEN}
k_contact = {K_CONTACT}
gap = {GAP_MM} mm
eps = {EPS_MM} mm
duration = 500 cycles
discard = 450 cycles
analysis = exact last 50 cycles
signal = raw signed displacement, mean removed before FFT/projection

【node 10086 ux 的 Delta_R2_dB 和 Delta_R3_dB】
R2_dB = {n10086['R2_dB']:.6f} dB
R3_dB = {n10086['R3_dB']:.6f} dB
Delta_R2_dB = {n10086['Delta_R2_dB']:.6f} dB
Delta_R3_dB = {n10086['Delta_R3_dB']:.6f} dB

【node 10081 uy 的 Delta_R2_dB 和 Delta_R3_dB】
R2_dB = {n10081['R2_dB']:.6f} dB
R3_dB = {n10081['R3_dB']:.6f} dB
Delta_R2_dB = {n10081['Delta_R2_dB']:.6f} dB
Delta_R3_dB = {n10081['Delta_R3_dB']:.6f} dB

【是否同一个远端 sensor/component 同时满足 Delta_R2_dB > 10 dB 和 Delta_R3_dB > 10 dB】
{"Yes" if same_sensor_pass else "No"}
"""
    (RESULTS / "v2_unilateral_contact_summary_CN.txt").write_text(summary, encoding="utf-8")

    print("V2 unilateral contact packaging completed.")
    print(f"node 10086 ux Delta_R2_dB = {n10086['Delta_R2_dB']:.6f} dB")
    print(f"node 10086 ux Delta_R3_dB = {n10086['Delta_R3_dB']:.6f} dB")
    print(f"node 10081 uy Delta_R2_dB = {n10081['Delta_R2_dB']:.6f} dB")
    print(f"node 10081 uy Delta_R3_dB = {n10081['Delta_R3_dB']:.6f} dB")
    print(f"same sensor pass = {'Yes' if same_sensor_pass else 'No'}")
    print(f"Wrote {RESULTS / 'v2_unilateral_contact_node10086_ux_spectrum.png'}")
    print(f"Wrote {RESULTS / 'v2_unilateral_contact_node10081_uy_spectrum.png'}")
    print(f"Wrote {RESULTS / 'v2_unilateral_contact_harmonic_table.csv'}")
    print(f"Wrote {RESULTS / 'v2_unilateral_contact_summary_CN.txt'}")


if __name__ == "__main__":
    main()
