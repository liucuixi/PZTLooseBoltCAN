from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_staged_openradioss_plate_workflow as staged
import steady_state_can_demo as demo


F0_HZ = 110e3
D0_MM = 1.0e-4
ETA2 = 8.0
ETA3 = 0.5
RUN_ROOT = "P110QDE8"
CASE_NAME = "nonlinear_polynomial_quadratic_dominant_eta2_8"
BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
OUT = BASE / "staged_results" / "stage3c_quadratic_dominant_eta2_8"
RUNS_110 = BASE / "staged_runs" / "110kHz"

BASELINE_CASES = [
    ("healthy_linear", "H110"),
    ("loose_bolt_linear_stiffness_drop", "L110"),
]
SENSORS = [
    (10086, "ux"),
    (10081, "uy"),
]


def sensor_component_column(df: pd.DataFrame, node_id: int, component: str) -> str:
    matches = [
        c for c in df.columns
        if "sensor_top_160_170mm_displacement" in c and f"{node_id}" in c
    ]
    if len(matches) < 3:
        raise RuntimeError(f"Cannot find displacement columns for sensor node {node_id}")
    return matches[{"ux": 0, "uy": 1, "uz": 2}[component]]


def exact_projection(time_s: np.ndarray, signal: np.ndarray, harmonic: int) -> float:
    y = signal - np.mean(signal)
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * F0_HZ * time_s)
    return float(abs(2.0 / len(y) * np.sum(y * kernel)))


def fft_spectrum(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = signal - np.mean(signal)
    dt = float(np.median(np.diff(time_s)))
    freq = np.fft.rfftfreq(len(y), dt)
    amp = np.abs(np.fft.rfft(y)) * 2.0 / len(y)
    return freq, amp


def load_sensor_window(run_root: str, sensor_node: int, component: str) -> tuple[np.ndarray, np.ndarray]:
    csv_path = RUNS_110 / run_root / f"{run_root}T01.csv"
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    col = sensor_component_column(df, sensor_node, component)
    time_s = df["time"].to_numpy(float) * 1e-3
    signal = df[col].to_numpy(float)
    return staged.exact_last_cycles(time_s, signal, F0_HZ)


def harmonic_row(case: str, run_root: str, sensor_node: int, component: str) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    time_s, signal = load_sensor_window(run_root, sensor_node, component)
    a1 = exact_projection(time_s, signal, 1)
    a2 = exact_projection(time_s, signal, 2)
    a3 = exact_projection(time_s, signal, 3)
    r2 = a2 / a1 if a1 > 0 else np.nan
    r3 = a3 / a1 if a1 > 0 else np.nan
    row = {
        "case": case,
        "run_root": run_root,
        "f0_kHz": F0_HZ / 1e3,
        "sensor_node": sensor_node,
        "component": component,
        "signal_used": f"raw signed {component} - mean(raw signed {component})",
        "analysis_window": "exact last 50 cycles",
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "R2": r2,
        "R3": r3,
        "R2_dB": 20.0 * np.log10(r2 + 1e-30),
        "R3_dB": 20.0 * np.log10(r3 + 1e-30),
    }
    return row, fft_spectrum(time_s, signal)


def analyze_and_plot() -> pd.DataFrame:
    rows = []
    spectra: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}

    for sensor_node, component in SENSORS:
        for case, run_root in [*BASELINE_CASES, (CASE_NAME, RUN_ROOT)]:
            row, spectrum = harmonic_row(case, run_root, sensor_node, component)
            rows.append(row)
            spectra[(sensor_node, component, case)] = spectrum

    table = pd.DataFrame(rows)
    for sensor_node, component in SENSORS:
        idx = (table["sensor_node"] == sensor_node) & (table["component"] == component)
        linear = table.loc[idx & (table["case"] == "loose_bolt_linear_stiffness_drop")].iloc[0]
        nlin_idx = idx & (table["case"] == CASE_NAME)
        table.loc[nlin_idx, "Delta_R2_dB"] = table.loc[nlin_idx, "R2_dB"].to_numpy()[0] - linear["R2_dB"]
        table.loc[nlin_idx, "Delta_R3_dB"] = table.loc[nlin_idx, "R3_dB"].to_numpy()[0] - linear["R3_dB"]
        table.loc[idx & (table["case"] != CASE_NAME), "Delta_R2_dB"] = np.nan
        table.loc[idx & (table["case"] != CASE_NAME), "Delta_R3_dB"] = np.nan

    table.to_csv(OUT / "eta2_8_harmonic_table.csv", index=False)

    fig, axes = plt.subplots(len(SENSORS), 1, figsize=(10.8, 8.0), sharex=True, constrained_layout=True)
    if len(SENSORS) == 1:
        axes = [axes]
    for ax, (sensor_node, component) in zip(axes, SENSORS):
        healthy_a1 = float(table.loc[
            (table["sensor_node"] == sensor_node)
            & (table["component"] == component)
            & (table["case"] == "healthy_linear"),
            "A1",
        ].iloc[0])
        for case, _run_root in [*BASELINE_CASES, (CASE_NAME, RUN_ROOT)]:
            freq, amp = spectra[(sensor_node, component, case)]
            ax.plot(freq / 1e3, 20.0 * np.log10(amp / healthy_a1 + 1e-15), lw=1.1, label=case)
        for fc, label in [
            (F0_HZ, "f0 = 110 kHz"),
            (2.0 * F0_HZ, "2f0 = 220 kHz"),
            (3.0 * F0_HZ, "3f0 = 330 kHz"),
        ]:
            ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
            ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top", fontsize=8)
        ax.set_xlim(0, 400)
        ax.set_ylim(-150, 10)
        ax.set_ylabel("Amplitude [dB re healthy A1]")
        ax.set_title(f"sensor {sensor_node}, raw signed {component}, exact last 50 cycles")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Frequency [kHz]")
    fig.savefig(OUT / "eta2_8_far_sensor_spectrum_comparison.png", dpi=260)
    plt.close(fig)
    return table


def write_summary(table: pd.DataFrame, deck_path: Path) -> None:
    def nlin(sensor_node: int, component: str) -> pd.Series:
        return table.loc[
            (table["case"] == CASE_NAME)
            & (table["sensor_node"] == sensor_node)
            & (table["component"] == component)
        ].iloc[0]

    row_10086_ux = nlin(10086, "ux")
    row_10081_uy = nlin(10081, "uy")
    target_r2 = "Yes" if row_10086_ux["Delta_R2_dB"] > 10.0 else "No"
    target_r3 = "Yes" if row_10081_uy["Delta_R3_dB"] > 10.0 else "No"

    summary = (
        "【是否真的跑了新 OpenRadioss 仿真】\n"
        f"Yes。新工况为 {CASE_NAME}，新 run root 为 {RUN_ROOT}。\n\n"
        "【新 deck 文件路径】\n"
        f"{deck_path}\n\n"
        "【关键参数】\n"
        f"d0 = {D0_MM:g} mm\n"
        f"eta2 = {ETA2:g}\n"
        f"eta3 = {ETA3:g}\n\n"
        "【关键数值】\n"
        f"node 10086 ux 的 Delta_R2_dB = {row_10086_ux['Delta_R2_dB']:.6f} dB\n"
        f"node 10086 ux 的 Delta_R3_dB = {row_10086_ux['Delta_R3_dB']:.6f} dB\n"
        f"node 10081 uy 的 Delta_R2_dB = {row_10081_uy['Delta_R2_dB']:.6f} dB\n"
        f"node 10081 uy 的 Delta_R3_dB = {row_10081_uy['Delta_R3_dB']:.6f} dB\n\n"
        "【是否达到目标】\n"
        f"node 10086 ux 的 Delta_R2_dB > 10 dB: {target_r2}\n"
        f"node 10081 uy 的 Delta_R3_dB > 10 dB: {target_r3}\n"
    )
    (OUT / "eta2_8_summary_CN.txt").write_text(summary, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    staged.D0_MM = D0_MM
    staged.configure_demo(F0_HZ)
    demo.D0_MM = D0_MM
    demo.ETA2 = ETA2
    demo.ETA3 = ETA3

    cfg = demo.CaseConfig(
        case=CASE_NAME,
        model="polynomial",
        run_root=RUN_ROOT,
        total_force=staged.TOTAL_FORCE_N,
    )
    row, _spectrum, _patch_nodes = staged.run_case(cfg, F0_HZ, OUT)
    deck_path = Path(row["run_dir"]) / f"{RUN_ROOT}_0000.rad"

    table = analyze_and_plot()
    write_summary(table, deck_path)

    print(table.to_string(index=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
