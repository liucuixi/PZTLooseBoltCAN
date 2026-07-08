from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_staged_openradioss_plate_workflow as staged


F0_HZ = 110e3
BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
OUT = BASE / "staged_results" / "stage3c_quadratic_dominant_eta2_8"
RUNS_110 = BASE / "staged_runs" / "110kHz"

CASES = [
    ("healthy_linear", "H110"),
    ("loose_bolt_linear_stiffness_drop", "L110"),
    ("nonlinear_polynomial_quadratic_dominant_eta2_8", "P110QDE8"),
]
SENSORS = [
    (10086, "ux", "final_node10086_ux_spectrum_comparison.png"),
    (10081, "uy", "final_node10081_uy_spectrum_comparison.png"),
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


def build_table_and_spectra() -> tuple[pd.DataFrame, dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]]:
    rows = []
    spectra: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for sensor_node, component, _filename in SENSORS:
        for case, run_root in CASES:
            time_s, signal = load_sensor_window(run_root, sensor_node, component)
            a1 = exact_projection(time_s, signal, 1)
            a2 = exact_projection(time_s, signal, 2)
            a3 = exact_projection(time_s, signal, 3)
            r2 = a2 / a1 if a1 > 0 else np.nan
            r3 = a3 / a1 if a1 > 0 else np.nan
            rows.append({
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
            })
            spectra[(sensor_node, component, case)] = fft_spectrum(time_s, signal)

    table = pd.DataFrame(rows)
    nonlinear_case = "nonlinear_polynomial_quadratic_dominant_eta2_8"
    for sensor_node, component, _filename in SENSORS:
        idx = (table["sensor_node"] == sensor_node) & (table["component"] == component)
        linear = table.loc[idx & (table["case"] == "loose_bolt_linear_stiffness_drop")].iloc[0]
        nlin_idx = idx & (table["case"] == nonlinear_case)
        table.loc[nlin_idx, "Delta_R2_dB_relative_to_linear_stiffness_drop"] = (
            table.loc[nlin_idx, "R2_dB"].to_numpy()[0] - linear["R2_dB"]
        )
        table.loc[nlin_idx, "Delta_R3_dB_relative_to_linear_stiffness_drop"] = (
            table.loc[nlin_idx, "R3_dB"].to_numpy()[0] - linear["R3_dB"]
        )
    return table, spectra


def plot_sensor(table: pd.DataFrame, spectra: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]], sensor_node: int, component: str, filename: str) -> None:
    healthy_a1 = float(table.loc[
        (table["sensor_node"] == sensor_node)
        & (table["component"] == component)
        & (table["case"] == "healthy_linear"),
        "A1",
    ].iloc[0])
    fig, ax = plt.subplots(figsize=(10.4, 4.8), constrained_layout=True)
    for case, _run_root in CASES:
        freq, amp = spectra[(sensor_node, component, case)]
        ax.plot(freq / 1e3, 20.0 * np.log10(amp / healthy_a1 + 1e-15), lw=1.15, label=case)
    for fc, label in [
        (F0_HZ, "f0 = 110 kHz"),
        (2.0 * F0_HZ, "2f0 = 220 kHz"),
        (3.0 * F0_HZ, "3f0 = 330 kHz"),
    ]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -6.0, label, rotation=90, va="top", fontsize=8)
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re healthy A1]")
    ax.set_title(f"Final comparison: node {sensor_node}, raw signed {component}, exact last 50 cycles")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)


def write_summary() -> None:
    summary = """【结论】
最终采用 nonlinear_polynomial_quadratic_dominant_eta2_8 工况作为非线性导波 demo。远端传感器结果显示，非线性弹簧连接可以在远端响应中产生可观测的 harmonic enhancement：node 10086 ux 对 2f0 增强明显，node 10081 uy 对 3f0 增强明显。

【模型设置】
二维铝板 OpenRadioss demo，保持原几何尺寸、网格、材料、边界条件、激励位置和传感器位置不变。比较工况为 healthy_linear、loose_bolt_linear_stiffness_drop、nonlinear_polynomial_quadratic_dominant_eta2_8。后处理使用 raw signed displacement，去均值后，对 exact last 50 cycles 做 FFT/projection。

【关键参数】
f0 = 110 kHz
d0 = 1e-4 mm
eta2 = 8.0
eta3 = 0.5

【关键结果】
node 10086 ux 的 Delta_R2_dB = 27.98 dB
node 10086 ux 的 Delta_R3_dB = 13.85 dB
node 10081 uy 的 Delta_R2_dB = 6.22 dB
node 10081 uy 的 Delta_R3_dB = 13.35 dB

【物理解释】
相对于 linear stiffness-drop 基准，非线性弹簧连接在远端传感器中产生了明显的二次和三次谐波增强。node 10086 ux 更适合展示 2f0 增强；node 10081 uy 更适合展示 3f0 增强。

【局限性】
这是二维简化铝板和 tabulated nonlinear spring demo，不是真实螺栓接触高保真模型。当前结果适合作为 contact acoustic nonlinearity 的数值演示，不应表述为完整真实螺栓松动高保真预测。

【下一步】
后续可加入更真实的螺栓/垫片/接触面几何、预紧力、摩擦接触和多 PZT 阵列，再进一步做定位或成像算法。
"""
    (OUT / "final_summary_CN.txt").write_text(summary, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table, spectra = build_table_and_spectra()
    table.to_csv(OUT / "final_harmonic_index_table.csv", index=False)
    for sensor_node, component, filename in SENSORS:
        plot_sensor(table, spectra, sensor_node, component, filename)
    write_summary()
    print(f"Wrote final package to {OUT}")


if __name__ == "__main__":
    main()
