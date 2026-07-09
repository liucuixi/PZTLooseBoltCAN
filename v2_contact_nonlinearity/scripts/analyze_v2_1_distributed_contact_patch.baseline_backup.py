from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "v2_contact_nonlinearity"
DECKS = V2 / "decks"
OUT = V2 / "results" / "v2_1_distributed_contact_patch"

F0_HZ = 110e3
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200
SOURCE_CENTER_MM = np.array([100.0, 10.0])
BOLT_NODE_ID = 900001
STRICT_MIN_DISTANCE_MM = 40.0
SENSOR_LABEL = "sensor_top_160_170mm_displacement"

CASES = [
    ("healthy_linear", "H110"),
    ("loose_bolt_linear_stiffness_drop", "L110"),
    ("v2_1_distributed_unilateral_contact_patch", "U21DIST"),
]
NONLINEAR_CASE = "v2_1_distributed_unilateral_contact_patch"
LINEAR_BASE = "loose_bolt_linear_stiffness_drop"


def node_xy(node_id: int) -> tuple[float, float]:
    i = (node_id - 1) % 1000
    j = (node_id - 1) // 1000
    return float(2.0 * i), float(2.0 * j)


def sensor_nodes(columns: list[str]) -> list[int]:
    out = set()
    for col in columns:
        match = re.search(rf"{re.escape(SENSOR_LABEL)}\s+(\d+)", col)
        if match:
            out.add(int(match.group(1)))
    return sorted(out)


def displacement_cols(columns: list[str], node_id: int) -> dict[str, str]:
    pattern = re.compile(rf"{re.escape(SENSOR_LABEL)}\s+{node_id}\s+")
    matches = [c for c in columns if pattern.search(c)]
    if len(matches) < 2:
        raise RuntimeError(f"Cannot find ux/uy columns for node {node_id}")
    return {"ux": matches[0], "uy": matches[1]}


def is_far_field(node_id: int) -> tuple[bool, str, float]:
    if node_id == BOLT_NODE_ID:
        return False, "excluded_bolt_node", 0.0
    x, y = node_xy(node_id)
    dist = float(np.linalg.norm(np.array([x, y]) - SOURCE_CENTER_MM))
    if dist < STRICT_MIN_DISTANCE_MM:
        return False, "excluded_near_source_or_patch", dist
    return True, "far_field_sensor", dist


def exact_last_cycles(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    t_start = float(t[-1]) - duration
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
    return np.fft.rfftfreq(len(signal), dt), np.abs(np.fft.rfft(signal)) * 2.0 / len(signal)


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


def load_data() -> tuple[dict[str, pd.DataFrame], list[int]]:
    raw = {}
    common_nodes: set[int] | None = None
    for case, root in CASES:
        csv_path = DECKS / case / f"{root}T01.csv"
        header = pd.read_csv(csv_path, nrows=0)
        nodes = sensor_nodes(list(header.columns))
        common_nodes = set(nodes) if common_nodes is None else common_nodes.intersection(nodes)
        usecols = ["time"]
        for node in nodes:
            cols = displacement_cols(list(header.columns), node)
            usecols.extend([cols["ux"], cols["uy"]])
        raw[case] = pd.read_csv(csv_path, usecols=usecols)
    return raw, sorted(common_nodes or [])


def analyze() -> tuple[pd.DataFrame, dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]]:
    raw, nodes = load_data()
    rows = []
    spectra = {}
    for node in nodes:
        keep, category, dist = is_far_field(node)
        x, y = node_xy(node)
        for component in ["ux", "uy"]:
            for case, _ in CASES:
                df = raw[case]
                cols = displacement_cols(list(df.columns), node)
                time_s = df["time"].to_numpy(float) * 1e-3
                signal = df[cols[component]].to_numpy(float)
                tw, sw = exact_last_cycles(time_s, signal)
                row = {
                    "sensor_id": node,
                    "x_mm": x,
                    "y_mm": y,
                    "distance_from_source_mm": dist,
                    "category": category,
                    "included_far_field": keep,
                    "component": component,
                    "case": case,
                    "steady_error": steady_error(time_s, signal),
                    "signal_used": f"raw signed {component}; mean removed before FFT/projection",
                }
                row.update(metrics(tw, sw))
                rows.append(row)
                spectra[(node, component, case)] = fft_spectrum(tw, sw)

    table = pd.DataFrame(rows)
    for node in nodes:
        for component in ["ux", "uy"]:
            idx = (table["sensor_id"] == node) & (table["component"] == component)
            base = table.loc[idx & (table["case"] == LINEAR_BASE)].iloc[0]
            nidx = idx & (table["case"] == NONLINEAR_CASE)
            table.loc[nidx, "Delta_R2_dB"] = table.loc[nidx, "R2_dB"].to_numpy()[0] - base["R2_dB"]
            table.loc[nidx, "Delta_R3_dB"] = table.loc[nidx, "R3_dB"].to_numpy()[0] - base["R3_dB"]
            table.loc[nidx, "passes_second_harmonic_standard"] = (
                (table.loc[nidx, "Delta_R2_dB"].to_numpy()[0] > 10.0)
                and (table.loc[nidx, "steady_error"].to_numpy()[0] < 1e-2)
            )
    return table, spectra


def plot_best(best: pd.Series, spectra: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]], out_path: Path) -> None:
    node = int(best["sensor_id"])
    component = str(best["component"])
    healthy_a1 = float(best["A1_healthy"])
    plt.figure(figsize=(8.2, 4.8))
    for case, _ in CASES:
        freq, amp = spectra[(node, component, case)]
        db = 20.0 * np.log10(amp / healthy_a1 + 1e-15)
        plt.plot(freq / 1e3, db, linewidth=1.2, label=case)
    for mult, label in [(1, "f0"), (2, "2f0"), (3, "3f0")]:
        plt.axvline(mult * F0_HZ / 1e3, color="0.25", linestyle="--", linewidth=0.9)
        plt.text(mult * F0_HZ / 1e3 + 2.0, -8.0, label, fontsize=9)
    plt.xlim(0, 400)
    plt.ylim(-150, 10)
    plt.xlabel("Frequency [kHz]")
    plt.ylabel("Amplitude [dB re healthy A1]")
    plt.title(f"V2.1 distributed contact best 2f0: node {node}, {component}")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def contact_source_status() -> str:
    pair_path = DECKS / NONLINEAR_CASE / "distributed_contact_pairs.csv"
    if not pair_path.exists():
        return "未找到 distributed_contact_pairs.csv，无法确认源处 pair 设置。"
    return f"已生成分布式 contact patch，node pair 数 = {len(pd.read_csv(pair_path))}。"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table, spectra = analyze()
    nonlinear = table[
        (table["case"] == NONLINEAR_CASE)
        & (table["included_far_field"])
        & (~table["category"].str.contains("source|bolt|patch", case=False, na=False))
    ].copy()
    healthy = table[table["case"] == "healthy_linear"][["sensor_id", "component", "A1"]].rename(
        columns={"A1": "A1_healthy"}
    )
    nonlinear = nonlinear.merge(healthy, on=["sensor_id", "component"], how="left")
    nonlinear = nonlinear.sort_values(
        ["passes_second_harmonic_standard", "Delta_R2_dB"],
        ascending=[False, False],
    )
    out_table = OUT / "v2_1_distributed_contact_far_field_table.csv"
    nonlinear.to_csv(out_table, index=False)
    best = nonlinear.iloc[0]
    passed = bool(best["passes_second_harmonic_standard"])
    plot_best(best, spectra, OUT / "v2_1_distributed_contact_best_R2_spectrum.png")

    pair_csv = DECKS / NONLINEAR_CASE / "distributed_contact_pairs.csv"
    pair_count = len(pd.read_csv(pair_csv)) if pair_csv.exists() else 0
    summary = f"""【结论】
{"V2.1 找到远端 2f0 增强点。" if passed else "V2.1 未找到满足标准的远端 2f0 增强点。"}

【是否真的跑了新 OpenRadioss 仿真】
是。新工况 {NONLINEAR_CASE} 已运行，run root = U21DIST。

【distributed contact patch 设置】
contact patch node pair 数 = {pair_count}
每根 spring 使用同一个 smooth unilateral/breathing contact law。
k_open_total = 0.005，k_contact_total = 0.5，按 {pair_count} 根 spring 平均缩放。
gap = 5e-5 mm，eps = 1e-6 mm。

【最佳远端 2f0 传感器】
node = {int(best['sensor_id'])}
component = {best['component']}
R2_dB = {best['R2_dB']:.6f} dB
Delta_R2_dB = {best['Delta_R2_dB']:.6f} dB
steady_error = {best['steady_error']:.6g}

【是否通过】
标准：Delta_R2_dB > 10 dB 且 steady_error < 1e-2
结果：{"Yes" if passed else "No"}

【如果失败，说明是否仍然是源处有 2f0 但远端不可观测】
{contact_source_status()}
{"当前最佳远端 Delta_R2_dB 仍未超过 10 dB，说明在已导出的远端传感器中二次谐波仍不可作为通过结果。" if not passed else "远端 2f0 已达到通过标准。"}
"""
    (OUT / "v2_1_distributed_contact_summary_CN.txt").write_text(summary, encoding="utf-8")

    print("Wrote", out_table)
    print("Wrote", OUT / "v2_1_distributed_contact_best_R2_spectrum.png")
    print("Wrote", OUT / "v2_1_distributed_contact_summary_CN.txt")
    print(f"best node={int(best['sensor_id'])} component={best['component']} R2_dB={best['R2_dB']:.6f} Delta_R2_dB={best['Delta_R2_dB']:.6f} steady_error={best['steady_error']:.6g}")
    print("passed=", "Yes" if passed else "No")


if __name__ == "__main__":
    main()
