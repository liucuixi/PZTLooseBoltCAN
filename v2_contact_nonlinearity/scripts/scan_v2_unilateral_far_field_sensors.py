from __future__ import annotations

from pathlib import Path
import re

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
SOURCE_CENTER_MM = np.array([100.0, 10.0])
BOLT_NODE_ID = 900001
STRICT_MIN_DISTANCE_MM = 40.0

CASES = [
    ("healthy_linear", "H110"),
    ("loose_bolt_linear_stiffness_drop", "L110"),
    ("nonlinear_unilateral_contact_v2", "U110V2"),
]
NONLINEAR_CASE = "nonlinear_unilateral_contact_v2"
LINEAR_BASE = "loose_bolt_linear_stiffness_drop"
SENSOR_LABEL = "sensor_top_160_170mm_displacement"


def node_xy(node_id: int) -> tuple[float, float]:
    i = (node_id - 1) % 1000
    j = (node_id - 1) // 1000
    return float(2.0 * i), float(2.0 * j)


def sensor_nodes_from_columns(columns: list[str]) -> list[int]:
    nodes = set()
    for col in columns:
        if SENSOR_LABEL not in col:
            continue
        match = re.search(rf"{re.escape(SENSOR_LABEL)}\s+(\d+)", col)
        if match:
            nodes.add(int(match.group(1)))
    return sorted(nodes)


def displacement_cols(columns: list[str], node_id: int) -> dict[str, str]:
    pattern = re.compile(rf"{re.escape(SENSOR_LABEL)}\s+{node_id}\s+")
    matches = [c for c in columns if pattern.search(c)]
    if len(matches) < 2:
        raise RuntimeError(f"Cannot find ux/uy for sensor node {node_id}.")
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


def load_headers() -> tuple[dict[str, pd.DataFrame], list[int]]:
    raw: dict[str, pd.DataFrame] = {}
    nodes: list[int] | None = None
    for case, root in CASES:
        csv_path = DECKS / case / f"{root}T01.csv"
        header = pd.read_csv(csv_path, nrows=0)
        case_nodes = sensor_nodes_from_columns(list(header.columns))
        nodes = case_nodes if nodes is None else sorted(set(nodes).intersection(case_nodes))
        usecols = ["time"]
        for nid in case_nodes:
            cols = displacement_cols(list(header.columns), nid)
            usecols.extend([cols["ux"], cols["uy"]])
        raw[case] = pd.read_csv(csv_path, usecols=usecols)
    return raw, nodes or []


def compute_table() -> tuple[pd.DataFrame, dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]]:
    raw, nodes = load_headers()
    rows = []
    spectra: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}

    for node_id in nodes:
        keep, category, dist = is_far_field(node_id)
        x, y = node_xy(node_id)
        for component in ["ux", "uy"]:
            for case, _ in CASES:
                df = raw[case]
                cols = displacement_cols(list(df.columns), node_id)
                time_s = df["time"].to_numpy(float) * 1e-3
                signal = df[cols[component]].to_numpy(float)
                tw, sw = exact_last_cycles(time_s, signal)
                row = {
                    "sensor_id": node_id,
                    "x_mm": x,
                    "y_mm": y,
                    "distance_from_source_mm": dist,
                    "category": category,
                    "included_far_field": keep,
                    "component": component,
                    "case": case,
                    "signal_used": f"raw signed {component}; mean removed before FFT/projection",
                    "steady_error": steady_error(time_s, signal),
                }
                row.update(metrics(tw, sw))
                rows.append(row)
                spectra[(node_id, component, case)] = fft_spectrum(tw, sw)

    table = pd.DataFrame(rows)
    for node_id in nodes:
        for component in ["ux", "uy"]:
            idx = (table["sensor_id"] == node_id) & (table["component"] == component)
            base = table.loc[idx & (table["case"] == LINEAR_BASE)].iloc[0]
            nidx = idx & (table["case"] == NONLINEAR_CASE)
            table.loc[nidx, "Delta_R2_dB"] = table.loc[nidx, "R2_dB"].to_numpy()[0] - base["R2_dB"]
            table.loc[nidx, "Delta_R3_dB"] = table.loc[nidx, "R3_dB"].to_numpy()[0] - base["R3_dB"]
            table.loc[nidx, "score_combined"] = np.minimum(
                table.loc[nidx, "Delta_R2_dB"].to_numpy()[0],
                table.loc[nidx, "Delta_R3_dB"].to_numpy()[0],
            )
    return table, spectra


def plot_spectrum(row: pd.Series, spectra: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]], out_path: Path, title: str) -> None:
    node_id = int(row["sensor_id"])
    component = str(row["component"])
    healthy_a1 = float(row["A1_healthy"])
    plt.figure(figsize=(8.2, 4.8))
    for case, _ in CASES:
        freq, amp = spectra[(node_id, component, case)]
        db = 20.0 * np.log10(amp / healthy_a1 + 1e-15)
        plt.plot(freq / 1e3, db, linewidth=1.2, label=case)
    for mult, label in [(1, "f0"), (2, "2f0"), (3, "3f0")]:
        plt.axvline(mult * F0_HZ / 1e3, color="0.25", linestyle="--", linewidth=0.9)
        plt.text(mult * F0_HZ / 1e3 + 2.0, -8.0, label, fontsize=9)
    plt.xlim(0, 400)
    plt.ylim(-150, 10)
    plt.xlabel("Frequency [kHz]")
    plt.ylabel("Amplitude [dB re healthy A1]")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table, spectra = compute_table()
    out_table = RESULTS / "v2_unilateral_multi_sensor_table.csv"
    table.to_csv(out_table, index=False)

    nl = table[
        (table["case"] == NONLINEAR_CASE)
        & (table["included_far_field"])
        & (~table["category"].str.contains("source|bolt|patch", case=False, na=False))
    ].copy()
    healthy = table[table["case"] == "healthy_linear"][["sensor_id", "component", "A1"]].rename(columns={"A1": "A1_healthy"})
    nl = nl.merge(healthy, on=["sensor_id", "component"], how="left")
    nl["passes_both"] = (nl["Delta_R2_dB"] > 10.0) & (nl["Delta_R3_dB"] > 10.0)

    best_r2 = nl.sort_values("Delta_R2_dB", ascending=False).iloc[0]
    best_r3 = nl.sort_values("Delta_R3_dB", ascending=False).iloc[0]
    best_combined = nl.sort_values("score_combined", ascending=False).iloc[0]
    any_pass = bool(nl["passes_both"].any())

    plot_spectrum(
        best_r2,
        spectra,
        RESULTS / "v2_unilateral_best_R2_spectrum.png",
        f"V2 unilateral best R2: node {int(best_r2['sensor_id'])}, {best_r2['component']}",
    )
    plot_spectrum(
        best_combined,
        spectra,
        RESULTS / "v2_unilateral_best_combined_spectrum.png",
        f"V2 unilateral best combined: node {int(best_combined['sensor_id'])}, {best_combined['component']}",
    )

    summary = f"""【结论】
{"存在同一个远端 sensor/component 同时满足 Delta_R2_dB > 10 dB 和 Delta_R3_dB > 10 dB。" if any_pass else "未找到同一个远端 sensor/component 同时满足 Delta_R2_dB > 10 dB 和 Delta_R3_dB > 10 dB。"}

【best R2 sensor】
node = {int(best_r2['sensor_id'])}
component = {best_r2['component']}
Delta_R2_dB = {best_r2['Delta_R2_dB']:.6f} dB
Delta_R3_dB = {best_r2['Delta_R3_dB']:.6f} dB

【best R3 sensor】
node = {int(best_r3['sensor_id'])}
component = {best_r3['component']}
Delta_R2_dB = {best_r3['Delta_R2_dB']:.6f} dB
Delta_R3_dB = {best_r3['Delta_R3_dB']:.6f} dB

【best combined sensor】
node = {int(best_combined['sensor_id'])}
component = {best_combined['component']}
Delta_R2_dB = {best_combined['Delta_R2_dB']:.6f} dB
Delta_R3_dB = {best_combined['Delta_R3_dB']:.6f} dB
score = {best_combined['score_combined']:.6f} dB

【是否存在同一个远端 sensor/component 同时满足】
Delta_R2_dB > 10 dB: {"Yes" if any_pass else "No"}
Delta_R3_dB > 10 dB: {"Yes" if any_pass else "No"}
"""
    (RESULTS / "v2_unilateral_best_sensor_summary_CN.txt").write_text(summary, encoding="utf-8")

    print("Wrote", out_table)
    print("Wrote", RESULTS / "v2_unilateral_best_sensor_summary_CN.txt")
    print("Wrote", RESULTS / "v2_unilateral_best_R2_spectrum.png")
    print("Wrote", RESULTS / "v2_unilateral_best_combined_spectrum.png")
    print(f"best_R2 node={int(best_r2['sensor_id'])} component={best_r2['component']} Delta_R2_dB={best_r2['Delta_R2_dB']:.6f} Delta_R3_dB={best_r2['Delta_R3_dB']:.6f}")
    print(f"best_R3 node={int(best_r3['sensor_id'])} component={best_r3['component']} Delta_R2_dB={best_r3['Delta_R2_dB']:.6f} Delta_R3_dB={best_r3['Delta_R3_dB']:.6f}")
    print(f"best_combined node={int(best_combined['sensor_id'])} component={best_combined['component']} score={best_combined['score_combined']:.6f}")
    print("passes_both =", "Yes" if any_pass else "No")


if __name__ == "__main__":
    main()
