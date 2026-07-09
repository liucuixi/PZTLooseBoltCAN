from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
V2 = ROOT / "v2_contact_nonlinearity"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import steady_state_can_demo as demo  # noqa: E402


F0_HZ = 110e3
K_OPEN = 0.005
K_CONTACT = 0.5
GAP_MM = 5e-5
EPS_MM = 1e-6
DURATION_CYCLES = 500
DISCARD_CYCLES = 450
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200
BOLT_NODE_ID = 900001
SOURCE_CENTER = np.array([100.0, 10.0])
STRICT_MIN_DISTANCE_MM = 40.0

CASES = [
    ("healthy_linear", "H110"),
    ("loose_bolt_linear_stiffness_drop", "L110"),
    ("nonlinear_unilateral_contact_v2", "U110V2"),
]
SENSOR_NODES = [10081, 10082, 10083, 10084, 10085, 10086]


def exact_window(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    t_end = float(t[-1])
    t_start = t_end - duration
    n = ANALYSIS_CYCLES * SAMPLES_PER_CYCLE
    t_exact = t_start + np.arange(n) * (duration / n)
    return t_exact, np.interp(t_exact, t, y)


def exact_window_ending(time_s: np.ndarray, signal: np.ndarray, end_time_s: float) -> np.ndarray:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    t_start = end_time_s - duration
    n = ANALYSIS_CYCLES * SAMPLES_PER_CYCLE
    t_exact = t_start + np.arange(n) * (duration / n)
    return np.interp(t_exact, t, y)


def projection(time_s: np.ndarray, signal: np.ndarray, harmonic: int) -> float:
    y = signal - np.mean(signal)
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * F0_HZ * time_s)
    return float(abs(2.0 / len(y) * np.sum(y * kernel)))


def fft_spectrum(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = signal - np.mean(signal)
    dt = float(np.median(np.diff(time_s)))
    return np.fft.rfftfreq(len(y), dt), np.abs(np.fft.rfft(y)) * 2.0 / len(y)


def node_xy(node_id: int) -> tuple[float, float]:
    i = (node_id - 1) % 1000
    j = (node_id - 1) // 1000
    return float(2.0 * i), float(2.0 * j)


def displacement_columns(df: pd.DataFrame, label: str, node_id: int) -> dict[str, str]:
    matches = [c for c in df.columns if label in c and str(node_id) in c]
    if len(matches) < 2:
        raise RuntimeError(f"Cannot find ux/uy columns for node {node_id} under {label}")
    return {"ux": matches[0], "uy": matches[1]}


def patch_ux_columns(df: pd.DataFrame) -> tuple[str | None, list[str]]:
    cols = [c for c in df.columns if "loose_bolt_contact_patch_displacement" in c]
    bolt = [c for c in cols if str(BOLT_NODE_ID) in c]
    ux_cols = []
    for node_id in demo.SENSOR_NODE_IDS:
        pass
    # DEF node output is ux, uy, uz, rx, ry, rz per node. Use columns ending in each
    # patch node id by ordered occurrence: first match is ux.
    patch_nodes = []
    for c in cols:
        for token in c.replace("(", " ").replace(")", " ").replace(",", " ").split():
            if token.isdigit():
                nid = int(token)
                if nid != BOLT_NODE_ID and nid not in patch_nodes:
                    patch_nodes.append(nid)
    for nid in patch_nodes:
        matches = [c for c in cols if str(nid) in c]
        if matches:
            ux_cols.append(matches[0])
    bolt_col = bolt[0] if bolt else None
    return bolt_col, ux_cols


def reconstructed_contact_force(d_mm: np.ndarray) -> np.ndarray:
    compression = 0.5 * ((d_mm - GAP_MM) + np.sqrt((d_mm - GAP_MM) ** 2 + EPS_MM**2))
    return K_OPEN * d_mm + K_CONTACT * compression


def actual_spring_force_columns(df: pd.DataFrame) -> list[str]:
    candidates = []
    for c in df.columns:
        cl = c.lower()
        if "spring" in cl and ("force" in cl or "fx" in cl or "def" in cl):
            candidates.append(c)
    return candidates


def load_case(case: str, run_root: str) -> pd.DataFrame:
    csv_path = V2 / "decks" / case / f"{run_root}T01.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run OpenRadioss for {case} first, then convert T01 to CSV."
        )
    df = pd.read_csv(csv_path)
    return df.loc[:, ~df.columns.str.match(r"^Unnamed")]


def harmonic_metrics(time_s: np.ndarray, signal: np.ndarray) -> dict[str, float]:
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


def steady_error(time_s: np.ndarray, signal: np.ndarray) -> float:
    duration = ANALYSIS_CYCLES / F0_HZ
    t_end = float(np.max(time_s))
    last = exact_window_ending(time_s, signal, t_end)
    prev = exact_window_ending(time_s, signal, t_end - duration)
    last = last - np.mean(last)
    prev = prev - np.mean(prev)
    denom = np.linalg.norm(last)
    return float(np.linalg.norm(last - prev) / denom) if denom > 0 else np.nan


def analyze() -> tuple[pd.DataFrame, pd.DataFrame, dict, str]:
    results_dir = V2 / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw = {case: load_case(case, root) for case, root in CASES}
    rows = []
    spectra = {}
    for node in SENSOR_NODES:
        x, y = node_xy(node)
        distance = float(np.linalg.norm(np.array([x, y]) - SOURCE_CENTER))
        category = "far_field_sensor"
        if node == BOLT_NODE_ID or distance < STRICT_MIN_DISTANCE_MM:
            category = "excluded_near_source_or_bolt"
        for component in ["ux", "uy"]:
            for case, run_root in CASES:
                df = raw[case]
                cols = displacement_columns(df, "sensor_top_160_170mm_displacement", node)
                time_s = df["time"].to_numpy(float) * 1e-3
                signal = df[cols[component]].to_numpy(float)
                tw, sw = exact_window(time_s, signal)
                row = {
                    "case": case,
                    "run_root": run_root,
                    "sensor_id": node,
                    "x_mm": x,
                    "y_mm": y,
                    "distance_from_source_mm": distance,
                    "category": category,
                    "component": component,
                    "steady_error": steady_error(time_s, signal),
                    "signal_used": f"raw signed {component} - mean(raw signed {component})",
                }
                row.update(harmonic_metrics(tw, sw))
                rows.append(row)
                spectra[(node, component, case)] = fft_spectrum(tw, sw)

    table = pd.DataFrame(rows)
    nonlinear_case = "nonlinear_unilateral_contact_v2"
    for node in SENSOR_NODES:
        for component in ["ux", "uy"]:
            idx = (table["sensor_id"] == node) & (table["component"] == component)
            linear = table.loc[idx & (table["case"] == "loose_bolt_linear_stiffness_drop")].iloc[0]
            nidx = idx & (table["case"] == nonlinear_case)
            table.loc[nidx, "Delta_R2_dB"] = table.loc[nidx, "R2_dB"].to_numpy()[0] - linear["R2_dB"]
            table.loc[nidx, "Delta_R3_dB"] = table.loc[nidx, "R3_dB"].to_numpy()[0] - linear["R3_dB"]
            table.loc[nidx, "score_combined"] = np.minimum(
                table.loc[nidx, "Delta_R2_dB"].to_numpy()[0],
                table.loc[nidx, "Delta_R3_dB"].to_numpy()[0],
            )
    table.to_csv(results_dir / "v2_harmonic_index_table.csv", index=False)

    strict = table[
        (table["case"] == nonlinear_case)
        & (table["category"] == "far_field_sensor")
    ].copy()
    strict["passes_strict_standard"] = (
        (strict["Delta_R2_dB"] > 10.0)
        & (strict["Delta_R3_dB"] > 10.0)
        & (strict["steady_error"] < 1e-2)
    )
    strict = strict.sort_values(["passes_strict_standard", "score_combined"], ascending=[False, False])
    strict.to_csv(results_dir / "v2_strict_sensor_selection.csv", index=False)

    if len(strict) and bool(strict.iloc[0]["passes_strict_standard"]):
        best = strict.iloc[0].to_dict()
        conclusion = "V2 通过严格远端传感器标准。"
    elif len(strict):
        best = strict.iloc[0].to_dict()
        conclusion = "No reliable far-field sensor/component found."
    else:
        best = {}
        conclusion = "No reliable far-field sensor/component found."

    force_mode = analyze_source_force(raw[nonlinear_case], best, results_dir)
    plot_best_spectrum(table, spectra, best, results_dir)
    write_summary(best, conclusion, force_mode, results_dir)
    return table, strict, best, conclusion


def analyze_source_force(df: pd.DataFrame, best: dict, results_dir: Path) -> str:
    time_s_full = df["time"].to_numpy(float) * 1e-3
    force_cols = actual_spring_force_columns(df)
    force_mode = "reconstructed"
    if force_cols:
        signal = df[force_cols].sum(axis=1).to_numpy(float)
        force_mode = "actual_solver_output"
    else:
        bolt_col, patch_cols = patch_ux_columns(df)
        if bolt_col is None or not patch_cols:
            raise RuntimeError("Cannot reconstruct contact force: missing bolt/patch displacement history.")
        d = df[bolt_col].to_numpy(float) - df[patch_cols].mean(axis=1).to_numpy(float)
        signal = reconstructed_contact_force(d)

    tw, sw = exact_window(time_s_full, signal)
    metrics = harmonic_metrics(tw, sw)
    pd.DataFrame([{
        "signal": "actual_spring_force" if force_mode == "actual_solver_output" else "reconstructed_F_connection",
        "force_mode": force_mode,
        **metrics,
    }]).to_csv(results_dir / "v2_source_vs_sensor_table.csv", index=False)

    freq, amp = fft_spectrum(tw, sw)
    ref = metrics["A1"] if metrics["A1"] > 0 else 1.0
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    ax.plot(freq / 1e3, 20.0 * np.log10(amp / ref + 1e-15), lw=1.1)
    for fc, label in [(F0_HZ, "f0"), (2 * F0_HZ, "2f0"), (3 * F0_HZ, "3f0")]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top", fontsize=8)
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re A1]")
    ax.set_title(f"V2 contact force spectrum ({force_mode})")
    ax.grid(True, alpha=0.3)
    fig.savefig(results_dir / "v2_contact_force_spectrum.png", dpi=260)
    plt.close(fig)
    return force_mode


def plot_best_spectrum(table: pd.DataFrame, spectra: dict, best: dict, results_dir: Path) -> None:
    if not best:
        return
    node = int(best["sensor_id"])
    component = str(best["component"])
    healthy_a1 = float(table.loc[
        (table["case"] == "healthy_linear")
        & (table["sensor_id"] == node)
        & (table["component"] == component),
        "A1",
    ].iloc[0])
    fig, ax = plt.subplots(figsize=(10.4, 4.8), constrained_layout=True)
    for case, _root in CASES:
        freq, amp = spectra[(node, component, case)]
        ax.plot(freq / 1e3, 20.0 * np.log10(amp / healthy_a1 + 1e-15), lw=1.1, label=case)
    for fc, label in [(F0_HZ, "f0"), (2 * F0_HZ, "2f0"), (3 * F0_HZ, "3f0")]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top", fontsize=8)
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re healthy A1]")
    ax.set_title(f"V2 far-field comparison: node {node}, {component}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(results_dir / "v2_far_field_spectrum_comparison.png", dpi=260)
    plt.close(fig)


def write_summary(best: dict, conclusion: str, force_mode: str, results_dir: Path) -> None:
    actual_force = "Yes" if force_mode == "actual_solver_output" else "No"
    if best:
        best_text = (
            f"node = {int(best['sensor_id'])}\n"
            f"component = {best['component']}\n"
            f"Delta_R2_dB = {best['Delta_R2_dB']:.6f} dB\n"
            f"Delta_R3_dB = {best['Delta_R3_dB']:.6f} dB\n"
            f"score_combined = {best['score_combined']:.6f} dB\n"
            f"steady_error = {best['steady_error']:.6g}\n"
        )
        passed = "Yes" if bool(best.get("passes_strict_standard", False)) else "No"
    else:
        best_text = "No reliable far-field sensor/component found.\n"
        passed = "No"
    summary = f"""【结论】
{conclusion}

【模型设置】
使用 unilateral/breathing contact model，而不是 polynomial spring。

【关键参数】
f0 = 110 kHz
k_open = {K_OPEN:g}
k_contact = {K_CONTACT:g}
gap = {GAP_MM:g} mm
eps = {EPS_MM:g} mm
duration = {DURATION_CYCLES} cycles
discard cycles = {DISCARD_CYCLES}
analysis cycles = {ANALYSIS_CYCLES}

【实际内力输出】
actual spring/contact force history 导出成功: {actual_force}
如果为 No，则当前 CSV 未包含可识别的 /TH/SPRING force 列，v2_source_vs_sensor_table.csv 中的 F_connection 标注为 reconstructed，不作为 solver 直接内力。

【最佳远端传感器】
{best_text}
【是否通过严格标准】
{passed}

【物理解释】
unilateral contact / breathing contact 可以引入偶次和奇次谐波；远端传感器是否能观测到取决于传播路径和方向分量。

【局限性】
这是二维简化铝板 + 等效 contact spring demo；不是真实三维螺栓预紧-摩擦-接触模型；结果用于 proof-of-concept，不是最终高保真模型。
"""
    (results_dir / "v2_best_sensor_summary_CN.txt").write_text(summary, encoding="utf-8")


def main() -> None:
    table, strict, best, conclusion = analyze()
    print(conclusion)
    if best:
        print(strict.head(1).to_string(index=False))
    print(f"Wrote V2 results to {V2 / 'results'}")


if __name__ == "__main__":
    main()
