from __future__ import annotations

import sys
from pathlib import Path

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
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200
BOLT_NODE_ID = 900001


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
    return t_exact, y_exact


def projection(time_s: np.ndarray, signal: np.ndarray, harmonic: int) -> float:
    y = signal - np.mean(signal)
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * F0_HZ * time_s)
    return float(abs(2.0 / len(y) * np.sum(y * kernel)))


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


def first_component_cols(df: pd.DataFrame, label: str, node_ids: list[int]) -> list[str]:
    cols: list[str] = []
    for nid in node_ids:
        matches = [c for c in df.columns if label in c and str(nid) in c]
        if not matches:
            raise RuntimeError(f"Cannot find {label} columns for node {nid}")
        cols.append(matches[0])
    return cols


def sensor_col(df: pd.DataFrame, node_id: int, component: str) -> str:
    matches = [c for c in df.columns if "sensor_top_160_170mm_displacement" in c and str(node_id) in c]
    if len(matches) < 2:
        raise RuntimeError(f"Cannot find sensor columns for node {node_id}")
    return matches[0 if component == "ux" else 1]


def find_patch_nodes(df: pd.DataFrame) -> list[int]:
    cols = [c for c in df.columns if "loose_bolt_contact_patch_displacement" in c]
    node_ids: list[int] = []
    for col in cols:
        tokens = col.replace("(", " ").replace(")", " ").replace(",", " ").split()
        for token in tokens:
            if token.isdigit():
                nid = int(token)
                if nid != BOLT_NODE_ID and nid not in node_ids:
                    node_ids.append(nid)
    return node_ids


def contact_law(d_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    compression = 0.5 * ((d_mm - GAP_MM) + np.sqrt((d_mm - GAP_MM) ** 2 + EPS_MM**2))
    force = K_OPEN * d_mm + K_CONTACT * compression
    return compression, force


def main() -> None:
    results_dir = V2 / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = V2 / "decks" / "nonlinear_unilateral_contact_v2" / "U110V2T01.csv"
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]

    time_s = df["time"].to_numpy(float) * 1e-3
    patch_nodes = find_patch_nodes(df)
    bolt_col = first_component_cols(df, "loose_bolt_contact_patch_displacement", [BOLT_NODE_ID])[0]
    patch_cols = first_component_cols(df, "loose_bolt_contact_patch_displacement", patch_nodes)

    bolt_ux = df[bolt_col].to_numpy(float)
    patch_mean_ux = df[patch_cols].mean(axis=1).to_numpy(float)
    d_full = bolt_ux - patch_mean_ux

    node10086_ux = df[sensor_col(df, 10086, "ux")].to_numpy(float)
    node10081_uy = df[sensor_col(df, 10081, "uy")].to_numpy(float)

    tw, d = exact_last_cycles(time_s, d_full)
    compression, f_contact = contact_law(d)
    _, ux10086 = exact_last_cycles(time_s, node10086_ux)
    _, uy10081 = exact_last_cycles(time_s, node10081_uy)

    d_minus_gap = d - GAP_MM
    f_linear_open = K_OPEN * d
    f_contact_max = float(np.max(np.abs(f_contact)))
    f_linear_open_max = float(np.max(np.abs(f_linear_open)))
    activation = {
        "d_max": float(np.max(d)),
        "d_min": float(np.min(d)),
        "gap": GAP_MM,
        "eps": EPS_MM,
        "max(d-gap)": float(np.max(d_minus_gap)),
        "min(d-gap)": float(np.min(d_minus_gap)),
        "compression_max": float(np.max(compression)),
        "compression_mean": float(np.mean(compression)),
        "contact_active_ratio_percent": float(100.0 * np.mean(d > GAP_MM)),
        "F_contact_max": f_contact_max,
        "F_linear_open_max": f_linear_open_max,
        "F_contact_ratio": f_contact_max / f_linear_open_max if f_linear_open_max > 0 else np.nan,
    }

    harmonic_rows = []
    for name, signal in [
        ("connection_relative_displacement_d", d),
        ("compression", compression),
        ("reconstructed_F_contact", f_contact),
        ("sensor_node10086_ux", ux10086),
        ("sensor_node10081_uy", uy10081),
    ]:
        row = {"signal": name}
        row.update(harmonic_metrics(tw, signal))
        harmonic_rows.append(row)

    rows = []
    for key, value in activation.items():
        rows.append({"section": "contact_activation", "quantity": key, "value": value})
    for row in harmonic_rows:
        for key in ["A1", "A2", "A3", "R2", "R3", "R2_dB", "R3_dB"]:
            rows.append({"section": "harmonic", "quantity": f"{row['signal']}:{key}", "value": row[key]})

    out_csv = results_dir / "v2_contact_activation_diagnostic.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    h = pd.DataFrame(harmonic_rows)
    contact_active_ratio = activation["contact_active_ratio_percent"]
    f_contact_ratio = activation["F_contact_ratio"]
    f_has_harmonics = bool(
        h.loc[h["signal"] == "reconstructed_F_contact", "R2_dB"].iloc[0] > -40.0
        or h.loc[h["signal"] == "reconstructed_F_contact", "R3_dB"].iloc[0] > -40.0
    )
    sensor_has_harmonics = bool(
        h.loc[h["signal"].str.startswith("sensor_"), "R2_dB"].max() > -80.0
        or h.loc[h["signal"].str.startswith("sensor_"), "R3_dB"].max() > -80.0
    )

    if contact_active_ratio < 10.0:
        judgement = "contact_active_ratio < 10%，gap 偏大或接触几乎没有闭合。"
    elif f_contact_ratio < 1.0:
        judgement = "F_contact_ratio < 1，k_contact 相对开口线性刚度贡献偏弱。"
    elif not f_has_harmonics:
        judgement = "F_contact(t) 自身没有明显 2f0/3f0，接触源没有有效激活。"
    elif not sensor_has_harmonics:
        judgement = "F_contact(t) 有谐波，但远端传感器没有，主要是传播/观测问题。"
    else:
        judgement = "接触源和远端传感器均有可观测谐波。"

    summary = f"""【接触激活诊断】
d_max = {activation['d_max']:.10g} mm
d_min = {activation['d_min']:.10g} mm
gap = {activation['gap']:.10g} mm
eps = {activation['eps']:.10g} mm
max(d-gap) = {activation['max(d-gap)']:.10g} mm
min(d-gap) = {activation['min(d-gap)']:.10g} mm
compression_max = {activation['compression_max']:.10g} mm
compression_mean = {activation['compression_mean']:.10g} mm
contact_active_ratio = {activation['contact_active_ratio_percent']:.6f} %
F_contact_max = {activation['F_contact_max']:.10g}
F_linear_open_max = {activation['F_linear_open_max']:.10g}
F_contact_ratio = {activation['F_contact_ratio']:.6f}

【谐波诊断】
d(t): R2_dB = {h.loc[h['signal'] == 'connection_relative_displacement_d', 'R2_dB'].iloc[0]:.6f} dB, R3_dB = {h.loc[h['signal'] == 'connection_relative_displacement_d', 'R3_dB'].iloc[0]:.6f} dB
compression(t): R2_dB = {h.loc[h['signal'] == 'compression', 'R2_dB'].iloc[0]:.6f} dB, R3_dB = {h.loc[h['signal'] == 'compression', 'R3_dB'].iloc[0]:.6f} dB
F_contact(t): R2_dB = {h.loc[h['signal'] == 'reconstructed_F_contact', 'R2_dB'].iloc[0]:.6f} dB, R3_dB = {h.loc[h['signal'] == 'reconstructed_F_contact', 'R3_dB'].iloc[0]:.6f} dB
node10086 ux(t): R2_dB = {h.loc[h['signal'] == 'sensor_node10086_ux', 'R2_dB'].iloc[0]:.6f} dB, R3_dB = {h.loc[h['signal'] == 'sensor_node10086_ux', 'R3_dB'].iloc[0]:.6f} dB
node10081 uy(t): R2_dB = {h.loc[h['signal'] == 'sensor_node10081_uy', 'R2_dB'].iloc[0]:.6f} dB, R3_dB = {h.loc[h['signal'] == 'sensor_node10081_uy', 'R3_dB'].iloc[0]:.6f} dB

【判断】
{judgement}
"""
    out_txt = results_dir / "v2_contact_activation_summary_CN.txt"
    out_txt.write_text(summary, encoding="utf-8")

    print("Wrote", out_csv)
    print("Wrote", out_txt)
    print("contact_active_ratio_percent =", f"{contact_active_ratio:.6f}")
    print("F_contact_ratio =", f"{f_contact_ratio:.6f}")
    print("judgement_written_to_summary = yes")


if __name__ == "__main__":
    main()
