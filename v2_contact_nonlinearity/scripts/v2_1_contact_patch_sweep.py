from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
V2 = ROOT / "v2_contact_nonlinearity"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(V2 / "scripts") not in sys.path:
    sys.path.insert(0, str(V2 / "scripts"))

import steady_state_can_demo as demo  # noqa: E402
from build_v2_contact_decks import insert_spring_time_history  # noqa: E402


F0_HZ = 110e3
TOTAL_FORCE_N = 1.0
DURATION_CYCLES = 500
RAMP_CYCLES = 20
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200
K_OPEN_TOTAL_DEFAULT = 0.005
K_CONTACT_TOTAL_DEFAULT = 0.5
GAP_DEFAULT = 5e-5
EPS_DEFAULT = 1e-6
BOLT_NODE_ID = 900001
SOURCE_CENTER_MM = np.array([100.0, 10.0])
STRICT_MIN_DISTANCE_MM = 40.0
SENSOR_LABEL = "sensor_top_160_170mm_displacement"
PAIR_LABEL = "distributed_contact_pair_nodes"

SWEEP_ROOT = V2 / "decks" / "v2_1_sweep"
RESULTS_ROOT = V2 / "results" / "v2_1_sweep"


@dataclass(frozen=True)
class PatchConfig:
    case_id: str
    run_root: str
    patch_nx: int = 3
    patch_ny: int = 3
    patch_x_center: float = 100.0
    patch_y_center: float = 10.0
    patch_dx: float = 2.0
    patch_dy: float = 2.0
    k_open_total: float = K_OPEN_TOTAL_DEFAULT
    k_contact_total: float = K_CONTACT_TOTAL_DEFAULT
    gap: float = GAP_DEFAULT
    eps: float = EPS_DEFAULT
    total_force: float = TOTAL_FORCE_N
    comments: str = ""


def safe_num(x: float) -> str:
    text = f"{x:g}".replace("-", "m").replace("+", "")
    return text.replace(".", "p")


def node_id_from_xy(x_mm: float, y_mm: float) -> int:
    if abs(x_mm / 2.0 - round(x_mm / 2.0)) > 1e-9 or abs(y_mm / 2.0 - round(y_mm / 2.0)) > 1e-9:
        raise ValueError(f"Node coordinate not on 2 mm grid: x={x_mm}, y={y_mm}")
    i = int(round(x_mm / 2.0))
    j = int(round(y_mm / 2.0))
    return j * 1000 + i + 1


def node_xy(node_id: int) -> tuple[float, float]:
    i = (node_id - 1) % 1000
    j = (node_id - 1) // 1000
    return float(2.0 * i), float(2.0 * j)


def centered_values(center: float, count: int, step: float) -> list[float]:
    offset0 = -(count - 1) / 2.0
    return [center + (offset0 + i) * step for i in range(count)]


def contact_pairs(cfg: PatchConfig) -> list[tuple[int, int]]:
    ys = centered_values(cfg.patch_y_center, cfg.patch_ny, cfg.patch_dy)
    xs = centered_values(cfg.patch_x_center, cfg.patch_nx, cfg.patch_dx)
    pairs: list[tuple[int, int]] = []
    for x in xs:
        for y in ys:
            n1 = node_id_from_xy(x - cfg.patch_dx, y)
            n2 = node_id_from_xy(x + cfg.patch_dx, y)
            if n1 != n2:
                pairs.append((n1, n2))
    return list(dict.fromkeys(pairs))


def configure_paths() -> None:
    openradioss_home = Path(os.environ.get(
        "OPENRADIOSS_HOME",
        r"D:\OpenRadioss_win64\OpenRadioss_win64\OpenRadioss",
    ))
    solver_src = Path(os.environ.get(
        "OPENRADIOSS_EXAMPLE_SRC",
        r"D:\OpenRadioss_win64\test\BirdStrike",
    ))
    demo.OPENRADIOSS = openradioss_home
    demo.SOLVER_SRC = solver_src
    demo.TH_TO_CSV = openradioss_home / "exec" / "th_to_csv_win64.exe"


def configure_demo(cfg: PatchConfig, n_pairs: int) -> None:
    demo.F0_HZ = F0_HZ
    demo.F0_CYCLES_PER_MS = F0_HZ / 1e3
    demo.DURATION_CYCLES = DURATION_CYCLES
    demo.RAMP_CYCLES = RAMP_CYCLES
    demo.FFT_CYCLES = ANALYSIS_CYCLES
    demo.SAMPLES_PER_CYCLE_FFT = SAMPLES_PER_CYCLE
    demo.K_OPEN = cfg.k_open_total / n_pairs
    demo.K_CONTACT = cfg.k_contact_total / n_pairs
    demo.GAP = cfg.gap
    demo.EPS = cfg.eps


def group_lines(ids: list[int], per_line: int = 8) -> list[str]:
    lines = []
    for i in range(0, len(ids), per_line):
        lines.append("".join(f"{x:10d}" for x in ids[i:i + per_line]))
    return lines


def th_node_lines(ids: list[int]) -> list[str]:
    return [f"{nid:10d}{0:10d}" for nid in ids]


def replace_spring_pairs(starter_path: Path, pairs: list[tuple[int, int]]) -> None:
    text = starter_path.read_text(encoding="ascii")
    replacement = ["/SPRING/2"]
    for sid, (n1, n2) in enumerate(pairs, start=1):
        replacement.append(f"{sid:10d}{n1:10d}{n2:10d}")
    text = re.sub(
        r"/SPRING/2\n(?:\s*\d+\s+\d+\s+\d+\n)+",
        "\n".join(replacement) + "\n",
        text,
        count=1,
    )
    starter_path.write_text(text, encoding="ascii")


def insert_pair_history(starter_path: Path, pairs: list[tuple[int, int]]) -> None:
    text = starter_path.read_text(encoding="ascii")
    if f"/TH/NODE/450" in text:
        return
    pair_nodes = sorted(set([n for pair in pairs for n in pair]))
    block = [
        "/GRNOD/NODE/450",
        PAIR_LABEL,
        *group_lines(pair_nodes),
        "/TH/NODE/450",
        PAIR_LABEL,
        "#     var1      var2      var3      var4      var5      var6      var7      var8      var9     var10",
        "DEF",
        "#    NODid     Iskew                                           NODname",
        *th_node_lines(pair_nodes),
    ]
    marker = "/BCS/1"
    if marker not in text:
        raise RuntimeError(f"Cannot insert pair time history: marker {marker} not found.")
    text = text.replace(marker, "\n".join(block) + "\n" + marker, 1)
    starter_path.write_text(text, encoding="ascii")


def write_case_files(cfg: PatchConfig, run_dir: Path, pairs: list[tuple[int, int]]) -> None:
    n_pairs = len(pairs)
    data = asdict(cfg)
    data.update({
        "N_pairs": n_pairs,
        "k_open_i": cfg.k_open_total / n_pairs,
        "k_contact_i": cfg.k_contact_total / n_pairs,
        "f0_Hz": F0_HZ,
        "duration_cycles": DURATION_CYCLES,
        "discard_cycles": DURATION_CYCLES - ANALYSIS_CYCLES,
        "analysis_cycles": ANALYSIS_CYCLES,
        "unit_system": "kg-mm-ms; d in mm",
    })
    (run_dir / "case_config.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    with (run_dir / "distributed_contact_pairs.csv").open("w", newline="", encoding="ascii") as fh:
        writer = csv.DictWriter(fh, fieldnames=["spring_id", "node_1", "node_2", "x1_mm", "y1_mm", "x2_mm", "y2_mm"])
        writer.writeheader()
        for sid, (n1, n2) in enumerate(pairs, start=1):
            x1, y1 = node_xy(n1)
            x2, y2 = node_xy(n2)
            writer.writerow({"spring_id": sid, "node_1": n1, "node_2": n2, "x1_mm": x1, "y1_mm": y1, "x2_mm": x2, "y2_mm": y2})
    readme = (
        f"case_id: {cfg.case_id}\n"
        f"run_root: {cfg.run_root}\n"
        f"patch: {cfg.patch_nx}x{cfg.patch_ny}, N_pairs={n_pairs}\n"
        f"k_open_total={cfg.k_open_total}, k_contact_total={cfg.k_contact_total}\n"
        f"k_open_i={cfg.k_open_total / n_pairs}, k_contact_i={cfg.k_contact_total / n_pairs}\n"
        f"gap={cfg.gap} mm, eps={cfg.eps} mm\n"
        f"comments: {cfg.comments}\n"
    )
    (run_dir / "README_case.txt").write_text(readme, encoding="utf-8")


def build_case(cfg: PatchConfig) -> Path:
    pairs = contact_pairs(cfg)
    if not 1 <= len(pairs) <= 80:
        raise ValueError(f"Unexpected contact pair count for {cfg.case_id}: {len(pairs)}")
    configure_demo(cfg, len(pairs))
    run_dir = SWEEP_ROOT / cfg.case_id
    run_dir.mkdir(parents=True, exist_ok=True)
    case = demo.CaseConfig(cfg.case_id, "unilateral", cfg.run_root, cfg.total_force)
    demo.build_deck(case, run_dir)
    starter = run_dir / f"{cfg.run_root}_0000.rad"
    replace_spring_pairs(starter, pairs)
    insert_pair_history(starter, pairs)
    insert_spring_time_history(starter, len(pairs))
    write_case_files(cfg, run_dir, pairs)
    return run_dir


def has_normal_termination(cfg: PatchConfig, run_dir: Path) -> bool:
    csv_path = run_dir / f"{cfg.run_root}T01.csv"
    out_path = run_dir / f"{cfg.run_root}_0001.out"
    return csv_path.exists() and out_path.exists() and "NORMAL TERMINATION" in out_path.read_text(encoding="ascii", errors="ignore")


def run_case(cfg: PatchConfig, run_dir: Path) -> None:
    if has_normal_termination(cfg, run_dir):
        print(f"Skipping completed {cfg.case_id}")
        return
    print(f"Running {cfg.case_id}: {cfg.patch_nx}x{cfg.patch_ny}, k_contact_total={cfg.k_contact_total:g}, gap={cfg.gap:g}")
    demo.run_radioss(demo.CaseConfig(cfg.case_id, "unilateral", cfg.run_root, cfg.total_force), run_dir)


def exact_last_cycles(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    t0 = float(t[-1]) - duration
    n = ANALYSIS_CYCLES * SAMPLES_PER_CYCLE
    tw = t0 + np.arange(n) * (duration / n)
    return tw, np.interp(tw, t, y)


def projection(time_s: np.ndarray, signal: np.ndarray, harmonic: int) -> float:
    y = signal - np.mean(signal)
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * F0_HZ * time_s)
    return float(abs(2.0 / len(y) * np.sum(y * kernel)))


def harmonic_row(time_s: np.ndarray, signal: np.ndarray) -> dict[str, float]:
    a1 = projection(time_s, signal, 1)
    a2 = projection(time_s, signal, 2)
    r2 = a2 / a1 if a1 > 0 else np.nan
    return {"A_f0": a1, "A_2f0": a2, "R2_dB": 20.0 * np.log10(r2 + 1e-30)}


def exact_window_ending(time_s: np.ndarray, signal: np.ndarray, end_time_s: float) -> np.ndarray:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = ANALYSIS_CYCLES / F0_HZ
    n = ANALYSIS_CYCLES * SAMPLES_PER_CYCLE
    tw = end_time_s - duration + np.arange(n) * (duration / n)
    out = np.interp(tw, t, y)
    return out - np.mean(out)


def steady_error(time_s: np.ndarray, signal: np.ndarray) -> float:
    duration = ANALYSIS_CYCLES / F0_HZ
    t_end = float(np.max(time_s))
    last = exact_window_ending(time_s, signal, t_end)
    prev = exact_window_ending(time_s, signal, t_end - duration)
    denom = np.linalg.norm(last)
    return float(np.linalg.norm(last - prev) / denom) if denom > 0 else np.nan


def displacement_cols(columns: list[str], label: str, node: int) -> dict[str, str]:
    pattern = re.compile(rf"{re.escape(label)}\s+{node}\s+")
    matches = [c for c in columns if pattern.search(c)]
    if len(matches) < 2:
        raise RuntimeError(f"Missing displacement columns for {label} node {node}")
    return {"ux": matches[0], "uy": matches[1]}


def sensor_nodes(columns: list[str], label: str = SENSOR_LABEL) -> list[int]:
    nodes = set()
    for col in columns:
        match = re.search(rf"{re.escape(label)}\s+(\d+)", col)
        if match:
            nodes.add(int(match.group(1)))
    return sorted(nodes)


def is_far_field(node: int) -> tuple[bool, str]:
    if node == BOLT_NODE_ID:
        return False, "excluded_bolt_node"
    x, y = node_xy(node)
    dist = float(np.linalg.norm(np.array([x, y]) - SOURCE_CENTER_MM))
    if dist < STRICT_MIN_DISTANCE_MM:
        return False, "excluded_near_source_or_patch"
    return True, "far_field_sensor"


def contact_law(d: np.ndarray, cfg: PatchConfig, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    k_open_i = cfg.k_open_total / n_pairs
    k_contact_i = cfg.k_contact_total / n_pairs
    compression = 0.5 * ((d - cfg.gap) + np.sqrt((d - cfg.gap) ** 2 + cfg.eps**2))
    force = k_open_i * d + k_contact_i * compression
    return compression, force


def contact_activation_metrics(d: np.ndarray, compression: np.ndarray, force: np.ndarray, cfg: PatchConfig) -> dict[str, float]:
    penetration = d - cfg.gap
    reverse_penetration = cfg.gap - d
    max_abs_force = float(np.max(np.abs(force)))
    max_abs_d = float(np.max(np.abs(d)))
    force_threshold = max(1e-12, 1e-6 * max_abs_force)
    penetration_threshold = max(1e-12, 1e-6 * max_abs_d)
    return {
        "max_relative_displacement": float(np.max(d)),
        "min_relative_displacement": float(np.min(d)),
        "max_penetration": float(np.max(penetration)),
        "min_penetration": float(np.min(penetration)),
        "max_reverse_penetration": float(np.max(reverse_penetration)),
        "min_reverse_penetration": float(np.min(reverse_penetration)),
        "max_compression": float(np.max(compression)),
        "mean_compression": float(np.mean(compression)),
        "max_contact_force": max_abs_force,
        "mean_contact_force": float(np.mean(force)),
        "force_threshold": float(force_threshold),
        "penetration_threshold": float(penetration_threshold),
        "duty_force": float(np.mean(np.abs(force) > force_threshold)),
        "duty_penetration": float(np.mean(penetration > penetration_threshold)),
        "duty_reverse_penetration": float(np.mean(reverse_penetration > penetration_threshold)),
        "contact_force_nearly_zero": bool(max_abs_force < 1e-12),
    }


def contact_diagnostics(cfg: PatchConfig, run_dir: Path, out_dir: Path) -> dict[str, float]:
    pairs = pd.read_csv(run_dir / "distributed_contact_pairs.csv")
    df = pd.read_csv(run_dir / f"{cfg.run_root}T01.csv")
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    t_full = df["time"].to_numpy(float) * 1e-3
    n_pairs = len(pairs)
    history = {"time_s": None}
    rows = []
    for rec in pairs.to_dict("records"):
        sid = int(rec["spring_id"])
        n1 = int(rec["node_1"])
        n2 = int(rec["node_2"])
        c1 = displacement_cols(list(df.columns), PAIR_LABEL, n1)["ux"]
        c2 = displacement_cols(list(df.columns), PAIR_LABEL, n2)["ux"]
        d_full = df[c2].to_numpy(float) - df[c1].to_numpy(float)
        tw, d = exact_last_cycles(t_full, d_full)
        compression, total_force = contact_law(d, cfg, n_pairs)
        k_contact_i = cfg.k_contact_total / n_pairs
        contact_branch_force = k_contact_i * compression
        metrics = contact_activation_metrics(d, compression, contact_branch_force, cfg)
        closed = d > cfg.gap
        if history["time_s"] is None:
            history["time_s"] = tw
        history[f"d_s{sid}"] = d
        history[f"penetration_s{sid}"] = d - cfg.gap
        history[f"compression_s{sid}"] = compression
        history[f"F_contact_s{sid}"] = contact_branch_force
        history[f"F_total_s{sid}"] = total_force
        history[f"closed_s{sid}"] = closed.astype(float)
        row = {
            "spring_id": sid,
            "node_pair": f"{n1}-{n2}",
            "gap": cfg.gap,
            "max_relative_disp": metrics["max_relative_displacement"],
            "min_relative_disp": metrics["min_relative_displacement"],
            "max_relative_displacement": metrics["max_relative_displacement"],
            "min_relative_displacement": metrics["min_relative_displacement"],
            "max_penetration": metrics["max_penetration"],
            "min_penetration": metrics["min_penetration"],
            "max_reverse_penetration": metrics["max_reverse_penetration"],
            "min_reverse_penetration": metrics["min_reverse_penetration"],
            "max_compression": metrics["max_compression"],
            "mean_compression": metrics["mean_compression"],
            "max_contact_force": metrics["max_contact_force"],
            "mean_contact_force": metrics["mean_contact_force"],
            "force_threshold": metrics["force_threshold"],
            "penetration_threshold": metrics["penetration_threshold"],
            "duty_force": metrics["duty_force"],
            "duty_penetration": metrics["duty_penetration"],
            "duty_reverse_penetration": metrics["duty_reverse_penetration"],
            "contact_force_nearly_zero": metrics["contact_force_nearly_zero"],
            "closed_ratio_d_gt_gap": float(np.mean(closed)),
        }
        rows.append(row)
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "contact_spring_histories_last50cycles.csv", index=False)
    diag = pd.DataFrame(rows)
    diag.to_csv(out_dir / "contact_patch_diagnostic.csv", index=False)
    patch_summary = {
        "max_of_max_penetration": float(diag["max_penetration"].max()),
        "mean_of_max_penetration": float(diag["max_penetration"].mean()),
        "max_contact_force": float(diag["max_contact_force"].max()),
        "mean_contact_duty_force": float(diag["duty_force"].mean()),
        "mean_contact_duty_penetration": float(diag["duty_penetration"].mean()),
        "mean_contact_duty_reverse_penetration": float(diag["duty_reverse_penetration"].mean()),
        "min_contact_duty_force": float(diag["duty_force"].min()),
        "max_contact_duty_force": float(diag["duty_force"].max()),
        "min_contact_duty_penetration": float(diag["duty_penetration"].min()),
        "max_contact_duty_penetration": float(diag["duty_penetration"].max()),
        "contact_force_nearly_zero": bool(diag["contact_force_nearly_zero"].all()),
    }
    pd.DataFrame([patch_summary]).to_csv(out_dir / "contact_patch_summary.csv", index=False)
    return {
        "mean_contact_duty_cycle": float(diag["duty_penetration"].mean()),
        "min_contact_duty_cycle": float(diag["duty_penetration"].min()),
        "max_contact_duty_cycle": float(diag["duty_penetration"].max()),
        "mean_duty_force": patch_summary["mean_contact_duty_force"],
        "mean_duty_penetration": patch_summary["mean_contact_duty_penetration"],
        "mean_duty_reverse_penetration": patch_summary["mean_contact_duty_reverse_penetration"],
        "min_duty_force": patch_summary["min_contact_duty_force"],
        "max_duty_force": patch_summary["max_contact_duty_force"],
        "min_duty_penetration": patch_summary["min_contact_duty_penetration"],
        "max_duty_penetration": patch_summary["max_contact_duty_penetration"],
        "max_penetration": patch_summary["max_of_max_penetration"],
        "mean_max_penetration": patch_summary["mean_of_max_penetration"],
        "max_contact_force": patch_summary["max_contact_force"],
        "contact_force_nearly_zero": patch_summary["contact_force_nearly_zero"],
    }


def load_reference_table(case: str, root: str, nodes: list[int], components: list[str]) -> pd.DataFrame:
    df = pd.read_csv(V2 / "decks" / case / f"{root}T01.csv")
    t_full = df["time"].to_numpy(float) * 1e-3
    rows = []
    for node in nodes:
        for component in components:
            col = displacement_cols(list(df.columns), SENSOR_LABEL, node)[component]
            tw, sig = exact_last_cycles(t_full, df[col].to_numpy(float))
            row = {"sensor_id": node, "component": component, "steady_error": steady_error(t_full, df[col].to_numpy(float))}
            row.update(harmonic_row(tw, sig))
            rows.append(row)
    return pd.DataFrame(rows)


def field_sensor_analysis(cfg: PatchConfig, run_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    df = pd.read_csv(run_dir / f"{cfg.run_root}T01.csv")
    t_full = df["time"].to_numpy(float) * 1e-3
    nodes = sensor_nodes(list(df.columns), SENSOR_LABEL)
    components = ["ux", "uy"]
    healthy = load_reference_table("healthy_linear", "H110", nodes, components)
    linear = load_reference_table("loose_bolt_linear_stiffness_drop", "L110", nodes, components)
    rows = []
    for node in nodes:
        keep, category = is_far_field(node)
        for component in components:
            col = displacement_cols(list(df.columns), SENSOR_LABEL, node)[component]
            sig_full = df[col].to_numpy(float)
            tw, sig = exact_last_cycles(t_full, sig_full)
            row = {
                "region": "remote sensor",
                "sensor_id": node,
                "component": component,
                "category": category,
                "included_far_field": keep,
                "steady_error": steady_error(t_full, sig_full),
            }
            row.update(harmonic_row(tw, sig))
            h = healthy[(healthy.sensor_id == node) & (healthy.component == component)].iloc[0]
            l = linear[(linear.sensor_id == node) & (linear.component == component)].iloc[0]
            row["Delta_R2_dB_vs_healthy"] = row["R2_dB"] - h["R2_dB"]
            row["Delta_R2_dB"] = row["R2_dB"] - l["R2_dB"]
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "field_sensor_r2_table.csv", index=False)
    remote = table[(table["included_far_field"]) & (~table["category"].str.contains("source|bolt|patch", case=False, na=False))]
    best = remote.sort_values("Delta_R2_dB", ascending=False).iloc[0]
    return table, {
        "best_remote_node": int(best["sensor_id"]),
        "best_remote_component": str(best["component"]),
        "R2_dB": float(best["R2_dB"]),
        "Delta_R2_dB": float(best["Delta_R2_dB"]),
        "steady_error": float(best["steady_error"]),
        "pass_or_not": bool(best["Delta_R2_dB"] > 10.0 and best["steady_error"] < 1e-2),
    }


def plot_best(cfg: PatchConfig, run_dir: Path, out_dir: Path, best: dict[str, float]) -> None:
    node = int(best["best_remote_node"])
    component = str(best["best_remote_component"])
    cases = [
        ("healthy_linear", "H110", V2 / "decks" / "healthy_linear"),
        ("loose_bolt_linear_stiffness_drop", "L110", V2 / "decks" / "loose_bolt_linear_stiffness_drop"),
        (cfg.case_id, cfg.run_root, run_dir),
    ]
    spectra = []
    healthy_a1 = 1.0
    for name, root, folder in cases:
        df = pd.read_csv(folder / f"{root}T01.csv")
        col = displacement_cols(list(df.columns), SENSOR_LABEL, node)[component]
        t, sig = exact_last_cycles(df["time"].to_numpy(float) * 1e-3, df[col].to_numpy(float))
        dt = float(np.median(np.diff(t)))
        freq = np.fft.rfftfreq(len(sig), dt)
        amp = np.abs(np.fft.rfft(sig - np.mean(sig))) * 2.0 / len(sig)
        if name == "healthy_linear":
            healthy_a1 = projection(t, sig, 1)
        spectra.append((name, freq, amp))
    plt.figure(figsize=(8.2, 4.8))
    for name, freq, amp in spectra:
        plt.plot(freq / 1e3, 20.0 * np.log10(amp / healthy_a1 + 1e-15), linewidth=1.2, label=name)
    for mult, label in [(1, "f0"), (2, "2f0"), (3, "3f0")]:
        plt.axvline(mult * F0_HZ / 1e3, color="0.25", linestyle="--", linewidth=0.9)
        plt.text(mult * F0_HZ / 1e3 + 2.0, -8.0, label, fontsize=9)
    plt.xlim(0, 400)
    plt.ylim(-150, 10)
    plt.xlabel("Frequency [kHz]")
    plt.ylabel("Amplitude [dB re healthy A1]")
    plt.title(f"{cfg.case_id}: best remote 2f0 node {node}, {component}")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "best_remote_R2_spectrum.png", dpi=220)
    plt.close()


def analyze_case(cfg: PatchConfig, run_dir: Path) -> dict[str, object]:
    out_dir = RESULTS_ROOT / cfg.case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    contact = contact_diagnostics(cfg, run_dir, out_dir)
    _, best = field_sensor_analysis(cfg, run_dir, out_dir)
    plot_best(cfg, run_dir, out_dir, best)
    pairs = contact_pairs(cfg)
    row: dict[str, object] = {
        "case_id": cfg.case_id,
        "patch_nx": cfg.patch_nx,
        "patch_ny": cfg.patch_ny,
        "N_pairs": len(pairs),
        "k_open_total": cfg.k_open_total,
        "k_contact_total": cfg.k_contact_total,
        "k_open_i": cfg.k_open_total / len(pairs),
        "k_contact_i": cfg.k_contact_total / len(pairs),
        "gap": cfg.gap,
        "eps": cfg.eps,
        "comments": cfg.comments,
    }
    row.update(best)
    row.update(contact)
    if bool(row.get("contact_force_nearly_zero", False)):
        row["diagnosis_comment"] = "contact force is nearly zero"
    elif float(row.get("mean_duty_penetration", row.get("mean_contact_duty_cycle", 0.0))) < 0.05:
        if float(row.get("mean_duty_reverse_penetration", 0.0)) > 0.95:
            row["diagnosis_comment"] = "penetration duty is near zero but reverse penetration is near one; check contact sign convention"
        else:
            row["diagnosis_comment"] = "penetration duty is near zero; gap may be too large or excitation too weak"
    elif float(row.get("mean_duty_penetration", row.get("mean_contact_duty_cycle", 0.0))) > 0.95:
        row["diagnosis_comment"] = "penetration duty is near one; contact is almost always closed and may behave nearly linear"
    else:
        row["diagnosis_comment"] = "penetration duty is in the breathing-contact range"
    row["pass_or_not"] = "Yes" if row["pass_or_not"] else "No"
    pd.DataFrame([row]).to_csv(out_dir / "case_summary.csv", index=False)
    return row


def baseline_config() -> PatchConfig:
    return PatchConfig(
        case_id="V2p1_kcontact_0p5_gap_5em5_patch_3x3",
        run_root="S21001",
        patch_nx=3,
        patch_ny=3,
        k_contact_total=0.5,
        gap=5e-5,
        comments="V2.1 baseline-equivalent configurable 3x3 patch",
    )


def sweep_configs() -> list[PatchConfig]:
    configs: list[PatchConfig] = [baseline_config()]
    idx = 2
    for kc in [1.0, 2.0, 5.0, 10.0, 20.0]:
        configs.append(PatchConfig(
            case_id=f"V2p1_kcontact_{safe_num(kc)}_gap_5em5_patch_3x3",
            run_root=f"S21{idx:03d}",
            patch_nx=3,
            patch_ny=3,
            k_contact_total=kc,
            gap=5e-5,
            comments="Sweep A: k_contact_total",
        ))
        idx += 1
    for gap in [0.0, 1e-5, 1e-4, 5e-4, 1e-3]:
        configs.append(PatchConfig(
            case_id=f"V2p1_kcontact_0p5_gap_{safe_num(gap)}_patch_3x3",
            run_root=f"S21{idx:03d}",
            patch_nx=3,
            patch_ny=3,
            k_contact_total=0.5,
            gap=gap,
            comments="Sweep B: gap, using baseline k_contact_total until a better completed case exists",
        ))
        idx += 1
    for size in [1, 5, 7]:
        configs.append(PatchConfig(
            case_id=f"V2p1_kcontact_0p5_gap_5em5_patch_{size}x{size}",
            run_root=f"S21{idx:03d}",
            patch_nx=size,
            patch_ny=size,
            k_contact_total=0.5,
            gap=5e-5,
            comments="Sweep C: patch size, baseline stiffness and gap",
        ))
        idx += 1
    return configs


def gap_preload_configs() -> list[PatchConfig]:
    configs: list[PatchConfig] = []
    for idx, gap in enumerate([1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 0.0, -1e-5, -5e-5], start=1):
        configs.append(PatchConfig(
            case_id=f"V2p1_gapdiag_kcontact_1_gap_{safe_num(gap)}_patch_3x3",
            run_root=f"G21{idx:03d}",
            patch_nx=3,
            patch_ny=3,
            k_open_total=0.005,
            k_contact_total=1.0,
            gap=gap,
            eps=1e-6,
            comments="Gap/preload activation diagnosis: fixed 3x3 patch, k_contact_total=1",
        ))
    return configs


def write_case_list(configs: list[PatchConfig]) -> None:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg in configs:
        pairs = contact_pairs(cfg)
        row = asdict(cfg)
        row.update({
            "N_pairs": len(pairs),
            "k_open_i": cfg.k_open_total / len(pairs),
            "k_contact_i": cfg.k_contact_total / len(pairs),
            "deck_dir": str((SWEEP_ROOT / cfg.case_id).relative_to(ROOT)),
        })
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS_ROOT / "planned_sweep_cases.csv", index=False)


def collect_summaries() -> pd.DataFrame:
    rows = []
    for path in RESULTS_ROOT.glob("*/case_summary.csv"):
        rows.append(pd.read_csv(path).iloc[0].to_dict())
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    table["pass_bool"] = table["pass_or_not"].astype(str).str.lower().eq("yes")
    table["steady_ok"] = table["steady_error"] < 1e-2
    table["duty_penalty"] = np.minimum(abs(table["mean_contact_duty_cycle"] - 0.5), 0.5)
    table = table.sort_values(
        ["pass_bool", "steady_ok", "Delta_R2_dB", "R2_dB", "duty_penalty"],
        ascending=[False, False, False, False, True],
    )
    table.to_csv(RESULTS_ROOT / "sweep_case_summary.csv", index=False)
    table.head(10).to_csv(RESULTS_ROOT / "top10_cases.csv", index=False)
    best = table.iloc[0]
    summary = f"""【best case】
case_id = {best['case_id']}
best_remote_node = {int(best['best_remote_node'])}
best_remote_component = {best['best_remote_component']}
R2_dB = {best['R2_dB']:.6f} dB
Delta_R2_dB = {best['Delta_R2_dB']:.6f} dB
steady_error = {best['steady_error']:.6g}
pass_or_not = {best['pass_or_not']}
mean_contact_duty_cycle = {best['mean_contact_duty_cycle']:.6g}

【判断】
{"存在 case 达到 Delta_R2_dB > 10 dB 且 steady_error < 1e-2。" if table['pass_bool'].any() else "当前已完成 case 中还没有达到 Delta_R2_dB > 10 dB 且 steady_error < 1e-2。"}
"""
    (RESULTS_ROOT / "best_case_summary_CN.txt").write_text(summary, encoding="utf-8")
    return table


def write_gap_sweep_summary(table: pd.DataFrame) -> None:
    if table.empty or "case_id" not in table:
        return
    gap = table[table["case_id"].astype(str).str.startswith("V2p1_gapdiag_")].copy()
    if gap.empty:
        return
    cols = [
        "case_id",
        "gap",
        "k_contact_total",
        "patch_nx",
        "patch_ny",
        "best_remote_node",
        "best_remote_component",
        "R2_dB",
        "Delta_R2_dB",
        "steady_error",
        "pass_or_not",
        "mean_duty_force",
        "mean_duty_penetration",
        "min_duty_penetration",
        "max_duty_penetration",
        "max_penetration",
        "max_contact_force",
        "diagnosis_comment",
    ]
    for col in cols:
        if col not in gap:
            gap[col] = np.nan
    gap["patch size"] = gap["patch_nx"].astype(str) + "x" + gap["patch_ny"].astype(str)
    gap = gap.sort_values("gap", ascending=False)
    out_cols = [
        "case_id",
        "gap",
        "k_contact_total",
        "patch size",
        "best_remote_node",
        "best_remote_component",
        "R2_dB",
        "Delta_R2_dB",
        "steady_error",
        "pass_or_not",
        "mean_duty_force",
        "mean_duty_penetration",
        "min_duty_penetration",
        "max_duty_penetration",
        "max_penetration",
        "max_contact_force",
        "diagnosis_comment",
    ]
    gap[out_cols].to_csv(RESULTS_ROOT / "gap_sweep_summary.csv", index=False)
    best = gap.sort_values(["pass_or_not", "steady_error", "Delta_R2_dB"], ascending=[False, True, False]).iloc[0]
    text = f"""【gap/preload sweep 结论】
已完成的 gap diagnosis cases 已汇总到 gap_sweep_summary.csv。

【当前最佳 gap case】
case_id = {best['case_id']}
gap = {best['gap']} mm
best_remote_node = {int(best['best_remote_node'])}
best_remote_component = {best['best_remote_component']}
R2_dB = {best['R2_dB']:.6f} dB
Delta_R2_dB = {best['Delta_R2_dB']:.6f} dB
steady_error = {best['steady_error']:.6g}
pass_or_not = {best['pass_or_not']}
mean_duty_force = {best.get('mean_duty_force', np.nan)}
mean_duty_penetration = {best.get('mean_duty_penetration', np.nan)}
max_penetration = {best.get('max_penetration', np.nan)}
max_contact_force = {best.get('max_contact_force', np.nan)}
diagnosis_comment = {best.get('diagnosis_comment', '')}

【阶段判断】
Increasing k_contact_total from 0.5 to 5 did not improve the remote second-harmonic indicator.
The previous penetration-based contact duty cycle remained zero in all priority stiffness cases.
Therefore, the current bottleneck is not contact stiffness magnitude but contact activation.
The next step is to tune gap/preload and verify the contact sign convention.
"""
    (RESULTS_ROOT / "gap_sweep_summary_CN.txt").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["baseline", "all", "gap"], default="baseline")
    parser.add_argument("--dry-run", action="store_true", help="Build decks and case list only; do not run OpenRadioss.")
    parser.add_argument("--run", action="store_true", help="Run OpenRadioss for selected cases.")
    parser.add_argument("--analyze", action="store_true", help="Analyze completed selected cases.")
    parser.add_argument("--collect", action="store_true", help="Collect completed case summaries and rank top cases.")
    parser.add_argument("--case-id", default="", help="Only process one case id from the selected suite.")
    parser.add_argument("--max-cases", type=int, default=0, help="Limit number of cases for cautious runs.")
    args = parser.parse_args()

    configure_paths()
    if args.suite == "baseline":
        configs = [baseline_config()]
    elif args.suite == "gap":
        configs = gap_preload_configs()
    else:
        configs = sweep_configs()
    if args.case_id:
        configs = [c for c in configs if c.case_id == args.case_id]
    if args.max_cases > 0:
        configs = configs[:args.max_cases]

    write_case_list(configs)
    for cfg in configs:
        run_dir = build_case(cfg)
        print(f"Prepared {cfg.case_id}: {run_dir}")
        if args.run:
            run_case(cfg, run_dir)
        if args.analyze:
            csv_path = run_dir / f"{cfg.run_root}T01.csv"
            if csv_path.exists():
                row = analyze_case(cfg, run_dir)
                print(f"Analyzed {cfg.case_id}: Delta_R2_dB={row['Delta_R2_dB']:.6f}, pass={row['pass_or_not']}")
            else:
                print(f"Skip analyze, missing {csv_path}")
    if args.collect:
        table = collect_summaries()
        write_gap_sweep_summary(table)
        print(f"Collected {len(table)} completed case summaries.")
    if args.dry_run or not args.run:
        print("Dry-run/deck generation complete. Use --run to execute OpenRadioss.")


if __name__ == "__main__":
    main()
