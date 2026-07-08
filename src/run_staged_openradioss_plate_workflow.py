from __future__ import annotations

import importlib
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import steady_state_can_demo as demo


# Stage 1/2/3 keep the existing 2D plate mesh, material, sensor and boundary
# construction from steady_state_can_demo.py. This file only reorganizes the
# run order, frequency selection, force-law parameters, and post-processing.
F0_LIST = [90e3, 110e3]
DURATION_CYCLES = 500
RAMP_CYCLES = 20
FFT_CYCLES = 50
SAMPLES_PER_CYCLE = 200
TOTAL_FORCE_N = 1.0
LINEAR_CLEAN_LIMIT_DB = -60.0

# Units: OpenRadioss deck uses kg, mm, ms, so contact d is in mm.
D0_MM = 0.002
K1 = 0.05
K_DROP = 0.005
K_OPEN = 0.005
EPS = 1e-5

ETA2_LIST = [0.5, 1.0, 2.0, 5.0]
ETA3_LIST = [0.5, 1.0, 2.0, 5.0]
K_CONTACT_LIST = [0.2, 0.5, 1.0, 2.0]

BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
RUNS = BASE / "staged_runs"
RESULTS = BASE / "staged_results"


def configure_demo(f0_hz: float) -> None:
    demo.F0_HZ = f0_hz
    demo.F0_CYCLES_PER_MS = f0_hz / 1e3
    demo.DURATION_CYCLES = DURATION_CYCLES
    demo.RAMP_CYCLES = RAMP_CYCLES
    demo.FFT_CYCLES = FFT_CYCLES
    demo.SAMPLES_PER_CYCLE_FFT = SAMPLES_PER_CYCLE
    demo.D0_MM = D0_MM
    demo.K1 = K1
    demo.K_DROP = K_DROP
    demo.K_OPEN = K_OPEN
    demo.EPS = EPS
    demo.BASE = BASE
    demo.RUNS_DIR = RUNS
    demo.RESULTS = RESULTS


def projection_amplitude(time_s: np.ndarray, signal: np.ndarray, f0_hz: float, harmonic: int) -> float:
    y = signal - np.mean(signal)
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * f0_hz * time_s)
    return float(abs(2.0 / len(y) * np.sum(y * kernel)))


def exact_last_cycles(time_s: np.ndarray, signal: np.ndarray, f0_hz: float) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = FFT_CYCLES / f0_hz
    t_end = float(t[-1])
    t_start = t_end - duration
    n = FFT_CYCLES * SAMPLES_PER_CYCLE
    t_exact = t_start + np.arange(n) * (duration / n)
    return t_exact, np.interp(t_exact, t, y)


def fft_spectrum(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = signal - np.mean(signal)
    dt = float(np.median(np.diff(time_s)))
    freq = np.fft.rfftfreq(len(y), dt)
    amp = np.abs(np.fft.rfft(y)) * 2.0 / len(y)
    return freq, amp


def analyze_run(cfg: demo.CaseConfig, run_dir: Path, patch_nodes: list[int], f0_hz: float) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    sig = demo.read_time_history(run_dir / f"{cfg.run_root}T01.csv", patch_nodes)
    time_s = sig["time_ms"].to_numpy(float) * 1e-3

    # FFT/projection signal used: raw signed ux. Do not use abs, magnitude,
    # RMS, envelope, energy, ux**2, or peak-to-peak histories.
    t_ux, ux = exact_last_cycles(time_s, sig["sensor_ux_mm"].to_numpy(float), f0_hz)
    freq, amp = fft_spectrum(t_ux, ux)

    a1 = projection_amplitude(t_ux, ux, f0_hz, 1)
    a2 = projection_amplitude(t_ux, ux, f0_hz, 2)
    a3 = projection_amplitude(t_ux, ux, f0_hz, 3)
    r2 = a2 / a1 if a1 > 0 else np.nan
    r3 = a3 / a1 if a1 > 0 else np.nan

    row = {
        "case": cfg.case,
        "model": cfg.model,
        "f0_hz": f0_hz,
        "f0_kHz": f0_hz / 1e3,
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "R2": r2,
        "R3": r3,
        "R2_dB": 20.0 * np.log10(r2 + 1e-30),
        "R3_dB": 20.0 * np.log10(r3 + 1e-30),
        "FFT_signal_used": "raw signed ux",
        "duration_cycles": DURATION_CYCLES,
        "discard_cycles": DURATION_CYCLES - FFT_CYCLES,
        "analysis_cycles": FFT_CYCLES,
        "d_units": "mm",
        "d_max": np.nan,
        "d_max_over_d0": np.nan,
        "max_abs_F_linear": np.nan,
        "max_abs_F_nonlinear": np.nan,
        "F_nonlinear_ratio": np.nan,
    }

    has_contact_history = "d_contact_mm" in sig and np.any(np.isfinite(sig["d_contact_mm"].to_numpy(float)))
    d = None
    if has_contact_history:
        _, d = exact_last_cycles(time_s, sig["d_contact_mm"].to_numpy(float), f0_hz)
        row["d_max"] = float(np.nanmax(np.abs(d)))
        row["d_max_over_d0"] = row["d_max"] / D0_MM

    if cfg.model in {"polynomial", "unilateral"} and d is not None:
        if cfg.model == "polynomial":
            f_total = demo.nonlinear_force("polynomial", d)
            f_linear = K1 * d
        else:
            f_total = demo.nonlinear_force("unilateral", d)
            f_linear = K_OPEN * d
        f_nonlinear = f_total - f_linear
        f_linear_max = float(np.nanmax(np.abs(f_linear)))
        row["max_abs_F_linear"] = f_linear_max
        row["max_abs_F_nonlinear"] = float(np.nanmax(np.abs(f_nonlinear)))
        row["F_nonlinear_ratio"] = (
            row["max_abs_F_nonlinear"] / f_linear_max if f_linear_max > 0 else np.nan
        )

    return row, (freq, amp)


def run_case(cfg: demo.CaseConfig, f0_hz: float, stage_dir: Path) -> tuple[dict, tuple[np.ndarray, np.ndarray], list[int]]:
    configure_demo(f0_hz)
    run_dir = RUNS / f"{int(f0_hz / 1e3)}kHz" / cfg.run_root
    patch_nodes = demo.build_deck(cfg, run_dir)
    if demo.has_completed_time_history(run_dir, cfg.run_root):
        print(f"Skipping completed {cfg.run_root}: {cfg.case}, f0={f0_hz / 1e3:g} kHz")
    else:
        print(f"Running {cfg.run_root}: {cfg.case}, f0={f0_hz / 1e3:g} kHz")
        demo.run_radioss(cfg, run_dir)
    row, spectrum = analyze_run(cfg, run_dir, patch_nodes, f0_hz)
    row["run_dir"] = str(run_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    return row, spectrum, patch_nodes


def plot_single_spectrum(path: Path, title: str, spectrum: tuple[np.ndarray, np.ndarray], row: dict) -> None:
    freq, amp = spectrum
    ref = row["A1"] if row["A1"] > 0 else 1.0
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    ax.plot(freq / 1e3, 20.0 * np.log10(amp / ref + 1e-15), lw=1.1)
    for fc, label in [(row["f0_hz"], "f0"), (2.0 * row["f0_hz"], "2f0"), (3.0 * row["f0_hz"], "3f0")]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re A1]")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_stage3_spectra(path: Path, spectra: dict[str, tuple[np.ndarray, np.ndarray]], rows: pd.DataFrame) -> None:
    healthy = rows.loc[rows["case"] == "healthy_linear"].iloc[0]
    ref = float(healthy["A1"]) if healthy["A1"] > 0 else 1.0
    f0_hz = float(healthy["f0_hz"])
    fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    for case, (freq, amp) in spectra.items():
        ax.plot(freq / 1e3, 20.0 * np.log10(amp / ref + 1e-15), lw=1.05, label=case)
    for fc, label in [(f0_hz, "f0"), (2.0 * f0_hz, "2f0"), (3.0 * f0_hz, "3f0")]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re healthy A1]")
    ax.set_title("Stage 3 nonlinear loose-bolt comparison, exact last 50 cycles, raw signed ux")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def run_stage0() -> pd.DataFrame:
    stage0 = importlib.import_module("stage0_local_force_verification")
    stage0.main()
    table = pd.read_csv(Path("stage0_local_force_results") / "stage0_local_force_harmonic_table.csv")
    nonlin = table[table["model"].isin(["polynomial", "smooth_unilateral_contact"])]
    if not len(nonlin) or not np.all(np.isfinite(nonlin[["A2", "A3"]].to_numpy())):
        raise RuntimeError("Stage 0 failed: local nonlinear force table has invalid A2/A3 values.")
    return table


def run_stage1_stage2() -> tuple[pd.DataFrame, dict[float, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    rows = []
    spectra_by_freq: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for f0_hz in F0_LIST:
        ftag = f"{int(f0_hz / 1e3)}kHz"
        spectra_by_freq[f0_hz] = {}

        healthy_cfg = demo.CaseConfig("healthy_linear", "healthy_linear", f"H{int(f0_hz / 1e3)}", TOTAL_FORCE_N)
        row, spectrum, _ = run_case(healthy_cfg, f0_hz, RESULTS / "stage1_healthy_linear")
        rows.append(row)
        spectra_by_freq[f0_hz][row["case"]] = spectrum
        plot_single_spectrum(
            RESULTS / "stage1_healthy_linear" / f"healthy_linear_spectrum_f0_{ftag}.png",
            f"Stage 1 healthy linear, f0={f0_hz / 1e3:g} kHz",
            spectrum,
            row,
        )

        linear_cfg = demo.CaseConfig(
            "loose_bolt_linear_stiffness_drop",
            "linear_stiffness_drop",
            f"L{int(f0_hz / 1e3)}",
            TOTAL_FORCE_N,
        )
        row, spectrum, _ = run_case(linear_cfg, f0_hz, RESULTS / "stage2_linear_stiffness_drop")
        rows.append(row)
        spectra_by_freq[f0_hz][row["case"]] = spectrum
        plot_single_spectrum(
            RESULTS / "stage2_linear_stiffness_drop" / f"linear_stiffness_drop_spectrum_f0_{ftag}.png",
            f"Stage 2 linear stiffness drop, f0={f0_hz / 1e3:g} kHz",
            spectrum,
            row,
        )

    table = pd.DataFrame(rows)
    (RESULTS / "stage1_healthy_linear").mkdir(parents=True, exist_ok=True)
    (RESULTS / "stage2_linear_stiffness_drop").mkdir(parents=True, exist_ok=True)
    table[table["case"] == "healthy_linear"].to_csv(
        RESULTS / "stage1_healthy_linear" / "healthy_linear_harmonic_table.csv", index=False
    )
    table[table["case"] == "loose_bolt_linear_stiffness_drop"].to_csv(
        RESULTS / "stage2_linear_stiffness_drop" / "linear_stiffness_drop_harmonic_table.csv", index=False
    )
    return table, spectra_by_freq


def select_clean_frequency(linear_table: pd.DataFrame) -> float:
    clean_candidates = []
    for f0_hz in F0_LIST:
        sub = linear_table[linear_table["f0_hz"] == f0_hz]
        if len(sub) != 2:
            continue
        if (sub["R2_dB"].max() < LINEAR_CLEAN_LIMIT_DB) and (sub["R3_dB"].max() < LINEAR_CLEAN_LIMIT_DB):
            score = float(max(sub["R2_dB"].max(), sub["R3_dB"].max()))
            clean_candidates.append((score, f0_hz))
    if not clean_candidates:
        raise RuntimeError(
            "No clean linear baseline: both healthy_linear and linear_stiffness_drop must have R2/R3 below -60 dB."
        )
    clean_candidates.sort()
    return clean_candidates[0][1]


def run_stage3(f0_hz: float, baseline_table: pd.DataFrame) -> pd.DataFrame:
    stage_dir = RESULTS / "stage3_nonlinear_loose_bolt"
    stage_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = baseline_table[baseline_table["f0_hz"] == f0_hz].copy()
    linear_drop_row = baseline_rows[baseline_rows["case"] == "loose_bolt_linear_stiffness_drop"].iloc[0]
    linear_drop_dmax = linear_drop_row["d_max"] if np.isfinite(linear_drop_row["d_max"]) else D0_MM
    gap_list = [0.0, 0.25 * linear_drop_dmax, 0.5 * linear_drop_dmax]

    rows = baseline_rows.to_dict("records")
    spectra: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for eta2 in ETA2_LIST:
        for eta3 in ETA3_LIST:
            configure_demo(f0_hz)
            demo.ETA2 = eta2
            demo.ETA3 = eta3
            root = f"P{int(f0_hz / 1e3)}E{int(eta2 * 10):02d}{int(eta3 * 10):02d}"
            case = f"poly_eta2_{eta2:g}_eta3_{eta3:g}"
            cfg = demo.CaseConfig(case, "polynomial", root, TOTAL_FORCE_N)
            row, spectrum, _ = run_case(cfg, f0_hz, stage_dir)
            row.update({"eta2": eta2, "eta3": eta3, "k_contact": np.nan, "gap_mm": np.nan})
            rows.append(row)
            spectra[case] = spectrum

    for k_contact in K_CONTACT_LIST:
        for gap in gap_list:
            configure_demo(f0_hz)
            demo.K_CONTACT = k_contact
            demo.GAP = gap
            root = f"U{int(f0_hz / 1e3)}K{int(k_contact * 10):02d}G{int(round(gap * 1e6)):06d}"
            case = f"unilateral_kcontact_{k_contact:g}_gap_{gap:.3g}mm"
            cfg = demo.CaseConfig(case, "unilateral", root, TOTAL_FORCE_N)
            row, spectrum, _ = run_case(cfg, f0_hz, stage_dir)
            row.update({"eta2": np.nan, "eta3": np.nan, "k_contact": k_contact, "gap_mm": gap})
            rows.append(row)
            spectra[case] = spectrum

    table = pd.DataFrame(rows)
    base = table[table["case"] == "loose_bolt_linear_stiffness_drop"].iloc[0]
    table["Delta_R2_dB"] = np.nan
    table["Delta_R3_dB"] = np.nan
    nonlinear = table["model"].isin(["polynomial", "unilateral"])
    table.loc[nonlinear, "Delta_R2_dB"] = table.loc[nonlinear, "R2_dB"] - base["R2_dB"]
    table.loc[nonlinear, "Delta_R3_dB"] = table.loc[nonlinear, "R3_dB"] - base["R3_dB"]
    table.to_csv(stage_dir / "harmonic_indices_table_clean.csv", index=False)

    baseline_spectra = {}
    for rec in baseline_rows.to_dict("records"):
        cfg = demo.CaseConfig(rec["case"], rec["model"], Path(rec["run_dir"]).name, TOTAL_FORCE_N)
        run_dir = Path(rec["run_dir"])
        patch_nodes = demo.build_deck(cfg, run_dir)
        _, spectrum = analyze_run(cfg, run_dir, patch_nodes, f0_hz)
        baseline_spectra[rec["case"]] = spectrum

    plot_cases = dict(baseline_spectra)
    if nonlinear.any():
        best = table[nonlinear].copy()
        best["best_delta"] = best[["Delta_R2_dB", "Delta_R3_dB"]].max(axis=1)
        for case in best.sort_values("best_delta", ascending=False).head(4)["case"]:
            if case in spectra:
                plot_cases[case] = spectra[case]
    plot_stage3_spectra(stage_dir / "plate_nonlinear_spectrum_clean.png", plot_cases, table)
    return table


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    print("Stage 0: local nonlinear force verification")
    run_stage0()

    print("Stage 1/2: OpenRadioss linear baselines")
    linear_table, _ = run_stage1_stage2()
    print(linear_table[["case", "f0_kHz", "A1", "A2", "A3", "R2_dB", "R3_dB"]].to_string(index=False))

    selected_f0 = select_clean_frequency(linear_table)
    print(f"Selected clean frequency: f0={selected_f0 / 1e3:g} kHz")

    print("Stage 3: nonlinear loose-bolt parameter sweep")
    nonlinear_table = run_stage3(selected_f0, linear_table)
    cols = [
        "case", "f0_kHz", "A1", "A2", "A3", "R2", "R3", "R2_dB", "R3_dB",
        "Delta_R2_dB", "Delta_R3_dB", "d_max", "d_max_over_d0",
        "max_abs_F_linear", "max_abs_F_nonlinear", "F_nonlinear_ratio",
    ]
    print(nonlinear_table[cols].sort_values(["Delta_R2_dB", "Delta_R3_dB"], ascending=False).to_string(index=False))
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
