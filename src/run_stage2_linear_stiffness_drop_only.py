from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_staged_openradioss_plate_workflow as staged
import steady_state_can_demo as demo


F0_HZ = 110e3
BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
OUT = BASE / "staged_results" / "stage2_linear_stiffness_drop"


def exact_window_ending_at(
    time_s: np.ndarray,
    signal: np.ndarray,
    f0_hz: float,
    end_time_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = staged.FFT_CYCLES / f0_hz
    t_start = end_time_s - duration
    n = staged.FFT_CYCLES * staged.SAMPLES_PER_CYCLE
    t_exact = t_start + np.arange(n) * (duration / n)
    return t_exact, np.interp(t_exact, t, y)


def steady_error(run_dir: Path, run_root: str, patch_nodes: list[int], f0_hz: float) -> float:
    sig = demo.read_time_history(run_dir / f"{run_root}T01.csv", patch_nodes)
    time_s = sig["time_ms"].to_numpy(float) * 1e-3
    ux = sig["sensor_ux_mm"].to_numpy(float)
    duration = staged.FFT_CYCLES / f0_hz
    t_end = float(time_s[-1])
    _, last = exact_window_ending_at(time_s, ux, f0_hz, t_end)
    _, prev = exact_window_ending_at(time_s, ux, f0_hz, t_end - duration)
    last = last - np.mean(last)
    prev = prev - np.mean(prev)
    denom = np.linalg.norm(last)
    return float(np.linalg.norm(last - prev) / denom) if denom > 0 else np.nan


def plot_spectrum(row: dict, spectrum: tuple[np.ndarray, np.ndarray]) -> None:
    freq, amp = spectrum
    ref = float(row["A1"]) if row["A1"] > 0 else 1.0
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    ax.plot(freq / 1e3, 20.0 * np.log10(amp / ref + 1e-15), lw=1.1)
    for fc, label in [(F0_HZ, "f0"), (2.0 * F0_HZ, "2f0"), (3.0 * F0_HZ, "3f0")]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re A1]")
    ax.set_title("linear stiffness-drop baseline, f0=110 kHz, raw signed ux")
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT / "linear_stiffness_drop_spectrum_f0_110kHz.png", dpi=240)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Stage 2 only: loose_bolt_linear_stiffness_drop baseline")
    print("FFT/projection signal used: raw signed ux - mean(raw signed ux)")
    print("No nonlinear cases. No parameter sweep.")

    cfg = demo.CaseConfig(
        case="loose_bolt_linear_stiffness_drop",
        model="linear_stiffness_drop",
        run_root="L110",
        total_force=staged.TOTAL_FORCE_N,
    )
    row, spectrum, patch_nodes = staged.run_case(cfg, F0_HZ, OUT)
    row["steady_error"] = steady_error(Path(row["run_dir"]), cfg.run_root, patch_nodes, F0_HZ)
    row["acceptable"] = bool(row["R2_dB"] < -60.0 and row["R3_dB"] < -60.0)

    plot_spectrum(row, spectrum)

    cols = [
        "case", "f0_kHz", "A1", "A2", "A3", "R2", "R3",
        "R2_dB", "R3_dB", "steady_error", "acceptable",
        "FFT_signal_used", "duration_cycles", "discard_cycles", "analysis_cycles",
    ]
    table = pd.DataFrame([row])
    table[cols].to_csv(OUT / "linear_stiffness_drop_harmonic_table.csv", index=False)

    summary = (
        f"A1={row['A1']:.12e}\n"
        f"A2={row['A2']:.12e}\n"
        f"A3={row['A3']:.12e}\n"
        f"R2_dB={row['R2_dB']:.6f}\n"
        f"R3_dB={row['R3_dB']:.6f}\n"
        f"steady_error={row['steady_error']:.12e}\n"
        f"acceptable={row['acceptable']}\n"
    )
    (OUT / "summary.txt").write_text(summary, encoding="ascii")
    print(summary)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
