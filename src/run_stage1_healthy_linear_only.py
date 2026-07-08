from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_staged_openradioss_plate_workflow as staged
import steady_state_can_demo as demo


F0_LIST = [90e3, 110e3]
BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
OUT = BASE / "staged_results" / "stage1_healthy_linear"


def steady_error(run_dir: Path, run_root: str, patch_nodes: list[int], f0_hz: float) -> float:
    sig = demo.read_time_history(run_dir / f"{run_root}T01.csv", patch_nodes)
    time_s = sig["time_ms"].to_numpy(float) * 1e-3
    ux = sig["sensor_ux_mm"].to_numpy(float)
    t_end = float(time_s[-1])
    t_last, y_last = staged.exact_last_cycles(time_s, ux, f0_hz)
    duration = staged.FFT_CYCLES / f0_hz
    _, y_prev = staged.exact_last_cycles(time_s[time_s <= t_end - duration], ux[time_s <= t_end - duration], f0_hz)
    denom = np.linalg.norm(y_last)
    return float(np.linalg.norm(y_last - y_prev) / denom) if denom > 0 else np.nan


def plot_spectrum(row: dict, spectrum: tuple[np.ndarray, np.ndarray]) -> None:
    freq, amp = spectrum
    f0_hz = float(row["f0_hz"])
    ref = float(row["A1"]) if row["A1"] > 0 else 1.0
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    ax.plot(freq / 1e3, 20.0 * np.log10(amp / ref + 1e-15), lw=1.1)
    for fc, label in [(f0_hz, "f0"), (2.0 * f0_hz, "2f0"), (3.0 * f0_hz, "3f0")]:
        ax.axvline(fc / 1e3, color="k", ls="--", lw=0.8)
        ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re A1]")
    ax.set_title(f"healthy_linear baseline, f0={f0_hz / 1e3:g} kHz, raw signed ux")
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT / f"healthy_linear_spectrum_f0_{int(f0_hz / 1e3)}kHz.png", dpi=240)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print("Stage 1 only: healthy_linear baseline")
    print("FFT/projection signal used: raw signed ux")
    print("No nonlinear cases. No parameter sweep.")

    for f0_hz in F0_LIST:
        cfg = demo.CaseConfig(
            case="healthy_linear",
            model="healthy_linear",
            run_root=f"H{int(f0_hz / 1e3)}",
            total_force=staged.TOTAL_FORCE_N,
        )
        row, spectrum, patch_nodes = staged.run_case(cfg, f0_hz, OUT)
        run_dir = Path(row["run_dir"])
        row["steady_error"] = steady_error(run_dir, cfg.run_root, patch_nodes, f0_hz)
        row["acceptable"] = bool(row["R2_dB"] < -60.0 and row["R3_dB"] < -60.0)
        rows.append(row)
        plot_spectrum(row, spectrum)

    table = pd.DataFrame(rows)
    cols = [
        "case", "f0_kHz", "A1", "A2", "A3", "R2", "R3",
        "R2_dB", "R3_dB", "steady_error", "acceptable",
        "FFT_signal_used", "duration_cycles", "discard_cycles", "analysis_cycles",
    ]
    table[cols].to_csv(OUT / "healthy_linear_harmonic_table.csv", index=False)
    print(table[cols].to_string(index=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
