from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Stage 0 only verifies the nonlinear force laws. It does not call OpenRadioss.
# Units: d is in mm.
F0_LIST = [90e3, 110e3]
FS = 20e6
DURATION_CYCLES = 100
D0_MM = 0.002
A_LIST = [0.5 * D0_MM, 1.0 * D0_MM, 2.0 * D0_MM]

K1 = 0.05
ETA2 = 0.5
ETA3 = 0.5
K_OPEN = 0.005
K_CONTACT = 0.2
# gap=0 gives a nearly half-wave response with strong 2f but very weak 3f.
# Stage 0 uses a small positive gap so the local force law demonstrably
# produces both 2f and 3f before any plate propagation is attempted.
GAP = 0.25 * D0_MM
EPS = 1e-5

BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
OUT = BASE / "stage0_local_force_results"


def exact_projection(time_s: np.ndarray, signal: np.ndarray, f0_hz: float, harmonic: int) -> float:
    y = signal - np.mean(signal)
    kernel = np.exp(-1j * 2.0 * np.pi * harmonic * f0_hz * time_s)
    return float(abs(2.0 / len(y) * np.sum(y * kernel)))


def fft_spectrum(time_s: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = signal - np.mean(signal)
    dt = float(np.median(np.diff(time_s)))
    freq = np.fft.rfftfreq(len(y), dt)
    amp = np.abs(np.fft.rfft(y)) * 2.0 / len(y)
    return freq, amp


def force_linear(d_mm: np.ndarray) -> np.ndarray:
    return K1 * d_mm


def force_polynomial(d_mm: np.ndarray) -> np.ndarray:
    return K1 * d_mm + K1 * ETA2 * (d_mm**2 / D0_MM) + K1 * ETA3 * (d_mm**3 / D0_MM**2)


def force_unilateral(d_mm: np.ndarray) -> np.ndarray:
    compression = 0.5 * ((d_mm - GAP) + np.sqrt((d_mm - GAP) ** 2 + EPS**2))
    return K_OPEN * d_mm + K_CONTACT * compression


def analyze_force(name: str, force: np.ndarray, time_s: np.ndarray, f0_hz: float) -> dict[str, float | str]:
    a1 = exact_projection(time_s, force, f0_hz, 1)
    a2 = exact_projection(time_s, force, f0_hz, 2)
    a3 = exact_projection(time_s, force, f0_hz, 3)
    r2 = a2 / a1 if a1 > 0 else np.nan
    r3 = a3 / a1 if a1 > 0 else np.nan
    return {
        "model": name,
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "R2": r2,
        "R3": r3,
        "R2_dB": 20.0 * np.log10(r2 + 1e-30),
        "R3_dB": 20.0 * np.log10(r3 + 1e-30),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | str]] = []

    for f0_hz in F0_LIST:
        duration_s = DURATION_CYCLES / f0_hz
        time_s = np.arange(0.0, duration_s, 1.0 / FS)

        fig, axes = plt.subplots(len(A_LIST), 1, figsize=(9.5, 8.0), sharex=True, constrained_layout=True)
        if len(A_LIST) == 1:
            axes = [axes]

        for ax, amp_d_mm in zip(axes, A_LIST):
            d_mm = amp_d_mm * np.sin(2.0 * np.pi * f0_hz * time_s)
            forces = {
                "linear": force_linear(d_mm),
                "polynomial": force_polynomial(d_mm),
                "smooth_unilateral_contact": force_unilateral(d_mm),
            }

            a1_linear = exact_projection(time_s, forces["linear"], f0_hz, 1)
            for model, force in forces.items():
                row = analyze_force(model, force, time_s, f0_hz)
                row.update({
                    "f0_hz": f0_hz,
                    "f0_kHz": f0_hz / 1e3,
                    "d_units": "mm",
                    "d0_mm": D0_MM,
                    "A_mm": amp_d_mm,
                    "A_over_d0": amp_d_mm / D0_MM,
                    "eta2": ETA2 if model == "polynomial" else np.nan,
                    "eta3": ETA3 if model == "polynomial" else np.nan,
                    "k_contact": K_CONTACT if model == "smooth_unilateral_contact" else np.nan,
                    "gap_mm": GAP if model == "smooth_unilateral_contact" else np.nan,
                })
                rows.append(row)

                freq, spec_amp = fft_spectrum(time_s, force)
                amp_db = 20.0 * np.log10(spec_amp / a1_linear + 1e-15)
                ax.plot(freq / 1e3, amp_db, lw=1.0, label=model)

            for fc, label in [(f0_hz, "f0"), (2.0 * f0_hz, "2f0"), (3.0 * f0_hz, "3f0")]:
                ax.axvline(fc / 1e3, color="k", ls="--", lw=0.75)
                ax.text(fc / 1e3 + 2.0, -5.0, label, rotation=90, va="top", fontsize=8)
            ax.set_xlim(0, 400)
            ax.set_ylim(-150, 15)
            ax.set_ylabel("Amp [dB re linear A1]")
            ax.set_title(f"f0={f0_hz / 1e3:g} kHz, A={amp_d_mm / D0_MM:g} d0")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        axes[-1].set_xlabel("Frequency [kHz]")
        fig.suptitle("Stage 0 local nonlinear force verification; d is in mm")
        fig.savefig(OUT / f"stage0_local_force_spectrum_f0_{int(f0_hz / 1e3)}kHz.png", dpi=240)
        plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stage0_local_force_harmonic_table.csv", index=False)

    cols = ["f0_kHz", "A_over_d0", "model", "A1", "A2", "A3", "R2", "R3", "R2_dB", "R3_dB"]
    print(table[cols].to_string(index=False))
    print(f"Wrote {OUT.resolve()}")


if __name__ == "__main__":
    main()
