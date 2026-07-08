from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Units in OpenRadioss decks: kg, mm, ms.
# Therefore the nonlinear contact relative displacement d is in mm.
F0_HZ = 100e3
F0_CYCLES_PER_MS = 100.0
DURATION_CYCLES = 300
RAMP_CYCLES = 20
FFT_CYCLES = 50
SAMPLES_PER_CYCLE_FFT = 200
# Contact relative displacement d is in mm. Keep the default scale tied to
# the physical loose-bolt workflow; parameter scans may override it.
D0_MM = 0.002
K1 = 0.05
ETA2 = 0.5
ETA3 = 1.0
K_DROP = 0.005
K_OPEN = 0.005
K_CONTACT = 0.2
GAP = 0.0
EPS = 1e-5
BANDWIDTH_HZ = 2e3

# Configure local paths through environment variables before running.
# Example: $env:PZT_CAN_BASE = "<path-to-your-working-directory>"
BASE = Path(os.environ.get("PZT_CAN_BASE", Path.cwd() / "PZTLooseBoltCAN_workdir"))
RUNS_DIR = BASE / "runs"
RESULTS = BASE / "results"
OPENRADIOSS = Path(os.environ.get("OPENRADIOSS_HOME", Path.cwd() / "OpenRadioss"))
SOLVER_SRC = Path(os.environ.get("OPENRADIOSS_EXAMPLE_SRC", Path.cwd()))
TH_TO_CSV = OPENRADIOSS / "exec" / "th_to_csv_win64.exe"

SENSOR_NODE_IDS = [10081, 10082, 10083, 10084, 10085, 10086]
BOLT_NODE_ID = 900001


@dataclass(frozen=True)
class CaseConfig:
    case: str
    model: str
    run_root: str
    total_force: float = 8.0


def band_peak(freq: np.ndarray, amp: np.ndarray, fc: float, bw: float = BANDWIDTH_HZ) -> float:
    idx = (freq >= fc - bw) & (freq <= fc + bw)
    return float(np.max(amp[idx])) if np.any(idx) else float("nan")


def connection_force_healthy_linear(d: np.ndarray, k_linear: float = K1) -> np.ndarray:
    # Healthy reference only: linear force, no abs/max/sqrt/gap/d**2/d**3 terms.
    return k_linear * d


def fft_signal(time_s: np.ndarray, x: np.ndarray, use_hann: bool = False) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = x[order] - np.mean(x[order])
    dt = float(np.median(np.diff(t)))
    win = np.hanning(len(y)) if use_hann else np.ones(len(y))
    freq = np.fft.rfftfreq(len(y), dt)
    amp = np.abs(np.fft.rfft(y * win)) * 2.0 / max(np.sum(win), 1e-30)
    return freq, amp


def ramped_sine(t_ms: float) -> float:
    t_ramp_ms = RAMP_CYCLES / F0_CYCLES_PER_MS
    if t_ms < t_ramp_ms:
        ramp = 0.5 * (1.0 - math.cos(math.pi * t_ms / t_ramp_ms))
    else:
        ramp = 1.0
    return ramp * math.sin(2.0 * math.pi * F0_CYCLES_PER_MS * t_ms)


def exact_last_integer_cycles(
    time_s: np.ndarray,
    signal: np.ndarray,
    cycles: int = FFT_CYCLES,
    samples_per_cycle: int = SAMPLES_PER_CYCLE_FFT,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time_s)
    t = time_s[order]
    y = signal[order].astype(float)
    duration = cycles / F0_HZ
    t_end = float(t[-1])
    t_start = t_end - duration
    n = cycles * samples_per_cycle
    t_exact = t_start + np.arange(n) * (duration / n)
    y_exact = np.interp(t_exact, t, y)
    return t_exact, y_exact


def nonlinear_force(model: str, d: np.ndarray) -> np.ndarray:
    # d is in mm.
    if model in {"linear", "healthy_linear"}:
        return connection_force_healthy_linear(d)
    if model == "polynomial":
        return K1 * d + K1 * ETA2 * (d**2 / D0_MM) + K1 * ETA3 * (d**3 / D0_MM**2)
    if model == "unilateral":
        compression = 0.5 * ((d - GAP) + np.sqrt((d - GAP) ** 2 + EPS**2))
        return K_OPEN * d + K_CONTACT * compression
    raise ValueError(model)


def local_force_verification() -> pd.DataFrame:
    out = RESULTS / "local_force_verification"
    out.mkdir(parents=True, exist_ok=True)
    fs = 20e6
    n_cycles = 100
    duration = n_cycles / F0_HZ
    t = np.arange(0.0, duration, 1.0 / fs)
    d = D0_MM * np.sin(2 * np.pi * F0_HZ * t)

    rows = []
    spectra = {}
    af_linear = None
    for name, model in [
        ("linear", "linear"),
        ("polynomial_eta2_0p5_eta3_1p0", "polynomial"),
        ("smooth_unilateral_contact", "unilateral"),
    ]:
        force = nonlinear_force(model, d)
        freq, amp = fft_signal(t, force)
        af = band_peak(freq, amp, F0_HZ)
        a2 = band_peak(freq, amp, 2 * F0_HZ)
        a3 = band_peak(freq, amp, 3 * F0_HZ)
        if model == "linear":
            af_linear = af
        rows.append({
            "case": name,
            "Af": af,
            "A2f": a2,
            "A3f": a3,
            "R2": a2 / af if af else np.nan,
            "R3": a3 / af if af else np.nan,
        })
        spectra[name] = (freq, amp)

    ref = af_linear or 1.0
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for name, (freq, amp) in spectra.items():
        amp_db = 20 * np.log10(amp / ref + 1e-15)
        ax.plot(freq / 1e3, amp_db, lw=1.2, label=name)
    for f, label in [(100, "f0"), (200, "2f0"), (300, "3f0")]:
        ax.axvline(f, color="k", ls="--", lw=0.8)
        ax.text(f + 3, -5, label, rotation=90, va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re linear Af]")
    ax.set_title(f"Local nonlinear force verification, d=A sin(2*pi*f0*t), A=d0={D0_MM:g} mm")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out / "local_force_spectrum_db.png", dpi=220)
    plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(out / "local_force_harmonics.csv", index=False)
    return table


def node_id(i: int, j: int) -> int:
    return j * 1000 + i + 1


def group_lines(ids: list[int], per_line: int = 8) -> list[str]:
    lines = []
    for i in range(0, len(ids), per_line):
        lines.append("".join(f"{x:10d}" for x in ids[i:i + per_line]))
    return lines


def th_node_lines(ids: list[int]) -> list[str]:
    return [f"{nid:10d}{0:10d}" for nid in ids]


def force_curve(model: str) -> list[str]:
    if model == "healthy_linear":
        xs = np.linspace(-0.05, 0.05, 401)
        ys = K1 * xs
        title = "healthy_linear_connection_k_0p05_d_mm"
    elif model == "linear_stiffness_drop":
        xs = np.linspace(-0.05, 0.05, 401)
        ys = K_DROP * xs
        title = "linear_loose_bolt_stiffness_drop_d_mm"
    elif model == "polynomial":
        # Keep the explicit spring table near the expected contact motion.
        # A very wide polynomial table creates huge far-field tangent stiffness
        # and collapses the OpenRadioss stable time step even though those
        # displacements are never reached.
        xs = np.linspace(-0.02, 0.02, 1001)
        ys = nonlinear_force("polynomial", xs)
        title = f"polynomial_contact_k1_0p05_d0_{D0_MM:g}_eta2_{ETA2:g}_eta3_{ETA3:g}_d_mm"
    elif model == "unilateral":
        xs = np.linspace(-0.05, 0.05, 1001)
        ys = nonlinear_force("unilateral", xs)
        title = f"smooth_unilateral_contact_kopen_{K_OPEN:g}_kcontact_{K_CONTACT:g}_gap_{GAP:g}_d_mm"
    else:
        raise ValueError(model)
    return ["/FUNCT/2", title, "#                  X                   Y"] + [
        f"{float(x):20.10g}{float(y):20.10g}" for x, y in zip(xs, ys)
    ]


def spring_property(use_curve: bool) -> list[str]:
    fid = 2 if use_curve else 0
    linear_k = "              5.0E-3              2.0E-6                   0                   0                   0"
    out = [
        "/PROP/SPR_BEAM/2",
        "loose_bolt_connection_spring",
        "#               Mass             Inertia   skew_ID   sens_ID    Isflag     Ifail     Ileng    Ifail2",
        "               1E-6                1E-6         0         0         0         0         0         0",
    ]
    for _ in range(3):
        out += [
            "#              KTens               CTens               ATens               BTens               DTens",
            linear_k,
            "#  fct_ID1     HTens   fct_ID2   fct_ID3   fct_ID4                 delta_minTens       delta_maxTens",
            f"{fid:10d}         1         0         0         0                          -0.05                0.05",
            "#                  F                   E              Ascale             Hscalex",
            "                   0                   0                   0                   0",
        ]
    for _ in range(3):
        out += [
            "#                  K                   C                   A                   B                   D",
            "              1.0E-4              1.0E-6                   0                   0                   0",
            "#       N1         H        N2        N3        N4                     theta_min           theta_max",
            "         0         1         0         0         0                             0                   0",
            "#                  F                   E              Ascale             Hscalex",
            "                   0                   0                   0                   0",
        ]
    out += [
        "#                 V0              Omega0                Fcut   Fsmooth",
        "                   0                   0                   0         0",
        "#                  C                   n               alpha                beta",
        "                   0                   0                   0                   0",
        "                   0                   0                   0                   0",
        "                   0                   0                   0                   0",
        "                   0                   0                   0                   0",
        "                   0                   0                   0                   0",
        "                   0                   0                   0                   0",
    ]
    return out


def build_deck(cfg: CaseConfig, run_dir: Path) -> list[int]:
    run_dir.mkdir(parents=True, exist_ok=True)
    length = 200.0
    height = 20.0
    dx = 2.0
    dy = 2.0
    nx = int(length / dx)
    ny = int(height / dy)
    duration_ms = DURATION_CYCLES / F0_CYCLES_PER_MS
    force_per_node = cfg.total_force / 6.0

    nodes: list[str] = []
    fixed_nodes: list[int] = []
    actuator_nodes: list[int] = []
    sensor_nodes: list[int] = []
    patch_nodes: list[int] = []

    for j in range(ny + 1):
        y = j * dy
        for i in range(nx + 1):
            x = i * dx
            nid = node_id(i, j)
            nodes.append(f"{nid:10d}{x:20.10g}{y:20.10g}{0.0:20.10g}")
            if i == 0:
                fixed_nodes.append(nid)
            if abs(y - height) < 1e-9 and 20.0 <= x <= 30.0:
                actuator_nodes.append(nid)
            if abs(y - height) < 1e-9 and 160.0 <= x <= 170.0:
                sensor_nodes.append(nid)
            if (x - 100.0) ** 2 + (y - 10.0) ** 2 <= 6.0 ** 2:
                patch_nodes.append(nid)

    has_bolt = cfg.model != "healthy"
    if has_bolt:
        nodes.append(f"{BOLT_NODE_ID:10d}{100.0:20.10g}{10.0:20.10g}{2.0:20.10g}")

    shells: list[str] = []
    eid = 1
    for j in range(ny):
        for i in range(nx):
            shells.append(f"{eid:10d}{node_id(i, j):10d}{node_id(i + 1, j):10d}{node_id(i + 1, j + 1):10d}{node_id(i, j + 1):10d}")
            eid += 1

    # Continuous sine with 20-cycle ramp-up. Use 100 points per cycle for load interpolation.
    npts = DURATION_CYCLES * 100
    funct_lines = []
    for k in range(npts + 1):
        t = duration_ms * k / npts
        val = ramped_sine(t)
        funct_lines.append(f"{t:20.10g}{val:20.10g}")

    starter = [
        "#RADIOSS STARTER",
        "/BEGIN",
        f"{cfg.run_root:<80s}",
        "      2019         0",
        "                  kg                  mm                  ms",
        "                  kg                  mm                  ms",
        "/TITLE",
        f"steady CAN loose bolt {cfg.case}; ramped continuous sine; d in mm",
        "/MAT/LAW1/1",
        "aluminum_E70GPa_nu033_rho2700",
        "#              RHO_I",
        "             2.7E-6",
        "#                  E                  Nu",
        "               70000                0.33",
        "/PROP/SHELL/1",
        "plate_shell_1mm",
        "#        Ishell    Ismstr     Ish3n    Idrill                             P_thick_fail",
        "        24         0         0         0                                       0",
        "#                 hm                  hf                  hr                  dm                  dn",
        "                  0                   0                   0                   0                   0",
        "#        N   Istrain               Thick              Ashear              Ithick     Iplas",
        "         5         1                   1                   0                   1         1",
    ]
    if has_bolt:
        starter += force_curve(cfg.model)
        starter += spring_property(use_curve=True)
    starter += ["/NODE", *nodes, "/PART/1", "aluminum_plate_shell", "         1         1         0", "/SHELL/1", *shells]
    if has_bolt:
        spring_pairs = [(nid, BOLT_NODE_ID) for nid in patch_nodes]
        spring_pairs += [
            (node_id(49, 5), node_id(51, 5)),
            (node_id(50, 4), node_id(50, 6)),
            (node_id(49, 4), node_id(51, 6)),
            (node_id(49, 6), node_id(51, 4)),
        ]
        starter += ["/PART/2", "loose_bolt_connection_region", "         2         0         0", "/SPRING/2"]
        for sid, (n1, n2) in enumerate(spring_pairs, start=1):
            starter.append(f"{sid:10d}{n1:10d}{n2:10d}")

    raw_contact_group = [BOLT_NODE_ID, *patch_nodes] if has_bolt else [node_id(50, 5), *patch_nodes]
    contact_group = list(dict.fromkeys(raw_contact_group))
    starter += [
        "/GRNOD/NODE/100", "fixed_left_edge_x0", *group_lines(fixed_nodes),
        "/GRNOD/NODE/200", "equivalent_pzt_actuator_top_20_30mm", *group_lines(actuator_nodes),
        "/GRNOD/NODE/300", "sensor_top_160_170mm", *group_lines(sensor_nodes),
        "/GRNOD/NODE/400", "loose_bolt_contact_patch_nodes", *group_lines(contact_group),
        "/TH/NODE/300", "sensor_top_160_170mm_displacement",
        "#     var1      var2      var3      var4      var5      var6      var7      var8      var9     var10",
        "DEF",
        "#    NODid     Iskew                                           NODname",
        *th_node_lines(sensor_nodes),
        "/TH/NODE/400", "loose_bolt_contact_patch_displacement",
        "#     var1      var2      var3      var4      var5      var6      var7      var8      var9     var10",
        "DEF",
        "#    NODid     Iskew                                           NODname",
        *th_node_lines(contact_group),
        "/BCS/1", "fixed_left_edge_x0", "#  Tra rot   skew_ID  grnod_ID", "   111 111         0       100",
        "/FUNCT/1", "ramped_continuous_sine_100kHz_300cycles", "#                  X                   Y", *funct_lines,
        "/CLOAD/1", "equivalent_PZT_x_force_continuous_sine",
        "#funct_IDT       Dir   skew_ID sensor_ID  grnod_ID   Itypfun             Ascalex             Fscaley",
        f"{1:10d}{'X':>10s}{0:10d}{0:10d}{200:10d}{1:10d}{1.0:20.10g}{force_per_node:20.10g}",
        "/END",
    ]

    engine = [
        "#RADIOSS ENGINE",
        "/MON/ON",
        "/PRINT/-100/0",
        f"/RUN/{cfg.run_root}/1/",
        f"{duration_ms:20.10g}",
        "/TFILE/0",
        "#            dT_HIS",
        "0.00005",
        "/TITLE",
        f"{cfg.run_root}_STEADY_CAN_LOOSE_BOLT",
        "/VERS/2019",
    ]

    (run_dir / f"{cfg.run_root}_0000.rad").write_text("\n".join(starter) + "\n", encoding="ascii")
    (run_dir / f"{cfg.run_root}_0001.rad").write_text("\n".join(engine) + "\n", encoding="ascii")
    return patch_nodes


def env_for_radioss() -> dict[str, str]:
    env = dict(os.environ)
    env["OPENRADIOSS_PATH"] = str(OPENRADIOSS)
    env["RAD_CFG_PATH"] = str(OPENRADIOSS / "hm_cfg_files")
    env["RAD_H3D_PATH"] = str(OPENRADIOSS / "extlib" / "h3d" / "lib" / "win64")
    env["KMP_STACKSIZE"] = "400m"
    env["OMP_NUM_THREADS"] = "1"
    env["KMP_AFFINITY"] = "disabled"
    env["I_MPI_PIN_DOMAIN"] = "auto"
    extra = [
        str(OPENRADIOSS / "extlib" / "hm_reader" / "win64"),
        str(OPENRADIOSS / "extlib" / "intelOneAPI_runtime" / "win64"),
    ]
    env["PATH"] = ";".join(extra + [env.get("PATH", "")])
    return env


def run_radioss(cfg: CaseConfig, run_dir: Path) -> None:
    shutil.copy2(SOLVER_SRC / "starter_win64.exe", run_dir / "starter_win64.exe")
    shutil.copy2(SOLVER_SRC / "engine_win64.exe", run_dir / "engine_win64.exe")
    env = env_for_radioss()
    subprocess.run([str(run_dir / "starter_win64.exe"), "-i", f"{cfg.run_root}_0000.rad"], cwd=run_dir, env=env, check=True)
    subprocess.run([str(run_dir / "engine_win64.exe"), "-i", f"{cfg.run_root}_0001.rad"], cwd=run_dir, env=env, check=True)
    subprocess.run([str(TH_TO_CSV), f"{cfg.run_root}T01"], cwd=run_dir, env=env, check=True)


def has_completed_time_history(run_dir: Path, run_root: str) -> bool:
    csv_path = run_dir / f"{run_root}T01.csv"
    out_path = run_dir / f"{run_root}_0001.out"
    if not csv_path.exists() or not out_path.exists():
        return False
    try:
        return "NORMAL TERMINATION" in out_path.read_text(encoding="ascii", errors="ignore")
    except OSError:
        return False


def first_ux_columns(df: pd.DataFrame, label: str, node_ids: list[int]) -> list[str]:
    cols = []
    for nid in node_ids:
        matches = [c for c in df.columns if label in c and str(nid) in c]
        if not matches:
            matches = [c for c in df.columns if str(nid) in c]
        if not matches:
            raise RuntimeError(f"Missing ux column for node {nid}")
        cols.append(matches[0])
    return cols


def read_time_history(csv_path: Path, patch_nodes: list[int]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    sensor_cols = first_ux_columns(df, "sensor_top_160_170mm_displacement", SENSOR_NODE_IDS)
    out = pd.DataFrame({
        "time_ms": df["time"].to_numpy(float),
        "sensor_ux_mm": df[sensor_cols].mean(axis=1).to_numpy(float),
    })
    if any(str(BOLT_NODE_ID) in c for c in df.columns):
        bolt_col = first_ux_columns(df, "loose_bolt_contact_patch_displacement", [BOLT_NODE_ID])[0]
        patch_cols = first_ux_columns(df, "loose_bolt_contact_patch_displacement", patch_nodes)
        out["d_contact_mm"] = df[bolt_col].to_numpy(float) - df[patch_cols].mean(axis=1).to_numpy(float)
    else:
        out["d_contact_mm"] = np.nan
    return out


def steady_window(sig: pd.DataFrame) -> pd.DataFrame:
    # FFT signal used: raw signed ux. Interpolate the final 50 cycles onto an
    # exact integer-period grid to avoid spectral leakage being misread as 2f/3f.
    time_s = sig["time_ms"].to_numpy(float) * 1e-3
    t_exact, ux_exact = exact_last_integer_cycles(time_s, sig["sensor_ux_mm"].to_numpy(float))
    if "d_contact_mm" in sig and np.any(np.isfinite(sig["d_contact_mm"].to_numpy(float))):
        _, d_exact = exact_last_integer_cycles(time_s, sig["d_contact_mm"].to_numpy(float))
    else:
        d_exact = np.full_like(ux_exact, np.nan)
    return pd.DataFrame({
        "time_ms": t_exact * 1e3,
        "sensor_ux_mm": ux_exact,
        "d_contact_mm": d_exact,
    })


def postprocess_plate(manifest: pd.DataFrame, patch_nodes_map: dict[str, list[int]]) -> pd.DataFrame:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    signals = []
    spectra = {}
    healthy_af = None

    for rec in manifest.to_dict("records"):
        run_dir = Path(rec["run_dir"])
        sig = read_time_history(run_dir / f"{rec['run_root']}T01.csv", patch_nodes_map[rec["run_root"]])
        sig["case"] = rec["case"]
        signals.append(sig)
        sw = steady_window(sig)
        freq, amp = fft_signal(sw["time_ms"].to_numpy(float) * 1e-3, sw["sensor_ux_mm"].to_numpy(float), use_hann=False)
        af = band_peak(freq, amp, F0_HZ)
        a2 = band_peak(freq, amp, 2 * F0_HZ)
        a3 = band_peak(freq, amp, 3 * F0_HZ)
        if rec["case"] == "healthy_linear":
            healthy_af = af

        d = sw["d_contact_mm"].to_numpy(float)
        dmax = float(np.nanmax(np.abs(d))) if np.any(np.isfinite(d)) else np.nan
        if rec["model"] == "polynomial":
            f_total = nonlinear_force("polynomial", d)
            f_linear = K1 * d
        elif rec["model"] == "unilateral":
            f_total = nonlinear_force("unilateral", d)
            f_linear = K_OPEN * d
        else:
            f_total = np.full_like(d, np.nan)
            f_linear = np.full_like(d, np.nan)
        nonlinear_ratio = np.nan
        if np.any(np.isfinite(f_total)):
            fnl = f_total - f_linear
            denom = np.nanmax(np.abs(f_linear))
            nonlinear_ratio = float(np.nanmax(np.abs(fnl)) / denom) if denom > 0 else np.nan

        rows.append({
            "case": rec["case"],
            "Af": af,
            "A2f": a2,
            "A3f": a3,
            "R2": a2 / af if af else np.nan,
            "R3": a3 / af if af else np.nan,
            "beta2": a2 / af**2 if af else np.nan,
            "beta3": a3 / af**3 if af else np.nan,
            "d_max_mm": dmax,
            "dmax_over_d0": dmax / D0_MM if np.isfinite(dmax) else np.nan,
            "nonlinear_ratio": nonlinear_ratio,
            "dt_us": float(np.median(np.diff(sw["time_ms"]))) * 1000.0,
            "n_fft": len(sw),
        })
        spectra[rec["case"]] = (freq, amp)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "harmonic_indices_table_clean.csv", index=False)
    pd.concat(signals, ignore_index=True).to_csv(RESULTS / "steady_plate_time_histories.csv", index=False)

    ref = healthy_af or 1.0
    fig, ax = plt.subplots(figsize=(10, 5.2), constrained_layout=True)
    for name, (freq, amp) in spectra.items():
        amp_db = 20 * np.log10(amp / ref + 1e-15)
        ax.plot(freq / 1e3, amp_db, lw=1.15, label=name)
    for f, lab in [(100, "f0"), (200, "2f0"), (300, "3f0")]:
        ax.axvline(f, color="k", ls="--", lw=0.8)
        ax.text(f + 3, -5, lab, rotation=90, va="top")
    ax.set_xlim(0, 400)
    ax.set_ylim(-150, 10)
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [dB re healthy Af]")
    ax.set_title("Plate steady-state spectrum, ramped continuous 100 kHz sine, FFT exact last 50 cycles")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(RESULTS / "plate_steady_state_spectrum_clean.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for name in spectra:
        sig = next(s for s in signals if s["case"].iloc[0] == name)
        sw = steady_window(sig)
        ax.plot(sw["time_ms"], sw["sensor_ux_mm"], lw=1.0, label=name)
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Mean sensor ux [mm]")
    ax.set_title("Plate steady-state time histories, exact FFT window")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(RESULTS / "plate_steady_state_time_window_clean.png", dpi=220)
    plt.close(fig)
    return table


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("FFT signal used: raw signed ux")
    print("Healthy force reference: connection_force_healthy_linear(d) = k_linear*d")
    print("Clean FFT: exact last 50 cycles, no abs/magnitude/RMS/envelope/energy.")
    local_table = local_force_verification()
    print("LOCAL FORCE VERIFICATION")
    print(local_table.to_string(index=False))
    if not np.all(local_table.loc[local_table["case"] != "linear", ["A2f", "A3f"]].to_numpy() > 0):
        print("Local nonlinear force failed to generate harmonics; stopping before plate model.")
        return

    configs = [
        CaseConfig("healthy_linear", "healthy", "SS001"),
        CaseConfig("loose_bolt_linear_stiffness_drop", "linear_stiffness_drop", "SS002"),
        CaseConfig("loose_bolt_nonlinear_polynomial", "polynomial", "SS003"),
        CaseConfig("loose_bolt_nonlinear_unilateral_contact", "unilateral", "SS004"),
    ]
    manifest_rows = []
    patch_nodes_map: dict[str, list[int]] = {}
    for cfg in configs:
        run_dir = RUNS_DIR / cfg.run_root
        patch_nodes = build_deck(cfg, run_dir)
        patch_nodes_map[cfg.run_root] = patch_nodes
        manifest_rows.append({
            "run_root": cfg.run_root,
            "run_dir": str(run_dir),
            "case": cfg.case,
            "model": cfg.model,
            "total_force": cfg.total_force,
            "d_units": "mm",
        })
        if has_completed_time_history(run_dir, cfg.run_root):
            print(f"Skipping completed {cfg.run_root}: {cfg.case}")
        else:
            print(f"Running {cfg.run_root}: {cfg.case}")
            run_radioss(cfg, run_dir)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(RESULTS / "steady_plate_manifest.csv", index=False)
    plate_table = postprocess_plate(manifest, patch_nodes_map)
    print("PLATE STEADY-STATE HARMONICS")
    print(plate_table.to_string(index=False))
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
