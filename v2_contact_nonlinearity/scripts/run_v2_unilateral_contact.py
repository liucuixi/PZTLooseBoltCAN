from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
V2 = ROOT / "v2_contact_nonlinearity"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(V2 / "scripts") not in sys.path:
    sys.path.insert(0, str(V2 / "scripts"))

import steady_state_can_demo as demo  # noqa: E402
from build_v2_contact_decks import (  # noqa: E402
    ANALYSIS_CYCLES,
    CASES,
    DURATION_CYCLES,
    EPS_MM,
    F0_HZ,
    GAP_MM,
    K_CONTACT,
    K_OPEN,
    RAMP_CYCLES,
    SAMPLES_PER_CYCLE,
    TOTAL_FORCE_N,
    insert_spring_time_history,
)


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


def configure_v2() -> None:
    demo.F0_HZ = F0_HZ
    demo.F0_CYCLES_PER_MS = F0_HZ / 1e3
    demo.DURATION_CYCLES = DURATION_CYCLES
    demo.RAMP_CYCLES = RAMP_CYCLES
    demo.FFT_CYCLES = ANALYSIS_CYCLES
    demo.SAMPLES_PER_CYCLE_FFT = SAMPLES_PER_CYCLE
    demo.K_OPEN = K_OPEN
    demo.K_CONTACT = K_CONTACT
    demo.GAP = GAP_MM
    demo.EPS = EPS_MM


def has_normal_termination(case: demo.CaseConfig, run_dir: Path) -> bool:
    csv_path = run_dir / f"{case.run_root}T01.csv"
    out_path = run_dir / f"{case.run_root}_0001.out"
    if not csv_path.exists() or not out_path.exists():
        return False
    return "NORMAL TERMINATION" in out_path.read_text(encoding="ascii", errors="ignore")


def main() -> None:
    configure_paths()
    configure_v2()
    decks_dir = V2 / "decks"
    decks_dir.mkdir(parents=True, exist_ok=True)

    for case in CASES:
        run_dir = decks_dir / case.case
        patch_nodes = demo.build_deck(case, run_dir)
        if case.case == "nonlinear_unilateral_contact_v2":
            insert_spring_time_history(run_dir / f"{case.run_root}_0000.rad", len(patch_nodes) + 4)
        if has_normal_termination(case, run_dir):
            print(f"Skipping completed {case.case}")
            continue
        print(f"Running V2 case: {case.case} ({case.run_root}), total_force={TOTAL_FORCE_N:g} N")
        demo.run_radioss(case, run_dir)

    print(f"V2 OpenRadioss cases completed under {decks_dir}")


if __name__ == "__main__":
    main()
