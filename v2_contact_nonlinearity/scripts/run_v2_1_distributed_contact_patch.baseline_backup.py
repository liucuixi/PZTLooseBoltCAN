from __future__ import annotations

import os
import re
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
from build_v2_contact_decks import insert_spring_time_history  # noqa: E402


CASE_NAME = "v2_1_distributed_unilateral_contact_patch"
RUN_ROOT = "U21DIST"
F0_HZ = 110e3
TOTAL_FORCE_N = 1.0
DURATION_CYCLES = 500
RAMP_CYCLES = 20
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200
GAP_MM = 5e-5
EPS_MM = 1e-6
K_OPEN_TOTAL = 0.005
K_CONTACT_TOTAL = 0.5


def node_id(i: int, j: int) -> int:
    return j * 1000 + i + 1


def distributed_pairs() -> list[tuple[int, int]]:
    left = [(49, 4), (49, 5), (49, 6)]   # x=98 mm, y=8/10/12 mm
    right = [(51, 4), (51, 5), (51, 6)]  # x=102 mm, y=8/10/12 mm
    return [(node_id(*a), node_id(*b)) for a in left for b in right]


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


def configure_model(n_springs: int) -> None:
    demo.F0_HZ = F0_HZ
    demo.F0_CYCLES_PER_MS = F0_HZ / 1e3
    demo.DURATION_CYCLES = DURATION_CYCLES
    demo.RAMP_CYCLES = RAMP_CYCLES
    demo.FFT_CYCLES = ANALYSIS_CYCLES
    demo.SAMPLES_PER_CYCLE_FFT = SAMPLES_PER_CYCLE
    demo.K_OPEN = K_OPEN_TOTAL / n_springs
    demo.K_CONTACT = K_CONTACT_TOTAL / n_springs
    demo.GAP = GAP_MM
    demo.EPS = EPS_MM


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


def has_normal_termination(run_dir: Path) -> bool:
    csv_path = run_dir / f"{RUN_ROOT}T01.csv"
    out_path = run_dir / f"{RUN_ROOT}_0001.out"
    if not csv_path.exists() or not out_path.exists():
        return False
    return "NORMAL TERMINATION" in out_path.read_text(encoding="ascii", errors="ignore")


def write_pair_manifest(run_dir: Path, pairs: list[tuple[int, int]]) -> None:
    lines = [
        "spring_id,node_1,node_2,x1_mm,y1_mm,x2_mm,y2_mm",
    ]
    for sid, (n1, n2) in enumerate(pairs, start=1):
        i1, j1 = (n1 - 1) % 1000, (n1 - 1) // 1000
        i2, j2 = (n2 - 1) % 1000, (n2 - 1) // 1000
        lines.append(f"{sid},{n1},{n2},{2*i1:g},{2*j1:g},{2*i2:g},{2*j2:g}")
    (run_dir / "distributed_contact_pairs.csv").write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    pairs = distributed_pairs()
    configure_paths()
    configure_model(len(pairs))

    run_dir = V2 / "decks" / CASE_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    case = demo.CaseConfig(CASE_NAME, "unilateral", RUN_ROOT, TOTAL_FORCE_N)
    demo.build_deck(case, run_dir)
    starter = run_dir / f"{RUN_ROOT}_0000.rad"
    replace_spring_pairs(starter, pairs)
    insert_spring_time_history(starter, len(pairs))
    write_pair_manifest(run_dir, pairs)

    if has_normal_termination(run_dir):
        print(f"Skipping completed {CASE_NAME}")
        return

    print(f"Running {CASE_NAME} with {len(pairs)} distributed unilateral spring pairs")
    print(f"k_open_i={demo.K_OPEN:g}, k_contact_i={demo.K_CONTACT:g}, gap={GAP_MM:g} mm, eps={EPS_MM:g} mm")
    demo.run_radioss(case, run_dir)
    print(f"Completed {CASE_NAME}: {run_dir}")


if __name__ == "__main__":
    main()
