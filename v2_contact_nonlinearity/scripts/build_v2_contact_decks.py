from __future__ import annotations

import csv
import sys
from pathlib import Path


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
TOTAL_FORCE_N = 1.0
DURATION_CYCLES = 500
RAMP_CYCLES = 20
ANALYSIS_CYCLES = 50
SAMPLES_PER_CYCLE = 200

CASES = [
    demo.CaseConfig("healthy_linear", "healthy_linear", "H110", TOTAL_FORCE_N),
    demo.CaseConfig("loose_bolt_linear_stiffness_drop", "linear_stiffness_drop", "L110", TOTAL_FORCE_N),
    demo.CaseConfig("nonlinear_unilateral_contact_v2", "unilateral", "U110V2", TOTAL_FORCE_N),
]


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


def insert_spring_time_history(starter_path: Path, spring_count: int) -> None:
    text = starter_path.read_text(encoding="ascii")
    if "/TH/SPRING/500" in text:
        return
    spring_ids = list(range(1, spring_count + 1))
    lines = [
        "/TH/SPRING/500",
        "actual_loose_bolt_spring_force_history_attempt",
        "# Request actual spring force/history output if supported by this OpenRadioss spring formulation.",
        "DEF",
        "# spring element ids",
        *demo.group_lines(spring_ids),
    ]
    marker = "/BCS/1"
    if marker not in text:
        raise RuntimeError(f"Cannot insert /TH/SPRING: marker {marker!r} not found in {starter_path}")
    text = text.replace(marker, "\n".join(lines) + "\n" + marker, 1)
    starter_path.write_text(text, encoding="ascii")


def build_all_decks() -> None:
    configure_v2()
    decks_dir = V2 / "decks"
    summaries_dir = V2 / "summaries"
    decks_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cfg in CASES:
        run_dir = decks_dir / cfg.case
        patch_nodes = demo.build_deck(cfg, run_dir)
        if cfg.case == "nonlinear_unilateral_contact_v2":
            # steady_state_can_demo connects every patch node to BOLT_NODE_ID and
            # adds 4 cross-interface springs.
            insert_spring_time_history(run_dir / f"{cfg.run_root}_0000.rad", len(patch_nodes) + 4)
        rows.append({
            "case": cfg.case,
            "model": cfg.model,
            "run_root": cfg.run_root,
            "deck_dir": str(run_dir.relative_to(ROOT)),
            "starter_deck": str((run_dir / f"{cfg.run_root}_0000.rad").relative_to(ROOT)),
            "engine_deck": str((run_dir / f"{cfg.run_root}_0001.rad").relative_to(ROOT)),
            "f0_kHz": F0_HZ / 1e3,
            "duration_cycles": DURATION_CYCLES,
            "discard_cycles": DURATION_CYCLES - ANALYSIS_CYCLES,
            "analysis_cycles": ANALYSIS_CYCLES,
            "d_units": "mm",
            "k_open": K_OPEN if cfg.model == "unilateral" else "",
            "k_contact": K_CONTACT if cfg.model == "unilateral" else "",
            "gap_mm": GAP_MM if cfg.model == "unilateral" else "",
            "eps_mm": EPS_MM if cfg.model == "unilateral" else "",
            "actual_force_output_requested": cfg.model == "unilateral",
            "actual_force_output_keyword": "/TH/SPRING/500" if cfg.model == "unilateral" else "",
        })

    with (summaries_dir / "v2_deck_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    build_all_decks()
    print(f"Wrote V2 decks to {V2 / 'decks'}")
    print(f"Wrote manifest to {V2 / 'summaries' / 'v2_deck_manifest.csv'}")


if __name__ == "__main__":
    main()
