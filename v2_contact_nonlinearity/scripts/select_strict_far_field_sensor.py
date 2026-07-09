from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "v2_contact_nonlinearity"
SCRIPTS = V2 / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import analyze_v2_contact_results as analyzer  # noqa: E402


def main() -> None:
    table_path = V2 / "results" / "v2_harmonic_index_table.csv"
    if not table_path.exists():
        analyzer.analyze()
        return

    table = pd.read_csv(table_path)
    strict = table[
        (table["case"] == "nonlinear_unilateral_contact_v2")
        & (table["category"] == "far_field_sensor")
    ].copy()
    strict["passes_strict_standard"] = (
        (strict["Delta_R2_dB"] > 10.0)
        & (strict["Delta_R3_dB"] > 10.0)
        & (strict["steady_error"] < 1e-2)
    )
    strict = strict.sort_values(["passes_strict_standard", "score_combined"], ascending=[False, False])
    out = V2 / "results" / "v2_strict_sensor_selection.csv"
    strict.to_csv(out, index=False)
    if len(strict) and bool(strict.iloc[0]["passes_strict_standard"]):
        print(strict.head(1).to_string(index=False))
    else:
        print("No reliable far-field sensor/component found.")


if __name__ == "__main__":
    main()
