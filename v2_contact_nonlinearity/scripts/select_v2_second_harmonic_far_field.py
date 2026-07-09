from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "v2_contact_nonlinearity"
SCRIPTS = V2 / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import scan_v2_unilateral_far_field_sensors as scan  # noqa: E402


RESULTS = V2 / "results"
NONLINEAR_CASE = "nonlinear_unilateral_contact_v2"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table, spectra = scan.compute_table()

    far = table[
        (table["case"] == NONLINEAR_CASE)
        & (table["included_far_field"])
        & (~table["category"].str.contains("source|bolt|patch", case=False, na=False))
    ].copy()
    healthy = table[table["case"] == "healthy_linear"][["sensor_id", "component", "A1"]].rename(
        columns={"A1": "A1_healthy"}
    )
    far = far.merge(healthy, on=["sensor_id", "component"], how="left")
    far["passes_second_harmonic_standard"] = (
        (far["Delta_R2_dB"] > 10.0)
        & (far["steady_error"] < 1e-2)
    )
    far = far.sort_values(
        ["passes_second_harmonic_standard", "Delta_R2_dB"],
        ascending=[False, False],
    )
    out_table = RESULTS / "v2_second_harmonic_far_field_table.csv"
    far.to_csv(out_table, index=False)

    best = far.iloc[0]
    passed = bool(best["passes_second_harmonic_standard"])
    scan.plot_spectrum(
        best,
        spectra,
        RESULTS / "v2_second_harmonic_best_sensor_spectrum.png",
        f"V2 second harmonic best: node {int(best['sensor_id'])}, {best['component']}",
    )

    summary = f"""【结论】
{"找到远端 2f0 增强点。" if passed else "未找到满足标准的远端 2f0 增强点。"}

【为什么只看二次谐波】
loose bolt / breathing contact 属于非对称接触非线性，二次谐波是合理主指标；三次谐波在本 V2 中只作为辅助输出，不作为通过标准。

【最佳远端传感器】
node = {int(best['sensor_id'])}
component = {best['component']}
Delta_R2_dB = {best['Delta_R2_dB']:.6f} dB
R2_dB = {best['R2_dB']:.6f} dB
Delta_R3_dB = {best['Delta_R3_dB']:.6f} dB
R3_dB = {best['R3_dB']:.6f} dB
steady_error = {best['steady_error']:.6g}

【是否通过】
标准：Delta_R2_dB > 10 dB 且 steady_error < 1e-2
结果：{"Yes" if passed else "No"}

【局限性】
这是二维简化铝板 + unilateral contact spring demo，不是真实三维螺栓预紧-摩擦-接触高保真模型。
"""
    out_summary = RESULTS / "v2_second_harmonic_best_sensor_summary_CN.txt"
    out_summary.write_text(summary, encoding="utf-8")

    print("Wrote", out_table)
    print("Wrote", out_summary)
    print("Wrote", RESULTS / "v2_second_harmonic_best_sensor_spectrum.png")
    print(f"best node={int(best['sensor_id'])} component={best['component']}")
    print(f"Delta_R2_dB={best['Delta_R2_dB']:.6f}")
    print(f"R2_dB={best['R2_dB']:.6f}")
    print(f"Delta_R3_dB={best['Delta_R3_dB']:.6f}")
    print(f"R3_dB={best['R3_dB']:.6f}")
    print(f"steady_error={best['steady_error']:.6g}")
    print("passed=", "Yes" if passed else "No")


if __name__ == "__main__":
    main()
