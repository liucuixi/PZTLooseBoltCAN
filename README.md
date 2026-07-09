# PZTLooseBoltCAN

Minimal OpenRadioss demo for PZT-enabled nonlinear guided-wave diagnosis of a simplified loose-bolt/contact acoustic nonlinearity.

This repository contains:

- A 2D aluminum plate OpenRadioss model generator.
- Linear healthy and linear stiffness-drop baselines.
- A nonlinear polynomial spring loose-bolt demo.
- Final harmonic-index post-processing for two far-field sensors.

The final selected nonlinear case is:

```text
case = nonlinear_polynomial_quadratic_dominant_eta2_8
f0 = 110 kHz
d0 = 1e-4 mm
eta2 = 8.0
eta3 = 0.5
```

## Repository Layout

```text
src/
  steady_state_can_demo.py
  run_staged_openradioss_plate_workflow.py
  stage0_local_force_verification.py
  run_stage1_healthy_linear_only.py
  run_stage2_linear_stiffness_drop_only.py
  run_stage3c_quadratic_dominant_eta2_8.py
  package_final_eta2_8_results.py

decks/
  healthy_linear_H110/
  linear_stiffness_drop_L110/
  nonlinear_eta2_8_P110QDE8/

results/
  final_node10086_ux_spectrum_comparison.png
  final_node10081_uy_spectrum_comparison.png
  final_harmonic_index_table.csv
  final_summary_CN.txt
```

## Requirements

- Windows
- OpenRadioss Windows build
- Python 3.10+
- Python packages:
  - numpy
  - pandas
  - matplotlib

Install Python packages:

```powershell
pip install -r requirements.txt
```

## Path Configuration

The scripts do not contain local personal paths. Set these environment variables before running:

```powershell
$env:PZT_CAN_BASE = "<path-to-your-working-directory>"
$env:OPENRADIOSS_HOME = "<path-to-your-OpenRadioss-folder>"
$env:OPENRADIOSS_EXAMPLE_SRC = "<path-to-any-folder-containing-starter_win64.exe-and-engine_win64.exe>"
```

Adjust the paths to match your own OpenRadioss installation.

## Reproduce Main Workflow

From the repository root:

```powershell
cd src
python stage0_local_force_verification.py
python run_stage1_healthy_linear_only.py
python run_stage2_linear_stiffness_drop_only.py
python run_stage3c_quadratic_dominant_eta2_8.py
python package_final_eta2_8_results.py
```

The final result package is written under:

```text
%PZT_CAN_BASE%/staged_results/stage3c_quadratic_dominant_eta2_8/
```

## Final Results

The final demo compares:

1. `healthy_linear`
2. `loose_bolt_linear_stiffness_drop`
3. `nonlinear_polynomial_quadratic_dominant_eta2_8`

Final far-field harmonic enhancement relative to the linear stiffness-drop baseline:

```text
node 10086 ux:
  Delta_R2_dB = 27.98 dB
  Delta_R3_dB = 13.85 dB

node 10081 uy:
  Delta_R2_dB = 6.22 dB
  Delta_R3_dB = 13.35 dB
```

Interpretation:

- `node 10086, ux` is the recommended far-field channel for showing 2f0 enhancement.
- `node 10081, uy` is the recommended far-field channel for showing 3f0 enhancement.
- The nonlinear polynomial spring connection produces observable far-field harmonic enhancement.

## Important Limitation

This is a 2D simplified aluminum-plate and tabulated nonlinear spring demo. It is not a high-fidelity real loose-bolt contact model. It is intended as a runnable finite-element demonstration of contact-acoustic-nonlinearity-style harmonic generation.

## V2 Contact Nonlinearity

V2 work is under:

```text
v2_contact_nonlinearity/
```

It adds a unilateral/breathing contact demo:

```text
nonlinear_unilateral_contact_v2
```

See:

```text
v2_contact_nonlinearity/README_V2.md
```

## Manual Git Commands

Do not run `git push` until you have reviewed the files.

```powershell
cd clean_repo
git init
git add .
git commit -m "Add OpenRadioss loose-bolt nonlinear guided-wave demo"
git branch -M main
git remote add origin https://github.com/你的用户名/PZTLooseBoltCAN.git
git status
```

After reviewing `git status`, push manually if ready:

```powershell
git push -u origin main
```
