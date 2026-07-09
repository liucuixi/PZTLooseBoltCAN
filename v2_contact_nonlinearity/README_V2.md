# V2 Contact Nonlinearity Demo

This folder contains the V2 upgrade from the V1 polynomial nonlinear spring demo to a unilateral/breathing contact acoustic nonlinearity demo.

V2 does not overwrite V1 files.

## Case

```text
nonlinear_unilateral_contact_v2
```

## Contact Model

```text
compression = 0.5*((d - gap) + sqrt((d - gap)^2 + eps^2))
F = k_open*d + k_contact*compression
```

Units:

```text
d, gap, eps are in mm.
```

Parameters:

```text
f0 = 110 kHz
k_open = 0.005
k_contact = 0.5
gap = 5e-5 mm
eps = 1e-6 mm
duration = 500 cycles
discard = 450 cycles
analysis = exact last 50 cycles
```

## Scripts

```text
scripts/build_v2_contact_decks.py
scripts/analyze_v2_contact_results.py
scripts/select_strict_far_field_sensor.py
```

## Step 1: Build Decks Only

This does not run OpenRadioss.

```powershell
cd clean_repo
python .\v2_contact_nonlinearity\scripts\build_v2_contact_decks.py
```

Expected deck folders:

```text
v2_contact_nonlinearity/decks/healthy_linear/
v2_contact_nonlinearity/decks/loose_bolt_linear_stiffness_drop/
v2_contact_nonlinearity/decks/nonlinear_unilateral_contact_v2/
```

The nonlinear V2 starter deck requests actual spring history output with:

```text
/TH/SPRING/500
```

If OpenRadioss does not emit spring force columns for this spring formulation, post-processing falls back to reconstructed `F_connection(t)` and labels it as reconstructed.

## Step 2: Run OpenRadioss Manually

Run each deck folder manually with your local OpenRadioss executables.

Example pattern:

```powershell
cd .\v2_contact_nonlinearity\decks\nonlinear_unilateral_contact_v2
.\starter_win64.exe -i U110V2_0000.rad
.\engine_win64.exe -i U110V2_0001.rad
```

Convert `T01` to CSV using your OpenRadioss `th_to_csv_win64.exe`:

```powershell
th_to_csv_win64.exe U110V2T01
```

Repeat for:

```text
H110
L110
U110V2
```

## Step 3: Analyze Results

After all `T01.csv` files exist:

```powershell
cd clean_repo
python .\v2_contact_nonlinearity\scripts\analyze_v2_contact_results.py
```

Outputs:

```text
v2_contact_nonlinearity/results/v2_far_field_spectrum_comparison.png
v2_contact_nonlinearity/results/v2_harmonic_index_table.csv
v2_contact_nonlinearity/results/v2_strict_sensor_selection.csv
v2_contact_nonlinearity/results/v2_best_sensor_summary_CN.txt
v2_contact_nonlinearity/results/v2_contact_force_spectrum.png
v2_contact_nonlinearity/results/v2_source_vs_sensor_table.csv
```

## Strict Far-Field Sensor Rule

The strict selector excludes source/bolt/patch nodes and near-source nodes. A sensor/component passes only if:

```text
Delta_R2_dB > 10 dB
Delta_R3_dB > 10 dB
steady_error < 1e-2
```

If no sensor/component passes, the summary reports:

```text
No reliable far-field sensor/component found.
```
