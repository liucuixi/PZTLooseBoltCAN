# V2.1 Distributed Contact Patch Sweep

This folder keeps the previous V1/V2/V2.1 results intact. The V2.1 sweep
framework is for diagnosing why the distributed unilateral contact patch improves
remote 2f0 but does not yet pass the far-field second-harmonic criterion.

## Main Script

```powershell
cd "C:\Users\P323252\Documents\Codex\2026-07-03\i-want-you-to-create-a\clean_repo"
& "C:\Users\P323252\AppData\Local\anaconda3\python.exe" .\v2_contact_nonlinearity\scripts\v2_1_contact_patch_sweep.py --suite baseline --dry-run
```

The default mode prepares decks and case lists only. It does not run
OpenRadioss unless `--run` is provided.

## Configurable Parameters

- `patch_nx`
- `patch_ny`
- `patch_x_center`
- `patch_y_center`
- `patch_dx`
- `patch_dy`
- `k_open_total`
- `k_contact_total`
- `gap`
- `eps`

Each spring uses scaled stiffness:

```text
k_open_i = k_open_total / N_pairs
k_contact_i = k_contact_total / N_pairs
```

## Sweep Cases

`--suite all` creates the planned small sweep:

- Sweep A: `k_contact_total = [0.5, 1, 2, 5, 10, 20]`
- Sweep B: `gap = [0, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3] mm`
- Sweep C: patch size `1x1`, `3x3`, `5x5`, `7x7`

Run one case at a time:

```powershell
& "C:\Users\P323252\AppData\Local\anaconda3\python.exe" .\v2_contact_nonlinearity\scripts\v2_1_contact_patch_sweep.py --suite all --case-id V2p1_kcontact_1_gap_5em5_patch_3x3 --run --analyze --collect
```

## Outputs

Decks:

```text
v2_contact_nonlinearity/decks/v2_1_sweep/<case_id>/
```

Per-case results:

```text
v2_contact_nonlinearity/results/v2_1_sweep/<case_id>/
```

Per-case files:

- `case_config.json`
- `distributed_contact_pairs.csv`
- `contact_spring_histories_last50cycles.csv`
- `contact_patch_diagnostic.csv`
- `field_sensor_r2_table.csv`
- `best_remote_R2_spectrum.png`
- `case_summary.csv`

Sweep-level files:

- `planned_sweep_cases.csv`
- `sweep_case_summary.csv`
- `top10_cases.csv`
- `best_case_summary_CN.txt`

## Pass Criterion

V2.1 second-harmonic observation passes when at least one far-field
sensor/component satisfies:

```text
Delta_R2_dB > 10 dB
steady_error < 1e-2
```

## Current Physical Status

The current V2.1 baseline improves over V2 single-spring contact, but does not
yet pass the far-field 2f0 criterion. The sweep is intended to determine whether
the limitation is source strength, contact duty cycle, or propagation/modal
coupling.
