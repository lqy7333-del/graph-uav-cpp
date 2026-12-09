# M2 payload experiment — per-candidate convergence histories

Read-only export of the M2 development/validation experiment. No GA was rerun and no
intermediate value was reconstructed from plots or endpoint means.

## Scope

- 20 fixed 10-field maps: seeds **1,980,000–1,980,019**
- Payload capacities: **25** and **100** (the M1-selected 0.5×/2× endpoints)
- Three frameworks per map/capacity: CC, D→P, P→D
- Search seed: **42** (from each result's `config.seed`)
- 20 × 2 × 3 = **120 searches**
- Both capacities use the same 20 map snapshots; this is **not** 20-field maps.

## Files

- **`evaluation_history.csv.gz`** — one row per recorded candidate evaluation.
- **`runs.csv`** — one row per search.
- **`validation.json`** — machine-readable counts, checks, hashes and common intervals.

## Source

Source root on the workstation:

`/home/ps/Desktop/Graph_planning/graph-uav-experiments/`

`runs.csv:source_file` is relative to that root, e.g.
`framework/m2_payload/results/instance_1980000_c25_cc.json`.

Identity was checked against:

- `docs/framework_m2_payload/manifest.json` (20 map/fingerprint entries)
- `docs/framework_m2_payload/resolved_config.json`
- `docs/framework_m2_payload/m2_cells.csv`

## `evaluation_history.csv.gz`

- `instance_id` — map ID, e.g. `instance_1980000`.
- `num_fields` — 10.
- `payload_capacity` — 25 or 100.
- `method` — `cc`, `divide_then_plan`, `plan_then_divide`.
- `search_seed` — 42.
- `evaluation` — original evaluation number, starting at initialization 1.
- `completed` — whether that candidate completed and returned.
- `candidate_time_s` — that candidate's complete mission+return time in seconds;
  blank for incomplete candidates; no interpolation.
- `best_so_far_s` — minimum completed time through this evaluation; blank only before a
  complete solution. All 120 runs have a complete initialization at evaluation 1.

Every history ends at its actual recorded stop. Wall-limited runs are not padded to 385.

## `runs.csv`

Includes `instance_id`, `num_fields`, `payload_capacity`, `method`, method label,
`search_seed`, `history_type`, `history_rows`, reported evaluations, first complete
evaluation, termination, search wall, final best, source path, snapshot SHA256,
`geometry_fingerprint` from the initial map, and map seed.

## Counts and validation

- **120 unique run keys**:
  - 25: 60 runs = 20 maps × 3 methods
  - 100: 60 runs = 20 maps × 3 methods
- **120 full-candidate histories**
  - **0 refresh-only**
  - **0 missing**
- History rows: **35,285**
- Incomplete candidate rows: **47**; their `candidate_time_s` is blank.
- Evaluation numbers are contiguous from 1; no gaps or duplicates.
- `history_rows == reported_evaluations` for all 120.
- Final history best vs `m2_cells.csv`: **maximum absolute error 0.0 s**.
- Final six-group means from the exported histories match the formal report at reported precision.

### Wall-limit counts

| capacity | CC | D→P | P→D |
|---:|---:|---:|---:|
| 25 | 14 | 14 | 18 |
| 100 | 4 | 0 | 1 |

### Common evaluation intervals

- **25 capacity:** **1–46** (60 runs; latest first complete = 1, min actual stop = 46)
- **100 capacity:** **1–261** (60 runs; latest first complete = 1, min actual stop = 261)

## Endpoint means (original precision)

| capacity | CC | D→P | P→D |
|---:|---:|---:|---:|
| 25 | 4569.266947 s | 5139.347768 s | 4914.759452 s |
| 100 | 2720.664470 s | 2586.867630 s | 2620.652676 s |

At the displayed report precision these are 4569.3/5139.3/4914.8 and
2720.7/2586.9/2620.7.

## Reproduce

```bash
python scripts/maneuver_time/export_m2_convergence.py \
  --output docs/framework_m2_payload/convergence_data
```

The script only reads the frozen M2 panel and result JSONs. It does not modify source
results and does not run GA.
