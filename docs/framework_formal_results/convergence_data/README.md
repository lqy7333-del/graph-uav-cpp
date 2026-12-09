# Framework formal experiment — per-candidate convergence histories

Read-only export from the formal 10/20-field results. No search was rerun and no curve was
reconstructed from PNGs or final means.

## Files

- **`evaluation_history.csv.gz`** — one row per actually recorded candidate evaluation.
- **`runs.csv`** — one row per complete search.
- **`validation.json`** — machine-readable audit of counts, hashes and checks.

## Source and method mapping

Source root on the workstation:

`/home/ps/Desktop/Graph_planning/graph-uav-experiments/`

`runs.csv:source_file` is relative to that root, e.g.
`framework/formal10_run/0000_cc.json`.

Methods and labels:

| `method` | Chinese label |
|---|---|
| `cc` | 新提出的路径规划框架（CC） |
| `divide_then_plan` | 先划分再规划（D→P） |
| `plan_then_divide` | 先规划再划分（P→D） |

All searches use `search_seed=42`. The 60 CC runs were reused from the earlier nested-GA
experiment; their formal result files contain full per-candidate histories, so no summary
was expanded or interpolated. D→P and P→D histories also contain one row per evaluation.

## `evaluation_history.csv.gz`

Columns:

- `num_fields` — 10 or 20.
- `instance_id` — frozen map ID, e.g. `instance_1500000`.
- `method` — canonical key above.
- `search_seed` — 42.
- `evaluation` — original evaluation number, starting at 1 (initialization).
- `completed` — whether that candidate completed and returned.
- `candidate_time_s` — that candidate's total mission time in seconds when completed;
  **blank** for incomplete candidates. It is not inferred.
- `best_so_far_s` — minimum completed-candidate time seen through this evaluation; blank
  only before any complete candidate. The first row contains a complete initialization
  for all 180 runs.

Wall-limited runs end at their actual recorded evaluation; no padding to 385 is added.

## `runs.csv`

Columns include the requested identity, termination, reported evaluation count, history
row count, final best and traceable source path. Extra fields record the method label and
`history_type=full_candidate`.

## Counts and completeness

| scale | method | runs | wall-limit |
|---:|---|---:|---:|
| 10 | CC | 30 | 7 |
| 10 | D→P | 30 | 3 |
| 10 | P→D | 30 | 4 |
| 20 | CC | 30 | 6 |
| 20 | D→P | 30 | 4 |
| 20 | P→D | 30 | 19 |

- **180 unique runs**; 30 maps per scale, three paired methods per map.
- **History types: 180 full-candidate, 0 refresh-only, 0 missing.**
- Total history rows: **65,918**.
- Incomplete candidate rows: **41**; their `candidate_time_s` is blank and their
  `best_so_far_s` remains the prior complete incumbent.
- No evaluation-number gaps or duplicates.
- `history_rows == reported_evaluations` for all 180.
- Best-so-far is monotone non-increasing in all histories.
- Final history best vs `formal10_rows`/`formal20_rows` `total_time`: **maximum absolute
  error 0.0 s** across all 180 runs.

## Common evaluation intervals

All 90 runs per scale have a complete solution from evaluation **1** onward.

- **10 fields:** common evaluation interval **1–184**
  (earliest all complete = 1, maximum common reached = 184).
- **20 fields:** **1–194**.

Runs continue to their individual actual stop; the common interval is for comparison only,
not a claim that every run has identical length.

## Final endpoints for plotting checks

| scale | CC mean | D→P mean | P→D mean |
|---:|---:|---:|---:|
| 10 | 3231.76 s | 3252.99 s | 3231.96 s |
| 20 | 6939.65 s | 7001.73 s | 7022.28 s |

## Reproducibility

Script: `scripts/maneuver_time/export_framework_convergence.py`

It reads:

- `framework/formal10_manifest.json`, `formal20_manifest.json`
- `framework/formal10_run/rows.json`, `formal20_run/rows.json`
- all 180 formal result JSONs

It does not write into the source result directories.
