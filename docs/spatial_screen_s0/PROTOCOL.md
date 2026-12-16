# S0 spatial-distribution screen — protocol record

## Starting state
- Branch `codex/framework-baselines`; base commit `781920e7d1f0234c65dca74e1307a8923491248d`.
- Existing untracked files were left untouched; no GA/RL/planner/UAV operator change; no sealed test.

## Fixed geometry seed sequence
- Sequence **2,050,000–2,050,019**, tried in order, max 20.
- Selection only by: total field area 90,000–120,000 m², valid geometry, and all three layouts constructible.
- 2,050,000 rejected (125,997 m²); **2,050,001, 2,050,002** accepted.
- Base config: original formal 10-field config; 5,000–20,000 m² fields; tessellated 8 m gap; max_payload **50**; max_energy 1500; speed 8 m/s; coverage width 10 m; payload_per_area 0.003.

## Layouts
- **S1 dense:** original tessellated map.
- **S2 sparse:** each polygon shape/area/orientation/grid unchanged; translate each centroid by **1.35×** its offset from the field-group centroid; depot unchanged.
- **S3 two-cluster:** deterministic 5/5 split by projection on the axis perpendicular to depot→group-centre; rigidly move clusters apart to a **150–200 m** minimum boundary gap (selected **175 m**); base unchanged.

## Pre-search checks
Same field IDs/count and depot; unchanged area, discretized task area, grid point count; no overlaps/workspace exit; all ten fields initially feasible; all six snapshots saved.

## Solvers
- CHANet: `episode10/formal_random_instances_s42/ckpt_update_1060.pt`, SHA256 `82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`; saved config; eval; greedy; no sampling/temperature/fine-tune/checkpoint reselection.
- Nested GA: outer3, outer generations3, inner3×2, max 55 evaluations, wall 240 s, seed42; no RL/CHANet init; planned 1+3×3×3×2=55 evaluations.

## Order, accounting, stop
Map1 S1→S2→S3, then map2 S1→S2→S3; same snapshot for GA and CHANet. Map1 S1 GA was the performance check and completed all 3 rounds (~77 s). Formal budget: 6 GA, 330 candidate evaluations, 6 CHANet greedy episodes. No convergence claim. Stop after the six paired scenes; no additional maps/seeds/generations.

Primary metric `T_extra=T_total-D_spray/8`; GA fitness unchanged. Ledger split: departure, inter-field, same-field re-entry, intra-field connector, return, spray. Every final action trace replay-verified; ledgers closed.
