# Scale-extension S3 protocol (30 and 40 fields)

**Written before any formal GA or CHANet episode on the new panels.**
Base branch `codex/framework-baselines`; base commit `e4cfbcd83d3f3f7210f15f49537a3fc93afd3525`.
No RL training, no original-NN control, no B/C/D ablation, no sealed test, no new
search seed, no CHANet-guided GA initialization, and no per-instance model selection.

## 1. Scope and seed blocks

- 30 fields: 30 new instances; candidate block **2,500,000–2,500,099**. The
  suggested 2,300,000 block is rejected because it overlaps the S2 G1 seed block
  (2,300,000–2,300,499); the collision audit records the actual hits.
- 40 fields: 30 new instances; candidate block **2,400,000–2,400,099** (the
  suggested block was free; it is the block actually screened).
- Generation: exact formal 10-field resolved generator and workspace, changing only
  `environment.num_fields`; tessellated, 8 m gap, 5,000–20,000 m², original depot
  offset 50–400 m, fixed UAV capability, randomize_uav=false, grid 10 m. No S2
  compact-scene filters, no workspace/area/gap changes.
- Fixed seed order. Expected geometry-generation/validation failures may advance the
  seed; all failures are recorded. Up to 100 candidates per scale. If fewer than 30
  valid instances are obtained, that scale is paused and no policy/GA result is
  generated for it. In particular, 40-field inability is reported rather than
  changing workspace or area rules.
- The first 30 valid instances are frozen. A candidate that generates overlapping
  polygons is a geometry-validation rejection (seed 2,500,005 in the 30-field scan);
  no policy or solver result influenced this.
- Full snapshot, fingerprint, config, manifest, SHA256 and generation log are saved.
  All methods use the same snapshot for a given seed.

## 2. Solvers and controls

Main comparison: Nested GA (search seed42) versus **A10 u1060**, frozen, greedy,
eval mode, one inference, no sampling/post-hoc/local search. A10 u1060 SHA256
`82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`.

Auxiliary on the same snapshots:

- A10 u1200: `10adbffca211cbb711793d3b2d19182a0ec66329cf40151ce8523185d0c63ab4`.
- A30 u1060: `48cc6a438ae272cf1592455eb963ee4acb0c33870389dab6a13d569bb68cc496`.
- A30 u1200: `3fbd50d3aee6a8e4103fc4822a8498db660ce2078d0fc0248f644dc2d8bb473a`.
- GA action-space nearest initializer.
- No original-NN run in this round.

A30 is a separate auxiliary model; it is never used to replace A10 or to select a
per-instance/per-scale winner. A10 u1060 is the continuous main model for all
scales. If an A30 checkpoint hash fails, record and continue the main experiment
without substitution.

## 3. GA protocol

`outer_population=4, outer_generations=6, inner_population=8, inner_generations=2,
max_evaluations=385, wall_seconds=1800, max_steps=500, search_seed=42`.

Planned evaluations `1 + 4×6×16 = 385`. One search per instance; 30 searches at 30
fields and 30 at 40 fields if and only if the 40 panel exists. No extra search
seeds. A normal wall-limit is retained, not a failure and not a reason to stop the
queue; no budget extension or deletion. Program exceptions, non-finite values,
ledger failures, replay mismatches, or no complete incumbent stop the affected
queue with diagnostics.

Logging adds **only** observations: per-candidate `candidate_time_s`,
`best_so_far_s`, incumbent-refresh records, and a replayable action sequence at
every refresh. Encoding, initialization, selection, crossover, mutation, repair,
fitness, environment, time, energy, payload and resupply rules are unchanged.

Queue: sequential per instance, atomic writes, expected code SHA, panel manifest
SHA, snapshot SHA, config/seed verification, and full replay validation of any
pre-existing result before skipping. Finished valid results are not rerun; invalid
existing files stop the queue with diagnostics.

## 4. Geometry precheck, tests and smoke

- Geometry precheck records success rate, failures/reasons, field count, area range
  and total, nearest-neighbour boundary distances, depot centroid/nearest distance,
  compactness, overlaps/outside, initial resource feasibility, and theoretical
  payload-frame lower bound.
- Run relevant historical tests plus new 30/40 tests. A 5-evaluation GA smoke and
  four frozen-CHANet greedy episodes are run on one independent 30-field instance
  outside the panel; 40-field smoke is run only if a valid 40-field snapshot exists.
  Smoke uses the same snapshot for every method and verifies completion, return,
  distance/time/energy/payload closure, no NaN/Inf, and independent action replay.
- Original persistent snapshots are used for all runs and replay; regeneration from
  seed is never substituted.
- Record Python, Shapely, NumPy, Torch and GEOS versions.

## 5. Statistics

Primary (pre-specified, if both panels exist):

1. 30-field `GA − A10 u1060` T_extra.
2. 40-field `GA − A10 u1060` T_extra.

If 40 is paused for geometry failure, its primary test is absent and the 30-field
primary is reported as the only available test; this limitation is explicit.

Paired unit = instance; mean and median paired difference, relative improvement,
wins/ties/losses (ties explicit), instance-level paired bootstrap 95% CI (10,000),
two-sided sign-flip permutation test (10,000), seed `20261216`; Holm over the
available pre-specified primary tests. Auxiliary: total time, A10 u1200,
A30 u1060/u1200, A10−A30 contrasts; independently labeled, not substitutes.

Five-scale descriptive analysis uses archived 10/15/20 plus 30 (and 40 if
available); scales are different maps, not repeated measures of one map. Absolute
net saving, relative improvement, return saving, inter-field loss and runtime ratio
are reported. Scale-trend uncertainty is estimated from instance-level paired
effects; no claim from mean monotonicity alone.

## 6. Trajectory/cost and budget-fairness analysis

Reuse S1 replay and ledgers. Both 8-component cost ledger and A/B closure are
verified to ≤1e-6 s. The complete per-sortie return leg is split into
last-spray→return-exit and return-exit→base; do not double-count entry/exit.
Retain all instances, including wall-limit and task failures where applicable.
Analyze GA wall-limit rate, eval distribution, completed outer rounds, full/partial
inner quotas, initial-population-only runs, fallback, last-refresh position and
per-candidate time. During common-budget comparisons use only common complete
incumbent evaluation indices, no interpolation/completion, no deletion, and no
claim that a fixed wall budget is GA's converged performance limit.

## 7. Figures/tables and stop rule

Required: five-scale extra-time, CI, improvement, log runtime, cost components,
return distance/same-boundary, 30/40 GA convergence, and representative true
trajectory maps with local entry/exit/return zoom. Three PPT tables: quality,
efficiency, cost mechanism. Save PNG, PDF and raw CSV.

Stop after the pre-specified panels (and the authorized 30-first/40-second
execution order), final replay/statistics/figures, CHANGELOG, commit and push. Do
not tune scenes, add seeds, retrain, add budgets, or auto-expand.


## 8. Frozen 40-field precheck failure (recorded before formal starts)

The 40-field suggested block 2,400,000–2,400,099 was screened in full. **0/100**
candidates generated a valid 40-field instance; all 100 failed the unmodified
tessellated generator with “Field placement failed after 8 attempts for
num_fields=40; the workspace is too crowded for this field count.” No overlap,
workspace, area, spacing, depot or settlement change was made. Per the stop rule,
the 40-field formal panel, controls, GA queue and smoke are **not started**. The
30-field panel remains valid and proceeds. Consequently the 40-field primary
comparison is unavailable; the 30-field primary is reported alone and the
five-scale figure/table will show 40 as unavailable rather than fabricate data.
