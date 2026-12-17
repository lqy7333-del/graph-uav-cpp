# S3 scale extension: 30-field formal comparison and 40-field geometry attempt

**Final status:** 30-field formal comparison completed (30/30 GA, 30/30 A10 main
controls, plus A10 u1200, A30 u1060, A30 u1200 and GA initializer). The 40-field
panel was not generated: 0/100 candidates produced a valid instance under the
unmodified 40-field tessellated configuration, so per protocol the 40-field
controls/GA were paused. The report therefore has **four available formal scales
(10/15/20/30)**, with every 40-field cell marked unavailable rather than imputed.
Frozen formal code: `e699826c5703da00527efd157da5b125f94270b7` (`s3-formal-freeze`).

## 1. Frozen scope and panels

- 30-field candidate block **2,500,000–2,500,099**: first 30 valid seeds frozen;
  31 candidates examined. Seed **2,500,005** was rejected because fields 6 and 7
  overlapped. The proposed 2,300,000 block was rejected because it overlaps S2 G1
  (actual audit hits recorded). A candidate fingerprint check against historical
  docs found no overlap.
- 40-field block **2,400,000–2,400,099**: **0/100** accepted; all 100 failed the
  original tessellated generator with workspace-placement errors. No workspace,
  area, spacing, depot or solver change was made.
- Same original formal 10-field generator/config, only `num_fields` changed:
  5,000–20,000 m², tessellated layout, 8 m parcel gap, original workspace/depot,
  fixed UAV capability, `randomize_uav=false`. No S2 compact-scene filters.
- Full snapshots, fingerprints, configs, manifests and SHA256 are in the persistent
  experiment tree; the small panel manifest/config/geometry tables are archived
  here. All methods used the same snapshot per seed.

## 2. Tests, replay and completion

- S3-specific tests: **4 passed**; relevant historical suite: **87 passed**.
- Independent 5-evaluation 30-field smoke: GA, initializer and all four CHANet
  models completed, returned, and replayed.
- Formal 30-field GA: **30/30 task-complete**, **30/30 wall_limit**; evaluations
  mean **196.77** (range 98–251); outer rounds mean **2.63** (1–3); no baseline-only
  or missing-incumbent run. GA search wall **54,003 s (15.0 h)**; queue wall 54,564 s.
- Controls: **150** episodes (four CHANet checkpoints + GA initializer, 30 each),
  all completed and replay-validated; CHANet greedy, eval mode, model loading
  excluded from episode timing.
- Full trajectory replay/classification: **180/180** traces (six solver/strategy labels ×30 instances): A10 u1060,
  A10 u1200, A30 u1060, A30 u1200, GA final and GA initializer; zero errors and
  zero regenerated actions.
- Ledger maxima: distance A **1.02e-10 m**, B **1.16e-10 m**, A/B extra difference
  **3.64e-12 s**, split last-spray→exit / exit→base closure **7.28e-12 s**. Every
  trace has 8 mutually exclusive cost components summing to T_extra.
- All 30 final incumbents retained, including wall-limited runs; no deletion or
  success-only means. All 180 archived coordinate traces and every GA refresh action
  are persistent in the experiment tree.

## 3. Main 30-field result

`ΔT = GA − A10 u1060` on T_extra; positive means CHANet faster. Paired unit =
instance; 30 pairs; bootstrap 10,000 / seed 20261216; two-sided sign-flip
permutation 10,000; pre-specified two-test family, 40 unavailable, p_holm shown
below (2× raw p for the available 30 test).

| metric | GA | A10 u1060 | mean ΔT | 95% CI | median ΔT | W/T/L | relative | raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T_extra | 6568.23 | 6395.10 | **+173.14 s** | [+109.35,+237.64] | +179.58 | 26/0/4 | **+2.636%** | 0.0001 | **0.0002** |
| total time | 10876.45 | 10673.52 | **+202.93 s** | [+138.70,+269.02] | +210.41 | 26/0/4 | +1.866% | 0.0001 | — |

GA is slower than CHANet on 26/30 instances; 30/30 tasks completed. The main
30-field advantage is therefore positive and statistically supported in this
single-search-seed experiment.

## 4. Five-scale description (40 unavailable)

The 10/15/20 rows are the archived S1 formal results; 30 is new. These are different
maps, not repeated measures of one map. The absolute scale-trend estimate from
instance-level paired differences is **+9.26 s per additional field**
(stratified bootstrap 95% CI **+5.65,+12.84**); the relative trend is **+0.141
percentage points per field** (95% CI +0.051,+0.226). The 30-field relative
improvement (2.636%) is below 20 fields (2.982%), so the direction is not perfectly
monotone for the relative metric. No 40-field trend can be estimated.

| fields | GA T_extra | A10 T_extra | net saving | improvement | 95% CI |
|---:|---:|---:|---:|---:|---:|
| 10 | 1779.7 | 1787.6 | −7.9 s | −0.442% | [−39.1,+22.7] |
| 15 | 2824.6 | 2787.4 | +37.2 s | +1.319% | [−3.2,+76.9] |
| 20 | 3993.3 | 3874.2 | +119.1 s | +2.982% | [+73.9,+164.9] |
| 30 | 6568.2 | 6395.1 | **+173.1 s** | **+2.636%** | [+109.3,+237.6] |
| 40 | unavailable | unavailable | unavailable | unavailable | — |

## 5. Hypothesis findings

- **H1 — advantage with scale:** partially supported. Absolute net saving grows
  10→30 and the instance-level slope is positive; relative improvement dips at 30
  versus20. The 40-field endpoint is unavailable; do not describe this as a complete
  five-scale trend.
- **H2 — exit/return advantages:** exit selection and exit-connector savings remain.
  At 30 fields CHANet chooses same-boundary exits less often (all-visit ratio 0.649
  vs GA 0.967; return-visit ratio 0.58 vs 0.97); all 1,808 GA and 1,657 CHANet
  visits had both exit types feasible, so there were no forced-choice visits. Mean
  Account-A exit-connector time was 107.17 s for CHANet vs 302.66 s for GA (195.49 s
  lower). Complete exit-to-base return
  distance per return is 10.46 m shorter for CHANet; using the earlier broader
  convention **last-spray→exit→base** the saving is **48.5 m/return** (at 20 fields
  the corresponding combined value is 82.1 m, consistent with the earlier “~81.8 m”
  number). The pure return-leg advantage has therefore shrunk with scale.
- **H3 — inter-field disadvantage worsens:** supported. Complete inter-field saving
  (GA−CHANet) is **−77.14 s** at30, compared with −60.94 s at20: CHANet's inter-field
  cost disadvantage has grown. The average inter-field transfer distance is 51.68 m
  longer for CHANet and CHANet has fewer inter-field transfers (GA count difference
  +0.87).
- **H4 — A30 versus A10:** supported for the validation-best A30 u1060: 147.01 s
  lower T_extra than A10 u1060 (95% CI [82.07,211.85], p=0.0004, 23/30 wins). The
  final A30 u1200 has a 42.78 s advantage over A10 u1200 (95% CI [−24.20,110.0],
  p=0.2305, 19/30), which is not statistically resolved. 40-field A30 evaluation is
  unavailable.
- **H5 — online efficiency gap:** mixed. Absolute time gap increases with scale, but
  the mean GA/CHANet time ratio falls from 362.9 (10 fields) to **153.3** (30), because
  CHANet episode time grows while GA is capped at1800 s. At30 fields GA is capped
  at1800 s while CHANet averages 11.74 s; 30/30 GA runs were wall-limited.

## 6. Cost and return mechanism at 30 fields

All values are `GA − CHANet`; positive means CHANet saves. Components sum to T_extra
(service is zero).

| component | saving at 30 fields |
|---|---:|
| depot → first spray | +37.32 s |
| complete inter-field | **−77.14 s** |
| same-field re-entry | +57.76 s |
| scan transit | +23.83 s |
| last spray → return exit | **+101.33 s** |
| return exit → depot | +28.34 s |
| maneuver | +1.69 s |
| **net T_extra** | **+173.14 s** |

- Return counts are instance-by-instance identical: **30/30**, 639 total returns in
  each method; CHANet does not gain by different refill counts.
- CHANet's complete last-spray→exit→base saving is **129.67 s** total, or about
  **6.09 s / 48.5 m per return**. The pure exit→base leg saves 10.46 m per return.
- Last-field centroid is 22.59 m closer to the depot for CHANet. Mean return distance
  is 10.46 m shorter; last-spray→exit distance saving is 101.33 s of flight time.
- CHANet's inter-field cost is worse by 77.14 s; same-field re-entry and scan
  connections still favor it. This is a trajectory/cost decomposition, not a causal
  attribution to a network component.

## 7. GA budget fairness

| fields | wall-limit rate | eval mean (range) | outer mean (range) | full inner quotas mean | fallback mean | last refresh median eval |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 23.3% | 361.8 (184–385) | 5.50 (2–6) | 22.47 | 23.7% | 318 |
| 15 | 6.7% | 379.5 (240–385) | 5.87 (3–6) | 23.60 | 26.9% | 310 |
| 20 | 20.0% | 376.7 (203–385) | 5.73 (3–6) | 23.40 | 29.4% | 271.5 |
| 30 | **100%** | **196.8 (98–251)** | **2.63 (1–3)** | **11.70** | 12.3% | **87** |

At 30 fields all GA runs hit the 1800 s cap; mean evaluations fall from 376.7 at20
to196.8 at30 (47.8% fewer), mean outer rounds from5.73 to2.63 (54.1% fewer), and
full inner quotas from23.4 to11.7 (50% fewer). This is an online-budget limitation,
not evidence of GA's converged performance ceiling.

At common evaluation 98 (the minimum across the 30-field runs), GA total time minus
CHANet total time is **+226.79 s** at30; using each scale's own common minimum the
values are +34.77 (10, eval184), +73.43 (15,240), +168.79 (20,203), +226.79
(30,98). This equal-budget check does not remove the CHANet advantage at30, so the
advantage is not explained solely by granting GA extra search evaluations. It does
not show that either solver has converged.

## 8. Online timing

Hardware: RTX 5090 for CHANet, CPU for GA; these are different hardware settings.
Timing includes complete online episode/search and environment execution; model
loading, offline training and independent replay are excluded. Percentiles are
instance-level.

| fields | GA mean | GA median | GA P90 | GA P95 | GA max | CHANet mean | CHANet median | CHANet P90 | CHANet P95 | CHANet max | mean ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1140.0 | 1094.6 | 1800.3 | 1800.5 | 1800.6 | 3.14 | 2.67 | 5.06 | 6.79 | 8.44 | 362.9× |
| 15 | 1124.8 | 1048.0 | 1631.0 | 1780.2 | 1800.2 | 3.17 | 2.92 | 4.00 | 5.32 | 9.38 | 354.7× |
| 20 | 1491.4 | 1461.3 | 1800.1 | 1800.1 | 1800.2 | 4.56 | 4.23 | 5.50 | 5.73 | 9.95 | 327.3× |
| 30 | 1800.1 | 1800.1 | 1800.2 | 1800.3 | 1800.7 | 11.74 | 11.44 | 13.25 | 14.96 | 16.10 | **153.3×** |
| 40 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | — |

At 30 fields the mean GA online time is1800.1 s and CHANet11.74 s (153.3×); GA mean
per-candidate time9.15 s, GA per-decision0.152 s, CHANet per-decision0.213 s.
GA and CHANet use different hardware; do not interpret the ratio as a pure
algorithm-factor speed comparison.

## 9. Quality metrics, A30 and other reporting

At30 fields: 30/30 completion for every solver; mean total mission time GA10876.4 s,
A10 u1060 10673.5 s, A30 u10528.6 s; mean total distance GA79,605.6 m, A10 77,995.7 m;
mean non-work distance GA45,139.9 m, A10 43,768.3 m; mean maneuver925.7 vs924.1 s;
visits60.27 vs55.23; mid-route resupplies20.3 vs20.3; returns21.3 vs21.3; coverage
0.9997 for both; mean energy GA13,251.5 vs A10 13,122.7. All models and all 30
instances are in `quality_metrics.csv`/`table_a30.csv`.

A30 is auxiliary only and never replaces A10. See H4 above.

## 10. Required final questions

1. **Does CHANet's advantage grow with field count?** Across 10→30, the absolute
   T_extra saving grows from −7.9 to173.1 s and the instance-level slope is positive
   [5.65,12.84 s/field]. Relative improvement is not monotone: 2.982% at20 vs2.636%
   at30. The 40-field endpoint is unavailable; H1 is therefore partially supported,
   not a completed five-scale confirmation.
2. **What are the 30/40-field extra-time improvements?** 30-field: **+173.14 s
   (2.636%)**, 95% CI[109.35,237.64], p=0.0001, Holm0.0002. 40-field: **not
   generated / not estimable** (0/100 geometry candidates).
3. **How much shorter is each return?** Pure return exit→base: **10.46 m/return**
   shorter for CHANet at30. Under the earlier broader “last spray→exit plus
   exit→base” convention: **48.5 m/return** (20-field equivalent82.1 m, consistent
   with the earlier ~81.8 m figure). Return counts are identical30/30.
4. **How much time comes from return, exit and inter-field?** At30, last
   spray→exit +101.33 s, exit→base +28.34 s, complete inter-field **−77.14 s**
   (loss), net +173.14 s. Same-field +57.76 s, scan +23.83 s, depot departure
   +37.32 s, maneuver +1.69 s.
5. **Is the 30-field-trained model better than the 10-field-trained model?** At30
   fields, A30 u1060 beats A10 u1060 by147.01 s T_extra (95% CI [82.07,211.85],
   p=0.0004, 23/30 wins). A30 u1200 beats A10 u1200 by42.78 s but p=0.2305 and
   19/30 wins, so the final-model contrast is not statistically resolved. 40 fields
   are unavailable.
6. **How much did GA search depth fall?** At30 vs20: mean evaluations376.7→196.8
   (−47.8%), outer rounds5.73→2.63 (−54.1%), full inner quotas23.4→11.7 (−50%);
   30/30 runs wall-limited, median last refresh evaluation87. This is not convergence.
7. **Could the advantage mainly be GA's fixed online budget?** At a common evaluation
   floor of98, GA total-time disadvantage remains+226.79 s at30; scale-specific common
   minima also remain positive. The CHANet advantage is not removed by equalizing
   evaluation counts. However all30-field GA runs hit the cap, so the results cannot
   estimate converged GA quality and budget limitation remains part of the protocol.
8. **How large is the online timing gap?** Mean1800.1 s GA vs11.74 s CHANet at30,
   ratio153.3×; absolute gap grows with scale while the ratio falls from362.9× at10.
   Hardware differs (CPU vs RTX5090); model load/offline training/replay excluded.
9. **What can be written as paper conclusions vs exploratory?** Supported:
   main 30-field CHANet T_extra advantage (173.14 s,2.636%, CI and Holm),
   identical return counts, exit-connector savings, growing inter-field penalty,
   A30-u1060 improvement, all-wall GA budget degradation and equal-eval-budget check.
   Exploratory/qualified: absolute scale trend (different maps; 40 unavailable),
   relative nonmonotonicity, return-distance advantage shrinkage, A30-u1200 contrast
   (p=0.2305), mechanism interpretation (not component causality), and all
   single-seed/single-training-seed limitations.

## 11. Figures, tables, artifacts and boundaries

- `plots/fig1_extra_time.*` through `plots/fig7_convergence.*`, plus
  `plots/fig8_representative_paths_30.*`; 40 cells are explicitly unavailable.
- The representative figure uses the pre-fixed rule: seed 2500001 has the
  GA−CHANet return-time difference (29.524 s) closest to the scale median (30.647 s).
  In that instance, field-12 visits have identical coverage (11,200 m²) and
  different exit boundaries (GA B2, CHANet B0); the figure shows the true archived
  full route, local entry/exit/scan detail, and final exit→depot return leg.
- Tables: `table1_quality.csv`, `table2_efficiency.csv`, `table3_mechanism.csv`,
  `table_a30.csv`.
- Data: `per_instance.csv`, `paired_comparison.csv`, `cost_components.csv`,
  `ga_candidate_history.csv`, `ga_refresh_index.csv`, `ga_runs/`,
  `controls/`, `trace_results.json.gz`, `visit_records.csv.gz`, `trace_manifest.csv`,
  `replay_validation.json`, `summary.json`, `quality_metrics.csv`.
- All 180 coordinate records and GA refresh actions are persistent in
  `/home/ps/Desktop/Graph_planning/graph-uav-experiments/nested_ga/independent30/`
  and `.../scale_extension_s3/traces/`; the report includes SHA paths in the manifest.
- 40-field artifact: `geometry40_precheck.json`, `geometry40_table.csv`,
  `geometry40_precheck.log`; no fabricated 40-field controls or GA.
- No RL training, no original-NN control, no B/C/D ablation, no sealed test, no new
  search seed, no per-instance model selection, no extra GA budget. The 30-field
  frozen protocol and formal code commit are archived in this directory.
