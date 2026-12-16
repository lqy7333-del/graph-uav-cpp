# S0 — spatial-distribution sensitivity screen

**2 base maps × 3 layouts; 6 lightweight GA searches and 6 frozen-CHANet greedy episodes. Trend screen only.**

- Base SHA `781920e7d1f0234c65dca74e1307a8923491248d`; branch `codex/framework-baselines`.
- 10 fields; max_payload **50**; max_energy 1500; speed 8 m/s; width 10 m; payload_per_area 0.003.
- CHANet checkpoint `episode10/formal_random_instances_s42/ckpt_update_1060.pt`, SHA256 `82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`, saved config, eval, greedy.
- Nested GA outer3/generations3/inner3×2, max 55 evaluations, 240 s wall, seed42, no RL initialization.
- No RL/reward/planner/UAV/GA-operator changes; no sealed test; no new 20/30-field work.

## Geometry acceptance

Fixed seed sequence 2,050,000–2,050,019. 2,050,000 rejected (area 125,997 m²); **2,050,001 / 2,050,002** accepted (106,973.0 / 115,929.6 m²).

| map | scene | field m² | task m² | grid | NN boundary m | NN centroid m | pairwise m | depot mean m | depot nearest m | cluster min m |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S0M1 | S1 dense | 106973.0 | 107200 | 1072 | 17.4 | 124.6 | 332.2 | 425.1 | 67.2 | — |
| S0M1 | S2 sparse | 106973.0 | 107200 | 1072 | **60.9** | 168.3 | 448.4 | 454.9 | 8.1 | — |
| S0M1 | S3 cluster | 106973.0 | 107200 | 1072 | 17.4 | 125.5 | 391.0 | 451.9 | 57.3 | 175.0 |
| S0M2 | S1 dense | 115929.6 | 118200 | 1182 | 16.5 | 112.7 | 334.3 | 609.4 | 322.1 | — |
| S0M2 | S2 sparse | 115929.6 | 118200 | 1182 | **55.9** | 152.2 | 451.3 | 625.8 | 245.3 | — |
| S0M2 | S3 cluster | 115929.6 | 118200 | 1182 | 18.4 | 127.4 | 406.9 | 633.2 | 332.0 | 175.0 |

S2 used the prescribed 1.35× centroid expansion, no polygon scaling; S0M1's 60.9 m is 0.9 m above the approximate 60 m target and is reported, not adjusted. S3 achieved 175 m. Same IDs, shapes, areas, grid counts and task areas across S1/S2/S3; depot unchanged; zero overlaps/exits; all 10 fields feasible in every snapshot. Mean depot distance increased +29.8/+26.8 m (S0M1) and +16.4/+23.8 m (S0M2); nearest-field distance changed strongly in S2 (67.2→8.1; 322.1→245.3), so base-leg geometry is **not fully controlled**.

![S0M1 layouts](geometry/S0M1_layouts.png)
![S0M2 layouts](geometry/S0M2_layouts.png)

## Table 1 — overall

`T_extra = T_total − D_spray/8`; net saving = GA minus CHANet extra time (positive = CHANet better).

| map | scene | GA extra s | CHANet extra s | net saving s | improvement % | GA total s | CHANet total s |
|---|---|---:|---:|---:|---:|---:|---:|
| S0M1 | S1 | 1417.4 | 1364.0 | **+53.3** | **+3.76%** | 2779.4 | 2700.9 |
| S0M1 | S2 | 1633.1 | 1715.8 | −82.6 | −5.06% | 2984.8 | 3047.5 |
| S0M1 | S3 | 1508.5 | 1556.4 | −48.0 | −3.18% | 2866.4 | 2901.0 |
| S0M2 | S1 | 1842.0 | 1913.5 | −71.5 | −3.88% | 3315.3 | 3370.8 |
| S0M2 | S2 | 2083.2 | 1986.7 | **+96.5** | **+4.63%** | 3566.7 | 3448.3 |
| S0M2 | S3 | 2111.6 | 1974.4 | **+137.2** | **+6.50%** | 3604.7 | 3431.7 |

No consistent direction: map1 favors CHANet only in dense; map2 favors CHANet in sparse/cluster. All 12 runs completed.

![extra](plots/extra_time_comparison.png)

## Table 2 — source of difference

Savings GA minus CHANet, seconds, positive = CHANet saves.

| map | scene | departure | inter-field | same-field | intra-connector | return | maneuver | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S0M1 | S1 | −60.7 | −120.4 | +0.5 | **+77.6** | **+159.0** | −2.6 | +53.3 |
| S0M1 | S2 | −64.5 | −212.8 | +15.2 | **+122.5** | +54.1 | +3.0 | −82.6 |
| S0M1 | S3 | −77.6 | −104.2 | +7.7 | +6.2 | **+163.4** | −43.4 | −48.0 |
| S0M2 | S1 | −30.4 | −50.3 | 0.0 | **+73.0** | −33.4 | −30.4 | −71.5 |
| S0M2 | S2 | −46.5 | −48.7 | +21.5 | **+124.0** | +1.8 | +44.4 | +96.5 |
| S0M2 | S3 | −17.2 | −45.6 | +8.8 | **+122.9** | +50.6 | +17.7 | +137.2 |

CHANet lowers intra-connectors in all six scenes and return in 5/6, but pays more departure and inter-field travel in all six. Net sign depends on the balance.

![components](plots/component_savings.png)

## Table 3 — behavior and compute

| map | scene | solver | visits | returns | cross moves | cross m | fields/sortie | evals | outer | solve wall s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0M1 | S1 | GA | 18 | 7 | 0 | 0 | 2.57 | 55 | 3 | 78.9 |
| S0M1 | S1 | CHANet | 16 | 7 | 0 | 0 | 2.29 | — | — | 1.6 |
| S0M1 | S2 | GA | 19 | 7 | 0 | 0 | 2.71 | 55 | 3 | 79.1 |
| S0M1 | S2 | CHANet | 16 | 7 | 0 | 0 | 2.29 | — | — | 1.3 |
| S0M1 | S3 | GA | 17 | 7 | 2 | 667.3 | 2.43 | 55 | 3 | 72.7 |
| S0M1 | S3 | CHANet | 17 | 7 | 4 | 1597.7 | 2.43 | — | — | 1.4 |
| S0M2 | S1 | GA | 17 | 8 | 0 | 0 | 2.13 | 55 | 3 | 80.7 |
| S0M2 | S1 | CHANet | 17 | 8 | 0 | 0 | 2.13 | — | — | 1.5 |
| S0M2 | S2 | GA | 20 | 8 | 0 | 0 | 2.50 | 55 | 3 | 83.8 |
| S0M2 | S2 | CHANet | 17 | 8 | 0 | 0 | 2.13 | — | — | 1.4 |
| S0M2 | S3 | GA | 22 | 8 | 1 | 430.9 | 2.75 | 55 | 3 | 87.4 |
| S0M2 | S3 | CHANet | 17 | 8 | 2 | 773.1 | 2.13 | — | — | 1.5 |

Returns = mid-route refills + final return. GA initialization and search improvement:

| map | scene | init s | final s | improvement s |
|---|---|---:|---:|---:|
| S0M1 | S1 | 2844.8 | 2779.4 | 65.4 |
| S0M1 | S2 | 3035.0 | 2984.8 | 50.1 |
| S0M1 | S3 | 2866.4 | 2866.4 | 0.0 |
| S0M2 | S1 | 3428.0 | 3315.3 | 112.7 |
| S0M2 | S2 | 3569.9 | 3566.7 | 3.2 |
| S0M2 | S3 | 3640.1 | 3604.7 | 35.4 |

All six GA runs used exactly 55 evaluations and 3 complete outer rounds; no 240 s wall. CHANet is fixed greedy.

![history](plots/ga_history.png)

## Answers

1. **Inter-field share increase?** As share of T_extra, S0M1 GA 9.59→9.95%, CHANet 18.80→21.88% (yes); S0M2 GA 10.40→7.95%, CHANet 12.64→10.79% (**no**). Not uniform.
2. **Absolute and relative advantage both expand?** No consistent expansion. S0M1 CHANet saves 53.3 s/3.76% dense, but GA saves 82.6/5.06 (sparse) and 48.0/3.18 (cluster). S0M2 GA saves 71.5/3.88 dense, CHANet saves 96.5/4.63 sparse and 137.2/6.50 cluster.
3. **Source?** CHANet saves intra-connector in all six (77.6,122.5,6.2,73.0,124.0,122.9 s) and usually return, but pays more departure/inter-field everywhere; maneuver is mixed. Order/entry/exit/intra effects are confounded.
4. **Cross-cluster avoidance?** No: S0M1 S3 CHANet 4 moves/1597.7 m vs GA 2/667.3; S0M2 S3 CHANet 2/773.1 vs GA 1/430.9. It also touches both clusters in more sorties (3 vs2; 2 vs1).
5. **GA gains more in sparse/cluster?** No consistent increase: S0M1 65.4→50.1→0.0 s; S0M2 112.7→3.2→35.4 s.
6. **Two maps agree?** No; the map-level sparse/cluster deltas are opposite.
7. **Evaluation-count effect?** No: all GA runs exactly 55/3; no wall.

The screen does **not** establish "more dispersed ⇒ larger CHANet advantage". CHANet's intra-connector savings are consistent, but base/inter/return/maneuver effects can reverse the net. Base geometry is not perfectly controlled (nearest field in S2), and only two maps/one seed are used. No significance, population or confirmatory claim. This is a lightweight screen, not a replacement for the 20-field experiment.

## Compute and deviation disclosure

- Formal: 6 GA × 55=330 evaluations; all 3 outer rounds; no walls. Search+CHANet execution ≈ **491 s (8.2 min)**, below the 24/35 min limits.
- One implementation preflight GA (55 evaluations, 76.1 s) and one CHANet preflight episode were run before the formal queue to validate loading/code. They are **not** in the six formal rows. Including preflight: 7 GA searches/385 evaluations and ≈9.5 min wall, still below 35 min. This deviation from "no duplicate smoke" is disclosed.

## Artifacts

- Tables: `table1_overall.csv`, `table2_sources.csv`, `table3_behavior.csv`, `initialization.csv`, `delta_questions.csv`, `geometry_table.csv`.
- Raw actions/histories: `raw/`; classification: `classified_runs.json`, `flight_segments.csv`, `ga_candidate_history.csv`.
- Snapshots/geometry: `geometry/`; figures: `plots/`; tests: `tests.log`.
- Persistent root: `/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s0/`.
- True execution trace figure: S0M2 S3; colors distinguish spray, departure/inter-field, return, same-field and intra connectors. No invented routes.

![trajectory](plots/trajectory_comparison.png)
