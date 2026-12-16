# S2 compact-scene lightweight validation

**Scope:** only Nested-GA (55-evaluation light config) and CHANet u1060 greedy
inference on six frozen 20-field maps. No RL training, NN, B/C/D ablation,
sealed test, new seeds, map selection by solver performance, or post-result scene
tuning.

**Result in one line:** G1 was generated and met its geometry targets, but it did
**not** amplify CHANet's mean advantage: mean `T_extra` saving fell from **136.8 s
(G0)** to **78.6 s (G1)**, **0/3** matched pairs had `I>0`, and mean relative
improvement fell **3.55% → 1.69%** (**−1.86 percentage points**). CHANet remained
better on average in G1 and won 2/3 pairs. This is a 3-pair lightweight screen, not
a significance or convergence claim.

## 1. G1 generation and matching

- G0: original generator, first three valid seeds **2200000, 2200001, 2200002**.
- G1: independent copy of the formal 20-field config, only depot-offset override
  75–125 m; 500 seeds (2300000–2300499) scanned. **91 candidates** passed all
  geometry/action filters. Seed collisions with prior manifests: none.
- Rejection reasons (a candidate can fail several): compact mean NN 154, area mix
  339, task >16,667 66, area CV 239, ≥2 small task fields 31, overlap 2, ≥80% NN
  ≤20 m 1. No candidate was rejected on either algorithm's result.
- Pre-run matching: one-to-one, payload frames within 1, total discrete task area
  ≤5%; minimized sum relative area difference. Result: **5% was sufficient**.
- Geometry precheck: **112.9 s**, no solver result inspected.
- G1 filters all passed: mean NN 8–15 m, ≥80% NN ≤20 m, actual depot 75–125 m,
  area mix 4–8/6–10/4–8, CV≥0.30, ≥1 task field >16,667 m², ≥2 small task fields,
  payload-frame lower bound 12–17, no overlaps/outside, all 20 fields feasible.
- G1 selected pairs:

| pair | G0 seed | G1 seed | task G0/G1 (m²) | rel. diff | frames G0/G1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2200000 | 2300092 | 227,700 / 227,800 | 0.044% | 14 / 14 |
| 2 | 2200001 | 2300122 | 190,300 / 195,500 | 2.73% | 12 / 12 |
| 3 | 2200002 | 2300195 | 235,000 / 235,000 | 0.00% | 15 / 15 |

### Important design caveat

G1 satisfies the absolute target ranges, but matched G0 maps can also be compact or
have close depots. G1 was **not uniformly more compact or closer than its matched
G0**:

| pair | NN boundary G0→G1 (m) | depot boundary G0→G1 (m) | area CV G0→G1 |
|---:|---:|---:|---:|
| 1 | 10.0 → **14.5** | 148.4 → **77.7** | 0.36 → 0.33 |
| 2 | 14.0 → **9.0** | 53.0 → **87.3** | 0.37 → 0.40 |
| 3 | 11.9 → **9.7** | 151.4 → **102.3** | 0.26 → 0.37 |

Pair 1 G1 is less compact; pair 2 G1's depot is farther. This is a limitation of the
matched contrast, not a post-result scene adjustment.

## 2. Formal runs

- Six formal GA searches, all **55 evaluations**, **3 outer rounds**, termination
  `evaluation_limit`, seed42, original total-time fitness, initializer unchanged.
  **330 evaluations** total. No 240 s wall was hit after the protocol correction.
- Six CHANet u1060 greedy episodes, eval mode, no sampling/post-hoc search. Model
  SHA256 `82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`.
- Formal GA search wall **1,564.0 s (26.1 min)**; GA process wall including replay
  1,592.2 s; CHANet **31.9 s**. Formal queue wall **1,624.0 s (27.1 min)**.
- With the two disclosed invalid/aborted attempts (240.1 s + 248.2 s), the known
  wall is **35.2 min** before interrupted partial work; geometry precheck 1.9 min.
  The overall run stayed within the 60 min safety ceiling (end-to-end including
  geometry, invalid attempts and partial work was about 40 min). No additional
  complete GA family was run.
- All 12 final traces completed and replayed; **12/12**, zero cost mismatch, zero
  regeneration.
- Ledger maxima: distance A/B **3.64e-11 m**; A/B extra difference **1.82e-12 s**.
- Tests: **2 passed**.

## 3. Primary comparison (T_extra)

`Δ = GA − CHANet`; positive saving = CHANet better. Improvement is
`(T_extra_GA − T_extra_CHANet)/T_extra_GA ×100%`.

| scene | GA total mean | CHANet total mean | GA T_extra | CHANet T_extra | mean saving | improvement | CH wins/ties/losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 6256.7 | 6107.2 | 3506.5 | 3369.7 | **+136.8 s** | **3.55%** | 2/0/1 |
| G1 | 6398.4 | 6299.4 | 3644.9 | 3566.3 | **+78.6 s** | **1.69%** | 2/0/1 |

**CHANet is still better in G1** (mean saving +78.6 s; 2/3 wins), but its advantage
is **smaller** than in G0. This directly distinguishes the two questions: "better
than GA in G1?" yes on average; "more advantage than in G0?" no.

### Pair-level `I`

`I = (GA−CHANet)_G1 − (GA−CHANet)_G0`.

| pair | G0 saving s | G1 saving s | advantage change I | G0 improvement | G1 improvement | improvement change pp |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 121.9 | 50.9 | **−71.0** | 2.949% | 1.513% | **−1.44** |
| 2 | −49.2 | −73.7 | **−24.5** | −1.751% | −2.323% | **−0.57** |
| 3 | 337.8 | 258.8 | **−79.0** | 9.449% | 5.880% | **−3.57** |
| **mean** | **136.8** | **78.6** | **−58.2** | **3.549%** | **1.690%** | **−1.86** |

**0/3 pairs** show an expanded advantage. Pair 2 is a CHANet loss in both scenes
(−49.2 → −73.7 s), and pairs 1 and 3 remain CHANet wins but with smaller margins.
No significance test or CI is reported: only three matched pairs, deliberately not
treated as 3 independent seeds.

## 4. Cost mechanism

Savings are `GA − CHANet`; positive = CHANet better. The return row is complete
last-spray→depot (it includes the final visit's exit connector and return leg), so
do not add it to the exit-connector row as if they were disjoint.

| source | G0 saving s | G1 saving s | G1−G0 |
|---|---:|---:|---:|
| departure (depot→first spray) | −18.7 | −15.6 | +3.1 |
| complete inter-field | **−58.2** | **−148.7** | **−90.5** |
| same-field re-entry | +33.8 | +33.8 | +0.0 |
| scan transit | +10.3 | −13.7 | −24.0 |
| return (last spray→depot) | **+164.2** | **+238.6** | **+74.4** |
| maneuver | +5.4 | −15.8 | −21.2 |
| **net T_extra** | **+136.8** | **+78.6** | **−58.2** |
| exit connector alone (Account A) | +49.6 | +96.0 | **+46.4** |

- The new scene **amplifies** both the return-leg advantage (+74.4 s) and the
  exit-connector advantage (+46.4 s).
- The new scene **amplifies the complete inter-field disadvantage by more**
  (−90.5 s), which outweighs those gains and reduces net T_extra advantage by
  58.2 s.
- Departure and same-field effects are small; scan and maneuver move against CHANet
  in G1.
- Returns were **identical per pair** in both scenes (14/12/15; mean 13.67), so the
  return-cost difference is not a different number of refills.
- CHANet visits are slightly fewer (G0 34.7 vs 38.3; G1 36.0 vs 39.7). CHANet's
  final field is much closer to the depot on average (G0 508.5 vs 612.1 m; G1 538.1
  vs 647.5 m), while its first field is farther (G0 530.6 vs 515.9; G1 548.5 vs
  524.3). This is consistent with a stronger final-return advantage.
- G1's complete inter-field loss is larger even though G1 is more compact in pairs
  2–3. Thus the observed attenuation is not explained simply by "closer fields
  reduce inter-field transfer loss."

![cost sources](plots/cost_sources.png)

## 5. GA initialization / search budget

| scene | GA init total | GA final total | GA init T_extra | GA final T_extra | init→final extra gain | fallback mean |
|---|---:|---:|---:|---:|---:|---:|
| G0 | 6286.1 | 6256.7 | 3528.9 | 3506.5 | 22.4 s | 4.39% |
| G1 | 6439.6 | 6398.4 | 3692.5 | 3644.9 | 47.6 s | 0.00% |

- All six searches used the full **55** evaluation budget and **3** outer rounds; no
  search hit the wall. The "lightweight" limitation is therefore the fixed 55
  evaluations, not a truncated budget.
- G1's GA initialization is worse in absolute T_extra, but GA's own search gain is
  larger in G1 (total +41.1 vs +29.5 s; extra +47.6 vs +22.4 s). This does not
  rescue CHANet's advantage, and it argues against "GA simply failed to search".
- GA fallback is negligible here: G0 mean 4.39% (4 sequence-exhausted, 1 skipped
  slot), G1 0%.
- These are still limited-budget results; 55 evaluations do not establish GA
  convergence.

## 6. Answers required by the task

1. **Was G1 successfully generated?** Yes. 91/500 candidates passed all deterministic geometry/action filters; three valid matched pairs were frozen before any
   solver run. G1 met the target NN, depot, area-CV, area-mix, task-size, and
   payload-frame ranges. G1 is not, however, uniformly more compact/closer than its
   matched G0 (pair 1 less compact; pair 2 depot farther).
2. **Is CHANet better than GA in G1?** On average yes: mean T_extra saving **78.6 s**,
   relative improvement **1.69%**, wins **2/3**. But it is less dominant than in G0.
3. **How many of the three pairs show an expanded CHANet advantage?** **0/3**.
   All three have negative `I`.
4. **How much did mean relative improvement change?** From **3.55% to 1.69%**:
   **−1.86 percentage points**.
5. **Do gains come mainly from return, exit, or inter-field?** Gains in the new
   scene come from a larger **return-leg** saving (+74.4 s) and **exit-connector**
   saving (+46.4 s), but the **complete inter-field loss** grows by 90.5 s and more
   than consumes them. Net T_extra advantage shrinks by 58.2 s.
6. **Did GA initialization quality or the limited budget matter?** All searches
   used 55 evaluations/3 rounds and no wall was hit. G1 initialization was worse,
   but GA's own search improvement was larger in G1; fallback was zero in G1. Thus
   the attenuation is not simply a missing-budget or fallback effect, though 55
   evaluations is not convergence and initialization still matters.
7. **Is further formal multi-instance comparison worthwhile?** Not as a confirmation
   of this amplification hypothesis: the three-pair trend is opposite, and the G1
   contrast is not uniformly more compact/closer than G0. A future formal test
   should first establish a stronger controlled compactness/depot contrast and ask
   whether the advantage attenuates; this screen does not justify automatically
   expanding the present design.

## 7. Implementation audit and deviations (disclosed)

The final six formal rows are valid and frozen, but the full execution history
included two invalid/aborted attempts that are **not** in the six rows:

1. The first formal G0-pair-1 search inherited a copied 240 s S0 per-run wall and
   stopped at **47 evaluations**. It was archived under `aborted/` and excluded; the
   formal queue was restarted to honor the task-required 55-evaluation budget.
2. During the corrected restart, an implementation routing bug ran one G1-pair-2 GA
   search on a G0 snapshot under a G0 label. The file was archived under `aborted/`
   and excluded; the formal G1 pair was then run on its correct snapshot. Two other
   interrupted partial workers from that stopped pool were not used.

No result from an invalid/aborted run was used to choose maps, scenarios, or solver
parameters. The formal G0-pair-1 CHANet run and the first valid 55-evaluation G0 GA
run served as the online correctness check. Six valid formal GA runs, 330
evaluations, and six CHANet episodes are reported. This is documented rather than
silently dropped.

## 8. Figures and artifacts

- `plots/six_maps.png` — 3×2 G0/G1 maps, true polygons, depot, field numbers and
  areas; pair rows share spatial limits.
- `plots/extra_time.png` — six instances, GA vs CHANet T_extra (without spray time).
- `plots/improvement_change.png` — G0→G1 relative improvement per pair, zero line,
  mean.
- `plots/cost_sources.png` — G0/G1 component savings, GA−CHANet sign.
- `plots/*.pdf`.
- Tables: `geometry_table.csv`, `geometry/g1_pool.csv`, `per_instance.csv`,
  `paired_comparison.csv`, `cost_components.csv`, `cost_source_data.csv`,
  `ga_candidate_history.csv`, `runs.csv`, `summary.json`,
  `formal_search_summary.json`, `replay_validation.json`.
- Snapshot files and complete actions: `geometry/` and `raw/`; persistent experiment
  directory `/home/ps/Desktop/Graph_planning/graph-uav-experiments/spatial_screen_s2/`.

![six maps](plots/six_maps.png)
![extra time](plots/extra_time.png)
![improvement](plots/improvement_change.png)
