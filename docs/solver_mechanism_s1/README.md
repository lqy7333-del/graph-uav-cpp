# S1 formal trajectory mechanism analysis

**90 formal instances (10/15/20 fields ×30), four stored solvers, 360 deterministic
replays; no new GA search, RL training, checkpoint selection or map.** Base commit:
`dc1c07f7a2a14d34f7a5c820e22c6214929f6ea4`.

## 1. Data audit and replay

- 90/90 instances found; 30 per scale; exact paired snapshots for GA and CHANet.
- Main CHANet: A10 **u1060** for all scales; auxiliary A10 **u1200**; GA action-space
  initializer; original NN not used. Model SHA256:
  - u1060 `82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`
  - u1200 `10adbffca211cbb711793d3b2d19182a0ec66329cf40151ce8523185d0c63ab4`
- GA seed42 formal incumbents; 15/90 wall-limit runs retained (10:7, 15:2, 20:6),
  75 evaluation-limit. GA final action traces and baseline/initializer traces present.
- All CHANet/u1200 actions were already stored; **regenerated = 0**. No seed43/44.
- 360/360 replay traces completed and returned; all expected costs matched
  (max total-time error **0.0 s**); zero-spray visits 0.
- Replay wall: 1,410.9 s (23.5 min). No training/search.
- Ledger closure maxima:
  - Account A distance: **4.37e-11 m**
  - Account B distance: **4.37e-11 m**
  - Account A/B time: **2.73e-12 s**
  - A/B extra difference: **1.82e-12 s**
- S1 tests: **6 passed**.

Code audit: `nearest_action` orders centroid distance, entry-boundary distance,
`entry != exit`, then action key; therefore same-boundary has tie priority. The
baseline root uses this nearest heuristic; initial outer individuals are mutations of
that root; outer encodings can select different exits; fallback calls
`nearest_action`. Stored best traces do **not** retain per-action source
(chromosome choice vs nearest/fallback). Aggregate fallback counts exist only.

## 2. Primary pre-frozen statistics

Unit = instance; `Δ = GA_final − CHANet_u1060`. For same-boundary ratio, positive
Δ means GA has more same-boundary choices (CHANet more different exit); for cost
metrics positive Δ means CHANet lower. 30 pairs per scale; paired bootstrap 95% CI
(10,000, seed 20261216); two-sided paired sign-flip test (10,000); Holm across nine
primary tests.

| fields | primary metric | GA mean | CHANet mean | mean Δ | 95% CI | W/T/L | relative | Holm p |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | same-boundary ratio (free) | 0.703 | 0.484 | **+0.220** | [+0.129,+0.303] | 26/0/4 | — | **0.0012** |
| 10 | exit connector (s) | 67.73 | 43.81 | **+23.91** | [+14.59,+33.18] | 25/0/5 | +35.3% | **0.0009** |
| 10 | complete between-field (s) | 227.82 | 248.23 | **−20.41** | [−40.97,+1.90] | 9/0/21 | −9.0% | 0.0816 |
| 15 | same-boundary ratio (free) | 0.890 | 0.487 | **+0.403** | [+0.336,+0.470] | 29/0/1 | — | **0.0009** |
| 15 | exit connector (s) | 105.07 | 60.76 | **+44.31** | [+30.86,+58.25] | 27/0/3 | +42.2% | **0.0009** |
| 15 | complete between-field (s) | 352.88 | 406.07 | **−53.19** | [−75.62,−30.36] | 8/0/22 | −15.1% | **0.0009** |
| 20 | same-boundary ratio (free) | 0.864 | 0.545 | **+0.319** | [+0.244,+0.389] | 29/0/1 | — | **0.0009** |
| 20 | exit connector (s) | 161.83 | 70.75 | **+91.08** | [+75.27,+107.65] | 30/0/0 | +56.3% | **0.0009** |
| 20 | complete between-field (s) | 473.69 | 534.63 | **−60.94** | [−92.85,−28.93] | 8/0/22 | −12.9% | **0.0018** |

Holm family: the nine tests above. The raw permutation p-value floor is 1e-4; the
Holm floor is 9e-4. The 10-field complete-transfer interval crosses zero.

**Feasibility:** every visit in all four solvers had both same-boundary and
different-boundary exits feasible (`forced_same=0`, `forced_diff=0` for every
scale/solver); no instance lacked a free-choice visit. Thus the same-boundary
contrast is not a forced-action artifact. All visits vs free-choice ratios are
therefore identical.

**Same boundary ≠ same point:** same-boundary visits with different entry/exit
coordinates: 10-field GA 388/574, CHANet 264/565; 15-field 757/877 vs 392/826;
20-field 971/1166 vs 566/1083. No visit had same coordinates with different
boundary IDs.

## 3. Cost ledgers

Account A:
`T_extra = departure + inter-field + same-field + entry connector + scan transit +
exit connector + return + maneuver + service`.

Account B:
`T_extra = depot→first-spray + complete between-field + complete same-field +
scan transit + last-spray→depot + maneuver + service`.

Both were computed from the same recorded paths; every visit's entry/exit segment is
assigned exactly once. All A/B totals and both ledger time/distance closures pass.

Because returns are identical in every instance (30/30 at each scale; total returns
223/337/439), the comparison is not driven by different refill counts.

## 4. What changes with scale

| fields | exit-connector saving | complete between-field saving | net T_extra saving | net per field | net per visit | relative |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | +23.9 s | **−20.4 s** | **−7.9 s** | −0.79 s | −0.41 s | −0.44% |
| 15 | +44.3 s | **−53.2 s** | **+37.2 s** | +2.48 s | +1.31 s | +1.32% |
| 20 | +91.1 s | **−60.9 s** | **+119.1 s** | +5.95 s | +3.18 s | +2.98% |

Positive saving = CHANet lower. The absolute and relative net advantage increases
from 10→20, but the complete between-field penalty also increases. It is not simply
“more fields ⇒ more advantage per field”: at 10 fields CHANet is slightly worse on
T_extra; at 15/20 it is better. Total mission time (including straight spray) is
near parity at 10 and favors CHANet at 15/20; GA fitness was not changed.

## 5. Where the difference comes from

Account A / B means (seconds; saving = GA−CHANet, positive CHANet saves):

| fields | solver | entry connector | scan transit | exit connector | complete between-field | last spray→depot | T_extra |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10 | GA | 66.2 | 232.7 | 67.7 | 227.8 | 506.2 | 1779.7 |
| 10 | CHANet | 86.4 | 236.1 | 43.8 | 248.2 | 441.3 | 1787.6 |
| 15 | GA | 118.8 | 336.8 | 105.1 | 352.9 | 886.5 | 2824.6 |
| 15 | CHANet | 136.1 | 334.1 | 60.8 | 406.1 | 784.1 | 2787.4 |
| 20 | GA | 164.0 | 438.7 | 161.8 | 473.7 | 1330.2 | 3993.3 |
| 20 | CHANet | 167.8 | 432.7 | 70.7 | 534.6 | 1180.5 | 3874.2 |

- CHANet **exit connector** is lower in all scales (primary H2; 25/30, 27/30,
  30/30 paired wins).
- CHANet **entry connector** is actually higher (not a saving); scan transit is
  slightly higher at 10 and slightly lower at 15/20.
- CHANet **complete between-field** air time is higher in all scales; this is the
  primary H3 result.
- CHANet **last-spray→depot** is much lower, reflecting exit+return on the last
  visits of sorties. The equal return counts mean this is not a different number of
  returns.
- Net T_extra is therefore a balance: local exit savings do not survive a complete
  between-field path comparison; total benefit, when present, comes from the final
  visit/return leg and other components.

![complete air](plots/complete_air.png)

## 6. GA initialization and fallback audit

| fields | solver | same-boundary free | entry connector s | exit connector s | complete between-field s | visits | T_extra s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10 | GA init | 1.000 | 103.6 | 105.8 | 217.7 | 20.2 | 1892.4 |
| 10 | GA final | 0.703 | 66.2 | 67.7 | 227.8 | 19.1 | 1779.7 |
| 10 | CHANet | 0.484 | 86.4 | 43.8 | 248.2 | 18.8 | 1787.6 |
| 15 | GA init | 1.000 | 154.1 | 145.7 | 336.1 | 30.4 | 2914.2 |
| 15 | GA final | 0.890 | 118.8 | 105.1 | 352.9 | 29.2 | 2824.6 |
| 15 | CHANet | 0.487 | 136.1 | 60.8 | 406.1 | 27.5 | 2787.4 |
| 20 | GA init | 1.000 | 210.0 | 201.4 | 451.6 | 40.0 | 4078.5 |
| 20 | GA final | 0.864 | 164.0 | 161.8 | 473.7 | 38.9 | 3993.3 |
| 20 | CHANet | 0.545 | 167.8 | 70.7 | 534.6 | 36.1 | 3874.2 |

- GA initialization is **100% same-boundary** at all scales. After formal search it
  falls to 70.3/89.0/86.4%, still above CHANet (48.4/48.7/54.5%).
- Search also reduces exit-connector cost and T_extra, but complete between-field
  cost rises relative to init at all scales. Initialization is a stronger
  same-boundary prior than the searched samples; the final solution retains part of
  it.
- Fallback aggregate: 138/230/344 fallback steps (mean per-trace ratios
  23.7/26.9/29.4%); sources initialization 0, sequence exhaustion 682, skipped
  slots 30. Fallback-to-final-same-ratio correlations are 0.299/−0.136/0.087
  (weak and inconsistent).
- **Per-action source is not recoverable** from stored formal logs: only aggregate
  `fallback_steps/fallback_sources` and the chromosome exist. Therefore fallback's
  exact contribution to same-boundary choices cannot be quantified, and no
  fallback exclusion is claimed. The observed difference cannot be attributed
  solely to initialization/fallback; it is present in final traces under free
  feasibility.
- Fallback cannot be dismissed either: 24–29% of best-trace steps are fallback, so
  H5 is only partially answerable.

## 7. Robustness and statistical boundaries

- Wall-limit vs evaluation-limit subgroups show the same direction at every scale:
  CHANet has lower free same-boundary ratio and lower exit connector, while GA has
  lower complete between-field time. Full table in `subgroup_statistics.csv`.
  Wall-limit runs are retained.
- Instance pairs with equal vs different visit counts both show lower CHANet exit
  connector and higher complete between-field time; the effect is not solely fewer
  visits (only 6/4/4 pairs have equal visit counts, so this is descriptive).
- Auxiliary u1200 has lower same-boundary ratio (0.422/0.449/0.499) and higher
  complete between-field time than GA at all scales; exit connector is still lower
  (46.0/57.7/73.6 s). Its T_extra is 1782.3/2769.9/3886.2 s, qualitatively matching
  u1060. No model was reselected.
- No per-visit independence, no 90-training-seed interpretation, no significance
  filtering; no confidence interval or p-value is attached to exploratory
  components. Single GA search seed and single RL training seed.

## 8. Answers to the required questions

1. **Does GA still use same-boundary in/out at formal budget?** Yes. Free-choice
   same-boundary ratios are 0.703/0.890/0.864; initialization was 1.000.
2. **Does CHANet choose different boundaries more?** Yes: same-boundary ratios
   0.484/0.487/0.545, lower than GA in all scales; H1 and H2 are significant after
   Holm. The H3 complete-transfer contrast is opposite: CHANet is worse on complete
   between-field time, significant at 15/20 and non-significant at 10.
3. **After excluding forced actions?** There are no forced visits: every visit has
   both exit types feasible, so the contrast remains.
4. **Where does CHANet save inside a field?** Exit connector only. Entry connector
   is worse for CHANet; scan transit is mixed/slightly worse at 10 and slightly
   better at 15/20. Visit count is slightly lower for CHANet, but the per-instance
   exit-connector effect remains in equal-visit pairs.
5. **Is exit saving retained after complete transfer?** No. Complete
   between-field path time is higher for CHANet at every scale (negative
   GA−CHANet saving), reversing the exit-only accounting. At 10 the total T_extra
   is also slightly worse for CHANet; at 15/20 the final-spray/return leg more than
   offsets the complete-transfer loss.
6. **When return counts are identical, where is the total difference?** Returns
   are identical 30/30 at every scale. The difference comes from boundary choice
   and path composition: CHANet lowers exit connector and last-spray→depot, but
   raises entry, complete between-field, and usually maneuver; net is a balance.
7. **What expands with field count?** Exit-connector saving (23.9→44.3→91.1 s),
   complete between-field penalty (20.4→53.2→60.9 s), and net T_extra (from −7.9 to
   +37.2 to +119.1 s). Per-field and per-visit net savings are in the scale table.
8. **GA initialization/fallback influence?** Initialization is 100% same-boundary;
   final retains 70–89%. Fallback accounts for 24–29% of steps and is mostly
   sequence exhaustion; per-action fallback attribution is unavailable, and its
   correlation with final same-boundary ratio is weak/inconsistent.
9. **Evidence for better internal/external organization?** Evidence supports
   different exit-boundary choices and lower exit connectors, but **not** better
   complete between-field transfer; in fact complete transfer is worse. The
   stronger supported statement is local exit-connector efficiency, not a general
   “better route organization” claim.
10. **Supported for the paper vs still causal?** Supported: description of
    same-boundary behavior, exit-connector savings, scale-dependent net T_extra
    with identical return counts, and failure of those savings to survive complete
    between-field accounting. Not supported: that a particular CHANet network
    component causes the behavior, that GA's same-boundary ratio is an error, or
    that CHANet generally solves all scales better. These remain causal/open
    questions.

## 9. Relation to the S0 development screen

The S0 screen (2 maps, 55 GA evaluations) found higher GA same-boundary ratios and
lower CHANet exit connectors. S1 confirms the direction on formal 10/15/20-field
data: GA final is still high (0.703/0.890/0.864) versus CHANet
(0.484/0.487/0.545), and CHANet exit connectors are lower. However, two S0 details
do **not** reproduce: S1 CHANet entry connectors are higher, not lower, at every
scale; and S1 complete between-field transfer is higher for CHANet, not merely
part of an exit-connector saving. S0's entry-connector saving and its
“CHANet saves both internal connectors” impression therefore remain
development-screen observations, not formal conclusions.

## 10. Figures, data, provenance

- `plots/boundary_selection.*` — GA init/final/CHANet same-boundary ratio, all vs
  free feasibility.
- `plots/internal_connectors.*` — entry/scan/exit connectors by scale.
- `plots/complete_air.*` — GA−CHANet complete air-travel components; positive =
  CHANet saves.
- `plots/exit_connector_scatter.*` — 30 per-scale paired exit-connector points.
- `plots/representative_paths_{10,15,20}.*` — true replay paths for the
  pre-frozen median exit-difference instances; local zoom; arrows; no invented
  routes. Representative instances: 1500020, 1700019, 1800020; zoom-field chosen
  as the largest absolute exit-connector field difference inside that instance.
- Raw plot data: `plots/*_data.csv`, `plots/representative_paths_*_data.csv`.
- Tables: `visit_records.csv.gz`, `instance_metrics.csv`, `boundary_selection.csv`,
  `cost_breakdown_A.csv`, `cost_breakdown_B.csv`,
  `ga_initialization_audit.csv`, `paired_statistics.csv`,
  `subgroup_statistics.csv`, `visit_count_groups.csv`, `data_manifest.csv`,
  `replay_validation.json`, `audit.json`, `summary.json`.
- Persistent raw traces/snapshots: `/home/ps/Desktop/Graph_planning/graph-uav-experiments/`.

![boundary](plots/boundary_selection.png)
![internal](plots/internal_connectors.png)
![complete](plots/complete_air.png)
![scatter](plots/exit_connector_scatter.png)
