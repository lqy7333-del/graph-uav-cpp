# S1 formal trajectory mechanism analysis — protocol

Frozen before computing the formal S1 mechanism statistics.

## Inputs and scope

- Branch `codex/framework-baselines`; base commit `dc1c07f7a2a14d34f7a5c820e22c6214929f6ea4`.
- Formal panels: 10 fields (30 maps, 1,500,000–1,500,029), 15 fields (30 maps,
  1,700,000–1,700,029), 20 fields (30 maps, 1,800,000–1,800,029). Total **90**.
- GA: formal seed42 final complete incumbents and stored final action traces;
  search budget 385 evaluations/1800 s; wall-limit runs retained.
- Main CHANet: pre-specified **A10 u1060** for all scales
  (`episode10/formal_random_instances_s42/ckpt_update_1060.pt`,
  SHA256 `82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`).
- Auxiliary: **A10 u1200** (SHA256
  `10adbffca211cbb711793d3b2d19182a0ec66329cf40151ce8523185d0c63ab4`) and GA
  action-space initializer; no original NN and no seed43/44.
- No search, training, checkpoint selection, new map, planner/GA/environment
  change, or sealed test.

## Audit and replay

- Match panels, manifests, snapshots, GA result/actions, CHANet saved actions,
  checkpoint hashes, configs, costs, stops and candidate counts before analysis.
- Replay stored final actions deterministically on pristine snapshots. CHANet
  actions are already saved; if any were missing, only identical frozen greedy
  inference would be allowed and would be marked regenerated. GA final action
  loss is not replaceable by search.
- Any incompatibility or mismatch is reported for that instance and not silently
  dropped.
- Every final trace must pass completion, return and ledger closure.

## Visit and cost definitions

- Record every visit: IDs, entry/exit points, same-boundary flag (IDs), Euclidean
  entry–exit distance, sortie/step, prior/remaining payload and energy, new
  coverage, uncovered area, first/repeat/consecutive-field flags, resupply and
  terminal-return flags.
- Same boundary means identical boundary **ID**, not identical coordinate.
- Missing path fields are errors, never zero-length fallbacks.
- **Account A** (field-internal/external):
  `T_extra = T_departure + T_inter_field + T_same_field + T_entry_connector +
  T_scan_transit + T_exit_connector + T_return + T_maneuver + T_service`.
- **Account B** (between-spray complete paths):
  - depot→first spray of each sortie = departure + entry connector;
  - different-field complete transfer = previous exit connector + inter-field
    transfer + next entry connector;
  - same-field complete transfer = previous exit connector + same-field transfer +
    next entry connector;
  - single-visit scan transit;
  - last spray→depot = exit connector + refill/final return.
  `T_extra = T_depot_to_spray + T_between_fields_complete +
  T_same_field_complete + T_scan_transit + T_spray_to_depot + T_maneuver +
  T_service`.
- `T_extra = T_total − D_spray/8`; actual executed spray distance only.
- Both ledgers must close to the original total distance/time and to each other.
  Any visit with no actual spray is handled separately; none is silently mixed
  into spray accounting.

## Boundary feasibility

At every action's true pre-state, enumerate all candidate actions and the action
mask. Fix selected field and selected entry boundary; count feasible exit
boundaries. Classify the visit as:

- only same boundary available;
- only different boundary available;
- both available (free choice).

Report actual same-boundary choice overall, per-instance-equal, and specifically
under free choice. If an instance has no free-choice visits, its ratio is
undefined, not zero.

## GA initialization / search source audit

Audit `nearest_action` ordering, baseline construction, mutation, inner encoding,
fallback and repair. Compare GA initializer, GA final and CHANet. Per-action
sources are reported only if the stored trace/chromosome/record proves them;
otherwise the limitation is stated and source is not inferred from boundary
choice.

## Primary and exploratory statistics

Unit is the instance, paired within each scale. Three primary metrics:

1. same-boundary ratio among free-choice visits (undefined if none);
2. cumulative exit-connector time per instance;
3. complete between-different-field air-travel time per instance (Account B).

`ΔT = T_GA − T_CHANet`; positive means CHANet lower. Report raw means, paired mean
and median, win/tie/loss, relative difference, and scatter. Paired bootstrap
95% CI uses 10,000 resamples with RNG seed **20261216**. Two-sided paired
sign-flip permutation test uses 10,000 draws and the same RNG family; Holm-adjust
the **nine** primary tests (3 scales × 3 metrics). Exploratory metrics are not
Holm-selected. No significance claim from the 90 instances as 90 training seeds;
visits are not independent samples. Wall-limit and evaluation-limit runs are
retained in the primary 90 and separately summarized.

## Figures

Required PNG ≥300 dpi plus PDF/SVG and underlying CSV: boundary-selection ratio,
internal-connector decomposition, complete air-travel decomposition, per-instance
exit-connector differences, and true-path examples. Representative path instance
per scale is chosen before seeing S1 results as the instance whose exit-connector
time difference (GA final−CHANet) is closest to the scale median; ties by
smallest instance ID. Actual replay segments only; no invented routes.

## Stop

After the 90-instance analysis, figures, tests, report and commit/push, stop. Do
not launch GA search, RL training, counterfactual candidates or spatial/payload
experiments.
