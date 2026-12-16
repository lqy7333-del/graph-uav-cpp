# S2 compact-scene validation — frozen protocol

## Inputs
- Base branch `codex/framework-baselines`, base commit `17460d7dd1922321c13394b54f2ac0e32dbcfc7a`.
- No RL training, NN, B/C/D ablation, GA operator/initializer change, builder default change,
  new search seed, sealed test, or post-result scenario-pool selection.

## G0 and G1
- 20-field original formal config: tessellated 8 m gap, field 5,000–20,000 m²,
  max_payload 50, payload_per_area 0.003, energy 1500, speed 8 m/s, width 10 m.
- G0: original generator, new seed block 2,200,000 onward; first three valid seeds.
- G1: same generator and only independent depot-offset override 75–125 m; new seed block
  2,300,000–2,300,499. Geometry-only filters:
  - mean nearest-neighbor boundary 8–15 m; ≥80% fields with NN ≤20 m;
  - actual depot-to-nearest-boundary 75–125 m;
  - area mix 4–8 / 6–10 / 4–8 for 5–8k / 8–14k / 14–20k m²;
  - area CV ≥0.30; ≥1 field task area >16,667 m²; ≥2 small task fields <8,333.5 m²;
  - nominal payload-frame lower bound 12–17; no overlap/outside; all fields initially feasible.
- Pairing before solver runs: one-to-one, payload-frame difference ≤1, total discrete
  task-area relative difference ≤5% (uniformly relaxed to 8% only if necessary; it was
  not); minimize sum relative area difference, tie by seed tuple. G0/G1 snapshots frozen.
- Selected pairs: 2200000–2300092, 2200001–2300122, 2200002–2300195.

## Solvers
- CHANet: u1060, SHA256 `82d67f410750cc525e1a9d23a9a542bea3bdd51ce789669cd16067818d70bc14`;
  eval, greedy, no sampling/post-hoc/local search.
- Nested GA: seed42, outer3, generations3, inner3×2, **55 evaluations primary**,
  max_steps500; a 3600 s process safety wall, with the overall 60 min safety cap.
  The first formal attempt under a copied S0 240 s wall stopped at 47 evaluations;
  it was aborted, archived, excluded from the six formal rows, and the formal queue
  was restarted to honor the task-required 55-evaluation budget. This is a disclosed
  protocol correction. Later, a routing bug ran one G1-pair-2 GA search on a G0 snapshot under a G0 label; that file was archived, excluded, and the formal G1 cell was rerun on its correct snapshot. Two interrupted partial workers from the stopped pool were not used. Six valid 55-evaluation formal GA rows are reported. No CHANet initialization; original total-time fitness.

## Execution
- 6 GA searches, 330 candidate evaluations; 6 CHANet greedy episodes; no extra full-GA
  smoke. First G0 GA/CHANet pair is the online correctness check. Remaining GA runs may
  use 2–3 independent CPU processes with one internal thread each; per-process output.
- Safety wall 60 min. If a safety stop occurs, retain progress and report a common
  actual-candidate-budget comparison; do not silently reduce a group.
- 55 evaluations is a lightweight trend screen, not GA convergence.

## Analysis
- Primary display metric `T_extra = T_total − D_spray/8`; ΔT = GA − CHANet.
- Reuse S1 ledger A/B and deterministic replay; all final traces independently replayed
  and distance/time ledgers closed.
- Per pair `I=(GA−CHANet)_G1−(GA−CHANet)_G0` on T_extra; relative improvement
  `(T_extra_GA−T_extra_CHANet)/T_extra_GA×100%`. Three pairs only: no significance,
  no confidence-interval claims, no policy-based scenario selection.
- Cost components: depot→first spray, complete inter-field, same-field, scan, last
  spray→depot, maneuver, service; auxiliary exit connector, same-boundary ratio, visits,
  returns, mid-route refills, mean refill distance, first/last field centroid distance,
  GA fallback ratio/source, GA init-to-final improvement.
- Stop after six searches/analyses and commit/push. No automatic expansion.
