# Frozen protocol: capacity-25 convergence-stopped framework comparison

Frozen before the 60 formal runs. This is a separate experiment from M2; M2 is not
overwritten and its capacity-100 results are untouched.

## Scope

- 20 fixed 10-field M2 snapshots: seeds **1,980,000–1,980,019**
- UAV payload capacity: **25** (not a 25-field map)
- Three methods: CC, D→P, P→D
- Search seed **42**
- 60 searches = 20 maps × three methods
- Same initialization, population sizes, genetic operators, inner search, feasibility,
  repair/completion rules and total-time objective as M2
- outer population 4; inner population 8 × 2 generations; max_steps 500

## Stop rule

Let \(B_g\) be the best complete mission time found from search start through the end of
complete outer generation \(g\).

- `B0` is set when the complete initial outer population has been scored.
- A generation counts only when all outer candidates have completed their full inner
  search, followed by the prescribed selection/breeding step.
- After at least **20 complete evolutionary generations**, check
  \(B_{g-20}-B_g \le 1.0\) seconds at every generation.
- First satisfaction stops with `convergence_plateau`.
- Small improvements accumulate across the window; a partially completed generation
  cannot trigger the rule.
- **No** 6-generation, 385-evaluation, or 1,800-second stop is applied.
- Non-finite cost, replay mismatch, process failure, or inability to form the next
  generation is recorded as an error, not as convergence.

This is an engineering stagnation criterion, not proof of global optimality.

## Resume state

Old M2 results contain `history`, `best`, `outer_records` and `inner_quotas`, but no
outer population, no current/inner population, no RNG state and no checkpoint. Exact
continuation is therefore impossible. Authorized choice: rerun all 60 from the original
snapshots and seed, with the new stop rule.

New runs checkpoint after the initial population and every complete generation:
population, RNG state, incumbent, history, generation, B sequence, cumulative search
time, and method-specific decode state. Queue restart resumes at the last complete
generation.

## Execution

Runs were executed in independent processes. This changes only scheduling, not candidate
sequences or the stop rule. Recorded search wall includes process waiting/restart and
parallel contention, so it is not directly comparable to serial M2 wall.
