# Capacity-25 convergence-stopped framework experiment

**60/60 runs reached `convergence_plateau`; 0 failures.** This is a new experiment, not a
continuation of M2. M2 capacity-25/100 results and the formal 10/20-field results remain
unchanged.

## Scope

- 20 fixed 10-field M2 maps (seeds 1,980,000–1,980,019)
- UAV payload capacity **25**
- CC, D→P, P→D; seed 42
- Full original nested-GA settings: outer4, inner8×2, max_steps500
- Stop only after at least 20 complete outer generations when
  \(B_{g-20}-B_g \le 1.0\) s
- No 385-evaluation, 1800-second or 6-generation cap

The old M2 records lacked population/RNG/checkpoint state, so all 60 were rerun from the
original snapshots. See [PROTOCOL.md](PROTOCOL.md).

## Convergence behavior

| method | converged | outer generations median [range] | candidate evals median [range] | search wall median [range] |
|---|---:|---|---|---|
| CC | 20/20 | **69.5 [22,127]** | 4513 [1473,8193] | 9.50 h [0.97,38.16] |
| D→P | 20/20 | **106.0 [49,168]** | 6849 [3201,10817] | 22.24 h [1.66,87.94] |
| P→D | 20/20 | **75.5 [30,171]** | 4897 [1985,11009] | 11.55 h [2.79,33.12] |

All 60 terminated by the frozen criterion. Search wall includes checkpoint restarts and
parallel-process contention; it is not a serial timing comparison.

## Endpoints

| method | convergence endpoint mean | M2 fixed-budget mean | extended-search saving |
|---|---:|---:|---:|
| CC | **4425.16 s** | 4569.27 s | **144.11 s** |
| D→P | **5031.62 s** | 5139.35 s | **107.73 s** |
| P→D | **4588.30 s** | 4914.76 s | **326.46 s** |

Pairing is the same map/method against the old M2 capacity-25 budget endpoint. These are
“two stopping protocols” endpoint differences, not replications of the same run.

### New endpoint contrasts

Differences are other−CC; positive means CC faster.

| contrast | mean | map-bootstrap 95% CI | CC wins / ties / other wins |
|---|---:|---:|---:|
| D→P−CC | **+606.46 s** | **[+452.77,+777.50]** | 19 / 0 / 1 |
| P→D−CC | **+163.14 s** | **[+81.62,+250.60]** | 18 / 0 / 2 |

Under the old M2 fixed budget these contrasts were +570.08 s (D→P) and +345.49 s (P→D).

## Core answer

**The low-payload CC advantage is retained after all three GAs are allowed to reach the
same stagnation standard.** CC remains the lowest-mean method at capacity 25.

- Against D→P, CC’s advantage is essentially unchanged/slightly larger
  (570.1 → 606.5 s).
- Against P→D, the gap **shrinks by about 53%** (345.5 → 163.1 s), but remains in CC’s
  favor with a CI above zero. P→D gains the most from extended search (+326.5 s).
- Per-map outcomes are not unanimous: D→P beats CC on 1/20 maps, P→D on 2/20; there are
  no ties.

This is a fixed 20-map descriptive comparison, not a claim of universal superiority.

## Convergence figure

![capacity-25 convergence](convergence25.png)

- x: complete outer generation; `g0` is the fully scored initial population.
- y: equal-weight mean of each map’s `B_g`.
- After a map reaches its own stop, its final value is held for the fixed 20-map mean.
- Each method’s line ends at its last map convergence:
  CC g127 = 4425.2 s, D→P g168 = 5031.6 s, P→D g171 = 4588.3 s.
- Original per-generation steps are preserved; no smoothing.

Vector: [convergence25.pdf](convergence25.pdf)

## Checks

- 60 unique `(map, method, seed)` runs; 20 maps × 3 methods.
- 60 convergence terminations; no missing/duplicate/error.
- Every final incumbent replayed; max replay/time error 0.0 s.
- Every history ends at its actual stop; B final equals final incumbent.
- Per-generation children and distinct chromosome counts exported.
- All 326,012 candidate rows and 5,093 generation rows retained.
- Old M2 and formal experiments untouched.

## Data

- [runs.csv](runs.csv): stops, generations, evaluations, wall, final, M2 pairing/saving, source.
- [generation_history.csv](generation_history.csv): B_g, population, produced children,
  distinct chromosomes per generation.
- [evaluation_history.csv.gz](evaluation_history.csv.gz): per-candidate completed cost and
  cumulative best.
- [validation.json](validation.json): hashes and checks.
- [tests.log](tests.log): full regression suite — **73 passed**.

Export/analysis code:
`scripts/maneuver_time/analyze_convergence25.py` and convergence driver/queue scripts.

Raw result JSONs and per-run checkpoints remain on the workstation at
`/home/ps/Desktop/Graph_planning/graph-uav-experiments/framework/convergence25/results/`.

## Limit

The stop rule is a pre-frozen engineering criterion (20 generations, 1 s), not proof of
global optimality. The 60-run wall times were collected under parallel execution and
queue restarts; candidate sequences and stop generations are unaffected, but wall times
are not clean serial timings.
