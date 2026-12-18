# Benchmark protocol: Starsim v4 vs the pipeline's own model code

This protocol says what is compared, how, and what counts as a win, before any evidence run. The plan for the port is in [docs/starsim/plan.md](../docs/starsim/plan.md); open choices are in [docs/starsim/decisions.md](../docs/starsim/decisions.md).

## The question

Is a pipeline whose agent builds its models with Starsim v4 better than one whose agent writes its own simulation code, on correctness and on speed? "Better" is judged metric by metric. A metric can come out as better, the same (within a fixed band), or worse, and every metric is reported whichever way it goes.

The aim is evidence that a skeptic would accept, so the design guards against the ways a benchmark can be bent towards its author's hopes:

- Both sides solve the same written specification, and are checked against an exact solution that neither side wrote (Tiers A and B) or by graders blind to the arm (Tier C).
- Each side's code is written to be as good as that side can be, and reviewed by someone who wants that side to win (see Fairness).
- Thresholds, sample sizes and tests are fixed here, before the evidence run. Runs made while building or fixing things are development runs, labeled as such, and never reported as evidence.
- If Starsim loses on a metric, the response is to fix Starsim and then repeat the whole evidence run, not to drop or redefine the metric.

Known in advance, from development runs (see [FINDINGS.md](FINDINGS.md)): Starsim is slower per run on small compartmental models (3–18× on the ODEs here, 2–40× in all) and costs about 0.3 s more to start a new process. So "better in every way" doesn't hold today. It is reachable only by fixing those gaps in Starsim first.

## The arms

- **Own code**: the model written in Python with NumPy, SciPy and optional Numba, as `v3/prompts/templates.py` (Stage 2a) tells the agent today.
- **Starsim**: the model built with Starsim v4, as the port's prompts will tell the agent (`bench/authoring/arms/starsim.md` is the same instruction in brief).

## Tier A: the same models, written once each way

Six models, each specified in words in `bench/models/<name>/spec.py` with an exact reference:

| Model | What it tests | Reference |
|---|---|---|
| `sir` | The simplest ODE | DOP853 at rtol 1e-12; final size |
| `seirs` | Seasonal forcing, waning, births and deaths over 10 years | DOP853 |
| `agevax` | Age groups, a contact matrix, a one-day all-or-nothing campaign | DOP853 with the campaign as a jump |
| `metapop` | Three places linked by commuting | DOP853 |
| `seir_stoch` | A chain of chance events from one case | Continuous-time limits: P(minor outbreak) = 1/R0, and the final size |
| `hetsus` | Agents with their own susceptibility | The final-size equation for gamma-distributed susceptibility |

Measured for each model and side (`python -m bench.engine`, then `python -m bench.report`):

1. **Correctness at the side's own default**: for ODEs, the largest error relative to each output's peak, at the default and three varied parameter sets; for stochastic models, the bias of the mean final size of a major outbreak and of the chance of a minor one, with their z by standard error (2,000 seeds for `seir_stoch`, 500 for `hetsus`). Also conservation of people.
2. **Work and precision**: the same at 1, 2, 4, 8 and 16 substeps per day, with the time per run, so accuracy and speed can be traded fairly.
3. **Speed**: build time (median of 10); one run with varied inputs (median of 100, or 50 for stochastic models); a batch of 1,000 runs (200 for stochastic models), each side by its own fastest means, with the means recorded; and a new process that imports, builds and runs once (as the verifier's clean-room `reproduce.py` does), median of 3. All with one thread, each (model, side) in its own process, two rounds with the order alternated, taking the better round.
4. **Lines of model code**, counted as LF's benchmark counts them (Starsim's shared base counted once).

Calibration (`python -m bench.calib --k 50`): 50 synthetic datasets from the exact SIR solution, with true values drawn from the prior and Poisson noise on weekly cases, fitted three ways: the own-code engine with the pipeline's `tempered_smc_amis`; the Starsim engine with the same sampler (isolating the engine); and Starsim's own `sim.fit(method='smc')`. Measured: coverage of 50% and 95% intervals (calibrated: about 0.50 and 0.95), error of the posterior median, runs, and wall time.

**Decision rules.** Accuracy: better if the error is at least 2× smaller (ODE) or the |z| of the bias is under 3 where the other side's is over 3 (stochastic); the same otherwise. Speed: a ratio between 0.9 and 1.1 is the same; outside it, better or worse. Coverage: within the binomial 95% band of the nominal value for 150 intervals (0.95: 0.91–0.98) is calibrated.

## Tier B: agents writing the models

What matters most in the pipeline is not the best code a careful person writes, but how often the agent's code is right. Each of the six briefs goes to a fresh agent (`claude --print`, model `claude-opus-5-5` for both arms, web tools off, $5 and one hour per attempt), in an empty folder outside the repo, told either to write its own code or to use Starsim (`bench/authoring/`). Ten attempts per task per arm: 120 attempts.

Graded automatically by the Tier A checks (`python -m bench.authoring.grade`), with pass thresholds fixed in `grade.py`:

- ODE: largest relative error ≤ 1e-3 at the attempt's own default
- Stochastic: |bias of the final size| ≤ 0.005 and its |z| ≤ 4, and |z| ≤ 4 for the chance of a minor outbreak where defined

**Primary endpoint**: the share of attempts that pass, compared across arms by a Cochran–Mantel–Haenszel test stratified by task (`python -m bench.stats authoring`). **Secondary**: agent cost, agent time, lines of code, and the speed of the passing models (Mann–Whitney), with Holm's correction over all five. Attempts whose transcript shows they read `bench/models` are left out and counted.

Power: with 60 attempts per arm, a pass rate of 50% against 85% is detected with power above 0.95; 70% against 85% with power about 0.5. If the first evidence run leaves the primary endpoint ambiguous, a second batch of the same size is run and the two are pooled, which is decided here, in advance.

## Tier C: the whole pipeline

Needs the port (on its own branch). Two stages:

1. **Smoke** (`python -m bench.pipeline.smoke_ab`): the synthetic live-micro run of `scripts/smoke_v3.py`, 10 per tree, alternating, same builder model. Measured: completed and verified (Fisher), cost, wall time, clean-room repro time (Mann–Whitney, Holm). This is the gate for stage 2: if the port fails more runs than main, it is fixed first.
2. **Studies** (`cloud/dmb_coiled_sweep.py --tree`): the 9 post-cutoff DMB tasks (outside the models' training data), each run twice per tree: 36 runs. Measured with the existing scoring (deterministic Raw, Gated and Living scores; the two-provider judge; the blinded head-to-head; the brief score), plus verifier hard failures, holdout error, wall hours and cost. Primary: the head-to-head win rate of the Starsim tree over the 18 pairs (binomial test against 0.5). Secondary: paired differences in each score by task (Wilcoxon signed-rank), Holm-corrected. The judges see the briefs with the name of the simulation library replaced by "the simulation library", so they can't tell the arms apart.

## Fairness

- **Who writes each side.** The Tier A own-code models were written to follow the Stage 2a prompt, with Numba kernels and a JIT warm-up, and tuned the way a careful modeler would. Before the evidence run, someone who wants the own-code side to win (e.g. the pipeline's author) reviews them and may replace any with faster or more accurate versions; likewise for the Starsim side. Both reviews are recorded.
- **Same conditions.** One machine, one thread per run, at most half the cores in use (`/proc/loadavg` is recorded); sides interleaved; JIT warm-ups and compiling outside the timed runs, and reported separately (cold start).
- **Each side's fastest batch.** Own code loops a Numba kernel over parameter sets; Starsim uses `ss.jit` where it covers the model and restarts otherwise. Which one ran is recorded beside each number.
- **Frozen inputs.** The evidence run records the commits of this repo and of Starsim, and the versions of NumPy, Numba and SciPy. Nothing in `bench/` changes between the start and the end of an evidence run.

## Cost

| Run | Cost |
|---|---|
| Tier A, engine | CPU only. Time it with one model first (`--models sir`); the quick run takes about 1 minute |
| Tier A, calibration | CPU only; the quick run (2 datasets) takes about 1 minute; 50 datasets about 25 times that |
| Tier B | 120 attempts at up to $5 each: at most $600, probably far less (not measured yet) |
| Tier C smoke | 20 runs at about $4–10: $80–200 |
| Tier C studies | 36 runs at about $60–170 (BENCHMARKS.md): about $2,200–6,100 |
