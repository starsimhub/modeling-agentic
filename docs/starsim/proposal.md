# Proposal: a pipeline where the agent writes the model and the harness does the rest

For [plan.md](plan.md) (Phase 1d) and [decisions.md](decisions.md) (decision 12). Written 2026-12-17.

## The problem with the comparison as framed

Issue 541 compares engines inside today's pipeline, and today's pipeline makes the agent write everything around the model too. In last night's Starsim run (`bench/results/pipeline-smoke/20261217-002502/starsim/rep3`), the agent wrote 1,184 lines across 8 files; the model itself (`build_sim`) is about 45 of them. The rest is likelihood wrappers, frozen draws, a coupling probe, folds, a lever audit, scenario loops, cost tables, figures and a report generator, each written to satisfy a verifier check (12,000 lines of verifier and orchestrator, 19,000 tokens of prompts). Over the 16 runs of that smoke, the agent wrote about 126,000 output tokens per run, the first calibration verify failed in 16 of 16 on this paperwork (ESS fields, recovery fields, a probe that crashed in the clean room, booleans), and repairs took about 8.5 of the 27 minutes.

That cost is the same whatever the engine, so a benchmark inside this pipeline can't show what Starsim saves; and some of the issue's framing misreads Starsim:

1. **Most of the checks guard against bugs Starsim can't have.** Conservation, step halving, burn-in, the pooled-compartment `(1-eff)` scan, post-freeze bolt-on scans and the treated-versus-billed audit exist because the agent hand-writes integrators and bookkeeping. A declared Starsim model conserves people, delivers interventions to the people eligible, and counts what it delivers; `sim.check_dt()` and `init='equilibrium'` do the step and burn-in checks. Yet the agent still writes code for each of them.
2. **The engine isn't tied to the kind of model.** The issue expects Starsim to "add unnecessary ABM Monte Carlo noise" on ODE tasks. A Starsim v4 model runs as an ODE, a chain binomial or agents by changing `solver=`, so the same model can be fitted deterministically and checked stochastically. Kinds A–D are solver choices within one Starsim model, not four reasons to pick a framework.
3. **Calibration is hand-wired.** The agent writes a likelihood and calls the pipeline's samplers. Starsim declares the likelihood on the data, fits by NUTS through JAX for ODEs (fixed for seasonal parameters in 4.0.4), by SMC with chains, or by PMMH and IF2 for stochastic models, and in 4.0.4 checks a fit itself (`fit.check_predictive()`, `fit.cross_validate()`, `fit.check_recovery()`).
4. **The metrics reward paperwork.** "First-pass `verify_ok`", repair rounds, and the rates of lever-flow and coupling failures mostly count whether the agent filled in files correctly, which says little about the model.

## The alternative

The agent writes the model and the reasoning; the harness does everything mechanical, from the model object itself.

**What the agent writes**: `model/model.py`, with `make_sim(data_dir)` (the Starsim sim: its `ss.par`s with priors from Stage 1, its data, its likelihoods), `ARMS` (each policy arm as a change to the sim: `pars=` or `interventions=`, with the lever and its zero-effect value named), `OUTCOMES`, `COSTS` and `HEALTH` (which results are costed or carry DALYs, by item of `unit_costs.csv`). Then the report's reasoning, the recommendation, the claims and their evidence. The floor test (2 runs, 2026-12-17) wrote roughly this in 19,000–29,000 output tokens.

**What the harness does**, with code that already exists or is a few hours away (`v3.lib.calibrate`, `v3.lib.scenarios`):

| Today the agent writes | Instead |
|---|---|
| `model_spec.yaml` | from `sim.describe()` |
| step-halving, burn-in, conservation checks | `sim.check_dt()`, `init='equilibrium'`, and nothing for conservation |
| likelihood, sampler call, diagnostics, `calibration.json`, folds, synthetic recovery, predictive intervals | `calibrate.run()`: `sim.fit()` (NUTS for ODEs, SMC with chains otherwise) and the fit's own checks |
| `frozen_posterior.py`, `reproduce.py`, the coupling probe | written by the harness, one generic script for every model; the probe runs each arm at its lever's zero value |
| scenario loops, discounting, PSA, frontiers, budget and price analyses, lever audit, `answer.json` numbers | `scenarios.run()` |
| holdout scoring | `calibrate.regenerate()` |
| standard figures | the harness (fit, scenarios, cost-effectiveness plane, acceptability curve) |

**What the verifier keeps**: everything that protects the science: the sealed holdout and its single look, clean-room offline reproduction with parity, the coupling probe, the pivotal targets, claim provenance, the report's numbers matching `answer.json`. It runs these on the harness's output, so they stop failing on formatting.

**The stages** become: 1 data and contract (unchanged) → 2 the agent writes `model.py` → the harness calibrates (compute only) → one critic reads `model.py`, `describe()`, the fit's figures and checks → repair if needed → the harness runs the arms and holdout → the agent writes the report → verify → publish. The critics read about 50 lines of model and a description instead of 1,200 lines of code, so each session is shorter and cheaper.

## What it should save

Measured so far, not yet end to end:

- The agent's output: about 126,000 tokens per run today; 19,000–29,000 in the floor test (the builder's output tokens are 56% of its cost, cache writes 32%).
- The first calibration verify: failed 16 of 16 today on paperwork; the library's files pass the verifier's checks on a test model with no hard failures.
- End to end: 27 minutes and $8.62 per run today; the floor test (no contract, no verifier) took 11.5 and 19 minutes and $1.75 and $2.37, about half of it compute.
- Calibration compute: on the floor model, single-chain SMC takes 52,000 runs (about 10 minutes on one core); two chains, needed for a real ESS and R-hat, took 102,000 runs (261 s on 4 workers) and still fell short (R-hat 1.03, ESS 44). NUTS should need far fewer runs, but fails on this model in 4.0.4 (`init='equilibrium'` with seasonal forcing: Starsim issue 16, sent to be fixed). Until it is fixed and measured, calibration compute is the part of a run that won't shrink.

So the agent's part should shrink 4–6×, and a whole run 2–4×; 10× needs calibration compute to drop too (NUTS once issue 16 is fixed, `ss.jit`). These are the targets to test, not results.

## How it fits issue 541

Do issue 541 as planned (Phase 1c): it makes the engine a choice and keeps own code the default. The alternative is a second axis, the harness: whether the agent writes the paperwork or the harness does. The harness's libraries take a function that runs an arm (`run_arm(draw, arm, seed)`), so own Python/Numba and camdl models can use them too, and the benchmark can separate what the engine gives from what the harness gives. Starsim gains most, because `describe()`, `check_dt()`, `sim.fit()` and the fit's checks are its own; other engines must supply equivalents.

Two changes to the benchmark keep it fair to every engine:

- **Score against known truth and the rubric, not paperwork**: synthetic tasks with known parameters and a known best policy (recovery error, coverage, the right recommendation), the frozen rubric, wall time and cost per completed run. Keep verifier failures as a secondary measure.
- **Add the lean harness as an arm**: `python`, `camdl`, `starsim` in today's pipeline, plus `starsim` in the lean one (and the others in it where they can supply the functions).

## Risks

- **The owner's principle** that the agent is accountable for every file. The lean harness keeps the agent accountable for the model and the reasoning, and the verifier still checks everything in a clean room; whether that is enough is the owner's call (decision 2).
- **Models Starsim can't express** (decision 3): the agent falls back to today's route, so nothing is lost.
- **Quality**: the critics today catch real model errors (a program switched on at the start of the simulation rather than at the policy start; a lost oscillation). The lean harness prevents the first kind by construction (arms start at the horizon); the second still needs the critic, which stays. The A/B below measures whether quality holds.

## Steps

1. `model/model.py` contract; the harness's generic `reproduce.py`, coupling probe and `model_spec.yaml` (about 3 hours, reusing `calibrate` and `scenarios`)
2. A lean mode in the orchestrator: the stages above, prompts for them (about 3 hours)
3. One critic for the model and the fit, one for the policy and report (about 1 hour)
4. Smoke A/B, 8 pairs on the 2026-12-17 baseline's task: completion, verify, rubric, time and cost (about $40 and 2–3 hours of runs)
5. If it holds, the lean harness becomes an arm of the 541 benchmark
