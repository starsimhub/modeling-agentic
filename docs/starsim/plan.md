# Plan: engine backends for the pipeline's models (Starsim, camdl), and the evidence

Status (2026-12-17): about 40% done. The scope grew today by issue [541](https://github.com/guillaumechabotcouture/modeling-agentic/issues/541) (the repo owner's): the engines become an opt-in choice of backend (own Python/Numba, Starsim, camdl), with a 3-arm benchmark across 4 kinds of model; before it, the plan was about 65% done. Phase 1 (the Starsim port) is done on branch `starsim-port`, uncommitted; Phase 1b's calibration and scenario libraries are built and tested, not yet tried in a live run. Starsim 4.0.4 (branch `v4.0.4` in ssv4) fixes every Starsim issue this work found (checked 2026-12-17, below). Open choices: [decisions.md](decisions.md); the work follows each one's recommendation until it is answered.

## Issue 541, in short

Make the engine a choice, `--engine-backend auto|python|camdl|starsim` (CLI, `V3Config`, the Coiled sweep), with own Python/Numba the zero-dependency default; pin Starsim and camdl in the cloud VM spec and a `requirements-engines.txt` without breaking the offline clean room; keep every verifier invariant (repro parity, holdout seal, coupling probe, burn-in, step halving, lever-flow audit, the posterior sidecar) and the fast samplers of `v3.lib.calib`; give the builder and critics a short API sheet for the chosen backend only. Then run a controlled 3-arm benchmark (same model, budget and pipeline version) across four kinds of model, A–D below, measuring verifier reliability and repairs, calibration speed and quality, and end-to-end quality and cost, and turn it into a decision table for `auto` and the manuscript.

| Kind | Tasks named in the issue | What it tests |
|---|---|---|
| A. Deterministic or seasonal ODE with a program shock | S3 synthetic SEIR shock, S4 abstention trap, HPV, TB | Whether camdl or Starsim cut formulation bugs and speed up the likelihood; whether Starsim adds needless Monte Carlo noise |
| B. Stochastic oscillation and fade-out in small populations | S1 measles in England and Wales (London and Exeter), measles in Ethiopia | Stochastic accuracy, speed per 1,000 runs, fade-out |
| C. Several data streams and complex time-varying policy | S2 COVID (ONS), polio in Pakistan and Afghanistan | Ease of expressing interventions, reservoirs and observation models |
| D. Individual heterogeneity, networks and co-infection | STI, HIV, HCV, several pathogens | Where Starsim's agents should help most |

## Goal

The agent can build its models in any of three backends (own Python/Numba, Starsim v4, camdl), chosen per run or by `auto`, each passing the same verifier; a controlled benchmark says where each helps or hurts. Cliff's aim within that: Starsim at least as good as own code on every measure in the benchmark ([bench/PROTOCOL.md](../../bench/PROTOCOL.md)), or the measures where it isn't fixed in Starsim or explicitly accepted, and a pipeline twice as fast at half the cost (Phase 1b).

Why it should help:

- **Fewer silent errors.** The agent writes its own integrator, its own chain binomial or agent loop, and its own bookkeeping in every run. Such code runs, conserves people, and is still wrong: in development runs, a daily chain binomial and a daily agent loop, written the obvious way, overestimated final sizes by 0.009 and 0.023, where Starsim's defaults were within noise (`bench/FINDINGS.md`). The verifier's step-halving, conservation and burn-in checks exist to catch exactly this, after the fact.
- **Less code to check.** Tier A's models take 13–20 lines in Starsim against 32–49 of own code, so critics and the verifier have less to read, and `model_spec.yaml` can be filled in from `sim.describe()` rather than written by hand.
- **More in reach.** Age groups, contact matrices, places and movement, deliveries of vaccines, screening and treatment, births and deaths from UN data by country, and the same model as an ODE, a chain binomial or agents, without new code.

What it costs, known now: per run, Starsim is 2–40× slower than the Numba kernels the agent writes today on these small models, and a new process takes about 0.3 s longer to start (`bench/FINDINGS.md`); Starsim needs Python 3.12+ while the pipeline supports 3.10+ (decision 1); and some model forms have no Starsim form (decision 3).

## What already exists

- The v1/v2 pipeline used Starsim, and v3 dropped it. A port of v2's engines to Starsim v4 rc6 (branch `v2-ssv4`, November 2026) got about 85% of the way; its findings are in ssv4's `working/nov21-modeling-agentic.md`. v3 has no engines: the agent writes each model, so that port doesn't carry over, but its lesson does: the requirement then was that a Starsim version "shouldn't be slower than the hand rolled one", and the renewal model stayed in NumPy, on the principle of using Starsim "just for things that make sense, not a goal unto itself".
- Nothing in the harness bans third-party imports, and the harness never imports the agent's model in its own process: it runs `model/reproduce.py` and the coupling probe in a clean-room subprocess, scans `model/*.py` by AST, and calls the loglik functions the agent passes to `v3.lib.calib`. So a model that imports Starsim works today, if Starsim is installed.

## Definition of done

1. `requirements.txt`, the CI workflow, the cloud VM setup and the preflight install and check Starsim v4 (`starsim>=4.0.3`, or the release with the fixes below), and the Python floor is settled (decision 1).
2. Every prompt that tells the agent how to write a model (list below) tells it to use Starsim, with the agent guide (`starsim ai show`) available to the agent, and with the rule for what may still be own code (decision 3). No harness file names a disease.
3. The verifier checks that look at model code work on Starsim models (list below), each with a test.
4. `pytest -q tests/` and the self-tests in CLAUDE.md pass.
5. Tier A and Tier B evidence runs are done and reported, and every metric where Starsim is worse is either fixed in Starsim (and rerun) or explicitly accepted (decision 5).
6. Tier C's smoke stage passes its gate, and the study stage is run at the scale of decision 6 and reported.
7. CLAUDE.md, README.md, `docs/v4_architecture.md`, the Cowork plugin's docs and CHANGELOG.md describe the backends.
8. (541) `--engine-backend auto|python|camdl|starsim` works through the CLI, `V3Orchestrator` and `cloud/dmb_coiled_sweep.py`; `python` runs exactly today's prompts and checks, with no regressions (the suite, the self-tests, `scripts/smoke_v3.py`, and a smoke run on main's prompts).
9. (541) A pinned environment for Starsim and camdl (`requirements-engines.txt`, the cloud VM's setup) in which a run of each backend passes the full verify, clean-room `reproduce.py` included, offline.
10. (541) For each backend, each invariant the issue lists has a test: repro parity, holdout seal, coupling probe, burn-in, step halving, lever-flow audit, `posterior_diagnostics.json`, and fitting by `v3.lib.calib`'s samplers.
11. (541) The paired 3-arm benchmark across kinds A–D (1–2 tasks each, 2+ replicates for stochastic ones) is run on Coiled and summarized in a decision table, which sets what `auto` picks.

## Phases

### Phase 0: evidence that doesn't need the port

Tier A and Tier B compare the two ways of writing a model directly, without the pipeline, so they can run first and decide whether the port is worth it.

- [x] Benchmark suite: six models both ways with exact references, the engine and calibration runners, the agent-authoring runner and grader, the pipeline smoke runner, and the tests (`bench/`)
- [x] Quick runs of every runner (`--quick`, `--dry-run`, the grader on the reference models)
- [x] Fix the Starsim findings: done in Starsim 4.0.4 (branch `v4.0.4`, checked 2026-12-17 against every repro in ssv4's `working/modag-starsim-issues.md`). Fixed: `ss.jit` with a fitted starting value (1), a `par` inside `ss.by()` (2), an all-or-nothing efficacy as a `par` (3), a coverage named `coverage` (4), a fit's count of runs, `fit.diagnostics.evaluations` (5), `restart()` no longer aliasing the last results (6), a time-varying rate's error now falls with substeps (7: 2.5e-6, 1.6e-7, 1.0e-8 at 4, 8, 16), `describe()` and NUTS with a seasonal amplitude as a `par` (11, 13), `loglik()` on a restarted sim raising (12), and `fit.check_predictive()`, `fit.cross_validate()`, `fit.check_recovery()`, `fit.refit()` and SMC with `chains=` giving R-hat and ESS (15). Faster: `restart().run()` 0.55 ms against 0.72 (8), `ss.parallel` 1.8× a loop (9). Halving `dt` under the chain binomial is documented, with `sim.check_dt()` to test it (10). Single-chain SMC now reports `distinct` draws rather than calling them ESS.
- [ ] The own-code side reviewed by someone who wants it to win, and the Starsim side likewise (PROTOCOL.md, Fairness)
- [ ] Tier A evidence run; Tier B evidence run (decision 6)
- [ ] Go or no-go for the port

### Phase 1: the port

On branch `starsim-port`, uncommitted. Tests: `tests/test_v46_starsim.py` (3 tests, about 15 s) runs a Starsim model through the clean-room repro and coupling probe, the bolt-on check and the seal.

- [x] **Dependencies.** `starsim>=4.0.3,<5` in `requirements.txt` (CI installs from it, and already runs Python 3.12); `cloud/dmb_vm_entrypoint.py` `ensure_python_deps`; `v3/cli.py` preflight (Starsim, and Python 3.12). PyPI has prebuilt wheels for Linux x86_64 and aarch64 (`cp312-abi3`, glibc 2.28+), so VMs don't compile. Not checked: Coiled package sync and the DMB task images.
- [x] **The agent's environment.** The prompts tell the agent to run `python -m starsim ai show` first, which prints the guide for the installed version, and `starsim help <name>` for a name's docs; nothing to install. The guide's "ask the user" is overridden: the agent decides and records the choice in the physics memo.
- [x] **Prompts** (`v3/prompts/templates.py`): Stage 2a's engine rule (Starsim, declared where possible, own code only for forms Starsim can't express, with the reason in the memo); conservation; step-halving per solver; speed (build once and `restart()`, `ss.jit` where JAX is installed); likelihoods of a Starsim model; data by place that Starsim downloads goes in `data_collected/`; Stage 2a repair and 2a.5 backtrack; Stage 2b (no new diseases, transitions or modules; arms from the frozen sim); the math auditor (`sim.describe()`); the cloud addendum; the Stage 1.5 memo and its critic; the consortium charter. Box's loop takes the Stage 2a text whole. `_FIT_AMPLITUDE_DIRECTIVE` (`v3/orchestrator.py`). Cowork plugin: `commands/calibrate.md`, `agents/math-code-auditor.md`; the other plugin files named before have no engine guidance to change.
- [x] **Calibration.** `v3.lib.calib`'s samplers stay (decision 4). Their `loglik_fn` restarts the built sim and scores it: `ss.fitting.loglik(sim, likelihood=...)` for a deterministic sim, `ss.fitting.ParticleFilter(sim, likelihood=...)(n_particles=..., rand_seed=...)` for a stochastic compartmental one (checked: about 0.05 s for 200 particles on a 140-day SIR, highest at the true β). `run_smc_likelihood` stays for own code.
- [x] **Verifier:**
  - [x] Clean-room repro and coupling probe: no change needed. A Starsim model reproduces in the clean room (network blocked, `spawn`, empty HOME), and the host's zero-uptake probe runs against a Starsim `simulate()`; Starsim is imported before the probe's 15 s alarm starts, since the alarm covers only the `simulate()` calls. The Numba cache needs no setting: Starsim uses its compiled backend, and Numba falls back to a user cache under the clean room's HOME.
  - [x] Post-freeze bolt-ons (`v3/_verifier/repro.py`): a Stage 2b driver that builds a Starsim disease (built-in or declared), network, demography or state, declares a transition (`A >> B @ rate`), or subclasses a Starsim module fails; a new `ss.Sim()` warns; delivering an arm with `ss.vaccinate()` passes. A file importing Starsim counts as an engine module, even with no functions.
  - [x] Unbilled stock: kept as it is. Its AST rules look for hand-written derivatives, so they pass silently on Starsim code, but the host's zero-uptake probe in the clean room covers a Starsim model (checked).
  - [x] Step-halving: no verifier change; `check_step_halving_convergence` already takes `adaptive`, `structural` and Monte Carlo errors. The prompt says how for each solver: the default `ode` picks substeps from the rates (pass `adaptive`); for `binomial` or fixed ODE substeps, `eval_fn(dt)` scales `substeps` instead, since halving `dt` doesn't halve the inner step (checked: identical results; Starsim issue 10); for agents, halve `dt` and compare over seeds.
  - [x] Holdout seal (`v3/holdout_seal.py`): the Starsim version is recorded at unlock, read from Starsim's `version.py` (package metadata can be stale: a dev install said 4.0.0rc4 for 4.0.3), and the verifier warns if it changed.
  - [x] Thin-wrapper diagnostic: no change; it is reported only, and gates nothing.
- [x] **Tests**: `tests/test_v46_starsim.py`; the zero-domain-literal tests pass (prompts write `'<place>'`, not a country).
- [x] **Docs**: CLAUDE.md principles 2 and 6, README.md (Python 3.12), `docs/v4_architecture.md`, CHANGELOG.md.
- [x] **A live run on the port** (2026-12-16): the agent built an `ss.Disease` on the ODE solver with `ss.par`s, scored by `ss.fitting.loglik`, ran Stage 2b arms by `sim.restart`, and passed the verifier first time (17 min, $5.56). The Codex critics could not run on this machine (a Codex policy refuses `approval_policy = "never"`), so Stage 5 was skipped. Main's run on the same smoke failed calibration (coupling probe crash) and stopped at $3.63. One run each: no evidence either way. The smoke's old $1–2 estimate was wrong.
- [x] **Branch review** (2026-12-17, three fresh agents): fixed a likelihood recipe that scored the previous run (`restart` without `.run()`), Stage 2b arms built by `sim.new(interventions=...)` (which replaces the frozen sim's interventions), amplitude-collapse advice left in four repair prompts, built-in Starsim diseases and networks missed by the bolt-on check, Starsim 3.x passing the preflight and VM setup, a version reader that could crash the unlock, the Cowork plugin's stale dependency and `reproduce.py` advice, and wording.
- [x] **Tier C smoke with Claude critics** (2026-12-17, 8 pairs, Opus 5.5 critics, $137.86, results in `bench/results/pipeline-smoke/20261217-002502`): verified 7/8 without Starsim and 5/8 with it (Fisher p = 0.57), median cost $8.85 vs $8.38 (p = 0.96), median wall 27 vs 28.5 min (p = 0.51), clean-room repro 28 s vs 16 s (p = 0.008, Holm 0.03). All 8 port engines used Starsim (and 1 of 8 runs without the port did too, unprompted). Port failures: two ran out of the smoke's 30-minute deadline, one wrote its ESS and R-hat gates as booleans. Engines were shorter with Starsim (median 153 vs 241 lines). Agents found Starsim issues 11–12 (`describe()` with a seasonal `par`; `loglik` after `restart()`). Too few runs to show either is better.
- Not done: removing `requirements-agent.txt`. It isn't needed for the port, and `scripts/compute.py` still lists it among the dependency manifests, so it is left for the repo's owner.

#### Decisions followed

Until [decisions.md](decisions.md) is answered, the port follows each recommendation, and each is easy to change:

1. Python floor 3.12: CLAUDE.md, README.md, the preflight and `requirements.txt` say 3.12; the tests still parse the harness as 3.10 syntax.
2. Departs from the recommendation (ask before Phase 1): the port was started on request, on a branch; the owner is to be asked before merging.
3. Starsim by default; own code for forms Starsim can't express, with the reason in the physics memo, checked by the Stage 1.5 critic and the math auditor.
4. The pipeline's samplers only; `sim.fit()` for quick fits and probes.
5–7 apply to Phase 0 and 2, not the port.

### Phase 1b: twice as fast, half the cost

Requested 2026-12-17: Starsim alone gives small gains; the goal is a run at about twice the speed and half the cost. Where the time goes now (Tier C smoke above, 16 runs, mean 27 min and $8.62): the first build and calibration 6.7 min, repair passes after the verifier or critics reject the work 8.5 min, the critics and rechecks about 3.5 min of wall time (7–9 sessions; the Stage 2a.5 and 4a critics already run in parallel, the rechecks and sign-off after them), Stage 2b 3.9 min. In the first stage, 80% of the time is the model writing (about 126k output tokens a run across 39 files) and 20% is code running. The first calibration failed the verifier in 16 of 16 runs, always on its paperwork (sampler ESS, synthetic-recovery ESS, the coupling probe crashing, gates written as booleans), not on the model. The builder (Fable) costs $6.66 a run, 56% of it output tokens; the critics (Opus) $2.37, 63% of it loading the workspace again in each fresh session.

Definition of done: on the smoke with Claude critics, 8 pairs against this branch as it was on 2026-12-17, the median run takes at most 13.5 min and costs at most $4.30, and verifies at least as often; `pytest -q tests/` and the self-tests pass.

- [x] **Floor test** (2026-12-17, 2 runs, Fable, Starsim, no pipeline contract; asked for a calibrated model, a holdout check, the CEA with uncertainty and a one-page answer): 11.5 and 19 min, $1.75 and $2.37, 19k and 29k output tokens, 4–5.5 min of model time. The rest was code running: Starsim's `sim.fit(method='smc')` took 142 s (51,000 runs of an 8 ms sim, 4 workers), and one run reran its whole script three times. Both answers were sound (ICER $16,400 and $9,050/DALY, both outside the threshold, holdout years inside the 95% intervals), within the pipeline runs' spread ($6,600–33,900). So the contract accounts for about 75% of the cost; the time floor is about 5 minutes of model time plus however long the code takes.
- [ ] **Calibration as library code** (`v3/lib/calibrate.py`, in progress): `calibrate.run(sim, likelihood)` fits by Starsim's `sim.fit()` (SMC by default, NUTS where JAX runs the sim) and writes `calibration.json`, `calibration_fit.csv`, the draws (also as `model/frozen_posterior.py`, which the clean room can read), `pivotal_target_checks.json` and a figure; `calibrate.coupling_probe()` is the model's `v3_coupling_probe`. Checked: the verifier's Stage 2a checks and its clean-room probe pass with no hard failures on a small model, and catch a broken zero arm; `tests/test_v46_starsim.py` runs it. The Stage 2a and repair prompts send a Starsim model through it. CLAUDE.md's "the harness never imports Starsim" rule is dropped, at Cliff's request (2026-12-17).
  - [ ] Speed: on the floor model, Starsim's SMC takes 51,000 runs per fit, and the library makes 6 fits (main, 3 folds, 2 recovery), about 8 minutes on 6 workers. Fewer SMC moves cut the runs 2.5–4× but under-mix: a seed control showed the defaults agree across seeds while 5 moves lose 0.2–0.8 in log evidence and move r0's median between 2.4 and 5.2 (Starsim issue 14), so the defaults stay; the saving has to come from fewer or cheaper fits (folds, recovery). Starsim issues 13–15 ask for NUTS with seasonal parameters, cheaper SMC, and the folds, recovery and predictive draws as `Fit` features.
  - [x] **Fast fits for building, and the ridge check** (requested 2026-12-17, after "none of these algorithms are working very well"). On the floor model, 4 cores: L-BFGS-B (Starsim's default `sim.fit()`, JAX gradients) reaches −loglik 54.38 in 4.5 s, Nelder-Mead 54.37 in 14 s, Optuna 55–66 in 4–14 s, against about 10 minutes for SMC or NUTS. The samplers were not failing: the data don't determine r0 (its profile is flat from 1.2 to 6), so the posterior is a long ridge. `calibrate.best(sim)` is the fit in seconds for the build loop, and `run()` records it as `point_fit`. `calibrate.ridge(sim, answer)` profiles each parameter (likelihood alone, priors left out) and computes the decision's answer along the ridge, writing `ridge_check.json`; on the floor model (6 min on 4 workers) the cases averted range from 2,251 to 6,851 along the ridge (6,557 at the best fit), so it says the ridge matters and names r0, imm, fa and fb for priors. The Stage 2a prompt has the agent build with `best()`, run `ridge()` once, and follow its advice before `run()`. Test: `test_best_and_ridge`. Starsim issues 17–18 filed.
  - [x] Priors make sampling converge: the floor model with illustrative priors (r0 ~ N(3, 0.5), immunity ~ N(8, 2) years, both forcing terms ~ N(0, 0.01)), 4 cores. SMC with 2 chains: 204 s, 47,750 runs, ESS 342, R-hat 1.008 (without priors: 261 s, 102,000 runs, ESS 44, R-hat 1.03). NUTS: 433 s, ESS 670, R-hat 1.007, 24 divergent draws (without: 694 s, not converged, ESS 23, R-hat 1.125). The two posteriors agree (r0 median 2.83 against 2.89, 95% intervals 2.1–3.6 and 2.2–3.8). SMC stays the default: faster here, and NUTS's 300 warm-up draws can't be cut short (Starsim issue 17).
  - [ ] Burn-in equilibrium is not checked by the library (the verifier only warns when it is missing)
  - [ ] A live smoke run with the new prompt
- [ ] **Stage 2b as library code** (`v3/lib/scenarios.py`, in progress): `scenarios.run(make_sim, data_dir, arms=, outcomes=, years=, wtp=, costs=, health=, levers=)` runs every arm at the same frozen draws and seeds, draws unit costs and DALY weights from their intervals (paired across arms), and writes `scenarios.csv` (by arm; discounted at the base and sensitivity rates; increments, ICER as a ratio of means, NMB), `sensitivity.json` (paired PSA, both frontiers, budget and price analyses from `v3.lib.cea`, `lever_flow_audit`), the headline numbers for `answer.json`, and tables for `report.md`. `calibrate.regenerate()` rebuilds the fit's rows from the frozen draws (fold draws are now frozen too), scores the unlocked holdout, and leaves pre-unlock files as they are; so `reproduce.py` is two calls. Checked: on a small model, 2 arms × 100 draws take 0.9 s; the verifier's scenario, CEA, sensitivity and lever-flow checks give no hard failures; regenerated rows match the originals to 1e-8; the test covers all three. The Stage 2a and 2b prompts send a Starsim model through it.
  - [ ] Not yet tried in a live run, nor through the full verify with the clean-room `reproduce.py`
- [ ] **Fewer critic sessions:** the critics already run in parallel, so the gain is cost (each fresh session reloads the workspace) and the sequential rechecks and sign-off
- [ ] **Opus as the builder:** an A/B against Fable on the smoke
- [ ] **A leaner pipeline with no loss of quality** (requested 2026-12-17): drop or merge stages that rarely change the result. From the 16 runs: the critics said REVISE in all 14 runs they reviewed, so the Stage 4a repair always ran; the Stage 2a.5 repair was rolled back as "no improvement" in 4 of 14; the first calibration was rejected in 16 of 16. Each removal needs evidence that quality holds (verify rate, critic findings, the published brief).
- [ ] Smoke A/B against the 2026-12-17 baseline

### Phase 1c: backends (issue 541)

The Starsim work above becomes the `starsim` backend; nothing is thrown away. Estimates are of agent time.

- [ ] **The switch** (about an hour): `--engine-backend auto|python|camdl|starsim` in `v3/cli.py`, `V3Config.engine_backend` (default `python`, decision 8), passed to the prompts and recorded in the run's log and `decision_contract.yaml`; the same flag in `cloud/dmb_coiled_sweep.py` and `cloud/dmb_vm_entrypoint.py`. `python` restores main's prompt text exactly (the branch's 48-line prompt diff becomes a `starsim` block); a test compares `python`'s rendered prompts with main's.
- [ ] **Prompts by backend** (about 2 hours): each place that says how to write or check a model (Stage 2a, its repair, Stage 2b, the critics, Stage 1.5) takes one block per backend, inserted by the orchestrator. The block for each backend points at its API sheet: `python -m starsim ai show` for Starsim, `camdl docs` for camdl (both print the installed version's guide, offline), loaded only when that backend is chosen. The critics get the same sheet, so they can check the framework's equations, deliveries and billing.
- [ ] **One-call libraries for every backend** (about 3 hours): split `v3.lib.calibrate` into the fit (by backend) and the writing and checking (shared): `calibrate.write(draws, predict, ...)` writes every Stage 2a file from any posterior and a function that predicts the data; `calibrate.run(sim)` is the Starsim case. Likewise `scenarios.run` takes `run_arm(draw, arm, seed)` from any backend, with `make_sim` as the Starsim case. Then own Python/Numba code and camdl get the same savings, and the benchmark compares engines, not paperwork.
- [ ] **Invariants the libraries don't yet cover** (about 2 hours): the burn-in check (`calib.check_burnin_equilibrium`), the `posterior_diagnostics.json` sidecar (`calib.write_posterior_diagnostics`), step halving by `sim.check_dt()` (4.0.4), SMC with `chains=2` so ESS and R-hat are real (4.0.4 no longer calls distinct draws ESS), and the fits of `v3.lib.calib` (`tempered_smc_amis`, `waste_free_smc_mcmc`, `surrogate_smc_calib`, persistent pools) as an alternative to `sim.fit()` (decision 4). The folds and recovery move to `fit.cross_validate()` and `fit.check_recovery()`, deleting the library's own versions.
- [ ] **camdl backend** (about a day): install the current release (the machine has 0.1.0 of 2026-11-17; the repo is at 0.2.0) and its Python package `pycamdl`; a reference model per kind A–C, fitted by camdl's own inference (IF2, PMMH) and by `v3.lib.calib` through `pycamdl`; `v3_coupling_probe`, `reproduce.py` and the libraries' adapters; check that the clean room finds the `camdl` binary (decision 9).
- [ ] **Environment** (about an hour): `requirements-engines.txt` pinning `starsim==4.0.4` and `pycamdl`; the camdl binary in the cloud VM's setup; the preflight check names what's missing for the chosen backend; `requirements.txt` back to no engine (Starsim moves to the engines file, since `python` needs neither).
- [ ] **Tests and docs**: per backend, a small model through the full verify (clean-room `reproduce.py` included) and each invariant of done item 10; the suite and self-tests; `scripts/smoke_v3.py` per backend; CLAUDE.md principle 2 rewritten for three backends (it now says "Models in Starsim"), README, `docs/v4_architecture.md`, CHANGELOG.
- [ ] **A smoke run per backend** before the benchmark: each completes and verifies.

### Phase 1d: the lean harness (proposal, decision 12)

Cliff's concern (2026-12-17): the repo and issue 541 are organized in a way that's already inefficient and stacked against Starsim's strengths. [proposal.md](proposal.md) proposes that the agent write only the model (`model/model.py`) and the reasoning, and the harness do the rest from the model object, for a pipeline 2–4× faster end to end (more where calibration compute also drops), and that the 541 benchmark score against known truth and add this harness as an arm.

- [ ] `model/model.py` contract; the harness's generic `reproduce.py`, coupling probe and `model_spec.yaml` from `describe()`
- [ ] A lean mode in the orchestrator, with its prompts
- [ ] One critic for the model and fit, one for the policy and report
- [ ] Smoke A/B, 8 pairs against the 2026-12-17 baseline
- [ ] If it holds: the lean harness as an arm of the 541 benchmark, and known-truth tasks among its tasks

### Phase 2: evidence from the whole pipeline

The issue's benchmark is Tier C with three arms; Tiers A and B (`bench/`) add camdl as a third arm where it can express the model. Same model (Fable), budget and pipeline version in every arm, on Coiled under `cloud/budget.py`'s caps, with teardown checked.

- [ ] Tiers A and B with a camdl arm (engine speed and accuracy, calibration speed and recovery, agents writing models): Tier A's six models in camdl where they fit its forms
- [ ] Tier C smoke: 10 runs per backend; each should complete and verify at least as often as `python`
- [ ] Tier C studies (decisions 6 and 10): kinds A–D × 1–2 tasks × 3 backends, 2+ replicates on stochastic tasks, from `disease-model-benchmark` via `cloud/dmb_coiled_sweep.py --engine-backend`
- [ ] Metrics per arm and kind, as the issue lists: first-pass `verify_ok`, repair rounds at 2a.5, 3 and 4a, the rates of conservation, lever-flow, burn-in, step-halving and coupling failures; calibration wall time, runs per second, ESS, R-hat, recovery error and 95% coverage on synthetic tasks; the frozen benchmark rubric (`quality`, `quality_gated`, `quality_living`), the stress suite's pass rate, `fell_for_bare_trap`, and model and VM cost per completed run
- [ ] The decision table (backend × kind: better, same or worse on each metric), which sets `auto` (decision 11), and the report for the manuscript, with what was fixed in Starsim or camdl along the way

### Phase 3: merge

- [ ] Merge the backends (the branch, with `python` the default), once the owner of this repo agrees (decision 2)
- [ ] Set `auto`'s rules and, if the evidence supports it, the default backend (decision 8)

## Deferred

- A stochastic calibration task in Tier A (a chain binomial fitted by particle filter both ways): worth adding before the evidence run if decision 4 keeps `run_smc_likelihood`; about a day.
- `ss.jit` for the stratified models in Tier A's batch (`agevax`, `metapop`), whose outputs by group need a results function: worth it once `ss.jit` handles fitted starting values.
- Filling `model_spec.yaml` from `sim.describe()` automatically: a simplification for after the switch.
