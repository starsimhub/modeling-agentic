# Decisions for the engine backends (Starsim, camdl)

For [plan.md](plan.md). Each has a recommendation; write the answer in its `[CK: ]` slot.

## 1. The Python floor

Starsim v4 needs Python 3.12 or later; this repo's CLAUDE.md requires code under `v3/`, `cloud/` and `scripts/` to work on 3.10–3.14. The agent's model runs in the harness's own interpreter (the clean room uses `sys.executable`), so Starsim has to be importable there.

- **Raise the floor to 3.12.** Python 3.10 reached end of life in October 2026, and 3.11 does in October 2027. The cost is one line in CLAUDE.md and the CI matrix, and any user still on 3.10 or 3.11 has to upgrade.
- **Keep 3.10 for the harness, and need 3.12 only for running models.** The harness would then call a second interpreter for every model run: more code, and two environments to keep in step.

Recommendation: raise the floor to 3.12.

[CK: ]

## 2. Agreement from the repo's owner

The pipeline's author wrote almost all of v3 and v4, and CLAUDE.md principle 2 ("The modeling scientist writes clean, vectorized native Python directly") is the rule this port reverses.

- **Ask before the port**, with the Tier A and Tier B results as the case: no work is wasted if the answer is no.
- **Port on a branch first**, and ask with the Tier C results too: a fuller case, but a week or two of work that may not be merged.

Recommendation: share the plan now and the Phase 0 results when they're in, before Phase 1.

Update (2026-12-17): the owner's issue 541 asks for the engines as an opt-in choice, with own Python/Numba the default and a 3-arm benchmark to decide the rest. The plan now follows that, so the branch can merge without reversing principle 2 for anyone who doesn't choose a backend. Recommendation: share the branch with the owner as the issue's first part (the `starsim` backend), and the Tier A results as they come.

[CK: ]

## 3. What may still be own code

Some model forms have no Starsim form, and Starsim has decided not to add some of them: infectiousness that depends on time since infection (a renewal or generation-interval model) under the compartmental solvers, and stochastic differential equations (LF's `deferred.md`, "Won't do"). Some studies need a purely statistical model with no simulation.

- **Starsim only, with code modules** (`ss.Module` with a `step()` in Python) for anything that can't be declared. Simple to state and to check, but a renewal model as an agent-based module is far slower than ten lines of NumPy.
- **Starsim by default; own code allowed for forms Starsim can't express, with the reason written in the physics memo**, and checked by the Stage 1.5 critic. This matches the earlier choice to keep the renewal engine in NumPy "just for things that make sense, not a goal unto itself".
- **Either, by the agent's choice.** Cheapest, but then the benchmark's results don't decide anything.

Recommendation: the second.

[CK: ]

## 4. Which sampler fits a Starsim model

The verifier reads its diagnostics (R-hat, ESS, Pareto k, the posterior sidecar) from `v3.lib.calib`'s samplers, which take any log-likelihood over a dict of parameter arrays, so they work with a Starsim model unchanged (`bench/calib.py` does exactly this). Starsim's own `sim.fit()` has more methods (NUTS with gradients for ODEs, particle MCMC, IF2, ABC-SMC) and needs no likelihood code, but reports its diagnostics in another form.

- **The pipeline's samplers only.** Nothing in the verifier changes; the agent writes the likelihood, as now.
- **Either**, with the verifier reading `fit.table` (R-hat, ESS) and `fit.diagnostics` too. More capable, about a day of verifier work, and the calibration benchmark compares them.
- **Starsim's only.** Least code in the end, but the biggest change, and the existing samplers' tuning for noisy and cliff-edged likelihoods would be lost.

Recommendation: the pipeline's samplers only for the port; revisit once the calibration benchmark has run.

Update (2026-12-17): Phase 1b's library already fits by `sim.fit()` (at Cliff's request: "why not use starsim's Fit?") and writes the files the verifier reads, so the verifier needed no change; issue 541 asks that `v3.lib.calib`'s samplers keep working too. Recommendation now: both, `sim.fit()` by default in the library, the pipeline's samplers selectable, and the calibration benchmark decides the default.

[CK: ]

## 5. What to do where Starsim is slower

On Tier A's small models, one Starsim run takes 0.5–6 ms against 0.02–0.6 ms for Numba (`bench/FINDINGS.md`). A calibration of 10^5 runs would take minutes longer. Starting a new process costs about 0.3 s more, which the clean-room repro pays once per worker.

- **Fix it in Starsim before the evidence run**: profile `restart()` on a small ODE, fix `ss.jit` with a fitted starting value (so batches use it), and look at why `ss.parallel(sim, pars=)` is only about 20% faster than a loop. Then rerun Tier A. This is the only route to "better in every way".
- **Accept it** where the absolute cost is small (a few minutes per study), and record it.

Recommendation: fix it first; accept what remains only if it is under a few percent of a study's wall time.

[CK: ]

## 6. How much to spend on the evidence

| Run | Cost | What it settles |
|---|---|---|
| Tier B, 10 attempts per task per arm (120) | Up to $600, probably far less | Whether agents get models right more often with Starsim; detects 50% vs 85% reliably, 70% vs 85% only half the time |
| Tier C smoke, 10 per tree (20) | $20–40 | Whether the port works end to end as often as main |
| Tier C studies, 9 post-cutoff tasks × 2 runs × 2 trees (36) | About $2,200–6,100 | Whether the whole pipeline's answers are better |

- **All three**, as in the protocol.
- **Tier B and the smoke stage only**, with the study stage on 3 tasks once (6 runs, about $400–1,000) as a check rather than a test.

Recommendation: all three, but the study stage only after Tier B and the smoke stage favor Starsim.

Update (2026-12-17): issue 541 adds camdl as a third arm and kinds A–D as strata (decision 10 for its cost).

[CK: ]

## 7. Who reviews each side of Tier A

The protocol has each side reviewed, before the evidence run, by someone who wants it to win. The own-code side was written here to the Stage 2a prompt.

- **The pipeline's author reviews the own-code side**, as the author of the prompt; Starsim's lead developer the Starsim side.
- **A fresh agent told to make each side as fast and accurate as it can**, with the result checked against the references. Cheaper and faster, but less convincing to a skeptic.

Recommendation: the pipeline's author, if willing (it also serves decision 2); otherwise the agent.

[CK: ]

## 8. The default backend

Issue 541 asks for own Python/Numba as the default, with Starsim and camdl opt-in. Cliff's aim is a Starsim pipeline that is better in every way.

- **`python` by default until the benchmark says otherwise**, then switch the default or set `auto` from the decision table. Matches the issue; nothing changes for anyone who doesn't ask.
- **`starsim` by default now.** The branch's current state; reverses the owner's principle 2 before the evidence is in.
- **`auto` by default**, choosing by kind of model from the start. Needs rules before there is evidence for them.

Recommendation: `python` by default; `auto` once the decision table exists.

[CK: ]

## 9. Getting camdl into the clean room and the cloud

camdl is a compiled program (OCaml compiler, Rust runtime) with a Python package (`pycamdl`). This machine has `camdl` 0.1.0 (2026-11-17) in `~/.local/bin`; its repo (`~/idm/camdl`) is at 0.2.0. The clean room runs `reproduce.py` in a fresh subprocess with the network blocked, so the binary must already be on its `PATH`.

- **Pin a released binary** (its `install.sh` or a release asset) in the VM setup and require it on `PATH`; the preflight fails clearly if it is missing.
- **Build from source in the VM.** Always current, but a slow and fragile setup step.

Recommendation: pin a released binary (0.2.0 or the latest), and check with camdl's author which release to use.

[CK: ]

## 10. The benchmark's tasks and cost

The issue's matrix is 4 kinds × 1–2 tasks × 3 backends, 2+ replicates on stochastic tasks: about 24–48 full runs. At the 2026-12-17 smoke's cost (about $8.60 and 27 minutes a run, with Fable building and Opus 5.5 critics) that is $200–400 in model cost plus Coiled VMs; at the cost of the earlier study estimate (decision 6, $60–170 a run) it is $1,500–8,000. The tasks live in `disease-model-benchmark`, which this machine doesn't have (`cloud/dmb_coiled_sweep.py` expects it at `~/disease-model-benchmark`), and which isn't public.

- **The full matrix**, once the smoke of each backend passes.
- **Kinds A and D first** (where the issue expects the clearest difference either way), then B and C if they differ.

Recommendation: the full matrix with 1 task per kind and 2 replicates (24 runs), after each backend's smoke passes; I need access to `disease-model-benchmark` and a Coiled budget cap for it.

[CK: ]

## 11. What `auto` picks before the benchmark

`auto` needs a rule. The kind of model is known after Stage 1 (from the decision contract), so Stage 1 can record it and the orchestrator choose.

- **Until the benchmark: `auto` = `python`**, and the decision table sets the rules.
- **A provisional rule now**: kind D (networks, individual heterogeneity) to Starsim, the rest to `python`; the benchmark then confirms or changes it.

Recommendation: the provisional rule, recorded as provisional in the run log, so `auto` is usable and testable now.

[CK: ]

## 12. The lean harness

[proposal.md](proposal.md): the agent writes only the model and the reasoning; the harness calibrates, runs the arms, writes the files and figures, and the verifier checks them in the clean room as now.

- **Build it now, alongside issue 541** (Phase 1d before 1c's camdl work), and A/B it on the smoke: about a day of work and $40 of runs; it answers Cliff's aim (2–10× faster) directly and makes the 541 benchmark fairer.
- **Issue 541 first, then this.** The owner's plan first; the lean harness later as an improvement.
- **Propose it to the owner first**, since it changes who writes what (decision 2).

Recommendation: build it now on the branch and A/B it, and bring the result to the owner with the 541 work, since a measured result is a stronger case than a proposal.

[CK: ]
