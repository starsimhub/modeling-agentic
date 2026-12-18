# Benchmark: Starsim v4 vs the pipeline's own model code

A suite for comparing the two ways the pipeline's agent can build a model, on correctness and speed. What is compared, the thresholds and the tests are fixed in [PROTOCOL.md](PROTOCOL.md); what building it showed so far is in [FINDINGS.md](FINDINGS.md); the port it supports is planned in [docs/starsim/plan.md](../docs/starsim/plan.md).

Run everything from the repo root, in an environment with Starsim v4 (Python 3.12+). Results go to `bench/results/` (ignored by git).

| Tier | What | Command | Cost |
|---|---|---|---|
| A | Six models written both ways: accuracy, work and precision, speed, lines | `python -m bench.engine`, then `python -m bench.report` | CPU |
| A | Calibration on synthetic data, three ways | `python -m bench.calib --k 50` | CPU |
| B | Fresh agents write each model, told to write their own code or to use Starsim | `python -m bench.authoring.run --reps 10`, then `python -m bench.authoring.grade <folder>` and `python -m bench.stats authoring <folder>` | Up to $600 |
| C | The whole pipeline, smoke runs on two trees | `python -m bench.pipeline.smoke_ab --tree own=<main> --tree starsim=<port> --reps 10`, then `python -m bench.stats smoke <folder>` | $80–200 (about $4–10 each, 15–25 minutes) |
| C | The whole pipeline on the post-cutoff studies | `cloud/dmb_coiled_sweep.py launch --tree <checkout>` per tree (see PROTOCOL.md) | $2,200–6,100 |

`--quick` on the Tier A commands checks that the suite works in about a minute each, and measures nothing. `python -m bench.authoring.run --dry-run` writes the Tier B prompts without running any agent.

## Layout

- `models/<name>/spec.py`: the model in words (`BRIEF`, which is also Tier B's task), its parameters, outputs and exact reference
- `models/<name>/own.py` and `models/<name>/with_starsim.py`: the two implementations, with the same interface (`Model(res)`, `.run(pars, seed)`, `.batch(pars_list, seeds)`)
- `models/starsim_base.py`: what the Starsim side shares (build once, restart, batch by `ss.jit` where it can)
- `engine.py`, `report.py`, `calib.py`: Tier A
- `authoring/`: Tier B (the task template, the two arms' instructions, the runner and grader)
- `pipeline/`: Tier C's smoke stage
- `stats.py`: the tests for Tiers B and C

## Adding a model

Write the three files in `models/<name>/` and add the name to `MODELS` in `common.py`. The brief should say everything needed to write the model, since Tier B's agents see only it; the reference should be exact (an analytic result, or an ODE solved to rtol 1e-12), not another implementation.

## Machine use

Tier A runs one process at a time, with one thread. Tier B runs 2 attempts at once by default (`--parallel`), each with up to 2 threads. Check `/proc/loadavg` first and keep to half the cores.
