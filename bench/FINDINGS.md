# Findings while building the benchmark

What building `bench/` showed about Starsim v4 (written up with repros for Starsim in ssv4's `working/modag-starsim-issues.md`) (4.0.3, the ssv4 checkout at c811ebbd). Each is a candidate fix in Starsim before the evidence run. The numbers are from development runs (`--quick`: one round, few runs, load about 1.3 on 20 cores), so they show the size of things, not evidence.

## Bugs and gaps

1. **`ss.jit` fails when a starting value is a parameter.** `init=dict(I=ss.par(1e-3))` runs under `sim.run()` and `sim.restart(pars=dict(I0=...))`, but `ss.jit(sim)` raises `TracerArrayConversionError` in `check_frac` (`starsim/solvers/engine.py:2076`), although `running_performance.qmd` says starting numbers can be any function of the parameters. Fitting a starting value is common, so the batch path falls back to restarting. Repro:

   ```python
   S, I, R = ss.states('S I R')
   d = ss.Disease(infection=S >> I @ ss.par(ss.perday(.3))*I, recovery=I >> R @ ss.par(ss.perday(.1)), init=dict(I=ss.par(1e-3)), name='sir')
   ss.jit(ss.Sim(d, total_pop=1.0, unit='day', stop=ss.days(50), solver='ode', verbose=0), results=['I'])(beta=[0.2, 0.3])
   ```

2. **A parameter inside `ss.by()` isn't registered.** `init=dict(I=ss.by(patch=[I0, 0, 0]))` with `I0 = ss.par(...)` leaves `I0` unknown to `restart(pars=)`, while `init=dict(I=I0*ss.by(patch=[1, 0, 0]))` works. Both should, or the first should say why not.
3. **An all-or-nothing vaccine's efficacy can't be a parameter.** `ss.vaccinate(efficacy=ss.par(0.9), leaky=False, ...)` is refused ("not par(0.9)"), so it can be neither fitted nor varied in a sweep, while a leaky one can.
4. **A delivery's coverage is named after the variable holding the delivery.** `campaign = ss.vaccinate(coverage=ss.par(0.5), ...)` gives a parameter called `seir.campaign`, not `coverage`; `name='cov'` fixes it. The error message lists the name, but an agent passing `coverage=` will be surprised.
5. **A posterior fit doesn't say how many runs it took** (`sim.fit(method='smc')`), so its cost can't be compared with another sampler's except by wall time.
6. **Results are overwritten in place by `restart()`** (documented, but easy to miss): a loop that collects `r.S.values` without `.copy()` returns the last run's numbers for every run. The first draft of this benchmark did exactly that, and an agent will too. A copy on read, or a warning in `restart()`'s docstring and the agent guide, would prevent it.
7. **A rate that varies in time has an error floor that substeps don't lower.** With seasonal forcing written with `ss.now`, the error falls with substeps up to 4 and then stays at about 6e-6 of the peak (a 1,000-day SIRS), while the same model without seasonality keeps falling at fourth order. In the 10-year `seirs` model, Starsim's default (5e-5) is no more accurate than daily RK4. It matches the deferred item that time variation within a step isn't resolved.

## Speed (development runs)

| Model | One run: own code | One run: Starsim | Build: Starsim | New process: own / Starsim |
|---|---|---|---|---|
| `sir` | 0.03 ms | 0.55 ms | 7 ms | 0.49 / 0.78 s |
| `seirs` | 0.58 ms | 5.6 ms | 22 ms | 0.50 / 0.91 s |
| `agevax` | 0.31 ms | 2.0 ms | 14 ms | 0.51 / 0.82 s |
| `metapop` | 0.32 ms | 0.97 ms | 8 ms | 0.51 / 0.83 s |
| `seir_stoch` | 0.02 ms | 0.90 ms | 9 ms | 0.51 / 0.81 s |
| `hetsus` | 60 ms | 116 ms | 121 ms | 0.64 / 1.25 s |

- Per run, Starsim is 2–40× slower than a Numba kernel. For a calibration of 10^5 runs, 0.5 ms more per run is about a minute, and 5 ms is about 8 minutes.
- `ss.parallel(sim, pars=...)` with 1,000 values was only about 20% faster than a loop of `restart()` (0.54 vs 0.69 s for a 200-day SIR, rerun alone), with or without workers, although the guide says such runs are "taken together, in compiled code".
- In the calibration smoke run, the same sampler took about 0.3 s with the own-code engine and 2.8 s with Starsim's; `sim.fit(method='smc')` took about 25 s.

## Accuracy (development runs)

- **ODEs**: Starsim's default (adaptive RK4 substeps) is 70–130× more accurate than daily RK4 on `sir`, `agevax` and `metapop`, and the same on `seirs` (finding 7). At equal fixed substeps, the two agree to the digits shown, as they should.
- **Stochastic**: the own-code chain binomial at a daily step overestimates the final size of `seir_stoch` by 0.009 (z ≈ 60 over 50 seeds), and the daily agent loop of `hetsus` by 0.023. Starsim's defaults (the chain binomial with 4 substeps; agents with midstep timing) are within noise. With 1 substep, Starsim's chain binomial has the same bias as the own code, as it should. This is the kind of error Tier B is meant to count: easy to make, and invisible without a reference.
