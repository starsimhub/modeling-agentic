"""Tier A, part 2: calibration on synthetic data with known truth (simulation-based calibration, in brief).

For each of K datasets, draw true values from the prior, simulate weekly reported cases with Poisson noise, and fit:

- `own_amis`:      the own-code engine, sampled by the pipeline's `v3.lib.calib.tempered_smc_amis`
- `starsim_amis`:  the Starsim engine, sampled by the same sampler (isolates the engine)
- `starsim_fit`:   Starsim's own `sim.fit(method='smc')` (the whole Starsim workflow)

Measured per arm: coverage of the 50% and 95% intervals over the K datasets (a calibrated method covers about 50% and 95%),
error of the posterior median, runs of the model, and wall time.

Usage: python -m bench.calib [--k 50] [--arms ...] [--quick]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from bench.common import ROOT, load

N = 100_000          # People, to turn fractions into counts
WEEKS = 20           # Weekly data over the first 20 weeks
PRIORS = dict(beta=(0.15, 0.6), gamma=(0.05, 0.2), I0=(1e-4, 1e-2))  # Uniform
ARMS = ['own_amis', 'starsim_amis', 'starsim_fit']


def weekly_cases(S):
    """Weekly new infections (counts) from S in fractions, for each run: runs × WEEKS."""
    S = np.atleast_2d(S)
    cum = (1 - S[:, :7*WEEKS + 1:7])*N
    return np.diff(cum, axis=1)


def poisson_loglik(lam, y):
    from scipy.special import gammaln
    lam = np.maximum(lam, 1e-9)
    return np.sum(y*np.log(lam) - lam - gammaln(y + 1), axis=-1)


def fit_amis(impl, data, seed, quick):
    from v3.lib.calib import PriorSpec, tempered_smc_amis
    model = load('sir', impl).Model()
    n_runs = [0]
    def loglik(params):
        pars_list = [dict(beta=b, gamma=g, I0=i) for b, g, i in zip(params['beta'], params['gamma'], params['I0'])]
        n_runs[0] += len(pars_list)
        return poisson_loglik(weekly_cases(model.batch(pars_list)['S']), data)
    priors = [PriorSpec(name=k, dist='uniform', a=lo, b=hi) for k, (lo, hi) in PRIORS.items()]
    kw = dict(n_particles=64, n_init=300, n_batch=200, n_post=200, ess_target=150) if quick else {}
    res = tempered_smc_amis(loglik, priors, seed=seed, **kw)
    draws = res['posterior_draws']
    return dict(draws={k: np.asarray(draws[k]) for k in PRIORS}, n_runs=n_runs[0],
                diagnostics=dict(ess=res['ess'], rhat_max=res['rhat_max'], degenerate=res['degenerate']))


def fit_starsim(data, seed, quick):
    import pandas as pd
    import starsim as ss
    S, I, R = ss.states('S I R')
    beta = ss.par(ss.perday(0.3), bounds=list(PRIORS['beta']))
    gamma = ss.par(ss.perday(0.1), bounds=list(PRIORS['gamma']))
    I0 = ss.par(1e-3, bounds=list(PRIORS['I0']))
    sir = ss.Disease(infection=S >> I @ beta*I, recovery=I >> R @ gamma, init=dict(I=I0), name='sir')
    df = pd.DataFrame({'t': np.arange(WEEKS)*7, 'sir.infection': data})
    sim = ss.Sim(sir, total_pop=N, unit='day', dt=ss.days(1), stop=ss.days(200), solver='ode', data=df, verbose=0)
    kw = dict(samples=200) if quick else {}
    fit = sim.fit(method='smc', likelihood=ss.poisson(), rand_seed=seed, verbose=False, workers=1, **kw)
    samples = fit.samples
    draws = {k: np.asarray(samples[k]) for k in PRIORS}
    return dict(draws=draws, n_runs=None,  # A posterior fit doesn't report how many runs it took: see bench/FINDINGS.md
                diagnostics=dict(converged=bool(getattr(fit, 'converged', False)), why=str(getattr(fit, 'why', ''))[:300]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, default=50, help='Number of synthetic datasets')
    ap.add_argument('--arms', nargs='*', default=ARMS)
    ap.add_argument('--quick', action='store_true', help='Two datasets and small samplers: checks the suite works, measures nothing')
    args = ap.parse_args()
    k = 2 if args.quick else args.k
    spec = load('sir', 'spec')
    stamp = time.strftime('%Y%m%d-%H%M%S') + ('-quick' if args.quick else '')
    outdir = ROOT / 'results' / 'calib' / stamp
    outdir.mkdir(parents=True)
    rng = np.random.default_rng(12345)
    with open(outdir / 'raw.jsonl', 'w') as raw:
        for rep in range(k):
            truth = {p: float(rng.uniform(*lims)) for p, lims in PRIORS.items()}
            S = spec.reference(truth)['S']  # Data from the exact solution, so no engine is favored
            data = rng.poisson(weekly_cases(S)[0]).astype(float)
            for arm in (args.arms if rep % 2 == 0 else args.arms[::-1]):
                t0 = time.perf_counter()
                try:
                    if arm == 'starsim_fit':
                        res = fit_starsim(data, seed=rep, quick=args.quick)
                    else:
                        res = fit_amis('own' if arm == 'own_amis' else 'with_starsim', data, seed=rep, quick=args.quick)
                    rec = dict(rep=rep, arm=arm, truth=truth, wall=time.perf_counter() - t0, n_runs=res['n_runs'], diagnostics=res['diagnostics'])
                    for p, d in res['draws'].items():
                        q = np.quantile(d, [0.025, 0.25, 0.5, 0.75, 0.975])
                        rec[p] = dict(q=q.tolist(), in50=bool(q[1] <= truth[p] <= q[3]), in95=bool(q[0] <= truth[p] <= q[4]),
                                      rel_error=float(abs(q[2] - truth[p])/truth[p]))
                except Exception as e:
                    rec = dict(rep=rep, arm=arm, truth=truth, error=f'{type(e).__name__}: {e}'[:2000])
                raw.write(json.dumps(rec, default=float) + '\n')
                raw.flush()
                print(f"dataset {rep} {arm:13s} {'ERROR ' + rec['error'][:200] if 'error' in rec else 'ok'} ({time.perf_counter() - t0:.0f} s)", flush=True)
    summarize(outdir)


def summarize(outdir):
    recs = [json.loads(line) for line in (Path(outdir) / 'raw.jsonl').read_text().splitlines()]
    lines = ['| Arm | Datasets | 50% coverage | 95% coverage | Median error of the median | Runs (median) | Wall (median) |', '|---|---|---|---|---|---|---|']
    for arm in ARMS:
        rs = [r for r in recs if r['arm'] == arm and 'error' not in r]
        if not rs:
            continue
        c50 = np.mean([r[p]['in50'] for r in rs for p in PRIORS])
        c95 = np.mean([r[p]['in95'] for r in rs for p in PRIORS])
        err = np.median([r[p]['rel_error'] for r in rs for p in PRIORS])
        lines.append(f"| {arm} | {len(rs)} | {c50:.2f} | {c95:.2f} | {err:.3f} | {np.median([r['n_runs'] for r in rs]) if all(r['n_runs'] is not None for r in rs) else float('nan'):.0f} | {np.median([r['wall'] for r in rs]):.1f} s |")
    errs = [r for r in recs if 'error' in r]
    text = '# Calibration recovery\n\n' + '\n'.join(lines) + '\n' + (f'\n{len(errs)} fits failed; see raw.jsonl.\n' if errs else '')
    (Path(outdir) / 'report.md').write_text(text)
    print(text)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
