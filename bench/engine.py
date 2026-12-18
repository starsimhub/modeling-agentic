"""Tier A: the same models written both ways, measured for correctness and speed.

Usage (from the repo root):
    python -m bench.engine                       # Every model, both sides, at full size
    python -m bench.engine --models sir --quick  # A smoke check: small numbers of runs, one round
    python -m bench.engine --one sir own out.json  # One model and side in this process (used by the runner)

Each (model, side) runs in its own subprocess, with one thread, and the sides are interleaved over `--rounds` rounds.
Results go to bench/results/engine/<timestamp>/: raw.jsonl (one record per model, side and round) and meta.json.
`python -m bench.report` turns them into tables. See bench/PROTOCOL.md for what is measured and why.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from bench.common import ROOT, MODELS, IMPLS, load, ode_error, zscore, pzscore, summarize_times, count_lines

RESOLUTIONS = [1, 2, 4, 8, 16]  # Substeps per day for the work-precision sweep
ONE_THREAD = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1',
                  STARSIM_THREADS='1', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1',
                  JAX_PLATFORMS='cpu')


def varied_pars(spec, n, seed=0):
    """n parameter sets drawn uniformly over the spec's ranges."""
    rng = np.random.default_rng(seed)
    return [{k: float(rng.uniform(*lims)) for k, lims in spec.VARY.items()} for _ in range(n)]


def conservation(spec, out):
    """Largest departure of the total over states from the population (fractions: 1; counts: N)."""
    states = [k for k in spec.OUTPUTS if '_' not in k]
    total = sum(np.asarray(out[k], dtype=float) for k in states)
    target = getattr(spec, 'N', 1.0)
    return float(np.max(np.abs(total - target))/target)


def correctness(spec, Model, res, n_seeds):
    """Error against the reference, at one resolution (None: the side's own default)."""
    t0 = time.perf_counter()
    model = Model(res)
    if spec.KIND == 'ode':
        rec = dict(res=res)
        for label, pars in [('default', {}), *[(f'varied{i}', p) for i, p in enumerate(varied_pars(spec, 3, seed=1))]]:
            out = model.run(pars)
            err, by_output = ode_error(out, spec.reference(pars), spec.OUTPUTS)
            rec[label] = dict(pars=pars, max_rel_error=err, by_output=by_output, conservation=conservation(spec, out))
        rec['max_rel_error'] = max(v['max_rel_error'] for k, v in rec.items() if isinstance(v, dict))
    else:
        out = model.batch([{}]*n_seeds, seeds=list(range(n_seeds)))
        s, ref = spec.stats(out), spec.reference()
        fm = s['final_major']
        rec = dict(res=res, n_seeds=n_seeds, p_minor=float(s['minor'].mean()), p_minor_ref=ref['p_minor'],
                   p_minor_z=pzscore(int(s['minor'].sum()), n_seeds, ref['p_minor']) if 0 < ref['p_minor'] < 1 else None,
                   final_major=float(fm.mean()) if len(fm) else None, final_major_ref=ref['final_major'],
                   final_major_bias=float(fm.mean() - ref['final_major']) if len(fm) else None,
                   final_major_se=float(fm.std(ddof=1)/np.sqrt(len(fm))) if len(fm) > 1 else None,
                   final_major_z=zscore(fm, ref['final_major']) if len(fm) > 1 else None,
                   conservation=conservation(spec, {k: v[0] for k, v in out.items()}))
    rec['seconds'] = time.perf_counter() - t0
    return rec


def speed(spec, Model, n_runs, n_batch, n_builds):
    """Build, one run with varied inputs, and a batch, each timed apart (wall and CPU)."""
    rec = {}
    builds = []
    for _ in range(n_builds):
        t0 = time.perf_counter()
        model = Model()
        builds.append(time.perf_counter() - t0)
    rec['build'] = summarize_times(builds)
    pars = varied_pars(spec, n_runs, seed=2)
    walls, cpus = [], []
    for i, p in enumerate(pars):
        w0, c0 = time.perf_counter(), time.process_time()
        model.run(p, seed=i)
        walls.append(time.perf_counter() - w0)
        cpus.append(time.process_time() - c0)
    rec['run'] = summarize_times(walls)
    rec['run_cpu'] = summarize_times(cpus)
    pars = varied_pars(spec, n_batch, seed=3)
    model.batch(pars[:2], seeds=[0, 1])  # Anything a batch builds once (e.g. compiling) is timed as `batch_setup`
    rec['batch_path'] = getattr(model, 'batch_path', 'own')
    rec['batch_error'] = getattr(model, 'batch_error', None)
    w0, c0 = time.perf_counter(), time.process_time()
    model.batch(pars, seeds=list(range(n_batch)))
    rec['batch'] = dict(n=n_batch, wall=time.perf_counter() - w0, cpu=time.process_time() - c0)
    return rec


def cold_start(model, impl, reps):
    """Seconds for a new process to import, build and run once (what a clean-room reproduce.py pays)."""
    code = f'from bench.common import load; M = load({model!r}, {impl!r}).Model(); M.run()'
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, '-c', code], cwd=ROOT.parent, check=True, env={**os.environ, **ONE_THREAD}, capture_output=True)
        times.append(time.perf_counter() - t0)
    return summarize_times(times)


def run_one(model, impl, quick=False):
    spec = load(model, 'spec')
    Model = load(model, impl).Model
    q = quick
    rec = dict(model=model, impl=impl, kind=spec.KIND)
    n_seeds = 50 if q else spec.N_SEEDS if spec.KIND != 'ode' else 0
    rec['correct_default'] = correctness(spec, Model, None, n_seeds)
    rec['work_precision'] = [correctness(spec, Model, r, n_seeds) for r in (RESOLUTIONS[:2] if q else RESOLUTIONS)]
    if spec.KIND == 'ode':
        rec['speed'] = speed(spec, Model, n_runs=10 if q else 100, n_batch=20 if q else 1000, n_builds=2 if q else 10)
    else:
        rec['speed'] = speed(spec, Model, n_runs=5 if q else 50, n_batch=10 if q else 200, n_builds=2 if q else 5)
    rec['cold_start'] = cold_start(model, impl, 1 if q else 3)
    path = ROOT / 'models' / model / f'{impl}.py'
    rec['lines'] = count_lines(path)
    return rec


def meta():
    def git(dir_):
        try:
            return subprocess.run(['git', '-C', str(dir_), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        except Exception:
            return None
    import numba, scipy
    out = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), python=sys.version, platform=platform.platform(),
               cpu=platform.processor(), n_cpu=os.cpu_count(), loadavg=os.getloadavg(), repo=git(ROOT.parent),
               numpy=np.__version__, numba=numba.__version__, scipy=scipy.__version__)
    try:
        import starsim as ss
        out.update(starsim=ss.__version__, starsim_file=ss.__file__, starsim_repo=git(Path(ss.__file__).parent))
    except ImportError:
        out['starsim'] = None
    out['lines_starsim_base'] = count_lines(ROOT / 'models' / 'starsim_base.py')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='*', default=MODELS)
    ap.add_argument('--impls', nargs='*', default=IMPLS)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--quick', action='store_true', help='Small numbers of runs, one round: checks the suite works, measures nothing')
    ap.add_argument('--one', nargs=3, metavar=('MODEL', 'IMPL', 'OUT'))
    args = ap.parse_args()

    if args.one:
        model, impl, out = args.one
        rec = run_one(model, impl, quick=os.environ.get('BENCH_QUICK') == '1')
        Path(out).write_text(json.dumps(rec, default=float))
        return

    load_now = os.getloadavg()[0]
    if load_now > (os.cpu_count() or 2)/2:
        print(f'Load is {load_now:.1f} on {os.cpu_count()} cores: timings will be noisy; consider waiting', flush=True)
    stamp = time.strftime('%Y%m%d-%H%M%S') + ('-quick' if args.quick else '')
    outdir = ROOT / 'results' / 'engine' / stamp
    outdir.mkdir(parents=True)
    (outdir / 'meta.json').write_text(json.dumps(meta(), indent=2, default=str))
    rounds = 1 if args.quick else args.rounds
    env = {**os.environ, **ONE_THREAD, 'BENCH_QUICK': '1' if args.quick else '0'}
    with open(outdir / 'raw.jsonl', 'w') as raw:
        for rnd in range(rounds):
            for model in args.models:
                for impl in (args.impls if rnd % 2 == 0 else args.impls[::-1]):  # Alternate which side goes first
                    tmp = outdir / f'{model}-{impl}-{rnd}.json'
                    t0 = time.perf_counter()
                    proc = subprocess.run([sys.executable, '-m', 'bench.engine', '--one', model, impl, str(tmp)],
                                          cwd=ROOT.parent, env=env, capture_output=True, text=True)
                    if proc.returncode:
                        rec = dict(model=model, impl=impl, error=proc.stderr[-3000:])
                    else:
                        rec = json.loads(tmp.read_text())
                        tmp.unlink()
                    rec['round'] = rnd
                    raw.write(json.dumps(rec, default=float) + '\n')
                    raw.flush()
                    print(f'round {rnd} {model:10s} {impl:12s} {"ERROR" if "error" in rec else "ok"} ({time.perf_counter() - t0:.0f} s)', flush=True)
    print(f'Results: {outdir}')


if __name__ == '__main__':
    main()
