"""Grade Tier B attempts: the same checks as Tier A, run on each agent's `model.py`, plus a pass or fail by fixed thresholds.

Usage: python -m bench.authoring.grade bench/results/authoring/<timestamp> [--seeds 500]

Writes grade.json beside each attempt, and grades.jsonl and report.md in the results folder.
Each attempt is graded in its own process with a time limit, since an agent's code can hang or crash.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.common import ROOT, load, count_lines

# Pass thresholds, fixed before any attempt is graded (bench/PROTOCOL.md)
ODE_MAX_REL_ERROR = 1e-3   # Largest error relative to each output's peak, at the attempt's own default
STOCH_MAX_BIAS = 0.005     # Absolute bias of the mean final size of a major outbreak (fraction of people)
STOCH_MAX_Z = 4.0          # ... and its z, by the standard error over the seeds
P_MINOR_MAX_Z = 4.0        # z of the chance of a minor outbreak, where it is defined


def grade_one(path, task, n_seeds):
    from bench.engine import correctness, speed
    spec = load(task, 'spec')
    mspec = importlib.util.spec_from_file_location(f'attempt_{task}', path)
    mod = importlib.util.module_from_spec(mspec)
    sys.path.insert(0, str(Path(path).parent))
    mspec.loader.exec_module(mod)
    n = n_seeds if spec.KIND != 'ode' else 0
    rec = dict(correct=correctness(spec, mod.Model, None, n))
    c = rec['correct']
    if spec.KIND == 'ode':
        rec['passed'] = bool(c['max_rel_error'] <= ODE_MAX_REL_ERROR)
    else:
        ok = c['final_major_bias'] is not None and abs(c['final_major_bias']) <= STOCH_MAX_BIAS and abs(c['final_major_z']) <= STOCH_MAX_Z
        if c.get('p_minor_z') is not None:
            ok = ok and abs(c['p_minor_z']) <= P_MINOR_MAX_Z
        rec['passed'] = bool(ok)
    rec['speed'] = speed(spec, mod.Model, n_runs=50, n_batch=200 if spec.KIND == 'ode' else 50, n_builds=3)
    rec['lines'] = count_lines(path)
    rec['uses_starsim'] = 'starsim' in Path(path).read_text()
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--seeds', type=int, default=500)
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--one', nargs=3, metavar=('MODEL_PY', 'TASK', 'OUT'))
    args = ap.parse_args()
    if args.one:
        path, task, out = args.one
        Path(out).write_text(json.dumps(grade_one(path, task, args.seeds), default=float))
        return

    folder = Path(args.folder)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'NUMBA_NUM_THREADS': '1', 'STARSIM_THREADS': '1'}
    grades = []
    for att in sorted(folder.glob('*/*/rep*/attempt.json')):
        a = json.loads(att.read_text())
        model_py = att.parent / 'model.py'
        g = dict(a)
        if not model_py.exists():
            g.update(passed=False, error='no model.py')
        else:
            out = att.parent / 'grade.json'
            try:
                p = subprocess.run([sys.executable, '-m', 'bench.authoring.grade', str(folder), '--seeds', str(args.seeds), '--one', str(model_py), a['task'], str(out)],
                                   cwd=ROOT.parent, env=env, capture_output=True, text=True, timeout=args.timeout)
                if p.returncode:
                    g.update(passed=False, error=p.stderr.strip().splitlines()[-1][:500] if p.stderr.strip() else f'exit {p.returncode}')
                else:
                    g.update(json.loads(out.read_text()))
            except subprocess.TimeoutExpired:
                g.update(passed=False, error=f'grading took over {args.timeout} s')
        grades.append(g)
        print(f"{g['arm']:8s} {g['task']:10s} rep {g['rep']}: {'PASS' if g['passed'] else 'fail'} {g.get('error', '')}", flush=True)
    with open(folder / 'grades.jsonl', 'w') as f:
        for g in grades:
            f.write(json.dumps(g, default=float) + '\n')
    report(folder, grades)


def report(folder, grades):
    by = defaultdict(list)
    for g in grades:
        by[(g['task'], g['arm'])].append(g)
    tasks = sorted({g['task'] for g in grades})
    arms = sorted({g['arm'] for g in grades})
    lines = ['# Tier B: agents writing the models', '', '| Task | Arm | Passed | Ran at all | Contaminated | Cost (median) | Agent time (median) | Lines (median) | One run (median of passes) |', '|---|---|---|---|---|---|---|---|---|']
    for t in tasks:
        for a in arms:
            gs = by[(t, a)]
            if not gs:
                continue
            passed = [g for g in gs if g['passed']]
            ran = [g for g in gs if 'error' not in g]
            med = lambda xs: float(np.median(xs)) if xs else float('nan')
            lines.append(f"| {t} | {a} | {len(passed)}/{len(gs)} | {len(ran)}/{len(gs)} | {sum(bool(g.get('read_answers')) for g in gs)} | "
                         f"${med([g['cost_usd'] for g in gs if g.get('cost_usd') is not None]):.2f} | {med([g['wall'] for g in gs if g.get('wall')])/60:.1f} min | "
                         f"{med([g['lines'] for g in ran if 'lines' in g]):.0f} | {med([g['speed']['run']['median'] for g in passed])*1e3:.3g} ms |")
    tot = {a: (sum(g['passed'] for g in grades if g['arm'] == a), sum(g['arm'] == a for g in grades)) for a in arms}
    lines += ['', 'Overall: ' + ', '.join(f'{a} {p}/{n}' for a, (p, n) in tot.items()) + '. The test of the difference is in bench/PROTOCOL.md (`python -m bench.stats`).']
    text = '\n'.join(lines) + '\n'
    (folder / 'report.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
