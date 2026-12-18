"""Tier B: fresh agents write each benchmark model from its brief, told either to write their own code or to use Starsim.

Each attempt runs `claude --print` in an empty folder outside the repo (so the reference implementations can't be read),
with web tools off for both arms, a dollar cap, and a time limit; the folder, transcript and cost are kept.
Grade with `python -m bench.authoring.grade <results folder>`.

Usage (from the repo root):
    python -m bench.authoring.run --reps 10                       # Every task, both arms (costs money: see PROTOCOL.md)
    python -m bench.authoring.run --tasks sir --reps 1 --dry-run  # Write the prompts only, run nothing
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from bench.common import ROOT, MODELS, load

HERE = Path(__file__).resolve().parent
ARMS = ['own', 'starsim']


def prompt(task, arm):
    spec = load(task, 'spec')
    k = list(spec.VARY)[0]
    return (HERE / 'task.md').read_text().format(
        brief=spec.BRIEF, pars=spec.PARS, T=spec.T, outputs=spec.OUTPUTS,
        example={k: spec.VARY[k][1]}, arm=(HERE / 'arms' / f'{arm}.md').read_text())


def attempt(task, arm, rep, outdir, args):
    dest = outdir / arm / task / f'rep{rep}'
    dest.mkdir(parents=True, exist_ok=True)
    text = prompt(task, arm)
    (dest / 'PROMPT.md').write_text(text)
    if args.dry_run:
        return dict(task=task, arm=arm, rep=rep, dry_run=True)
    work = Path(tempfile.mkdtemp(prefix=f'bench-{arm}-{task}-', dir=args.workdir))
    (work / 'PROMPT.md').write_text(text)
    cmd = ['claude', '--print', '--verbose', '--output-format=stream-json', '--permission-mode=bypassPermissions',
           f'--model={args.model}', f'--max-budget-usd={args.budget:.2f}', '--disallowedTools=WebSearch,WebFetch']
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'NUMBA_NUM_THREADS': '2', 'STARSIM_THREADS': '1',
           'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1'}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, input='Read PROMPT.md in this folder and do the task it describes.', cwd=work, env=env,
                              capture_output=True, text=True, timeout=args.timeout)
        status, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        status, stdout, stderr = 'timeout', (e.stdout or b'').decode() if isinstance(e.stdout, bytes) else (e.stdout or ''), ''
    wall = time.perf_counter() - t0
    (dest / 'transcript.jsonl').write_text(stdout)
    if stderr:
        (dest / 'stderr.txt').write_text(stderr[-20000:])
    for f in work.glob('*.py'):
        shutil.copy2(f, dest / f.name)
    shutil.rmtree(work, ignore_errors=True)
    result = next((json.loads(line) for line in reversed(stdout.splitlines()) if line.startswith('{') and '"type":"result"' in line.replace(' ', '')), {})
    rec = dict(task=task, arm=arm, rep=rep, status=status, wall=wall, cost_usd=result.get('total_cost_usd'),
               turns=result.get('num_turns'), model=args.model, has_model=(dest / 'model.py').exists(),
               read_answers='bench/models' in stdout)  # Contamination check: did it find the reference implementations?
    (dest / 'attempt.json').write_text(json.dumps(rec, indent=2))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tasks', nargs='*', default=MODELS)
    ap.add_argument('--arms', nargs='*', default=ARMS)
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--model', default='claude-opus-5-5', help='The same model for both arms')
    ap.add_argument('--budget', type=float, default=5.0, help='Dollar cap per attempt')
    ap.add_argument('--timeout', type=int, default=3600, help='Seconds per attempt')
    ap.add_argument('--parallel', type=int, default=2, help='Attempts at once (each uses up to 2 threads)')
    ap.add_argument('--workdir', default=None, help='Where the empty folders go (default: the system temp folder, outside the repo)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    outdir = ROOT / 'results' / 'authoring' / (time.strftime('%Y%m%d-%H%M%S') + ('-dry' if args.dry_run else ''))
    outdir.mkdir(parents=True)
    (outdir / 'args.json').write_text(json.dumps(vars(args), indent=2))
    jobs = [(t, a, r) for r in range(args.reps) for t in args.tasks for a in (args.arms if r % 2 == 0 else args.arms[::-1])]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex, open(outdir / 'attempts.jsonl', 'w') as log:
        for rec in ex.map(lambda j: attempt(*j, outdir, args), jobs):
            log.write(json.dumps(rec) + '\n')
            log.flush()
            done = 'dry run' if args.dry_run else f"{rec['status']}, {rec['wall']:.0f} s, ${rec['cost_usd']}"
            print(f"{rec['arm']:8s} {rec['task']:10s} rep {rec['rep']}: {done}", flush=True)
    print(f'Results: {outdir}')


if __name__ == '__main__':
    main()
