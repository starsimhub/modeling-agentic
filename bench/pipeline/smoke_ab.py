"""Tier C, cheap stage: the live-micro smoke run of the whole pipeline (about $4–10 and 15–25 minutes each), repeated on two trees.

Each tree is a checkout: the current pipeline (e.g. main) and the Starsim port (its branch). Runs alternate between the trees.
Each run's `smoke_summary.json` (status, verifier result, costs, stage times, repro time) is kept, with the model code it wrote.

Usage (from the repo root; costs money: see bench/PROTOCOL.md):
    python -m bench.pipeline.smoke_ab --tree own=/path/to/main-worktree --tree starsim=/path/to/port-worktree --reps 10
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench.common import ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tree', action='append', required=True, help='name=path, twice')
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--builder-model', default=None, help='The same for both trees (default: smoke_v3.py\'s)')
    ap.add_argument('--deadline', type=int, default=1800)
    ap.add_argument('--critic', choices=['codex', 'claude'], default=None, help='The same for both trees (default: smoke_v3.py\'s)')
    ap.add_argument('--critic-model', default=None, help='Also used as the fallback model')
    ap.add_argument('--max-cost', type=float, default=None, help='Stop starting runs once the total spent passes this (USD)')
    args = ap.parse_args()
    trees = dict(t.split('=', 1) for t in args.tree)
    outdir = ROOT / 'results' / 'pipeline-smoke' / time.strftime('%Y%m%d-%H%M%S')
    outdir.mkdir(parents=True)
    for name, path in trees.items():
        commit = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', path, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip())
        (outdir / f'{name}.tree.json').write_text(json.dumps(dict(path=path, commit=commit, dirty=dirty), indent=2))
    spent = 0.0
    with open(outdir / 'runs.jsonl', 'w') as log:
        for rep in range(args.reps):
            if args.max_cost is not None and spent >= args.max_cost:
                print(f'Stopping: ${spent:.2f} spent, cap ${args.max_cost}', flush=True)
                break
            for name in (list(trees) if rep % 2 == 0 else list(trees)[::-1]):
                work = outdir / name / f'rep{rep}'
                cmd = [sys.executable, 'scripts/smoke_v3.py', '--mode', 'live-micro', '--work-dir', str(work), '--keep-workdir',
                       '--deadline', str(args.deadline)]
                if args.builder_model:
                    cmd += ['--builder-model', args.builder_model]
                if args.critic:
                    cmd += ['--critic', args.critic]
                if args.critic_model:
                    cmd += ['--critic-model', args.critic_model, '--critic-fallback-model', args.critic_model]
                t0 = time.perf_counter()
                p = subprocess.run(cmd, cwd=trees[name], capture_output=True, text=True)
                rec = dict(tree=name, rep=rep, exit=p.returncode, wall=time.perf_counter() - t0)
                summaries = list(work.rglob('smoke_summary.json'))
                if summaries:
                    rec['summary'] = json.loads(summaries[0].read_text())
                (work / 'stdout.txt').write_text(p.stdout[-200000:])
                (work / 'stderr.txt').write_text(p.stderr[-50000:])
                for cache in work.rglob('_cache'):
                    shutil.rmtree(cache, ignore_errors=True)
                log.write(json.dumps(rec) + '\n')
                log.flush()
                s = rec.get('summary', {})
                spent += float(s.get('total_cost_usd') or 0)
                print(f"{name:8s} rep {rep}: exit {p.returncode}, status {s.get('status')}, verify_ok {s.get('verify_ok')}, ${s.get('total_cost_usd')}, {rec['wall']/60:.1f} min", flush=True)
    print(f'Results: {outdir}')


if __name__ == '__main__':
    main()
