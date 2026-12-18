"""Turn a Tier A results folder into Markdown tables, with each side's numbers beside the other's.

Usage: python -m bench.report [bench/results/engine/<timestamp>]   (default: the latest)

It reports every metric for every model, with no summary score: the decision rules are in bench/PROTOCOL.md.
Times are the minimum over rounds of each round's median (one thread, interleaved); a ratio is own/Starsim, so above 1 means Starsim is faster.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from bench.common import ROOT, MODELS


def fmt(x, kind='g'):
    if x is None:
        return 'n/a'
    if kind == 'ms':
        return f'{x*1e3:.3g} ms'
    if kind == 's':
        return f'{x:.3g} s'
    if kind == 'e':
        return f'{x:.1e}'
    return f'{x:.3g}'


def main(folder=None):
    folder = Path(folder) if folder else sorted((ROOT / 'results' / 'engine').iterdir())[-1]
    recs = [json.loads(line) for line in (folder / 'raw.jsonl').read_text().splitlines()]
    meta = json.loads((folder / 'meta.json').read_text())
    by = defaultdict(list)
    for r in recs:
        by[(r['model'], r['impl'])].append(r)

    out = [f'# Tier A results: {folder.name}', '',
           f"Starsim {meta.get('starsim')} ({meta.get('starsim_repo', '')[:8]}), repo {str(meta.get('repo'))[:8]}, Python {meta['python'].split()[0]}, "
           f"{meta['n_cpu']} CPUs, load {meta['loadavg'][0]:.1f} at the start. Quick run: numbers check the suite, not the question."
           if 'quick' in folder.name else
           f"Starsim {meta.get('starsim')} ({str(meta.get('starsim_repo', ''))[:8]}), repo {str(meta.get('repo'))[:8]}, Python {meta['python'].split()[0]}, {meta['n_cpu']} CPUs, load {meta['loadavg'][0]:.1f} at the start.", '']
    errors = [r for r in recs if 'error' in r]
    if errors:
        out += ['## Errors', ''] + [f"- {r['model']} / {r['impl']} (round {r['round']}): `{r['error'].strip().splitlines()[-1]}`" for r in errors] + ['']

    def best(model, impl, *path):
        vals = []
        for r in by[(model, impl)]:
            if 'error' in r:
                continue
            v = r
            for p in path:
                v = v.get(p) if isinstance(v, dict) else None
            if v is not None:
                vals.append(v)
        return min(vals) if vals else None

    def first(model, impl):
        return next((r for r in by[(model, impl)] if 'error' not in r), None)

    models = [m for m in MODELS if (m, 'own') in by or (m, 'with_starsim') in by]
    out += ['## Correctness at each side\'s default', '',
            '| Model | Measure | Own code | Starsim |', '|---|---|---|---|']
    for m in models:
        o, s = first(m, 'own'), first(m, 'with_starsim')
        if not (o and s):
            continue
        if o['kind'] == 'ode':
            out.append(f"| {m} | Largest error, relative to each output's peak | {fmt(o['correct_default']['max_rel_error'], 'e')} | {fmt(s['correct_default']['max_rel_error'], 'e')} |")
        else:
            co, cs = o['correct_default'], s['correct_default']
            out.append(f"| {m} | Final size of a major outbreak: bias (z) | {fmt(co['final_major_bias'], 'e')} ({fmt(co['final_major_z'])}) | {fmt(cs['final_major_bias'], 'e')} ({fmt(cs['final_major_z'])}) |")
            if co.get('p_minor_z') is not None:
                out.append(f"| {m} | Chance of a minor outbreak vs {co['p_minor_ref']:.3f} (z) | {co['p_minor']:.3f} ({fmt(co['p_minor_z'])}) | {cs['p_minor']:.3f} ({fmt(cs['p_minor_z'])}) |")
        out.append(f"| {m} | Conservation (largest departure, relative) | {fmt(o['correct_default'].get('conservation', o['correct_default'].get('default', {}).get('conservation')), 'e')} | {fmt(s['correct_default'].get('conservation', s['correct_default'].get('default', {}).get('conservation')), 'e')} |")

    out += ['', '## Work and precision', '', 'Error (ODE) or |z| of the final-size bias (stochastic) against the run time of one run, by substeps per day.', '',
            '| Model | Substeps | Own: error | Starsim: error |', '|---|---|---|---|']
    for m in models:
        o, s = first(m, 'own'), first(m, 'with_starsim')
        if not (o and s):
            continue
        for wo, ws in zip(o['work_precision'], s['work_precision']):
            key = 'max_rel_error' if o['kind'] == 'ode' else 'final_major_z'
            out.append(f"| {m} | {wo['res']} | {fmt(wo.get(key), 'e' if o['kind'] == 'ode' else 'g')} | {fmt(ws.get(key), 'e' if o['kind'] == 'ode' else 'g')} |")

    out += ['', '## Speed', '', '| Model | Measure | Own code | Starsim | Own / Starsim |', '|---|---|---|---|---|']
    for m in models:
        for label, path, kind in [('Build (median)', ('speed', 'build', 'median'), 's'),
                                  ('One run, varied inputs (median)', ('speed', 'run', 'median'), 'ms'),
                                  ('Batch (wall)', ('speed', 'batch', 'wall'), 's'),
                                  ('New process: import, build, run (median)', ('cold_start', 'median'), 's')]:
            vo, vs = best(m, 'own', *path), best(m, 'with_starsim', *path)
            ratio = f'{vo/vs:.2g}' if vo and vs else 'n/a'
            out.append(f'| {m} | {label} | {fmt(vo, kind)} | {fmt(vs, kind)} | {ratio} |')
        s = first(m, 'with_starsim')
        if s:
            n = s['speed']['batch']['n']
            note = f"{n} runs, by `{s['speed']['batch_path']}`" + (f"; ss.jit refused: {s['speed']['batch_error'][:120]}" if s['speed'].get('batch_error') else '')
            out.append(f'| {m} | Batch, how Starsim ran it | | {note} | |')

    out += ['', '## Lines of model code', '', f"Counted as LF's benchmark counts them; the Starsim side's shared base (`models/starsim_base.py`) is {meta['lines_starsim_base']} lines more in all.", '',
            '| Model | Own code | Starsim |', '|---|---|---|']
    for m in models:
        o, s = first(m, 'own'), first(m, 'with_starsim')
        out.append(f"| {m} | {o['lines'] if o else 'n/a'} | {s['lines'] if s else 'n/a'} |")
    text = '\n'.join(out) + '\n'
    (folder / 'report.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:])
