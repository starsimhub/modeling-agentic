"""The pre-registered tests of bench/PROTOCOL.md, for Tier B (agents writing models) and the cheap stage of Tier C (pipeline smoke runs).

Usage:
    python -m bench.stats authoring bench/results/authoring/<timestamp>     # after bench.authoring.grade
    python -m bench.stats smoke bench/results/pipeline-smoke/<timestamp>

Every test is two-sided, with Holm's correction across the metrics of each tier; a result is reported for every metric,
whichever way it goes. Tier A needs no tests (its comparisons are exact or by fixed bands; see bench/report.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def holm(pvals):
    """Holm-adjusted p-values, in the original order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank)*p[i]))
        adj[i] = running
    return adj


def cmh(tables):
    """Cochran–Mantel–Haenszel test over 2×2 tables [[a, b], [c, d]] (rows: arms; columns: pass, fail), with the common odds ratio."""
    num = den = var = 0.0
    or_num = or_den = 0.0
    for t in tables:
        (a, b), (c, d) = t
        n = a + b + c + d
        if n < 2:
            continue
        r1, c1 = a + b, a + c
        num += a
        den += r1*c1/n
        var += r1*(c + d)*c1*(b + d)/(n**2*(n - 1))
        or_num += a*d/n
        or_den += b*c/n
    chi2 = (abs(num - den) - 0.5)**2/var if var > 0 else 0.0
    return dict(chi2=chi2, p=float(stats.chi2.sf(chi2, 1)), common_odds_ratio=(or_num/or_den if or_den > 0 else float('inf')))


def authoring(folder):
    grades = [json.loads(line) for line in (Path(folder) / 'grades.jsonl').read_text().splitlines()]
    grades = [g for g in grades if not g.get('read_answers')]  # Attempts that found the reference implementations are left out (and counted)
    tasks = sorted({g['task'] for g in grades})
    A, B = 'starsim', 'own'
    tables = []
    for t in tasks:
        row = lambda arm: [sum(g['passed'] for g in grades if g['task'] == t and g['arm'] == arm),
                           sum(not g['passed'] for g in grades if g['task'] == t and g['arm'] == arm)]
        tables.append([row(A), row(B)])
    res = {'primary: correct models (CMH over tasks)': cmh(tables)}
    pv, names = [res['primary: correct models (CMH over tasks)']['p']], ['correct']
    for metric, get in [('agent cost (USD)', lambda g: g.get('cost_usd')), ('agent wall time (s)', lambda g: g.get('wall')),
                        ('lines of code', lambda g: g.get('lines')), ('one run (s), passes only', lambda g: g['speed']['run']['median'] if g.get('passed') else None)]:
        xs = [get(g) for g in grades if g['arm'] == A and get(g) is not None]
        ys = [get(g) for g in grades if g['arm'] == B and get(g) is not None]
        if len(xs) > 1 and len(ys) > 1:
            u = stats.mannwhitneyu(xs, ys, alternative='two-sided')
            res[metric] = dict(starsim_median=float(np.median(xs)), own_median=float(np.median(ys)), p=float(u.pvalue))
            pv.append(u.pvalue)
            names.append(metric)
    for name, padj in zip(names, holm(pv)):
        key = next(k for k in res if name in k)
        res[key]['p_holm'] = float(padj)
    res['left_out_as_contaminated'] = sum(1 for line in (Path(folder) / 'grades.jsonl').read_text().splitlines() if json.loads(line).get('read_answers'))
    return res


def smoke(folder):
    runs = [json.loads(line) for line in (Path(folder) / 'runs.jsonl').read_text().splitlines()]
    trees = sorted({r['tree'] for r in runs})
    ok = lambda r: bool(r.get('summary', {}).get('status') == 'completed' and r['summary'].get('verify_ok') is True)
    res = {}
    if len(trees) == 2:
        t1, t2 = trees
        table = [[sum(ok(r) for r in runs if r['tree'] == t), sum(not ok(r) for r in runs if r['tree'] == t)] for t in (t1, t2)]
        res['completed and verified (Fisher)'] = dict(table={t1: table[0], t2: table[1]}, p=float(stats.fisher_exact(table).pvalue))
        pv = [res['completed and verified (Fisher)']['p']]
        for metric, get in [('cost (USD)', lambda r: r.get('summary', {}).get('total_cost_usd')), ('wall (s)', lambda r: r.get('wall')),
                            ('repro (s)', lambda r: r.get('summary', {}).get('repro_seconds'))]:
            xs = [get(r) for r in runs if r['tree'] == t1 and get(r) is not None]
            ys = [get(r) for r in runs if r['tree'] == t2 and get(r) is not None]
            if len(xs) > 1 and len(ys) > 1:
                res[metric] = {f'{t1}_median': float(np.median(xs)), f'{t2}_median': float(np.median(ys)),
                               'p': float(stats.mannwhitneyu(xs, ys, alternative='two-sided').pvalue)}
                pv.append(res[metric]['p'])
        for key, padj in zip(res, holm(pv)):
            res[key]['p_holm'] = float(padj)
    return res


if __name__ == '__main__':
    which, folder = sys.argv[1], sys.argv[2]
    out = authoring(folder) if which == 'authoring' else smoke(folder)
    text = json.dumps(out, indent=2, default=float)
    (Path(folder) / f'stats_{which}.json').write_text(text)
    print(text)
