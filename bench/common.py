"""Shared pieces of the engine benchmark: loading models, reference solutions, error measures, timing, and counting lines.

Every benchmark model lives in `bench/models/<name>/` as three files:

- `spec.py`: the model in words (`BRIEF`), its parameters (`PARS`), its outputs, and its reference solution
- `own.py`: the model as the pipeline's agent writes it today (NumPy, SciPy, optional Numba)
- `with_starsim.py`: the same model in Starsim v4

Both implementations define `Model(res=None)`, built once, with:

- `run(pars=None, seed=0)`: one run, returning a dict of 1-D arrays on the daily grid `0..T` (T+1 points)
- `batch(pars_list, seeds)`: many runs, returning a dict of 2-D arrays (runs × T+1); each side uses its own fastest way

`res` is the number of substeps per day (None: the implementation's own default, as a user would run it).
"""
import ast
import importlib
import io
import time
import tokenize
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
MODELS = ['sir', 'seirs', 'agevax', 'metapop', 'seir_stoch', 'hetsus']
IMPLS = ['own', 'with_starsim']


def load(model, part):
    """Import bench/models/<model>/<part>.py (run from the repo root, or with it on the path)."""
    return importlib.import_module(f'bench.models.{model}.{part}')


def merge(defaults, pars):
    """Default parameters overridden by any given."""
    out = dict(defaults)
    out.update(pars or {})
    return out


# %% References

def ode_reference(rhs, y0, T, names, jumps=None):
    """Solve an ODE to near machine precision (DOP853, rtol 1e-12) on the daily grid 0..T.

    `jumps` is a dict {day: fn(y) -> y} of instantaneous changes (e.g. a vaccination campaign), applied at that day.
    """
    days = np.arange(T + 1)
    cuts = sorted(jumps or {})
    edges = [0] + cuts + [T]
    y = np.asarray(y0, dtype=float)
    out = np.zeros((len(y), T + 1))
    out[:, 0] = y
    for a, b in zip(edges[:-1], edges[1:]):
        if a in (jumps or {}):
            y = jumps[a](y.copy())
        if b > a:
            t_eval = days[(days > a) & (days <= b)]
            sol = solve_ivp(rhs, (a, b), y, method='DOP853', rtol=1e-12, atol=1e-14, t_eval=t_eval)
            assert sol.success, sol.message
            out[:, t_eval] = sol.y
            y = sol.y[:, -1]
    return {name: out[i] for i, name in enumerate(names)}


def final_size(R0, eps=0.0, k=None):
    """Final size z of a major outbreak: 1 - z = (1 - eps) * L(R0*z), with L the Laplace transform of susceptibility.

    k=None is homogeneous susceptibility (L(u) = exp(-u)); otherwise gamma-distributed with mean 1 and shape k.
    `eps` is the fraction infected at the start.
    """
    L = (lambda u: np.exp(-u)) if k is None else (lambda u: (1 + u / k) ** (-k))
    return brentq(lambda z: 1 - z - (1 - eps) * L(R0 * z), 1e-9, 1 - 1e-15)


# %% Errors

def ode_error(out, ref, names):
    """Largest error over the outputs and days, relative to the largest value of each output in the reference."""
    errs = {n: float(np.max(np.abs(np.asarray(out[n]) - ref[n])) / max(np.max(np.abs(ref[n])), 1e-300)) for n in names}
    return max(errs.values()), errs


def zscore(values, expected):
    """z of the mean of `values` against an expected value (by the standard error of the mean)."""
    values = np.asarray(values, dtype=float)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return float((values.mean() - expected) / se) if se > 0 else float('nan')


def pzscore(hits, n, expected):
    """z of a proportion against an expected one (binomial standard error at the expected value)."""
    se = np.sqrt(expected * (1 - expected) / n)
    return float((hits / n - expected) / se)


# %% Timing

def timed(fn, *args, **kwargs):
    """Call fn and return (seconds, result)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return time.perf_counter() - t0, out


def summarize_times(times):
    times = np.asarray(times)
    return dict(n=len(times), min=float(times.min()), median=float(np.median(times)), mean=float(times.mean()), max=float(times.max()))


# %% Lines of code

def count_lines(path):
    """Lines of model code, the way LF's benchmark counts them: no blank lines, comments, docstrings or imports; a line over 100 characters counts twice."""
    src = Path(path).read_text()
    tree = ast.parse(src)
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            skip.update(range(node.lineno, node.end_lineno + 1))
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            skip.update(range(body[0].lineno, body[0].end_lineno + 1))
    code_lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            code_lines.update(range(tok.start[0], tok.end[0] + 1))
    lines = src.splitlines()
    return sum(2 if len(lines[i - 1]) > 100 else 1 for i in sorted(code_lines - skip))
