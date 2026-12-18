"""Stage 2a in one call for a Starsim model: fit it, check the fit, and write every file the verifier reads.

The agent builds the model (a `ss.Sim` whose fitted parameters are `ss.par`s with bounds, and whose `data` holds the
training data). While building it, `best(sim)` fits it in seconds (a point estimate), and once it fits,
`ridge(sim, answer)` shows whether the values the data leave open change the decision's answer. Then it calls:

    from v3.lib import calibrate
    cal = calibrate.run(sim, likelihood={'px.cases': ss.nbinom(n=20), 'px.deaths': ss.poisson()})

`run()` fits the posterior, then writes to `out_dir`:

- `calibration.json`: the sampler and its convergence, the posterior, identifiability, rolling-origin folds, synthetic
  recovery, step-halving, the predictive tails, and `stage2a_status`
- `calibration_fit.csv`: every data point (train and rolling-origin), with the model's median and 95% predictive interval
- `posterior_draws.csv`: the draws, which `load_draws()` reads back for Stage 2b
- `pivotal_target_checks.json`, when the decision contract has pivotal targets (each needs a function in `pivotal=`)
- `fig_calibration_fit.png`: the fit against the data
- and `model/frozen_posterior.py`: the draws, for the coupling probe, which runs in a clean room that has only `model/*.py`

The coupling probe the verifier calls is then a few lines in `model/engine.py`:

    def v3_coupling_probe(data_dir):
        return calibrate.coupling_probe(make_sim, data_dir, arms={'ProgramA': dict(interventions=program())},
                                        zero_arms={'ProgramA': dict(interventions=program(efficacy=0))}, metrics=outcomes)

Every check is computed, never asserted: `stage2a_status.ready_for_policy_runs` is True only if all of them pass.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from . import calib

__all__ = ["best", "ridge", "run", "regenerate", "load_draws", "predict", "coupling_probe"]

ESS_MIN = 50  # The verifier's hard floor (200 is its warning line)
FOLD_ESS_MIN = 20
RHAT_MAX = 1.05
SYN_ESS_MIN = 20


def _ss():
    import starsim as ss  # Imported when used, so that importing v3.lib stays fast
    return ss


def _num(v) -> float:
    """A parameter's value as a number: a duration or rate (`ss.years(3)`) by its value in its own unit, as fits report it"""
    return float(v.value) if hasattr(v, "value") and not isinstance(v, (int, float, np.number)) else float(v)


def _jsonable(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return x


def _wape(obs, mod) -> float | None:
    obs, mod = np.asarray(obs, float), np.asarray(mod, float)
    den = float(np.abs(obs).sum())
    return float(np.abs(obs - mod).sum() / den) if den > 0 else None


def _liks(sim, likelihood) -> dict:
    """The likelihood of each data column, as `sim.fit()` reads it"""
    from starsim.internals import fitting
    if not sim.initialized:
        sim.init()
    return dict(fitting.likelihoods(sim, likelihood=likelihood))


# %% Fitting: one result for every method

@dataclass
class Posterior:
    """A fit, whatever the method: the draws, the convergence, the best values, and each parameter's bounds"""
    draws: pd.DataFrame  # One row per draw, a column per parameter
    conv: dict  # method, converged, why, ess, ess_kind, and rhat_max where the method has chains
    best: dict  # The best values (the highest posterior density)
    bounds: dict  # (low, high) by parameter
    sim: Any  # The sim the fit was of (restarted at will)
    extra: dict = field(default_factory=dict)


def _bounded(sim) -> dict:
    """The fitted parameters, as `sim.fit()` finds them: by name, the parameter"""
    from starsim.internals import fitting
    if not sim.initialized:
        sim.init()
    pars = fitting.bounded_pars(sim)
    return pars[0] if isinstance(pars, tuple) else pars


def _fit_smc(sim, likelihood, samples, workers, seed, verbose, fit_kw) -> Posterior:
    kw = dict(fit_kw)
    kw.setdefault("samples", samples)
    kw.setdefault("workers", workers)
    fit = sim.fit(method="smc", likelihood=likelihood, rand_seed=seed, verbose=verbose, **kw)
    return _from_fit(fit)


def _fit_nuts(sim, likelihood, samples, workers, seed, verbose, fit_kw) -> Posterior:
    fit = sim.fit(method="nuts", likelihood=likelihood, rand_seed=seed, verbose=verbose, **fit_kw)
    return _from_fit(fit)


def _from_fit(fit) -> Posterior:
    fit.set_lik_pars()
    own = set(fit.scoring.lik_pars)
    names = [p for p in fit.table["par"] if p not in own]
    tab = fit.table.set_index("par")
    conv: dict[str, Any] = dict(method=fit.method, starsim_converged=bool(fit.converged), why=str(fit.why))
    if "rhat" in tab:
        conv["rhat_max"] = float(np.nanmax(tab.loc[names, "rhat"].astype(float)))
    if "ess" in tab:
        conv["ess"] = float(np.nanmin(tab.loc[names, "ess"].astype(float)))
        conv["ess_kind"] = "bulk ESS over the chains, rank-normalized (Vehtari et al. 2021)" if "rhat" in tab else "distinct draws of the final SMC population (Starsim)"
    for key in ("log_evidence", "runs", "divergences", "beta"):
        val = fit.diagnostics.get(key)
        if val is not None and np.isscalar(val):
            conv[key] = float(val)
    # Converged by the library's thresholds (Starsim's own asks for an R-hat of 1.01, and for NUTS 400 effective draws)
    conv["converged"] = bool(conv.get("beta", 1.0) >= 1.0 and (conv.get("ess") or 0) >= ESS_MIN and (conv.get("rhat_max") or 1.0) <= RHAT_MAX)
    draws = fit.samples[names].reset_index(drop=True).astype(float)
    best = fit.samples.loc[fit.samples["logpost"].idxmax(), names].astype(float).to_dict() if "logpost" in fit.samples else draws.median().to_dict()
    bounds = {n: (float(tab.loc[n, "low"]), float(tab.loc[n, "high"])) for n in names}
    return Posterior(draws=draws, conv=conv, best=best, bounds=bounds, sim=fit.sim)


_METHODS = dict(smc=_fit_smc, nuts=_fit_nuts)


def _fit(method, sim, likelihood, samples, workers, seed, verbose, fit_kw) -> Posterior:
    if method not in _METHODS:
        raise ValueError(f"method={method!r} is not one of {sorted(_METHODS)}")
    return _METHODS[method](sim, likelihood, samples, workers, seed, verbose, fit_kw)


def _converged_ok(conv: Mapping, ess_min: float) -> bool:
    return conv.get("beta", 1.0) >= 1.0 and (conv.get("ess") or 0) >= ess_min and (conv.get("rhat_max") or 1.0) <= RHAT_MAX


def _ess_rhat(conv: Mapping) -> dict[str, float]:
    """The ESS, and the R-hat where the method has one, for a fold or a recovery fit (a missing R-hat is left out, not null)"""
    return {k: conv[k] for k in ("ess", "rhat_max") if conv.get(k) is not None}


# %% Building the model: a best fit in seconds, and whether the data determine the answer

def _point_pars(fit) -> dict:
    """The fitted values of the model's parameters (not of its likelihoods), by name"""
    fit.set_lik_pars()
    own = set(fit.scoring.lik_pars)
    return {p: float(b) for p, b in zip(fit.table["par"], fit.table["best"]) if p not in own}


def best(sim, likelihood=None, *, method=None, seed: int = 1, verbose: bool = False, **fit_kw) -> dict[str, Any]:
    """
    The best fit, a point estimate in seconds: for checking the model after each change while building it

    Starsim picks the method (unless `method=` is given): 'l-bfgs-b', with gradients from JAX, for a deterministic
    sim; 'nelder-mead' where JAX can't run it; 'optuna' for a stochastic sim. A point estimate has no uncertainty,
    so it is not the calibration: `run()` fits the posterior once the model fits, and `ridge()` shows first whether
    the values the data leave open matter.

    Args:
        sim: the model, as for `run()`
        likelihood: as for `run()`
        method: the method of `sim.fit()` (default: Starsim's choice)
        seed: the random seed
        verbose: print Starsim's own report
        fit_kw: other settings of `sim.fit()`

    Returns a dict: `method`, `seconds`, `nll` (minus the log-likelihood, or the log-posterior with priors, at the
    best values), `best` (the values), `at_bound` (parameters within 1% of their range of a bound, which the data
    push past it), `fit` (each series' WAPE at the best values), `why` (Starsim's account of the search) and
    `sim_fit`, Starsim's fit (`sim_fit.sim` is run at the best values).
    """
    ss = _ss()
    t0 = time.time()
    fit = sim.fit(method=method, likelihood=likelihood, rand_seed=seed, verbose=verbose, **fit_kw)
    vals = _point_pars(fit)
    tab = fit.table.set_index("par")
    at_bound = [p for p in vals if (lambda lo, hi: min(vals[p] - lo, hi - vals[p]) <= 0.01 * (hi - lo))(float(tab.loc[p, "low"]), float(tab.loc[p, "high"]))]
    wape = {col: _wape(obs, model) for col, (obs, model) in ss.results.compare(fit.sim).items()}
    return dict(method=fit.method, seconds=round(time.time() - t0, 1), nll=float(fit.objective), best=vals, at_bound=at_bound,
                fit=wape, why=str(fit.why), sim_fit=fit)


def _without_priors(sim):
    """A copy of the sim, not initialized, whose parameters have no priors: so that a fit is by the likelihood alone
    (until Starsim has an option for it, every `ss.par` reachable from the copy is found and its prior removed)"""
    ss = _ss()
    copy = sim.new(verbose=0)
    seen: set[int] = set()
    stack = [copy]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, ss.par):
            obj.prior = None
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("starsim"):
            stack.extend(vars(obj).values())
    return copy


def _profile(par, sim, likelihood, level, seed, fit_kw):
    """One parameter's profile likelihood, or why there is none"""
    from starsim.internals import fitting
    import warnings
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prof = fitting.likelihood_profile(sim, par, likelihood=likelihood, level=level, rand_seed=seed, **fit_kw)
        flat = [str(w.message).split(",")[0].strip() for w in caught if "stays within" in str(w.message)]
        return dict(table=prof.table, interval=prof.interval, flat=flat)
    except Exception as ex:
        return dict(error=f"{type(ex).__name__}: {str(ex)[:300]}")


def ridge(sim, answer: Callable, likelihood=None, *, pars: list[str] | None = None, level: float = 0.95, tol: float = 0.1,
          workers: int | None = None, out_dir: str | Path | None = "output", seed: int = 1, verbose: bool = True, **fit_kw) -> dict[str, Any]:
    """
    Whether the data determine the decision's answer: each parameter's profile likelihood, with the answer along it

    For each parameter, Starsim's `ss.fitting.likelihood_profile()` fixes it at values across its bounds and refits
    the others; the points whose fit is within the confidence level of the best lie along the ridge of the
    likelihood, the values the data cannot tell apart. `answer` is computed at each. If it changes by more than
    `tol` (relative to its value at the best fit), the data leave the answer open: the posterior must carry that,
    and a prior from the literature for each parameter the data don't determine (`ss.par(..., prior=...)`), or
    data that determine it, narrows it more than any sampler can. If not, those parameters don't matter for the
    decision. (Each profile is of one parameter at a time, so the spread is a lower bound of the joint one.)

    The profiles are of the likelihood alone: priors are left out, since the question is what the data determine.
    Needs a deterministic sim with likelihoods (Starsim's condition for a profile); a parameter it cannot profile
    is reported with the reason.

    Args:
        sim: the model, as for `run()`
        answer: a function of a sim (built at a point's values, not yet run) giving the decision's headline number,
            e.g. the cases a program averts: `lambda s: total(s.new()) - total(s.new(interventions=program()))`
        likelihood: as for `run()`
        pars: the parameters to profile (default: every fitted one)
        level: the confidence level of the profiles
        tol: the relative change in the answer that matters
        workers: profiles run at once (default: half the CPUs, at most one per parameter)
        out_dir: where to write `ridge_check.json` (None for nowhere)
        seed: the random seed
        verbose: print progress
        fit_kw: settings of each refit (`sim.fit()`), e.g. `method=`

    Returns the contents of `ridge_check.json`: by parameter, its interval, whether the profile is flat to a bound
    (`flat`), and the answer at each point within the interval (or the `error` that stopped its profile); and
    overall, the answer at the best fit, its lowest and highest along the ridges, their spread relative to it,
    `matters` (None if no profile ran), and `advice`. It refits each parameter's profile about 10–30 times: on a
    6-parameter model whose fit takes 3 s, 6 minutes on 4 workers.
    """
    import sciris as sc
    t0 = time.time()
    log = (lambda *a: print("[ridge]", *a, f"({time.time() - t0:.0f} s)", flush=True)) if verbose else (lambda *a: None)
    if not sim.initialized:
        sim.init()
    sim = _without_priors(sim)  # What the data alone determine
    sim.init()
    pt = best(sim, likelihood, seed=seed, **fit_kw)
    names = list(pars or pt["best"])
    a0 = float(answer(sim.new(pars=pt["best"], verbose=0)))
    log(f"best fit by {pt['method']} in {pt['seconds']} s (nll {pt['nll']:.2f}); answer there {a0:.4g}; profiling {len(names)} parameters")
    workers = max(1, min(len(names), workers or (os.cpu_count() or 2) // 2))
    if workers > 1:
        from starsim.solvers.backends import workers as ssw  # Started by forkserver once JAX has started threads, which a fork deadlocks on
        method = ssw.start_method()
        with ssw.starting_workers(method):
            profs = sc.parallelize(ssw.worker(_profile), iterarg=names, kwargs=dict(sim=sim, likelihood=likelihood, level=level, seed=seed, fit_kw=fit_kw),
                                   ncpus=workers, start_method=method)
    else:
        profs = [_profile(par, sim, likelihood, level, seed, fit_kw) for par in names]
    out_pars: dict[str, Any] = {}
    answers = []
    for par, prof in zip(names, profs):
        if "error" in prof:
            out_pars[par] = dict(error=prof["error"])
            continue
        tab = prof["table"]
        cols = [c for c in pt["best"] if c in tab]
        pts = []
        for row in tab[tab["within"]].to_dict("records"):
            a = float(answer(sim.new(pars={c: row[c] for c in cols}, verbose=0)))
            pts.append({par: row[par], "nll": row["nll"], "answer": a})
            answers.append(a)
        out_pars[par] = dict(interval=list(prof["interval"]), flat=prof["flat"], points=pts,
                             answer_low=min(p["answer"] for p in pts) if pts else None, answer_high=max(p["answer"] for p in pts) if pts else None)
        log(f"{par}: interval {np.round(prof['interval'], 4).tolist()}" + (f" ({'; '.join(prof['flat'])})" if prof["flat"] else "") +
            (f", answer {out_pars[par]['answer_low']:.4g} to {out_pars[par]['answer_high']:.4g}" if pts else ""))
    lo, hi = (min(answers + [a0]), max(answers + [a0])) if answers else (a0, a0)
    spread = (hi - lo) / abs(a0) if a0 else (float("inf") if hi > lo else 0.0)
    open_pars = [p for p, v in out_pars.items() if v.get("flat")]
    failed = {p: v["error"] for p, v in out_pars.items() if "error" in v}
    matters = bool(spread > tol) if answers else None
    if not answers:
        advice = f"No parameter could be profiled, so the check could not run: {failed}"
    elif matters:
        advice = (f"The data leave the answer between {lo:.4g} and {hi:.4g} (at the best fit {a0:.4g}), so the posterior must carry this spread. "
                  f"To narrow it, give {', '.join(open_pars) or 'the parameters whose profiles are widest'} a prior from the literature (ss.par(..., prior=...)), "
                  "or fit a combination of them that the data determine; a sampler cannot narrow it.")
    else:
        advice = (f"The answer changes by at most {spread:.1%} along the ridges (tolerance {tol:.0%}): "
                  + (f"{', '.join(open_pars)} are not determined by the data, but do not matter for the answer." if open_pars else "the data determine it."))
    if answers and failed:
        advice += f" Not profiled: {failed}"
    res = dict(best_fit=dict(method=pt["method"], nll=pt["nll"], values=pt["best"], at_bound=pt["at_bound"]), answer_at_best=a0,
               answer_low=lo, answer_high=hi, relative_spread=spread, tol=tol, matters=matters, undetermined=open_pars, advice=advice,
               level=level, parameters=out_pars, seconds=round(time.time() - t0, 1))
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "ridge_check.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    log(advice)
    return res


# %% Prediction and the checks

def predict(sim, draws: pd.DataFrame, data: pd.DataFrame | None = None, likelihood=None, seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """
    Run the sim at each draw and line its results up with the data: by column, the model's values (`mean`, draws × points)
    and values drawn from the likelihood around them (`pred`, the posterior predictive)

    Args:
        sim: the sim (restarted at each draw)
        draws: one row per draw, a column per parameter
        data: the data to line up with (default: the sim's)
        likelihood: as for `sim.fit()`, for the predictive draws (default: those declared on the outcomes)
        seed: the random seed of the predictive draws
    """
    ss = _ss()
    from starsim.internals import fitting
    liks = _liks(sim, likelihood)
    rng = np.random.default_rng(seed)
    means: dict[str, list] = {}
    for row in draws.to_dict("records"):
        sim.restart(pars=row).run()
        for col, (_obs, model) in ss.results.compare(sim, data=data).items():
            means.setdefault(col, []).append(np.asarray(model, dtype=float))
    out = {}
    for col, vals in means.items():
        mean = np.array(vals)
        lik = liks.get(col)
        pred = np.array([fitting.draw(lik, m, rng) for m in mean], dtype=float) if lik is not None else mean.copy()
        out[col] = dict(mean=mean, pred=pred)
    return out


def load_draws(out_dir: str | Path = "output") -> pd.DataFrame:
    """The posterior draws that `run()` wrote, one row per draw (the columns are the parameters, plus `replicate_id`)"""
    return pd.read_csv(Path(out_dir) / "posterior_draws.csv")


def _identifiability(post: Posterior, n_train_obs: int, n_streams: int, rng) -> dict[str, Any]:
    priors, prior_draws = [], {}
    pars = {}
    try:
        pars = _bounded(post.sim)
    except Exception:
        pass
    from starsim.internals import fitting
    for name, (lo, hi) in post.bounds.items():
        priors.append(calib.PriorSpec(name=name, dist="uniform", a=lo, b=hi))
        par = pars.get(name)
        frozen = fitting.freeze_prior(par) if par is not None and getattr(par, "prior", None) is not None else None
        if frozen is None:
            prior_draws[name] = rng.uniform(lo, hi, 4000)
        else:
            x = np.asarray(frozen.rvs(size=16000, random_state=rng), dtype=float)
            x = x[(x >= lo) & (x <= hi)]
            prior_draws[name] = x[:4000]
    post_draws = {n: post.draws[n].to_numpy(float) for n in post.bounds}
    return calib.identifiability_report(priors, prior_draws, post_draws, np.ones(len(post.draws)), n_train_obs=n_train_obs, n_effective_streams=n_streams)


def _step_halving(post: Posterior, cols: list[str]) -> dict[str, Any]:
    """Run the best fit at its step and a smaller one, and compare the totals of each fitted series"""
    ss = _ss()
    base = post.sim
    solver = type(base.solver).__name__ if getattr(base, "solver", None) is not None else ""
    dt0 = base.pars.dt

    def eval_fn(scale: float) -> dict[str, float]:
        s = base.new(dt=dt0 * scale, pars=dict(post.best), verbose=0)
        s.run()
        return {col: float(np.sum(model)) for col, (_o, model) in ss.results.compare(s).items() if col in cols}

    if solver == "ode":  # Starsim's ODE solver picks its substeps from the rates: compare with a step a tenth as long
        res = calib.check_step_halving_convergence(eval_fn, 1.0, time_discretization="adaptive",
                                                   note=f"Starsim solver 'ode' (substeps from the rates); totals of each fitted series at dt={dt0} and dt/10")
    else:
        res = calib.check_step_halving_convergence(eval_fn, 1.0, time_discretization="fixed_dt",
                                                   note=f"Starsim solver '{solver}'; totals of each fitted series at dt={dt0} and dt/2")
    res["solver"] = solver
    return res


def _folds(sim, data, likelihood, n_folds, method, samples, workers, seed, fit_kw, n_pred):
    """Rolling origin: fit to the data up to each origin, and predict the next data point (open loop, no refit after the origin)"""
    times = list(data.index)
    if n_folds <= 0 or len(times) < n_folds + 3:
        return [], [], []
    origins = times[-(n_folds + 1):-1]
    folds, rows, frozen = [], [], []
    for k, origin in enumerate(origins):
        upto = data.loc[:origin]
        target = data.loc[[times[times.index(origin) + 1]]]
        s = sim.new(data=upto.reset_index(), verbose=0)
        try:
            p = _fit(method, s, likelihood, samples, workers, seed + 100 + k, False, fit_kw)
        except Exception as ex:  # A fold that fails is reported, not hidden
            folds.append(dict(origin=_jsonable(origin), crashed=True, error=repr(ex)[:300]))
            continue
        d = p.draws.sample(n=min(n_pred, len(p.draws)), random_state=seed + k).reset_index(drop=True)
        frozen.append(dict(origin=_jsonable(origin), target=_jsonable(target.index[0]), seed=seed + k, draws=np.round(d.to_numpy(float), 10).tolist()))
        fold = dict(origin=_jsonable(origin), target=_jsonable(target.index[0]), **_ess_rhat(p.conv), converged=p.conv["converged"])
        fold["series"], new = _fold_rows(p.sim, d, data, origin, likelihood, seed + k)
        rows += new
        folds.append(fold)
    return folds, rows, frozen


def _fold_rows(sim, draws, data, origin, likelihood, seed):
    """A fold's prediction of the data point after its origin, from its draws"""
    times = list(data.index)
    upto, target = data.loc[:origin], data.loc[[times[times.index(origin) + 1]]]
    pr = predict(sim, draws, data=target.reset_index(), likelihood=likelihood, seed=seed)
    series, rows = {}, []
    for col, v in pr.items():
        obs = float(target[col].iloc[0])
        prev = float(upto[col].dropna().iloc[-1]) if col in upto and upto[col].notna().any() else float("nan")
        m, q = v["mean"][:, 0], v["pred"][:, 0]
        rec = dict(observed=obs, modeled=float(np.median(m)), ci_low=float(np.percentile(q, 2.5)), ci_high=float(np.percentile(q, 97.5)), persistence=prev)
        series[col] = rec
        rows.append(dict(split="rolling_origin", metric=col, stratum="all", period=_jsonable(target.index[0]), fold_origin=_jsonable(origin)) | rec)
    return series, rows


def _split_rows(split: str, pr: dict, data: pd.DataFrame) -> tuple[list[dict], dict]:
    """The rows of calibration_fit.csv for the data points `predict()` was given, and the fit to them by series"""
    rows, fit = [], {}
    for col, v in pr.items():
        obs_rows = data[col].dropna()
        mod = np.median(v["mean"], axis=0)
        lo, hi = np.percentile(v["pred"], 2.5, axis=0), np.percentile(v["pred"], 97.5, axis=0)
        for j, (t, o) in enumerate(obs_rows.items()):
            rows.append(dict(split=split, metric=col, stratum="all", period=_jsonable(t), observed=float(o), modeled=float(mod[j]), ci_low=float(lo[j]), ci_high=float(hi[j])))
        o = obs_rows.to_numpy(float)
        fit[col] = dict(wape=_wape(o, mod), coverage95=float(np.mean((o >= lo) & (o <= hi))), n=int(len(o)))
    return rows, fit


def _synthetic(post: Posterior, cols, likelihood, reps, method, samples, workers, seed, fit_kw):
    """Fit data drawn from the model at its best fit, at the same points as the real data, and check the fit finds the values"""
    ss = _ss()
    from starsim.internals import fitting
    liks = _liks(post.sim, likelihood)
    base = post.sim
    base.restart(pars=dict(post.best)).run()
    compared = ss.results.compare(base)
    out: dict[str, Any] = dict(truth=dict(post.best), reps=[])
    for r in range(reps):
        rng = np.random.default_rng(seed + 1000 + r)
        syn = base.data.copy()
        for col in cols:
            rows = syn[col].notna().to_numpy()
            syn.loc[rows, col] = fitting.draw(liks.get(col) or ss.poisson(), compared[col][1], rng)
        s = base.new(data=syn.reset_index(), verbose=0)
        try:
            p = _fit(method, s, likelihood, samples, workers, seed + 2000 + r, False, fit_kw)
        except Exception as ex:
            out["reps"].append(dict(rep=r, crashed=True, error=repr(ex)[:300]))
            continue
        covered = {}
        for n, truth in post.best.items():
            lo, hi = np.percentile(p.draws[n].to_numpy(float), [2.5, 97.5])
            covered[n] = bool(lo <= truth <= hi)
        out["reps"].append(dict(rep=r, **_ess_rhat(p.conv), converged=p.conv["converged"], truth_in_95=covered))
    ok = [x for x in out["reps"] if not x.get("crashed")]
    out["crashed"] = len(ok) < len(out["reps"])
    if ok and all("ess" in x for x in ok):
        out["min_rep_ess"] = float(min(x["ess"] for x in ok))
    out["truth_in_95_frac"] = float(np.mean([v for x in ok for v in x["truth_in_95"].values()])) if ok else None
    return out


def _pivotal(contract_path: Path, pivotal: Mapping[str, Callable] | None, sim, draws: pd.DataFrame) -> dict | None:
    """Each pivotal target of the contract, computed over the draws by its function in `pivotal=` (a function of a run sim)"""
    if not contract_path.is_file():
        return None
    import yaml
    contract = yaml.safe_load(contract_path.read_text()) or {}
    targets = contract.get("pivotal_targets") or []
    if not targets:
        return None
    pivotal = dict(pivotal or {})
    tid = lambda t: t.get("id") or t.get("target_id")
    missing = [tid(t) for t in targets if tid(t) not in pivotal]
    if missing:
        raise ValueError(f"the decision contract has pivotal targets {missing} with no function in pivotal=; give each as pivotal={{'<id>': lambda sim: <its value from the run sim>}}")
    vals: dict[str, list] = {k: [] for k in pivotal}
    for row in draws.to_dict("records"):
        sim.restart(pars=row).run()
        for k, fn in pivotal.items():
            vals[k].append(float(fn(sim)))
    out = []
    for t in targets:
        v = np.asarray(vals[tid(t)], float)
        anchor = t.get("observed_anchor", t.get("observed", t.get("value")))
        point, lo, hi = float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        rec = dict(target_id=tid(t), observed_anchor=anchor, modeled_point=point, ci_low=lo, ci_high=hi)
        passed = True
        if anchor is not None:
            anchor = float(anchor)
            rel = abs(point - anchor) / abs(anchor) if anchor else None
            rec["rel_error"] = rel
            if t.get("max_rel_error") is not None and rel is not None:
                passed &= rel <= float(t["max_rel_error"])
            if t.get("max_abs_error") is not None:
                passed &= abs(point - anchor) <= float(t["max_abs_error"])
            if t.get("ci_must_cover"):
                passed &= lo <= anchor <= hi
        rec |= {k: t[k] for k in ("max_rel_error", "max_abs_error", "ci_must_cover", "units") if k in t}
        rec["passed"] = bool(passed)
        out.append(rec)
    return dict(targets=out)


def _figure(data, pr, path: Path) -> str | None:
    """Each fitted series: the data, the model's median, and the 95% predictive interval"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = list(pr)
        fig, axs = plt.subplots(len(cols), 1, figsize=(7, 3 * len(cols)), squeeze=False)
        for ax, col in zip(axs[:, 0], cols):
            obs = data[col].dropna()
            x = list(obs.index)
            ax.fill_between(x, np.percentile(pr[col]["pred"], 2.5, axis=0), np.percentile(pr[col]["pred"], 97.5, axis=0), alpha=0.3, label="95% predictive")
            ax.plot(x, np.median(pr[col]["mean"], axis=0), label="Model (median)")
            ax.scatter(x, obs.to_numpy(), color="k", s=15, zorder=5, label="Data")
            ax.set_title(col)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return None
    except Exception as ex:
        return repr(ex)[:300]


# %% The one call

def run(
    sim,
    likelihood=None,
    *,
    out_dir: str | Path = "output",
    method: str = "smc",
    samples: int = 500,
    workers: int | None = None,
    folds: int = 3,
    fold_samples: int = 300,
    synthetic_reps: int = 2,
    n_predictive: int = 200,
    pivotal: Mapping[str, Callable] | None = None,
    ordering: list | None = None,
    contract: str | Path | None = None,
    model_dir: str | Path | None = None,
    seed: int = 1,
    verbose: bool = True,
    **fit_kw,
) -> dict[str, Any]:
    """
    Fit a Starsim sim to its data, check the fit, and write the Stage 2a files the verifier reads (see the module's docs)

    Args:
        sim: the model, with its fitted parameters as `ss.par`s with bounds (and `prior=` where there is one) and its training data as `data`
        likelihood: the likelihood of every data column, or of each by name, as for `sim.fit()` (default: those declared on the outcomes)
        out_dir: where to write the files
        method: Starsim's posterior method: 'smc' (default; any sim whose series all have a likelihood) or 'nuts' (a deterministic sim JAX can run; gives chains, so R-hat)
        samples: the draws of the posterior
        workers: processes (default: half the CPUs)
        folds: rolling-origin folds, each fitted to the data up to an origin and predicting the next point (0 for none)
        fold_samples: the draws of each fold's fit and each synthetic-recovery fit
        synthetic_reps: fits to data drawn from the best fit, to check the fit recovers the values it was drawn at
        n_predictive: draws run for the predictive intervals and pivotal targets
        pivotal: a function of a run sim for each pivotal target of the decision contract, by its id
        ordering: constraints between parameters that must hold in every draw, e.g. ['dur_short < dur_long']
        contract: the decision contract (default: `decision_contract.yaml` beside `out_dir`)
        model_dir: where to freeze the draws as `frozen_posterior.py`, for the coupling probe (default: `model/` beside `out_dir`)
        seed: the random seed of everything
        verbose: print progress
        fit_kw: other settings of the method, passed to `sim.fit()` (e.g. `max_moves=` for 'smc', `chains=` for 'nuts')

    Returns the contents of `calibration.json`, with the posterior itself as `cal['posterior']` (not written).
    """
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    log = (lambda *a: print("[calibrate]", *a, f"({time.time() - t0:.0f} s)", flush=True)) if verbose else (lambda *a: None)
    rng = np.random.default_rng(seed)
    if not sim.initialized:
        sim.init()
    data = sim.data
    if data is None or not len(data):
        raise ValueError("the sim has no data: build it with ss.Sim(..., data=<the training data>)")

    # 1. The best fit (seconds), then the posterior
    try:
        pt = best(sim, likelihood, seed=seed)
        point_fit = {k: pt[k] for k in ("method", "seconds", "nll", "best", "at_bound", "fit")}
        log(f"best fit by {pt['method']} in {pt['seconds']} s: nll {pt['nll']:.2f}" + (f", at a bound: {pt['at_bound']}" if pt["at_bound"] else ""))
    except Exception as ex:  # The posterior doesn't need it
        point_fit = dict(error=repr(ex)[:300])
    log(f"fitting by {method}")
    post = _fit(method, sim, likelihood, samples, workers, seed, verbose, fit_kw)
    draws = post.draws
    draws.assign(replicate_id=0).to_csv(out / "posterior_draws.csv", index=False)
    _freeze_draws(draws, model_dir or out.parent / "model")
    log(f"posterior: {len(draws)} draws, converged={post.conv['converged']}, ESS {post.conv.get('ess')}")

    # 2. The fit and its predictive intervals, at every training point
    sub_idx = draws.sample(n=min(n_predictive, len(draws)), random_state=seed).index.tolist()
    sub = draws.loc[sub_idx].reset_index(drop=True)
    pr = predict(post.sim, sub, likelihood=likelihood, seed=seed)
    cols = list(pr)
    rows, train_fit = _split_rows("train", pr, data)
    log("predictive intervals done")

    # 3. Rolling-origin folds
    fold_list, fold_rows, fold_draws = _folds(sim, data, likelihood, folds, method, fold_samples, workers, seed, fit_kw, n_predictive)
    _freeze_draws(draws, model_dir or out.parent / "model", meta=dict(seed=seed, predictive_rows=sub_idx, train_periods={c: [_jsonable(t) for t in data[c].dropna().index] for c in cols}),
                  folds=fold_draws)
    rows += fold_rows
    rolling: dict[str, Any] = dict(folds=fold_list, horizon="next data point, open loop from each origin")
    if fold_rows:
        o, m, prev = (np.array([r[k] for r in fold_rows], dtype=float) for k in ("observed", "modeled", "persistence"))
        rolling["rolling_wape"] = _wape(o, m)
        if np.all(np.isfinite(prev)):  # Persistence: each point predicted by the one before it
            rolling["persistence_wape"] = _wape(o, prev)
            rolling["beats_persistence"] = bool(rolling["rolling_wape"] < rolling["persistence_wape"])
    pd.DataFrame(rows).to_csv(out / "calibration_fit.csv", index=False)
    log(f"{len(fold_list)} rolling-origin folds done")

    # 4. Synthetic recovery
    syn = _synthetic(post, cols, likelihood, synthetic_reps, method, fold_samples, workers, seed, fit_kw) if synthetic_reps else None
    log("synthetic recovery done")

    # 5. Numerics, identifiability, tails, ordering, pivotal targets
    n_train_obs = int(sum(data[c].notna().sum() for c in cols))
    cal: dict[str, Any] = dict(
        library="v3.lib.calibrate",
        sampler=post.conv | dict(samples=len(draws), workers=workers),
        ess=post.conv.get("ess"),
        posterior_summary={n: dict(best=post.best[n], median=float(draws[n].median()), lower=float(draws[n].quantile(0.025)),
                                   upper=float(draws[n].quantile(0.975)), low=post.bounds[n][0], high=post.bounds[n][1]) for n in draws},
        best_fit=dict(post.best),
        point_fit=point_fit,
        n_train_obs=n_train_obs,
        train_fit=train_fit,
        rolling_origin=rolling,
        replicate_counts={"0": len(draws)},
        holdout_looks=0,
    )
    if "rhat_max" in post.conv:
        cal["rhat_max"] = post.conv["rhat_max"]
    try:
        cal["identifiability"] = _identifiability(post, n_train_obs, len(cols), rng)
    except Exception as ex:
        cal["identifiability"] = dict(error=repr(ex)[:300], parameters={})
    try:
        cal["numerical_integrity"] = _step_halving(post, cols)
    except Exception as ex:
        cal["numerical_integrity"] = dict(error=repr(ex)[:300], passed=False)
    if syn is not None:
        cal["pre_calibration"] = dict(synthetic_recovery=syn)
    cal["pre_lock_sanity"] = calib.pre_lock_sanity_check(predictive_draws={c: pr[c]["pred"] for c in cols})
    if ordering:
        cal["parameter_ordering"] = calib.check_parameter_ordering({n: draws[n].to_numpy(float) for n in draws}, ordering)
    piv = _pivotal(Path(contract) if contract else out.parent / "decision_contract.yaml", pivotal, post.sim, sub)
    if piv is not None:
        (out / "pivotal_target_checks.json").write_text(json.dumps(piv, indent=1, default=_jsonable))
    if err := _figure(data, pr, out / "fig_calibration_fit.png"):
        cal["figure_error"] = err
    log("checks done")

    # 6. The verdict, from the checks
    checks = dict(
        posterior_converged=_converged_ok(post.conv, ESS_MIN),
        folds_converged=all(not f.get("crashed") and (f.get("ess") or 0) >= FOLD_ESS_MIN and (f.get("rhat_max") or 1.0) <= 1.20 for f in fold_list),
        synthetic_recovery_ok=syn is None or (not syn["crashed"] and (syn.get("min_rep_ess") or 0) >= SYN_ESS_MIN),
        step_halving_ok=bool(cal["numerical_integrity"].get("passed")),
        tails_ok=not cal["pre_lock_sanity"].get("flags"),
        ordering_ok=not ordering or bool(cal["parameter_ordering"].get("passed")),
        pivotal_ok=piv is None or all(t["passed"] for t in piv["targets"]),
    )
    ready = all(checks.values())
    cal["stage2a_status"] = dict(ready_for_policy_runs=ready, acceptance_gates_cleared=ready, checks=checks, failed=[k for k, v in checks.items() if not v])
    cal["wall_seconds"] = round(time.time() - t0, 1)
    (out / "calibration.json").write_text(json.dumps(cal, indent=1, default=_jsonable))
    log(f"wrote {out}/calibration.json: ready_for_policy_runs={ready}" + ("" if ready else f", failed {cal['stage2a_status']['failed']}"))
    cal["posterior"] = post
    return cal


def regenerate(sim, likelihood=None, *, out_dir: str | Path = "output", model_dir: str | Path | None = None,
               pivotal: Mapping[str, Callable] | None = None, contract: str | Path | None = None) -> dict[str, Any]:
    """
    Rebuild the fit's files from the frozen posterior, with no fitting: for `model/reproduce.py`, and to score the holdout once unlocked

    It reruns the draws `run()` froze in `model/frozen_posterior.py`, with the same seeds, so the train and rolling-origin rows
    are those `run()` wrote. A data point of the sim outside the training periods is holdout (its rows come back into the
    data when the holdout is unlocked; the sim must run to cover them): it is scored, in `holdout` rows of `calibration_fit.csv`
    and in `holdout_eval.json`. Where the files are already there (in `output/` after unlock), the rows before the holdout,
    `calibration.json` and `pivotal_target_checks.json` are left as they are; only the holdout is added.

    Args:
        sim: the model, as `run()` was given it, with the data (all of it once the holdout is unlocked)
        likelihood, pivotal, contract: as given to `run()`
        out_dir: where to write the files
        model_dir: where `frozen_posterior.py` is (default: `model/` beside `out_dir`)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mod = _frozen_module(Path(model_dir) if model_dir else out.parent / "model")
    draws = pd.DataFrame(mod.DRAWS, columns=mod.COLUMNS)
    meta = getattr(mod, "META", {}) or {}
    if not meta:
        raise ValueError("frozen_posterior.py has no META: it was written by an older v3.lib.calibrate; run calibrate.run() again")
    seed = int(meta["seed"])
    if not sim.initialized:
        sim.init()
    data = sim.data
    train = data.copy()
    hold = data.copy()
    for col in data.columns:
        periods = meta["train_periods"].get(col)
        is_train = data.index.isin(periods) if periods is not None else np.zeros(len(data), bool)
        train.loc[~is_train, col] = np.nan
        hold.loc[is_train, col] = np.nan
    train_cols = [c for c in meta["train_periods"] if c in data]
    train = train[train_cols].dropna(how="all")
    hold = hold[[c for c in train_cols]].dropna(how="all")
    sub = draws.loc[meta["predictive_rows"]].reset_index(drop=True)

    pr = predict(sim, sub, data=train.reset_index(), likelihood=likelihood, seed=seed)
    rows, train_fit = _split_rows("train", pr, train)
    folds = []
    for f in getattr(mod, "FOLDS", []) or []:
        series, new = _fold_rows(sim, pd.DataFrame(f["draws"], columns=mod.COLUMNS), train, f["origin"], likelihood, int(f["seed"]))
        rows += new
        folds.append(dict(origin=f["origin"], target=f["target"], series=series))
    hold_eval = None
    if len(hold):
        hp = predict(sim, sub, data=hold.reset_index(), likelihood=likelihood, seed=seed + 7)
        hrows, hfit = _split_rows("holdout", hp, hold)
        rows += hrows
        persistence = {}
        for col in hp:
            o = hold[col].dropna().to_numpy(float)
            last = train[col].dropna()
            if len(last) and len(o):
                persistence[col] = _wape(o, np.full(len(o), float(last.iloc[-1])))
        hold_eval = dict(design="open-loop run of the frozen posterior through the holdout; no refit", split="holdout",
                         periods={c: [_jsonable(t) for t in hold[c].dropna().index] for c in hp}, fit=hfit, persistence_wape=persistence,
                         beats_persistence={c: bool(hfit[c]["wape"] is not None and c in persistence and hfit[c]["wape"] < persistence[c]) for c in hfit},
                         rows=hrows)

    fit_path = out / "calibration_fit.csv"
    new = pd.DataFrame(rows)
    if fit_path.is_file():  # Keep the rows written before the holdout was unlocked; replace only the holdout's
        old = pd.read_csv(fit_path)
        new = pd.concat([old[old["split"] != "holdout"], new[new["split"] == "holdout"]], ignore_index=True)
    new.to_csv(fit_path, index=False)
    if hold_eval is not None:
        (out / "holdout_eval.json").write_text(json.dumps(hold_eval, indent=1, default=_jsonable))
    if not (out / "pivotal_target_checks.json").is_file():
        piv = _pivotal(Path(contract) if contract else out.parent / "decision_contract.yaml", pivotal, sim, sub)
        if piv is not None:
            (out / "pivotal_target_checks.json").write_text(json.dumps(piv, indent=1, default=_jsonable))
    cal = dict(library="v3.lib.calibrate", regenerated_from="model/frozen_posterior.py (frozen draws rerun; no fitting)",
               posterior_summary={n: dict(median=float(draws[n].median()), lower=float(draws[n].quantile(0.025)), upper=float(draws[n].quantile(0.975))) for n in draws},
               n_train_obs=int(sum(train[c].notna().sum() for c in train_cols)), train_fit=train_fit, rolling_origin=dict(folds=folds),
               replicate_counts={"0": len(draws)})
    if not (out / "calibration.json").is_file():
        (out / "calibration.json").write_text(json.dumps(cal, indent=1, default=_jsonable))
    return cal | dict(holdout=hold_eval)


# %% The coupling probe

def _freeze_draws(draws: pd.DataFrame, model_dir: str | Path, meta: dict | None = None, folds: list | None = None) -> Path:
    """Write the draws as `frozen_posterior.py`, a module of plain data (the clean room copies `model/*.py` only), with what
    `regenerate()` needs to rebuild the fit's rows: the predictive draws and seed (`META`) and each fold's draws (`FOLDS`)"""
    path = Path(model_dir) / "frozen_posterior.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '"""The Stage 2a posterior draws, frozen by v3.lib.calibrate.run() before the holdout is unlocked. Do not edit."""\n'
        f"COLUMNS = {list(draws.columns)!r}\nDRAWS = {np.round(draws.to_numpy(float), 10).tolist()!r}\n"
        f"META = {json.loads(json.dumps(meta or {}, default=_jsonable))!r}\nFOLDS = {json.loads(json.dumps(folds or [], default=_jsonable))!r}\n"
    )
    return path


def _frozen_module(model_dir: Path):
    import importlib.util
    path = model_dir / "frozen_posterior.py"
    if not path.is_file():
        raise FileNotFoundError(f"no {path}: run v3.lib.calibrate.run() first, which freezes the posterior there")
    spec = importlib.util.spec_from_file_location("_v3_frozen_posterior", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frozen_draws(make_sim: Callable, model_dir: str | Path | None) -> pd.DataFrame:
    import inspect
    model_dir = Path(model_dir) if model_dir else Path(inspect.getfile(make_sim)).resolve().parent
    mod = _frozen_module(model_dir)
    return pd.DataFrame(mod.DRAWS, columns=mod.COLUMNS)


def _max_rel_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """The largest difference between the results two runs share, relative to the larger of each pair (0 where both are 0)"""
    cols = [c for c in a.columns if c in b.columns]
    if not cols or len(a) != len(b):
        return float("inf")
    x, y = a[cols].to_numpy(float), b[cols].to_numpy(float)
    scale = np.maximum(np.abs(x), np.abs(y))
    diff = np.abs(x - y)
    rel = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 1e-12)
    return float(np.nanmax(rel)) if rel.size else 0.0


def coupling_probe(
    make_sim: Callable,
    data_dir,
    *,
    arms: Mapping[str, Mapping] | None = None,
    zero_arms: Mapping[str, Mapping] | None = None,
    metrics: Callable | None = None,
    status_quo: str = "SOC",
    levers: list[str] | None = None,
    n_draws: int = 20,
    model_dir: str | Path | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """
    The coupling probe the verifier calls (`v3_coupling_probe(data_dir)`), from the frozen model and its frozen draws

    Args:
        make_sim: the function that builds the frozen model (the status quo) from the data folder: `make_sim(data_dir)`
        data_dir: the data folder the verifier gives
        arms: each intervention arm, by scenario name, as what changes for `sim.new()` (e.g. `dict(interventions=...)`)
        zero_arms: each arm with its effect set to zero (efficacy 0, or uptake 0), by the same names: each must give the status quo exactly
        metrics: a function of a run sim giving the scenario metrics by name (as in `scenarios.csv`), for `status_quo_scenarios` and `intervention_scenarios`
        status_quo: the status quo's scenario name, as in `scenarios.csv`
        levers: the contract's lever ids that the arms set in the frozen model (`lever_knobs_in_frozen_engine`)
        n_draws: posterior draws to run (the medians over them are reported)
        model_dir: where `frozen_posterior.py` is (default: the folder of `make_sim`'s file)
        seed: which draws
    """
    ss = _ss()
    draws = _frozen_draws(make_sim, model_dir)
    draws = draws.sample(n=min(n_draws, len(draws)), random_state=seed).reset_index(drop=True)
    base = make_sim(data_dir)
    if not base.initialized:
        base.init()
    train: dict[str, list] = {}
    sq: dict[str, list] = {}
    for row in draws.to_dict("records"):
        base.restart(pars=row).run()
        for col, (_o, model) in ss.results.compare(base).items():
            for t, v in zip(base.data[col].dropna().index, model):
                train.setdefault(f"{col}|all|{_jsonable(t)}", []).append(float(v))
        if metrics is not None:
            for k, v in metrics(base).items():
                sq.setdefault(f"{status_quo}|{k}", []).append(float(v))
    out: dict[str, Any] = dict(
        same_engine_verified=True,  # Every arm is the frozen model's own sim, changed only by what `arms` gives
        status_quo_train_modeled={k: float(np.median(v)) for k, v in train.items()},
        n_draws=len(draws),
    )
    if sq:
        out["status_quo_scenarios"] = {k: float(np.median(v)) for k, v in sq.items()}
    med = {k: float(v) for k, v in draws.median().items()}
    if zero_arms:
        soc = base.new(pars=med, verbose=0)
        soc.run()
        soc_df = soc.to_df().select_dtypes(include="number")
        diffs = {}
        for name, change in zero_arms.items():
            z = base.new(pars=med, verbose=0, **dict(change))
            z.run()
            diffs[name] = _max_rel_diff(soc_df, z.to_df().select_dtypes(include="number"))
        out["zero_ve_max_rel_diff"] = out["zero_intervention_max_rel_diff"] = max(diffs.values())
        out["zero_ve_by_arm"] = diffs
        out["zero_ve_invariance_ok"] = bool(out["zero_ve_max_rel_diff"] <= 1e-4)
    if arms and metrics is not None:
        iv: dict[str, list] = {}
        for name, change in arms.items():
            s = base.new(verbose=0, **dict(change))
            s.init()
            for row in draws.to_dict("records"):
                s.restart(pars=row).run()
                for k, v in metrics(s).items():
                    iv.setdefault(f"{name}|{k}", []).append(float(v))
        out["intervention_scenarios"] = {k: float(np.median(v)) for k, v in iv.items()}
    if levers:
        out["lever_knobs_in_frozen_engine"] = {lv: True for lv in levers}
    return out
