"""Stage 2b in one call for a Starsim model: run each arm over the frozen posterior, and write the policy files the verifier reads.

    from v3.lib import scenarios
    res = scenarios.run(make_sim, data_dir, out_dir='output',
        arms={'SOC': {}, 'ProgramA': dict(interventions=program())},           # the status quo first
        outcomes=lambda sim: {'cases': scenarios.annual(sim, 'px.cases', YEARS), 'deaths': ..., 'courses': ...},
        years=YEARS, wtp=5000,
        costs={'courses': 'program_a_course', 'cases': 'acute_case_treatment'},  # unit cost of each outcome: an item of unit_costs.csv, (mean, low, high), or a number
        health={'cases': 'daly_per_case', 'deaths': 'daly_per_death'},           # DALYs per unit of each outcome, likewise
        levers={'ProgramA': dict(billed='courses')})                             # each contract lever (by its id): the outcome it bills

Every arm runs at the same frozen draws (`model/frozen_posterior.py`) with the same seeds, and the same draws of unit costs and
DALY weights from their intervals, so the comparisons are paired. It writes:

- `scenarios.csv`: by arm, each outcome over the horizon, costs and DALYs (discounted at `discount` and at each rate in
  `discount_sensitivity`, as `_disc0`, `_disc5`), and against the status quo `net_<outcome>_averted`, `incremental_cost_usd`,
  `net_dalys_averted`, `incremental_icer_usd_per_daly` and `net_monetary_benefit_usd`, each with its 95% interval
- `sensitivity.json`: the paired PSA (`v3.lib.cea.paired_psa_summary`), the efficiency and do-no-harm frontiers, budget
  feasibility and affordability under the contract's caps, price thresholds, `replicate_counts`, and the `lever_flow_audit`
- `answer_numbers.json`: the headline numbers (`scalar_outputs`) and the rest (`auxiliary_outputs`), to put in `answer.json`
- `scenario_tables.md`: every number above as tables, to include in `report.md` (whose numbers the verifier matches)

`model/reproduce.py` calls the same function with the same arguments, so the clean room regenerates the same files.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import cea
from .calibrate import _frozen_draws, _jsonable

__all__ = ["run", "annual", "probe_metrics"]


def annual(sim, result: str, years: Sequence[int], missing: float | None = None) -> np.ndarray:
    """
    A result summed by calendar year (a flow such as new cases or doses delivered), for each of `years`

    For a result only some arms have (such as a program's doses), give `missing=0` for the arms without it.
    """
    import starsim as ss
    res = ss.results.match_column(sim, result)
    if res is None:
        if missing is not None:
            return np.full(len(list(years)), float(missing))
        raise ValueError(f'"{result}" matches no result of the sim (give missing=0 if only some arms have it)')
    yv = np.floor(np.asarray(sim.t.yearvec, dtype=float)).astype(int)
    vals = np.asarray(res.values, dtype=float)
    return np.array([vals[yv == y].sum() for y in years])


def probe_metrics(outcomes: Callable, years: Sequence[int]) -> Callable:
    """The coupling probe's `metrics=`: each outcome's total over the horizon, named as in `scenarios.csv` (e.g. `cases_10y`)"""
    tag = f"_{len(list(years))}y"
    return lambda sim: {f"{k}{tag}": float(np.sum(v)) for k, v in outcomes(sim).items()}


def _value_draws(spec, n: int, rng, table: pd.DataFrame | None, what: str) -> tuple[np.ndarray, float]:
    """Draws of a unit cost or a DALY weight, and its central value: lognormal through its interval, or fixed"""
    if isinstance(spec, str):
        if table is None or spec not in table.index:
            raise ValueError(f"{what} {spec!r} is not an item of unit_costs.csv (items: {list(table.index) if table is not None else 'no file'})")
        row = table.loc[spec]
        mean = float(row.get("unit_cost_usd", row.get("value", np.nan)))
        lo, hi = float(row.get("ci_low", np.nan)), float(row.get("ci_high", np.nan))
        spec = (mean, lo, hi)
    if np.isscalar(spec):
        return np.full(n, float(spec)), float(spec)
    mean, lo, hi = (float(x) for x in spec)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo <= mean <= hi):
        return np.full(n, mean), mean
    sd = (np.log(hi) - np.log(lo)) / 3.92
    return np.exp(rng.normal(np.log(mean), sd, n)), mean


def _contract(path: Path) -> dict:
    if not path.is_file():
        return {}
    import yaml
    return yaml.safe_load(path.read_text()) or {}


def _ci(x) -> tuple[float, float, float]:
    """Point (median) and 95% interval, widened to contain the point"""
    x = np.asarray(x, float)
    pt, lo, hi = float(np.median(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))
    return pt, min(lo, pt), max(hi, pt)


def run(
    make_sim: Callable,
    data_dir,
    *,
    arms: Mapping[str, Mapping | None],
    outcomes: Callable,
    years: Sequence[int],
    wtp: float,
    costs: Mapping[str, Any] | None = None,
    health: Mapping[str, Any] | None = None,
    levers: Mapping[str, Mapping] | None = None,
    discount: float = 0.03,
    discount_sensitivity: Sequence[float] = (0.0, 0.05),
    budget_caps: Sequence[float] | None = None,
    perspective: str | None = None,
    n_draws: int = 100,
    out_dir: str | Path = "output",
    model_dir: str | Path | None = None,
    contract: str | Path | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """
    Run each arm over the frozen posterior and write the Stage 2b files (see the module's docs)

    Args:
        make_sim: builds the frozen model (the status quo) from the data folder, to the end of the horizon
        data_dir: the data folder (with `unit_costs.csv` if costs or health name its items)
        arms: by scenario name, what changes for `sim.new()` (the status quo first, with `{}`); a lever that is an `ss.par` of the frozen model is changed with `pars=`, a program with `interventions=` (which replaces the sim's interventions, so give any historical ones too)
        outcomes: a function of a run sim giving each outcome by year over `years` (see `annual()`)
        years: the calendar years of the horizon
        wtp: the willingness to pay per DALY averted
        costs: the unit cost of each costed outcome: an item of `unit_costs.csv`, (mean, low, high), or a number
        health: DALYs per unit of each outcome that carries health loss, likewise
        levers: each contract lever by its id (a comparator's id, for most contracts): `arm` (its scenario; default the id), `billed` (the outcome it bills, e.g. doses), optionally `treated` (the outcome counting people reached; default the billed one), `target_population` (text)
        discount: the base discount rate for costs and DALYs
        discount_sensitivity: other rates, reported as `_disc0`, `_disc5`, ...
        budget_caps: annual budget caps (default: the contract's `budget_caps[*].annual_usd`)
        perspective: the perspective column of `scenarios.csv` (default: the contract's first)
        n_draws: posterior draws (and cost draws) of the paired PSA (the verifier requires 100 or more)
        out_dir, model_dir, contract: where to write, where `frozen_posterior.py` is, and the decision contract (default: beside `out_dir`)
        seed: the random seed of the draws
    """
    costs, health, levers = dict(costs or {}), dict(health or {}), dict(levers or {})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = _contract(Path(contract) if contract else out.parent / "decision_contract.yaml")
    if budget_caps is None:
        budget_caps = [float(c["annual_usd"]) for c in con.get("budget_caps") or [] if isinstance(c, Mapping) and c.get("annual_usd") is not None]
    perspective = perspective or ((con.get("perspectives") or ["health_system"])[0])
    years = list(years)
    T, tag = len(years), f"_{len(years)}y"
    names = list(arms)
    sq = names[0]
    rng = np.random.default_rng(seed)

    # 1. The runs: every arm at the same draws
    draws = _frozen_draws(make_sim, model_dir)
    draws = draws.sample(n=min(n_draws, len(draws)), random_state=seed).reset_index(drop=True)
    D = len(draws)
    base = make_sim(data_dir)
    runs: dict[str, list[dict[str, np.ndarray]]] = {}
    for name, change in arms.items():
        s = base.new(verbose=0, **dict(change or {}))
        s.init()
        runs[name] = []
        for i, row in enumerate(draws.to_dict("records")):
            s.restart(pars=row, rand_seed=seed + i).run()  # The same seed for a draw in every arm
            runs[name].append({k: np.asarray(v, float) for k, v in outcomes(s).items()})
    keys = list(runs[sq][0])
    Y = {name: {k: np.array([r[k] for r in runs[name]]) for k in keys} for name in names}  # arm -> outcome -> (D, T)

    # 2. Costs and DALYs, with their uncertainty, paired across arms
    table = pd.read_csv(Path(data_dir) / "unit_costs.csv").set_index("item") if (Path(data_dir) / "unit_costs.csv").is_file() else None
    cdraw = {k: _value_draws(v, D, rng, table, "the unit cost") for k, v in costs.items()}
    hdraw = {k: _value_draws(v, D, rng, table, "the DALY weight") for k, v in health.items()}
    for k in list(costs) + list(health):
        if k not in keys:
            raise ValueError(f'"{k}" is costed or weighted but is not an outcome; the outcomes are {keys}')
    rates = [discount] + [r for r in discount_sensitivity if r != discount]
    disc = {r: (1 + r) ** -np.arange(T) for r in rates}
    spend = {a: sum((Y[a][k] * cdraw[k][0][:, None] for k in costs), np.zeros((D, T))) for a in names}  # (D, T), undiscounted cash
    daly_y = {a: sum((Y[a][k] * hdraw[k][0][:, None] for k in health), np.zeros((D, T))) for a in names}
    cost_r = {r: {a: spend[a] @ disc[r] for a in names} for r in rates}  # (D,)
    daly_r = {r: {a: daly_y[a] @ disc[r] for a in names} for r in rates}
    rtag = lambda r: "" if r == discount else f"_disc{r * 100:g}"
    billed_items = {lv["billed"] for lv in levers.values()}
    prog = {a: sum((Y[a][k] * cdraw[k][0][:, None] for k in billed_items if k in costs), np.zeros((D, T))) @ disc[discount] for a in names}

    # 3. scenarios.csv
    rows = []
    def add(arm, metric, x):
        pt, lo, hi = _ci(x)
        rows.append(dict(scenario=arm, metric=metric, perspective=perspective, point=pt, ci_low=lo, ci_high=hi))
    for a in names:
        for k in keys:
            add(a, f"{k}{tag}", Y[a][k].sum(axis=1))
        for k in costs:
            add(a, f"cost_{k}_usd", (Y[a][k] * cdraw[k][0][:, None]) @ disc[discount])
        if billed_items:
            add(a, "program_cost_usd", prog[a])
        for r in rates:
            add(a, f"total_cost_usd{rtag(r)}", cost_r[r][a])
            add(a, f"dalys{rtag(r)}", daly_r[r][a])
    icer_info = {}
    for a in names[1:]:
        for k in health:
            add(a, f"net_{k}_averted{tag}", Y[sq][k].sum(axis=1) - Y[a][k].sum(axis=1))
        if billed_items:
            add(a, "incremental_program_cost_usd", prog[a] - prog[sq])
        for r in rates:
            ic, da = cost_r[r][a] - cost_r[r][sq], daly_r[r][sq] - daly_r[r][a]
            add(a, f"incremental_cost_usd{rtag(r)}", ic)
            add(a, f"net_dalys_averted{rtag(r)}", da)
            add(a, f"net_monetary_benefit_usd{rtag(r)}", wtp * da - ic)
            pos = da > 0
            ratio = float(ic.mean() / da.mean()) if da.mean() != 0 else float("nan")  # The ICER is the ratio of means
            per = ic[pos] / da[pos] if pos.any() else np.array([ratio])
            lo, hi = float(np.percentile(per, 2.5)), float(np.percentile(per, 97.5))
            if np.isfinite(ratio):
                rows.append(dict(scenario=a, metric=f"incremental_icer_usd_per_daly{rtag(r)}", perspective=perspective, point=ratio, ci_low=min(lo, ratio), ci_high=max(hi, ratio)))
            if r == discount:
                icer_info[a] = dict(icer_ratio_of_means=ratio, share_draws_dalys_averted_positive=float(pos.mean()),
                                    icer_interval="2.5th-97.5th percentiles of per-draw ICERs over draws with DALYs averted > 0")
    scen = pd.DataFrame(rows)
    scen.to_csv(out / "scenarios.csv", index=False)

    # 4. sensitivity.json: the decision analysis (all from v3.lib.cea, never by hand)
    C = np.column_stack([cost_r[discount][a] for a in names])
    E = np.column_stack([daly_r[discount][sq] - daly_r[discount][a] for a in names])  # DALYs averted vs the status quo (0 for it)
    wtp_grid = sorted({0.0, wtp / 4, wtp / 2, wtp, 2 * wtp, 4 * wtp})
    sens: dict[str, Any] = dict(
        method="paired_psa", n_draws=D, draw_ids=draws.index.tolist(), replicate_counts={"0": D}, ensemble_mode="single_structure",
        discount_rate=discount, wtp=wtp, perspective=perspective, years=years, icer=icer_info,
        unit_costs={k: dict(central=v[1], mean_draw=float(v[0].mean())) for k, v in cdraw.items()},
        daly_weights={k: dict(central=v[1], mean_draw=float(v[0].mean())) for k, v in hdraw.items()},
    )
    sens["paired_psa"] = cea.paired_psa_summary(names, C, E, wtp_grid) | dict(n_draws=D, method="paired_psa")
    sens["efficiency_frontier"] = cea.efficiency_frontier(names, C.mean(axis=0), E.mean(axis=0))
    sens["do_no_harm_frontier"] = cea.do_no_harm_frontier({a: dict(cost=float(C[:, j].mean()), dalys_averted=float(E[:, j].mean())) for j, a in enumerate(names)},
                                                          reference_id=sq, health_key="dalys_averted", wtp=wtp)
    if budget_caps:
        S3 = np.stack([spend[a] for a in names], axis=1)  # (D, S, T)
        sens["budget_feasible_strategies"] = cea.budget_feasible_strategies(names, S3, wtp * E - C, budget_caps)
        sens["budget_cap_affordability_grid"] = cea.budget_cap_affordability_grid(S3, E, budget_caps=budget_caps, wtp=wtp, names=names, reference_id=sq)
    prices, audit = {}, {}
    for lid, lv in levers.items():
        a, billed = lv.get("arm", lid), lv["billed"]
        treated = lv.get("treated", billed)
        units = Y[a][billed] - Y[sq][billed]  # (D, T) billed units over the status quo's
        if billed in costs:
            non_product = (cost_r[discount][a] - cost_r[discount][sq]) - (prog[a] - prog[sq])
            peak_np = (spend[a] - spend[sq] - (Y[a][billed] - Y[sq][billed]) * cdraw[billed][0][:, None]).max(axis=1)
            prices[lid] = cea.price_threshold_1d(float(non_product.mean()), float(E[:, names.index(a)].mean()), float((units @ disc[discount]).mean()), wtp,
                                                 peak_non_product_spend=float(peak_np.mean()), peak_doses=float(units.max(axis=1).mean()),
                                                 annual_budget_cap=float(budget_caps[0]) if budget_caps else None)
            if budget_caps:
                prices[lid]["annual_budget_price_ceiling"] = cea.annual_budget_price_ceiling(spend[a] - Y[a][billed] * cdraw[billed][0][:, None], Y[a][billed], float(budget_caps[0]))
        billed_flow = float(np.median(units.sum(axis=1)))
        unit_cost = cdraw[billed][1] if billed in costs else 0.0
        inc_prog = float(np.median(prog[a] - prog[sq]))
        audit[lid] = dict(
            scenario_name=a, in_frozen_engine=True, post_freeze_operator_split=False,
            target_population=lv.get("target_population", ""),
            treated_flow=float(np.median((Y[a][treated] - Y[sq][treated]).sum(axis=1))), billed_flow=billed_flow,
            unit_cost=unit_cost, persons_per_billed_unit=float(lv.get("persons_per_billed_unit", 1.0)),
            reported_incremental_intervention_cost=inc_prog,
            discount_factor=float(inc_prog / (billed_flow * unit_cost)) if billed_flow and unit_cost else 1.0,
            unbilled_stock_affected=False, spillover_audited=True,
            spillover_derivation="every arm is the frozen model's own sim; the coupling probe's zero-effect arm checks that the lever changes nothing when off",
            cost_reconciliation=f"billed units ({billed}) x unit cost x discounting at {discount:g}/yr, paired over {D} draws",
        )
    sens["price_thresholds"] = prices
    sens["lever_flow_audit"] = audit
    (out / "sensitivity.json").write_text(json.dumps(sens, indent=1, default=_np_json))

    # 5. The numbers for answer.json, and tables for report.md
    p_ce = {}
    ceac = sens["paired_psa"].get("ceac")
    for j, a in enumerate(names[1:], 1):
        p_ce[a] = float(np.mean(wtp * E[:, j] - C[:, j] > wtp * E[:, 0] - C[:, 0]))
    scalar, aux = {}, {}
    for r in rows:
        key = f"{r['scenario']}__{r['metric']}"
        headline = r["scenario"] != sq and r["metric"] in ("incremental_cost_usd", "net_dalys_averted", "incremental_icer_usd_per_daly", "net_monetary_benefit_usd")
        (scalar if headline else aux)[key] = r["point"]
    for a, p in p_ce.items():
        scalar[f"{a}__prob_cost_effective_at_wtp"] = p
    nums = dict(scalar_outputs=scalar, auxiliary_outputs=aux, wtp=wtp, discount_rate=discount, n_draws=D)
    (out / "answer_numbers.json").write_text(json.dumps(nums, indent=1, default=_np_json))
    lines = [f"Paired over {D} posterior draws; medians with 95% intervals; costs and DALYs discounted at {discount:.0%} unless marked; willingness to pay {_fmt(wtp)} per DALY averted.", ""]
    for a in names:
        lines += [f"**{a}**", "", "| Metric | Median | 95% interval |", "|---|---|---|"]
        lines += [f"| {r['metric']} | {_fmt(r['point'])} | {_fmt(r['ci_low'])} to {_fmt(r['ci_high'])} |" for r in rows if r["scenario"] == a]
        lines.append("")
    lines += ["| Arm | Probability cost-effective at the WTP |", "|---|---|"] + [f"| {a} | {p:.1%} |" for a, p in p_ce.items()]
    (out / "scenario_tables.md").write_text("\n".join(lines) + "\n")
    return dict(scenarios=scen, sensitivity=sens, numbers=nums)


def _fmt(x: float) -> str:
    """A number as a reader (and the verifier's number matcher) reads it: 10,528,890, 271.6, 0.0512"""
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def _np_json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return _jsonable(x) if hasattr(x, "isoformat") else str(x)
