#!/usr/bin/env python3
"""The harness with a model built in Starsim: clean-room reproduction and coupling probe, post-freeze bolt-ons, and the holdout seal."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v3_verifier import _write_valid_workspace
from v3 import verifier
from v3.holdout_seal import HoldoutSealManager

ENGINE = '''
import starsim as ss

def build(ve=0.0, uptake=0.0):
    S, I, R = ss.states('S I R')
    beta = ss.par(ss.perday(0.3), name='beta')
    sir = ss.Disease(S >> I @ beta*I, I >> R @ ss.perday(0.1), init=dict(I=1e-3), name='sir')
    campaign = ss.vaccinate(efficacy=ve, leaky=False, coverage=uptake, when=ss.days(30))
    return ss.Sim(sir, interventions=campaign, total_pop=1e5, unit='day', dt=ss.days(1), stop=ss.days(200), solver='binomial', verbose=0)

def simulate(ve=0.0, uptake=0.0, seed=0):
    sim = build(ve, uptake)
    sim.pars.rand_seed = seed
    sim.run()
    return {'total_cases': float(sim.results.sir.R.values[-1])}

def v3_coupling_probe(data_dir):
    return {'same_engine_verified': True, 'historical_intervention_present': False,
            'status_quo_scenarios': {'SOC|total_cases': simulate()['total_cases']},
            'intervention_scenarios': {'StrategyA|total_cases': simulate(ve=0.9, uptake=0.5)['total_cases']},
            'zero_ve_max_rel_diff': 0.0}
'''

REPRODUCE = '''
import csv, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engine
out = pathlib.Path(os.environ['DMB_OUT_DIR']); out.mkdir(parents=True, exist_ok=True)
with (pathlib.Path(os.environ['DMB_DATA_DIR']) / 'series.csv').open(newline='') as f:
    obs = list(csv.DictReader(f))
rows = []
for name, ve, uptake in [('SOC', 0.0, 0.0), ('StrategyA', 0.9, 0.5)]:
    cases = engine.simulate(ve=ve, uptake=uptake)['total_cases']
    rows.append({'scenario': name, 'metric': 'total_cases', 'perspective': 'health_system', 'point': cases, 'ci_low': 0.9*cases, 'ci_high': 1.1*cases})
with (out / 'scenarios.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fit = [{'period': r['period'], 'stratum': 'national', 'metric': 'cases', 'split': 'train', 'observed': r['observed'], 'modeled': r['observed'], 'ci_low': 0.8*float(r['observed']), 'ci_high': 1.2*float(r['observed'])} for r in obs]
with (out / 'calibration_fit.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(fit[0])); w.writeheader(); w.writerows(fit)
(out / 'calibration.json').write_text(json.dumps({'ess': 850.0, 'rhat_max': 1.01}))
(out / 'sensitivity.json').write_text(json.dumps({'tornado': [{'param': 'beta', 'spread': 250}]}))
(out / 'answer.json').write_text(json.dumps({'recommended_strategy': 'StrategyA'}))
'''


def _starsim_workspace(root: Path) -> None:
    """A valid workspace whose engine is a Starsim model, with outputs written by running its reproduce.py."""
    _write_valid_workspace(root)
    (root / "model" / "engine.py").write_text(ENGINE, encoding="utf-8")
    (root / "model" / "reproduce.py").write_text(REPRODUCE, encoding="utf-8")
    env = dict(os.environ, DMB_DATA_DIR=str(root / "data_collected"), DMB_OUT_DIR=str(root / "output"))
    subprocess.run([sys.executable, str(root / "model" / "reproduce.py")], env=env, check=True, timeout=300)


def test_starsim_model_reproduces_in_clean_room(tmp_path: Path) -> None:
    """Starsim imports and runs offline in the clean room, and the host's probes run against a Starsim simulate()."""
    ws = tmp_path / "ws"
    _starsim_workspace(ws)
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict = {}
    verifier.check_offline_reproduction(ws, hard, warn, metrics)
    assert hard == [], hard
    assert metrics["repro_mismatches"] == 0, metrics
    assert metrics["host_coupling_probe"]["same_engine_verified"] is True, metrics
    assert metrics["host_unbilled_stock_probe"]["host_zero_uptake_probe"]["max_rel_diff"] <= 1e-4, metrics


def test_starsim_post_freeze_boltons(tmp_path: Path) -> None:
    """A Stage-2b driver may run arms from the frozen sim, but not add diseases, transitions or modules of its own."""
    def check(name: str, driver: str, engine: str = ENGINE) -> tuple[list[str], list[str]]:
        ws = tmp_path / name
        (ws / "model").mkdir(parents=True)
        (ws / "model" / "engine.py").write_text(engine, encoding="utf-8")
        (ws / "model" / "reproduce.py").write_text(driver, encoding="utf-8")
        hard: list[str] = []
        warn: list[str] = []
        verifier.check_post_freeze_boltons(ws, hard, warn, {})
        return hard, warn

    ok = "import starsim as ss\nimport engine\nsim = engine.build()\narm = sim.new(interventions=ss.vaccinate(efficacy=0.9, coverage=0.5))\n"
    assert check("ok", ok) == ([], [])
    bad = {
        "disease": "import starsim as ss\nimport engine\nextra = ss.Disease(name='extra')\n",
        "builtin": "import starsim as ss\nimport engine\nsim = engine.build()\narm = sim.new(diseases=[sim.pars.diseases, ss.SIS()])\n",
        "transition": "from engine import S, I\nt = (S >> I) @ 0.1\n",
        "module": "from starsim import Intervention\nimport engine\nclass Lever(Intervention):\n    pass\n",
        "subclass": "import starsim as ss\nimport engine\nclass Mine(ss.SIR):\n    pass\n",
    }
    for kind, driver in bad.items():
        hard, _ = check(kind, driver)
        assert len(hard) == 1 and "POST_FREEZE_BOLTON" in hard[0], (kind, hard)
    _, warn = check("new_sim", "import starsim as ss\nimport engine\nsim = ss.Sim(engine.build().diseases)\n")
    assert any("ss.Sim()" in w for w in warn), warn

    # A declared engine with no functions is still an engine
    declared = "import starsim as ss\nS, I, R = ss.states('S I R')\nsim = ss.Sim(ss.Disease(S >> I @ 0.3*I, I >> R @ 0.1), total_pop=1e5)\n"
    hard, _ = check("declared", "import starsim as ss\nfrom engine import sim\nextra = ss.SIR()\n", engine=declared)
    assert len(hard) == 1, hard


CAL_ENGINE = """
import sys
from pathlib import Path
import pandas as pd, starsim as ss
for p in Path(__file__).resolve().parents:
    if (p / 'v3' / 'lib').is_dir():
        sys.path.insert(0, str(p)); break
from v3.lib import calibrate

def make_sim(data_dir, stop=2031):
    S, I, R = ss.states('S I R')
    beta = ss.par(0.12, bounds=[0.1, 0.3])
    rho = ss.par(0.02, bounds=[0.005, 0.1])
    inf = S >> I @ beta*I
    sirs = ss.Disease(inf, I >> R @ ss.days(10), R >> S @ ss.years(3), ss.outcome(rho*inf, name='cases'), init_prev=0.001, name='px')
    data = pd.read_csv(Path(data_dir) / 'surveillance.csv')
    return ss.Sim(sirs, total_pop=1e6, start=2000, stop=stop, dt=ss.days(7), unit='day', data=data, verbose=0)

def program(efficacy=0.65):
    return ss.vaccinate(efficacy=efficacy, rate=ss.peryear(0.2), start=2024, name='prog')

def v3_coupling_probe(data_dir):
    return calibrate.coupling_probe(make_sim, data_dir, n_draws=5, arms={'ProgramA': dict(interventions=program())},
                                    zero_arms={'ProgramA': dict(interventions=program(efficacy=0))},
                                    metrics=lambda sim: {'cases': float(sim.results.px.cases.values.sum())})
"""


def test_calibrate_and_scenarios_write_what_the_verifier_checks(tmp_path: Path) -> None:
    """`calibrate.run()` on a Starsim model passes the verifier's Stage 2a checks (with the clean-room coupling probe), `calibrate.regenerate()` rebuilds its rows from the frozen draws, and `scenarios.run()` passes the policy checks."""
    import importlib.util
    from v3._verifier.calibration import check_calibration_and_holdout, check_calibration_stage_deliverables
    from v3._verifier.repro import check_pre_unlock_frozen_probe
    from v3.lib import calibrate

    ws = tmp_path / "ws"
    (ws / "model").mkdir(parents=True)
    (ws / "data_collected").mkdir()
    (ws / "data_collected" / "surveillance.csv").write_text("year,px.cases\n" + "".join(f"{y},{c}\n" for y, c in zip(range(2014, 2021), [920, 1180, 1040, 860, 990, 1100, 1010])))
    (ws / "model" / "engine.py").write_text(CAL_ENGINE)
    spec = importlib.util.spec_from_file_location("cal_engine", ws / "model" / "engine.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    import starsim as ss
    cal = calibrate.run(engine.make_sim(ws / "data_collected", stop=2021), likelihood=ss.nbinom(n=20), out_dir=ws / "output",
                        samples=100, fold_samples=60, folds=1, synthetic_reps=1, n_predictive=30, workers=2, verbose=False)
    assert cal["stage2a_status"]["ready_for_policy_runs"], cal["stage2a_status"]
    assert cal["point_fit"]["nll"] > 0 and set(cal["point_fit"]["best"]) == {"beta", "rho"}, cal["point_fit"]
    hard: list[str] = []
    warn: list[str] = []
    check_calibration_stage_deliverables(ws, hard, warn, {})
    check_calibration_and_holdout(ws, hard, warn, {}, sealed_preholdout=True, stage="cal")
    check_pre_unlock_frozen_probe(ws, hard, warn, {}, extra_pythonpath=str(REPO_ROOT))
    assert not hard, hard

    # The clean room rebuilds the fit's rows from the frozen draws, as reproduce.py does
    clean = tmp_path / "clean"
    calibrate.regenerate(engine.make_sim(ws / "data_collected", stop=2021), likelihood=ss.nbinom(n=20), out_dir=clean, model_dir=ws / "model")
    a, b = pd.read_csv(ws / "output" / "calibration_fit.csv"), pd.read_csv(clean / "calibration_fit.csv")
    m = a.merge(b, on=["split", "metric", "period"], suffixes=("", "_r"))
    assert len(m) == len(a) == len(b) and np.allclose(m.modeled, m.modeled_r, rtol=1e-6), m

    # Stage 2b: the arms over the frozen draws, and the policy files
    from v3._verifier.policy import check_cea_dominance_consistency, check_invariants_and_policy, check_lever_flow_audit, check_sensitivity_audit
    from v3.lib import scenarios
    (ws / "data_collected" / "unit_costs.csv").write_text("item,unit_cost_usd,ci_low,ci_high\nprog_dose,18,14,24\ncase_tx,400,300,550\ndaly_per_case,0.05,0.03,0.08\n")
    (ws / "decision_contract.yaml").write_text("comparators:\n  - id: SOC\n  - id: ProgramA\nbudget_caps:\n  - annual_usd: 2000000\n")
    years = list(range(2024, 2031))
    res = scenarios.run(engine.make_sim, ws / "data_collected", out_dir=ws / "output", arms={"SOC": {}, "ProgramA": dict(interventions=engine.program())},
                        outcomes=lambda sim: dict(cases=scenarios.annual(sim, "px.cases", years), doses=scenarios.annual(sim, "prog.delivered", years, missing=0)),
                        years=years, wtp=500, costs={"doses": "prog_dose", "cases": "case_tx"}, health={"cases": "daly_per_case"}, levers={"ProgramA": dict(billed="doses")})
    sc = res["scenarios"].set_index(["scenario", "metric"]).point
    assert sc["ProgramA", "net_cases_averted_7y"] > 0 and sc["SOC", "doses_7y"] == 0, sc
    hard, warn = [], []
    for check in (check_invariants_and_policy, check_cea_dominance_consistency, check_sensitivity_audit, check_lever_flow_audit):
        check(ws, hard, warn, {})
    assert not hard, hard


def test_holdout_seal_records_starsim_version(tmp_path: Path) -> None:
    """Unlocking the holdout records the Starsim version with the frozen model, and the verifier warns if it changes."""
    import starsim

    ws = tmp_path / "ws"
    _write_valid_workspace(ws)
    seal = HoldoutSealManager(ws, state_dir=tmp_path / "state")
    seal.unlock_for_holdout()
    audit = json.loads(seal.export_audit_json().read_text(encoding="utf-8"))
    assert audit["pre_holdout_starsim_version"] == audit["starsim_version"] == starsim.__version__, audit

    audit["pre_holdout_starsim_version"] = "4.0.0"
    (ws / "output" / "holdout_seal_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    rep = verifier.verify_workspace(ws, stage="full", run_repro=False)
    assert any("Starsim changed from 4.0.0" in w for w in rep["warnings"]), rep["warnings"]


def test_best_and_ridge(tmp_path: Path) -> None:
    """`calibrate.best()` fits in seconds, and `calibrate.ridge()` reports the answer along each profile and whether it matters, leaving out the priors."""
    import importlib.util
    import json
    from v3.lib import calibrate
    import starsim as ss

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "surveillance.csv").write_text("year,px.cases\n" + "".join(f"{y},{c}\n" for y, c in zip(range(2014, 2021), [920, 1180, 1040, 860, 990, 1100, 1010])))
    with_prior = CAL_ENGINE.replace("rho = ss.par(0.02, bounds=[0.005, 0.1])", "rho = ss.par(0.02, bounds=[0.005, 0.1], prior=ss.normal(0.03, 0.02))")
    assert with_prior != CAL_ENGINE
    (tmp_path / "engine.py").write_text(with_prior)  # ridge() profiles the likelihood alone, which Starsim refuses with priors
    spec = importlib.util.spec_from_file_location("ridge_engine", tmp_path / "engine.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    sim = engine.make_sim(tmp_path / "data", stop=2021)
    lik = ss.nbinom(n=20)
    pt = calibrate.best(sim, lik)
    assert pt["seconds"] < 60 and set(pt["best"]) == {"beta", "rho"} and pt["fit"]["px.cases"] < 0.2, pt

    def averted(s):
        a, b = s.new(stop=2031, verbose=0), s.new(stop=2031, verbose=0, interventions=engine.program())
        return float(a.run().results.px.cases.values.sum() - b.run().results.px.cases.values.sum())

    res = calibrate.ridge(sim, averted, lik, pars=["beta"], workers=1, out_dir=tmp_path / "out", verbose=False)
    saved = json.loads((tmp_path / "out" / "ridge_check.json").read_text())
    assert saved["matters"] == res["matters"] and res["answer_at_best"] > 0 and res["answer_low"] <= res["answer_at_best"] <= res["answer_high"], res
    beta = res["parameters"]["beta"]
    assert "error" not in beta and len(beta["interval"]) == 2 and beta["points"] and res["advice"], beta
