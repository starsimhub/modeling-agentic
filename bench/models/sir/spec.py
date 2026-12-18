"""SIR, deterministic: the simplest case, with an exact final size."""
import numpy as np
from bench.common import ode_reference, final_size, merge

BRIEF = """A deterministic SIR model in continuous time, in fractions of the population (S + I + R = 1).
Infection: S -> I at rate beta*S*I. Recovery: I -> R at rate gamma*I.
Start: I = I0, S = 1 - I0, R = 0. Run from day 0 to day T.
Report S, I and R at each whole day 0..T (T+1 values each)."""

KIND = 'ode'
T = 200
PARS = dict(beta=0.3, gamma=0.1, I0=1e-3)
VARY = dict(beta=(0.15, 0.6), gamma=(0.05, 0.2))  # Ranges for runs with varied inputs
OUTPUTS = ['S', 'I', 'R']


def reference(pars=None):
    p = merge(PARS, pars)
    def rhs(t, y):
        S, I, R = y
        inf, rec = p['beta']*S*I, p['gamma']*I
        return [-inf, inf - rec, rec]
    ref = ode_reference(rhs, [1 - p['I0'], p['I0'], 0], T, OUTPUTS)
    ref['final_size'] = final_size(p['beta']/p['gamma'], eps=p['I0'])  # The limit as T -> infinity, for reference only
    return ref
