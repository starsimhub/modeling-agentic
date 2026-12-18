"""SEIRS with seasonal transmission, waning immunity, births and deaths: ten years, damped and forced oscillations."""
import numpy as np
from bench.common import ode_reference, merge

BRIEF = """A deterministic SEIRS model in continuous time, in fractions of the population (S + E + I + R = 1).
Infection: S -> E at rate beta(t)*S*I, with beta(t) = beta0*(1 + amp*cos(2*pi*t/365)), t in days.
Progression: E -> I at rate sigma*E. Recovery: I -> R at rate gamma*I. Waning: R -> S at rate omega*R.
Births into S at rate mu (per person per day, times the whole population); deaths from every state at rate mu.
Start: I = I0, S = 1 - I0. Run from day 0 to day T.
Report S, E, I and R at each whole day 0..T."""

KIND = 'ode'
T = 3650
PARS = dict(beta0=0.5, amp=0.2, sigma=0.2, gamma=0.1, omega=1/365, mu=1/(50*365), I0=1e-3)
VARY = dict(beta0=(0.3, 0.8), amp=(0.0, 0.4))
OUTPUTS = ['S', 'E', 'I', 'R']


def reference(pars=None):
    p = merge(PARS, pars)
    def rhs(t, y):
        S, E, I, R = y
        beta = p['beta0']*(1 + p['amp']*np.cos(2*np.pi*t/365))
        inf = beta*S*I
        mu = p['mu']
        return [mu*(S + E + I + R) - inf + p['omega']*R - mu*S,
                inf - p['sigma']*E - mu*E,
                p['sigma']*E - p['gamma']*I - mu*I,
                p['gamma']*I - p['omega']*R - mu*R]
    return ode_reference(rhs, [1 - p['I0'], 0, p['I0'], 0], T, OUTPUTS)
