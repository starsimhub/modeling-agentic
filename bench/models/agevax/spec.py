"""Age-structured SEIR with a contact matrix and a one-day vaccination campaign."""
import numpy as np
from bench.common import ode_reference, merge

BRIEF = """A deterministic SEIR model in continuous time with three age groups (0-14, 15-64, 65+) holding fractions
FRAC = [0.25, 0.6, 0.15] of the population, and no ageing, births or deaths.
Contacts per day: row i is the contacts of a person in group i with people of group j,
C = [[10, 4, 0.5], [2, 8, 0.5], [1.5, 3, 2]].
Infection in group i: S_i -> E_i at rate beta * S_i * sum_j C[i][j] * I_j / N_j, with N_j the size of group j.
Progression: E -> I at rate sigma. Recovery: I -> R at rate gamma.
Start: in each group, a fraction I0 of its people is in I, the rest in S.
On day 30, a vaccination campaign reaches a fraction cov of everyone in each group (whatever their state),
with an all-or-nothing vaccine: a fraction eff of the vaccinated susceptibles are fully protected for good;
protected people still count as S, but cannot be infected.
Run from day 0 to day T. Report the totals S, E, I, R, and I in each group (I_0, I_1, I_2), at each whole day 0..T."""

KIND = 'ode'
T = 200
FRAC = np.array([0.25, 0.6, 0.15])
C = np.array([[10, 4, 0.5], [2, 8, 0.5], [1.5, 3, 2]])
PARS = dict(beta=0.05, sigma=0.25, gamma=1/7, I0=1e-4, cov=0.5, eff=0.9)
VARY = dict(beta=(0.03, 0.08), cov=(0.0, 0.9))
CAMPAIGN_DAY = 30
OUTPUTS = ['S', 'E', 'I', 'R', 'I_0', 'I_1', 'I_2']


def reference(pars=None):
    p = merge(PARS, pars)
    # States: S (unprotected), P (protected, counted as S), E, I, R; each by group (3)
    def rhs(t, y):
        S, P, E, I, R = y.reshape(5, 3)
        foi = p['beta']*C @ (I/FRAC)
        inf = foi*S
        return np.concatenate([-inf, 0*P, inf - p['sigma']*E, p['sigma']*E - p['gamma']*I, p['gamma']*I])
    def campaign(y):
        y = y.reshape(5, 3)
        moved = p['cov']*p['eff']*y[0]
        y[0] -= moved
        y[1] += moved
        return y.ravel()
    y0 = np.concatenate([FRAC*(1 - p['I0']), np.zeros(3), np.zeros(3), FRAC*p['I0'], np.zeros(3)])
    names = [f'{s}{g}' for s in 'SPEIR' for g in range(3)]
    raw = ode_reference(rhs, y0, T, names, jumps={CAMPAIGN_DAY: campaign})
    out = {s: sum(raw[f'{s}{g}'] for g in range(3)) for s in 'SPEIR'}
    out['S'] = out['S'] + out.pop('P')
    out.update({f'I_{g}': raw[f'I{g}'] for g in range(3)})
    return out
