"""SIR in three places linked by commuting."""
import numpy as np
from bench.common import ode_reference, merge

BRIEF = """A deterministic SIR model in continuous time in three places, a, b and c, holding fractions SIZE = [0.5, 0.3, 0.2]
of the population. People keep their home but spend part of their time elsewhere: M[i][k] is the fraction of their time
that people from place i spend in place k (i != k), M = [[0, 0.04, 0.01], [0.05, 0, 0.02], [0.02, 0.03, 0]],
and they spend the rest at home. With T the full matrix (T[i][i] = 1 - sum_k M[i][k]), the force of infection on people
from place i is lambda_i = sum_k T[i][k] * beta * (sum_j T[j][k] I_j) / (sum_j T[j][k] N_j), with I_j and N_j the
infectious and total people from place j. Infection: S_i -> I_i at rate lambda_i*S_i. Recovery: I -> R at rate gamma.
Start: a fraction I0 of the people of place a is in I; nobody elsewhere. Run from day 0 to day T.
Report the totals S, I, R, and I in each place (I_0, I_1, I_2), at each whole day 0..T."""

KIND = 'ode'
T = 150
SIZE = np.array([0.5, 0.3, 0.2])
M = np.array([[0, 0.04, 0.01], [0.05, 0, 0.02], [0.02, 0.03, 0]])
TT = M + np.diag(1 - M.sum(axis=1))
PARS = dict(beta=0.4, gamma=0.2, I0=1e-3)
VARY = dict(beta=(0.25, 0.6), gamma=(0.1, 0.3))
OUTPUTS = ['S', 'I', 'R', 'I_0', 'I_1', 'I_2']


def reference(pars=None):
    p = merge(PARS, pars)
    def rhs(t, y):
        S, I, R = y.reshape(3, 3)
        lam = TT @ (p['beta']*(TT.T @ I)/(TT.T @ SIZE))
        inf = lam*S
        return np.concatenate([-inf, inf - p['gamma']*I, p['gamma']*I])
    I0 = np.array([p['I0']*SIZE[0], 0, 0])
    raw = ode_reference(rhs, np.concatenate([SIZE - I0, I0, np.zeros(3)]), T, [f'{s}{g}' for s in 'SIR' for g in range(3)])
    out = {s: sum(raw[f'{s}{g}'] for g in range(3)) for s in 'SIR'}
    out.update({f'I_{g}': raw[f'I{g}'] for g in range(3)})
    return out
