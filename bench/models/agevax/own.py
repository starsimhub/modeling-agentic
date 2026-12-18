"""Age-structured SEIR with a campaign, as the pipeline's agent writes it: fixed-step RK4 in a Numba kernel."""
import numba as nb
import numpy as np
from bench.models.agevax.spec import PARS, T, FRAC, C, CAMPAIGN_DAY

KEYS = ['beta', 'sigma', 'gamma', 'I0', 'cov', 'eff']


@nb.njit(cache=True)
def rhs(y, beta, sigma, gamma, C, frac):
    """y: 5 states (S unprotected, P protected, E, I, R) × 3 groups."""
    dy = np.zeros_like(y)
    foi = beta*(C @ (y[3]/frac))
    inf = foi*y[0]
    dy[0] = -inf
    dy[2] = inf - sigma*y[2]
    dy[3] = sigma*y[2] - gamma*y[3]
    dy[4] = gamma*y[3]
    return dy


@nb.njit(cache=True)
def simulate(P, res, C, frac):
    n = P.shape[0]
    h = 1.0/res
    out = np.zeros((n, 5, 3, T + 1))
    for i in range(n):
        beta, sigma, gamma, I0, cov, eff = P[i, 0], P[i, 1], P[i, 2], P[i, 3], P[i, 4], P[i, 5]
        y = np.zeros((5, 3))
        y[0] = frac*(1 - I0)
        y[3] = frac*I0
        out[i, :, :, 0] = y
        for day in range(T):
            if day == CAMPAIGN_DAY:
                moved = cov*eff*y[0]
                y[0] -= moved
                y[1] += moved
            for _ in range(res):
                k1 = rhs(y, beta, sigma, gamma, C, frac)
                k2 = rhs(y + h/2*k1, beta, sigma, gamma, C, frac)
                k3 = rhs(y + h/2*k2, beta, sigma, gamma, C, frac)
                k4 = rhs(y + h*k3, beta, sigma, gamma, C, frac)
                y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
            out[i, :, :, day + 1] = y
    return out


class Model:
    def __init__(self, res=None):
        self.res = res or 1
        simulate(np.array([[PARS[k] for k in KEYS]]), 1, C.astype(float), FRAC)  # Warm up the JIT once

    def batch(self, pars_list, seeds=None):
        P = np.array([[{**PARS, **q}[k] for k in KEYS] for q in pars_list])
        y = simulate(P, self.res, C.astype(float), FRAC)
        tot = y.sum(axis=2)
        out = dict(S=tot[:, 0] + tot[:, 1], E=tot[:, 2], I=tot[:, 3], R=tot[:, 4])
        out.update({f'I_{g}': y[:, 3, g] for g in range(3)})
        return out

    def run(self, pars=None, seed=0):
        return {k: v[0] for k, v in self.batch([pars or {}]).items()}
