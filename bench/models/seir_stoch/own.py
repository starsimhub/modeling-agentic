"""Stochastic SEIR as the pipeline's agent writes it: a chain binomial in a Numba kernel."""
import numba as nb
import numpy as np
from bench.models.seir_stoch.spec import PARS, T, N

KEYS = ['beta', 'sigma', 'gamma', 'I0']


@nb.njit(cache=True)
def simulate(P, seeds, res):
    n = P.shape[0]
    h = 1.0/res
    out = np.zeros((n, 4, T + 1))
    for i in range(n):
        np.random.seed(seeds[i])
        beta, sigma, gamma = P[i, 0], P[i, 1], P[i, 2]
        I = int(P[i, 3])
        S, E, R = N - I, 0, 0
        out[i, :, 0] = S, E, I, R
        for day in range(T):
            for _ in range(res):
                n_SE = np.random.binomial(S, 1 - np.exp(-beta*I/N*h))
                n_EI = np.random.binomial(E, 1 - np.exp(-sigma*h))
                n_IR = np.random.binomial(I, 1 - np.exp(-gamma*h))
                S, E, I, R = S - n_SE, E + n_SE - n_EI, I + n_EI - n_IR, R + n_IR
            out[i, :, day + 1] = S, E, I, R
    return out


class Model:
    def __init__(self, res=None):
        self.res = res or 1
        simulate(np.array([[PARS[k] for k in KEYS]], dtype=float), np.array([0]), 1)  # Warm up the JIT once

    def batch(self, pars_list, seeds=None):
        seeds = np.arange(len(pars_list)) if seeds is None else np.asarray(seeds)
        P = np.array([[{**PARS, **q}[k] for k in KEYS] for q in pars_list], dtype=float)
        out = simulate(P, seeds, self.res)
        return {k: out[:, i] for i, k in enumerate('SEIR')}

    def run(self, pars=None, seed=0):
        return {k: v[0] for k, v in self.batch([pars or {}], [seed]).items()}
