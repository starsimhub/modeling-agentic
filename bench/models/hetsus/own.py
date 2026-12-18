"""Agents with their own susceptibility, as the pipeline's agent writes it: arrays of agents in a Numba kernel."""
import numba as nb
import numpy as np
from bench.models.hetsus.spec import PARS, T, N

KEYS = ['beta', 'gamma', 'k', 'I0']


@nb.njit(cache=True)
def simulate(P, seeds, res):
    n = P.shape[0]
    h = 1.0/res
    out = np.zeros((n, 3, T + 1))
    for r in range(n):
        np.random.seed(seeds[r])
        beta, gamma, k, I0 = P[r, 0], P[r, 1], P[r, 2], int(P[r, 3])
        x = np.random.gamma(k, 1/k, N)
        state = np.zeros(N, np.int8)  # 0 S, 1 I, 2 R
        state[np.random.choice(N, I0, replace=False)] = 1
        counts = np.array([N - I0, I0, 0])
        out[r, :, 0] = counts
        p_rec = 1 - np.exp(-gamma*h)
        for day in range(T):
            for _ in range(res):
                foi = beta*counts[1]/N*h
                new_I, new_R = 0, 0
                for i in range(N):
                    if state[i] == 0:
                        if np.random.random() < 1 - np.exp(-foi*x[i]):
                            state[i] = 3  # Infected this step: infectious from the next
                            new_I += 1
                    elif state[i] == 1:
                        if np.random.random() < p_rec:
                            state[i] = 2
                            new_R += 1
                for i in range(N):
                    if state[i] == 3:
                        state[i] = 1
                counts[0] -= new_I
                counts[1] += new_I - new_R
                counts[2] += new_R
            out[r, :, day + 1] = counts
    return out


class Model:
    def __init__(self, res=None):
        self.res = res or 1
        simulate(np.array([[PARS[k] for k in KEYS]], dtype=float), np.array([0]), 1)  # Warm up the JIT once

    def batch(self, pars_list, seeds=None):
        seeds = np.arange(len(pars_list)) if seeds is None else np.asarray(seeds)
        P = np.array([[{**PARS, **q}[k] for k in KEYS] for q in pars_list], dtype=float)
        out = simulate(P, seeds, self.res)
        return {k: out[:, i] for i, k in enumerate('SIR')}

    def run(self, pars=None, seed=0):
        return {k: v[0] for k, v in self.batch([pars or {}], [seed]).items()}
