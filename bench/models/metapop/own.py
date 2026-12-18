"""Three-place SIR with commuting, as the pipeline's agent writes it: fixed-step RK4 in a Numba kernel."""
import numba as nb
import numpy as np
from bench.models.metapop.spec import PARS, T, SIZE, TT

KEYS = ['beta', 'gamma', 'I0']


@nb.njit(cache=True)
def rhs(y, beta, gamma, TT, size):
    """y: 3 states (S, I, R) × 3 places."""
    lam = TT @ (beta*(TT.T @ y[1])/(TT.T @ size))
    inf = lam*y[0]
    dy = np.empty_like(y)
    dy[0] = -inf
    dy[1] = inf - gamma*y[1]
    dy[2] = gamma*y[1]
    return dy


@nb.njit(cache=True)
def simulate(P, res, TT, size):
    n = P.shape[0]
    h = 1.0/res
    out = np.zeros((n, 3, 3, T + 1))
    for i in range(n):
        beta, gamma, I0 = P[i, 0], P[i, 1], P[i, 2]
        y = np.zeros((3, 3))
        y[0] = size
        y[0, 0] -= I0*size[0]
        y[1, 0] = I0*size[0]
        out[i, :, :, 0] = y
        for day in range(T):
            for _ in range(res):
                k1 = rhs(y, beta, gamma, TT, size)
                k2 = rhs(y + h/2*k1, beta, gamma, TT, size)
                k3 = rhs(y + h/2*k2, beta, gamma, TT, size)
                k4 = rhs(y + h*k3, beta, gamma, TT, size)
                y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
            out[i, :, :, day + 1] = y
    return out


class Model:
    def __init__(self, res=None):
        self.res = res or 1
        simulate(np.array([[PARS[k] for k in KEYS]]), 1, TT, SIZE)  # Warm up the JIT once

    def batch(self, pars_list, seeds=None):
        P = np.array([[{**PARS, **q}[k] for k in KEYS] for q in pars_list])
        y = simulate(P, self.res, TT, SIZE)
        tot = y.sum(axis=2)
        out = dict(S=tot[:, 0], I=tot[:, 1], R=tot[:, 2])
        out.update({f'I_{g}': y[:, 1, g] for g in range(3)})
        return out

    def run(self, pars=None, seed=0):
        return {k: v[0] for k, v in self.batch([pars or {}]).items()}
