"""SIR as the pipeline's agent writes it: fixed-step RK4 in a Numba kernel, looping over a batch of parameter sets."""
import numba as nb
import numpy as np
from bench.models.sir.spec import PARS, T

KEYS = ['beta', 'gamma', 'I0']


@nb.njit(cache=True)
def rhs(y, beta, gamma):
    inf, rec = beta*y[0]*y[1], gamma*y[1]
    return np.array([-inf, inf - rec, rec])


@nb.njit(cache=True)
def simulate(P, res):
    """P: runs × (beta, gamma, I0); returns runs × 3 states × T+1 days."""
    n = P.shape[0]
    h = 1.0/res
    out = np.zeros((n, 3, T + 1))
    for i in range(n):
        beta, gamma, I0 = P[i, 0], P[i, 1], P[i, 2]
        y = np.array([1 - I0, I0, 0.0])
        out[i, :, 0] = y
        for day in range(T):
            for _ in range(res):
                k1 = rhs(y, beta, gamma)
                k2 = rhs(y + h/2*k1, beta, gamma)
                k3 = rhs(y + h/2*k2, beta, gamma)
                k4 = rhs(y + h*k3, beta, gamma)
                y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
            out[i, :, day + 1] = y
    return out


class Model:
    def __init__(self, res=None):
        self.res = res or 1
        simulate(np.array([[PARS[k] for k in KEYS]]), 1)  # Warm up the JIT once, as the prompt asks

    def batch(self, pars_list, seeds=None):
        P = np.array([[{**PARS, **q}[k] for k in KEYS] for q in pars_list])
        out = simulate(P, self.res)
        return dict(S=out[:, 0], I=out[:, 1], R=out[:, 2])

    def run(self, pars=None, seed=0):
        return {k: v[0] for k, v in self.batch([pars or {}]).items()}
