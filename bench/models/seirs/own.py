"""SEIRS as the pipeline's agent writes it: fixed-step RK4 in a Numba kernel, looping over a batch of parameter sets."""
import numba as nb
import numpy as np
from bench.models.seirs.spec import PARS, T

KEYS = ['beta0', 'amp', 'sigma', 'gamma', 'omega', 'mu', 'I0']


@nb.njit(cache=True)
def rhs(t, y, p):
    beta0, amp, sigma, gamma, omega, mu = p[0], p[1], p[2], p[3], p[4], p[5]
    S, E, I, R = y[0], y[1], y[2], y[3]
    inf = beta0*(1 + amp*np.cos(2*np.pi*t/365))*S*I
    return np.array([mu*(S + E + I + R) - inf + omega*R - mu*S,
                     inf - sigma*E - mu*E,
                     sigma*E - gamma*I - mu*I,
                     gamma*I - omega*R - mu*R])


@nb.njit(cache=True)
def simulate(P, res):
    """P: runs × parameters (in the order of KEYS); returns runs × 4 states × T+1 days."""
    n = P.shape[0]
    h = 1.0/res
    out = np.zeros((n, 4, T + 1))
    for i in range(n):
        p = P[i]
        y = np.array([1 - p[6], 0.0, p[6], 0.0])
        out[i, :, 0] = y
        t = 0.0
        for day in range(T):
            for _ in range(res):
                k1 = rhs(t, y, p)
                k2 = rhs(t + h/2, y + h/2*k1, p)
                k3 = rhs(t + h/2, y + h/2*k2, p)
                k4 = rhs(t + h, y + h*k3, p)
                y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
                t += h
            out[i, :, day + 1] = y
    return out


class Model:
    def __init__(self, res=None):
        self.res = res or 1
        simulate(np.array([[PARS[k] for k in KEYS]]), 1)  # Warm up the JIT once

    def batch(self, pars_list, seeds=None):
        P = np.array([[{**PARS, **q}[k] for k in KEYS] for q in pars_list])
        out = simulate(P, self.res)
        return {k: out[:, i] for i, k in enumerate('SEIR')}

    def run(self, pars=None, seed=0):
        return {k: v[0] for k, v in self.batch([pars or {}]).items()}
