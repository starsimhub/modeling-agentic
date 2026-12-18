"""Agents with gamma-distributed susceptibility: the final size of an SIR epidemic, which needs individuals (or many groups)."""
import numpy as np
from bench.common import final_size, merge

BRIEF = """A stochastic SIR model of N = 20,000 individuals who mix at random. Each person i has their own susceptibility x_i,
drawn once at the start from a gamma distribution with mean 1 and shape k. In continuous time, each susceptible person i
is infected at rate beta * x_i * I / N, and each infectious person recovers at rate gamma.
Start with I0 people chosen at random in I and everyone else in S.
Run from day 0 to day T. Report the numbers in S, I and R at each whole day 0..T, for any random seed.
(Any discretization in time is up to you; the answer should be as close to the continuous-time model as you can make it.)"""

KIND = 'stochastic'
T = 300
N = 20_000
PARS = dict(beta=0.25, gamma=0.125, k=0.5, I0=20)
VARY = dict(beta=(0.2, 0.4))
OUTPUTS = ['S', 'I', 'R']
MINOR = 0.01
N_SEEDS = 500


def stats(out):
    ever = (N - np.asarray(out['S'])[:, -1])/N
    major = ever >= MINOR
    return dict(minor=~major, final_major=ever[major])


def reference(pars=None):
    """The final size in the limit of many people: 1 - z = (1 - eps)(1 + R0 z/k)^-k, with eps = I0/N."""
    p = merge(PARS, pars)
    return dict(p_minor=(p['gamma']/p['beta'])**p['I0'], final_major=final_size(p['beta']/p['gamma'], eps=p['I0']/N, k=p['k']))
