"""Stochastic SEIR from one infectious person: chance of a minor outbreak, and the size of a major one."""
import numpy as np
from bench.common import final_size, merge

BRIEF = """A stochastic SEIR model of a closed population of N = 100,000 people, as a continuous-time Markov chain:
each susceptible is infected at rate beta*I/N, each exposed person becomes infectious at rate sigma,
and each infectious person recovers at rate gamma. Start with one person in I and everyone else in S.
Run from day 0 to day T. Report the numbers in S, E, I and R at each whole day 0..T, for any random seed.
(Any discretization in time is up to you; the answer should be as close to the continuous-time model as you can make it.)"""

KIND = 'stochastic'
T = 365
N = 100_000
PARS = dict(beta=0.3, sigma=0.2, gamma=0.1, I0=1)
VARY = dict(beta=(0.2, 0.5))
OUTPUTS = ['S', 'E', 'I', 'R']
MINOR = 0.01  # An outbreak that ever infects fewer than 1% of people is minor
N_SEEDS = 2000


def stats(out):
    """Statistics of a batch of runs (dict of runs × T+1 arrays) to compare with the reference."""
    ever = (N - np.asarray(out['S'])[:, -1])/N
    major = ever >= MINOR
    return dict(minor=~major, final_major=ever[major])


def reference(pars=None):
    """The continuous-time limits: the chance of a minor outbreak from one infectious person (1/R0), and the final size."""
    p = merge(PARS, pars)
    R0 = p['beta']/p['gamma']
    return dict(p_minor=min(1.0, 1/R0), final_major=final_size(R0, eps=p['I0']/N))
