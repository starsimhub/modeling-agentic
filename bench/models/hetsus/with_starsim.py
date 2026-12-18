"""Agents with their own susceptibility in Starsim v4: a declared disease whose rel_sus is a distribution."""
import numpy as np
import starsim as ss
from bench.models.hetsus.spec import PARS, T, N
from bench.models.starsim_base import StarsimModel


class Model(StarsimModel):
    module = 'sir'
    defaults = PARS

    def make_sim(self, res):
        S, I, R = ss.states('S I R')
        beta, k = ss.par(ss.perday(PARS['beta'])), PARS['k']
        sir = ss.Disease(infection=S >> I @ beta*I, recovery=I >> R @ ss.perday(PARS['gamma']),
                         init_n=dict(I=PARS['I0']), rel_sus=ss.gamma(shape=k, scale=1/k), name='sir')
        return ss.Sim(sir, n_agents=N, total_pop=N, unit='day', dt=ss.days(1/(res or 1)), stop=ss.days(T), verbose=0)

    def collect(self, sim):
        r = sim.results.sir
        step = self.res or 1  # Results at each whole day
        return {k: np.array(r[k].values[::step], dtype=float) for k in 'SIR'}
