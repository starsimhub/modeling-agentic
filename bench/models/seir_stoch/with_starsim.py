"""Stochastic SEIR in Starsim v4: a declared disease under the chain-binomial solver."""
import starsim as ss
from bench.models.seir_stoch.spec import PARS, T, N
from bench.models.starsim_base import StarsimModel


class Model(StarsimModel):
    module = 'seir'
    defaults = PARS
    outputs = {k: (lambda r, k=k: r[k].values) for k in 'SEIR'}

    def make_sim(self, res):
        S, E, I, R = ss.states('S E I R')
        beta = ss.par(ss.perday(PARS['beta']))
        seir = ss.Disease(infection=S >> E @ beta*I, progression=E >> I @ ss.perday(PARS['sigma']),
                          recovery=I >> R @ ss.perday(PARS['gamma']), init_n=dict(I=PARS['I0']), name='seir')
        solver = ss.solvers.binomial(substeps=res) if res else 'binomial'
        return ss.Sim(seir, total_pop=N, unit='day', dt=ss.days(1), stop=ss.days(T), solver=solver, verbose=0)
