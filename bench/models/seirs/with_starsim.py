"""SEIRS in Starsim v4: a declared disease with a seasonal rate, waning, births and deaths."""
import numpy as np
import starsim as ss
from bench.models.seirs.spec import PARS, T
from bench.models.starsim_base import StarsimModel


class Model(StarsimModel):
    module = 'seirs'
    defaults = PARS
    outputs = {k: (lambda r, k=k: r[k].values) for k in 'SEIR'}
    jit_states = ['S', 'E', 'I', 'R']

    def make_sim(self, res):
        S, E, I, R = ss.states('S E I R')
        beta0, amp, I0 = ss.par(ss.perday(PARS['beta0'])), ss.par(PARS['amp']), ss.par(PARS['I0'])
        seirs = ss.Disease(
            infection=S >> E @ beta0*(1 + amp*np.cos(2*np.pi*ss.now/ss.days(365)))*I,
            progression=E >> I @ ss.perday(PARS['sigma']),
            recovery=I >> R @ ss.perday(PARS['gamma']),
            waning=R >> S @ ss.perday(PARS['omega']),
            init=dict(I=I0), name='seirs',
        )
        mu = ss.perday(PARS['mu'])
        solver = ss.solvers.ode(substeps=res) if res else 'ode'
        return ss.Sim(seirs, demographics=[ss.birth(S, rate=mu), ss.death(rate=mu)], total_pop=1.0, unit='day',
                      dt=ss.days(1), stop=ss.days(T), solver=solver, verbose=0)
