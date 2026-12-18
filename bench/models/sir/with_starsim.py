"""SIR in Starsim v4: a declared disease."""
import starsim as ss
from bench.models.sir.spec import PARS, T
from bench.models.starsim_base import StarsimModel


class Model(StarsimModel):
    module = 'sir'
    defaults = PARS
    outputs = {k: (lambda r, k=k: r[k].values) for k in 'SIR'}
    jit_states = ['S', 'I', 'R']

    def make_sim(self, res):
        S, I, R = ss.states('S I R')
        beta, gamma, I0 = ss.par(ss.perday(PARS['beta'])), ss.par(ss.perday(PARS['gamma'])), ss.par(PARS['I0'])
        sir = ss.Disease(infection=S >> I @ beta*I, recovery=I >> R @ gamma, init=dict(I=I0), name='sir')
        solver = ss.solvers.ode(substeps=res) if res else 'ode'
        return ss.Sim(sir, total_pop=1.0, unit='day', dt=ss.days(1), stop=ss.days(T), solver=solver, verbose=0)
