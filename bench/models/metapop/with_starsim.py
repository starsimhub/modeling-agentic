"""Three-place SIR with commuting in Starsim v4: a declared disease stratified by place, with a movement matrix."""
import starsim as ss
from bench.models.metapop.spec import PARS, T, SIZE, M
from bench.models.starsim_base import StarsimModel


class Model(StarsimModel):
    module = 'sir'
    defaults = PARS
    outputs = {**{k: (lambda r, k=k: r[k].values) for k in 'SIR'},
               **{f'I_{g}': (lambda r, g=g: r.I.by('patch').values[:, g]) for g in range(3)}}

    def make_sim(self, res):
        S, I, R = ss.states('S I R')
        beta, gamma, I0 = ss.par(ss.perday(PARS['beta'])), ss.par(ss.perday(PARS['gamma'])), ss.par(PARS['I0'])
        sir = ss.Disease(infection=S >> I @ beta*I, recovery=I >> R @ gamma, init=dict(I=I0*ss.by(patch=[1, 0, 0])), name='sir')
        places = ss.geo.geography(names=['a', 'b', 'c'], populations=SIZE)
        sir.stratify(patch=ss.levels(places, mobility=ss.geo.Mobility(matrix=M)))
        solver = ss.solvers.ode(substeps=res) if res else 'ode'
        return ss.Sim(sir, total_pop=1.0, unit='day', dt=ss.days(1), stop=ss.days(T), solver=solver, verbose=0)
