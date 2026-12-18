"""Age-structured SEIR with a campaign in Starsim v4: a declared disease, stratified by age, with a contact matrix and a delivery."""
import starsim as ss
from bench.models.agevax.spec import PARS, T, FRAC, C, CAMPAIGN_DAY
from bench.models.starsim_base import StarsimModel


class Model(StarsimModel):
    module = 'seir'
    defaults = PARS
    outputs = {**{k: (lambda r, k=k: r[k].values) for k in 'SEIR'},
               **{f'I_{g}': (lambda r, g=g: r.I.by('age').values[:, g]) for g in range(3)}}

    def make_sim(self, res):
        S, E, I, R = ss.states('S E I R')
        beta, I0 = ss.par(ss.perday(PARS['beta'])), ss.par(PARS['I0'])
        seir = ss.Disease(S >> E @ beta*I, E >> I @ ss.perday(PARS['sigma']), I >> R @ ss.perday(PARS['gamma']), init=dict(I=I0), name='seir')
        seir.stratify(age=dict(zip([0, 15, 65], FRAC)))
        contacts = ss.contacts(ages=[0, 15, 65], matrix=C)
        cov = ss.par(PARS['cov'], name='cov')
        eff = PARS['eff']  # Starsim refuses an ss.par here ("not par(0.9)") with leaky=False: see bench/FINDINGS.md
        campaign = ss.vaccinate(efficacy=eff, leaky=False, coverage=cov, when=ss.days(CAMPAIGN_DAY))
        solver = ss.solvers.ode(substeps=res) if res else 'ode'
        return ss.Sim(seir, networks=contacts, interventions=campaign, total_pop=1.0, unit='day', dt=ss.days(1),
                      stop=ss.days(T), solver=solver, verbose=0)
