"""What every Starsim benchmark model shares: build once, run by restarting, and batch in one JAX call where it can.

Its lines count towards the Starsim side (once), since the own-code side needs nothing like it.
"""
import numpy as np
import starsim as ss


class StarsimModel:
    module = None      # Name of the disease whose results are reported
    outputs = None     # {output name: function of the module's results -> 1-D array}
    defaults = None    # Default parameter values (the spec's PARS)
    jit_states = None  # Outputs that are whole states (e.g. ['S', 'I', 'R']), for a batch by ss.jit; None: batch by restarting

    def make_sim(self, res):
        raise NotImplementedError

    def __init__(self, res=None):
        self.res = res
        self.sim = self.make_sim(res)
        self.sim.run()
        self._jit = None
        self.batch_path = None   # How the last batch ran: 'jit' or 'restart'
        self.batch_error = None  # Why it couldn't use ss.jit, if it tried

    def collect(self, sim):
        r = sim.results[self.module]
        return {k: np.array(fn(r), dtype=float) for k, fn in self.outputs.items()}  # Copies: the next restart overwrites results in place

    def run(self, pars=None, seed=0):
        return self.collect(self.sim.restart(pars=pars or {}, rand_seed=seed).run())

    def batch(self, pars_list, seeds=None):
        seeds = list(range(len(pars_list))) if seeds is None else list(seeds)
        if self.jit_states and ss.solvers.why_not(self.sim, 'jax') is None:
            try:
                if self._jit is None:
                    self._jit = ss.jit(self.make_sim(self.res), results=self.jit_states)
                keys = sorted({k for p in pars_list for k in p})
                vals = {k: np.array([{**self.defaults, **p}[k] for p in pars_list], dtype=float) for k in keys}
                r = self._jit(**vals)
                self.batch_path = 'jit'
                return {k: np.atleast_2d(np.asarray(getattr(r, k), dtype=float)) for k in self.jit_states}
            except Exception as e:  # Recorded with the results, never silent
                self.batch_error = f'{type(e).__name__}: {str(e)[:300]}'
        self.batch_path = 'restart'
        outs = [self.run(p, s) for p, s in zip(pars_list, seeds)]
        return {k: np.array([o[k] for o in outs]) for k in outs[0]}
