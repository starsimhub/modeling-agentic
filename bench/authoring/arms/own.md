## How to write it

Implement the mechanistic engine in self-contained Python (`numpy`/`scipy`/`pandas`/`matplotlib`, plus optional `@numba.njit` for hot stepping loops). Verify strict compartment mass conservation and, for a stochastic model, finite-population susceptible depletion. Check that halving the time step does not change the answer materially. Vectorize inner loops (or JIT-compile slow `>20 ms/eval` time-stepping inner loops with `@numba.njit`, warming up once).
