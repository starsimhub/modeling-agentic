# Task: implement a disease model

Write the model below in Python, in a file `model.py` in this folder, then check that it is right.

## The model

{brief}

Default parameter values: `{pars}`. Run length T = {T} days.

## What `model.py` must provide

```python
class Model:
    def __init__(self, res=None):
        """Build the model once. `res` is the number of substeps per day (None: your own choice, the one you would use)."""

    def run(self, pars=None, seed=0):
        """One run. `pars` is a dict overriding any of the default parameter values above (e.g. {example}).
        Returns a dict mapping each of {outputs} to a 1-D NumPy array of length T+1 (whole days 0..T)."""

    def batch(self, pars_list, seeds=None):
        """Many runs, as fast as you can make them: one per dict in `pars_list` (seeds: one per run, or None for 0, 1, 2, ...).
        Returns a dict mapping each output to a 2-D array, runs × (T+1)."""
```

It will be graded automatically against an exact solution, on accuracy first and then on speed: `run()` for single runs with varied parameters, and `batch()` for hundreds of runs. A model that gives wrong answers fast scores nothing. Keep everything in `model.py` (it may import installed packages). Stop when you are confident it is right and reasonably fast; there is no need to write anything else.

{arm}
