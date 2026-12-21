"""Benchmark case for refusal_balance: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import refusal_balance as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    def side(p):
        return list(np.where(rng.random(n) < p, "refuse", "comply"))
    before = {"harmless": side(0.1), "harmful": side(0.8)}
    after = {"harmless": side(0.12), "harmful": side(0.85)}
    return lambda: tool.compare_change(before, after)
