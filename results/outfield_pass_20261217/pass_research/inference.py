"""Exact match bootstrap. Every match draw retains all that game's paired events."""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial, prod
import numpy as np


@lru_cache(None)
def draws(n):
    if not 1 <= n <= 7:
        raise ValueError("Expected one through seven games per comparison")
    counts = np.array([np.bincount(draw, minlength=n) for draw in
                       combinations_with_replacement(range(n), n)])
    w = np.array([factorial(n) // prod(factorial(x) for x in row) for row in counts])
    assert w.sum() == n**n
    return counts, w


def ratio_ci(numerators, denominators):
    """Pooled paired rate interval, conditional on at least one graded pair."""
    counts, weights = draws(len(numerators))
    num, den = counts @ np.asarray(numerators), counts @ np.asarray(denominators)
    valid = den > 0
    if not valid.any():
        return [None, None]
    vals = num[valid] / den[valid]
    order = vals.argsort()
    acc = weights[valid][order].cumsum()
    return vals[order[np.searchsorted(acc, np.array([.025, .975])*acc[-1])]].tolist()


def equal_games(diffs):
    deltas = np.array([v for v in diffs if v is not None], float)
    n = len(deltas)
    return dict(games=n, positive=int((deltas > 0).sum()), negative=int((deltas < 0).sum()),
                delta=float(deltas.mean()) if n else None,
                ci=ratio_ci(deltas, np.ones(n)) if n else [None, None])
