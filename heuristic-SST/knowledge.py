"""What the word table from corpus.py says about a sentence."""
import pickle
from functools import lru_cache

import numpy as np

from rules import parse


@lru_cache(1)
def table():
    return pickle.load(open("data/corpus.pkl", "rb"))


def summary(s):
    """Sums and extremes of the word scores, with negation and turns applied as in rules.py."""
    scores, near = table()
    w, negated, turn = parse(s)
    n, root, out = len(w), max(1, len(w)) ** .5, []
    grams = w + [a + " " + b for a, b in zip(w, w[1:])]
    at = np.r_[np.arange(n), np.arange(max(0, n - 1))]
    flip = np.r_[np.where(negated, -.5, 1), np.ones(max(0, n - 1))]
    V = np.array([scores.get(g, (0, 0)) for g in grams], float)
    for v in V.T:
        u = v * flip
        out += [v.sum() / root, u.sum() / root, u[at > turn].sum() / root, u.max(), u.min()]
    V = np.array([near.get(x, (0, 0, 0)) for x in w], float)
    for v in V.T:
        u = v * flip[:n]
        out += [v.sum() / root, u.sum() / root, u[turn + 1:].sum() / root, u.max(), u.min(), u.sum(), abs(v).sum() / root]
    return out
