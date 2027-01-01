"""Word knowledge counted from text: IMDB review scores, and which words tweets use alike."""
import collections
import pickle
import re
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

import rules

TABLE = "../SST-2/data/corpus.pkl"  # written by ../SST-2/corpus.py


@lru_cache(1)
def table():
    return pickle.load(open(TABLE, "rb"))


@lru_cache(100000)
def summary(s):
    """Sums and extremes of the IMDB word scores in a tweet."""
    scores, near = table()
    _, w, negated = rules.parse(s)
    w = [x.lstrip("#") for x in w]
    root, out = max(1, len(w)) ** .5, []
    flip = np.where(negated, -.5, 1) if w else np.ones(1)
    for v in np.array([near.get(x, (0, 0, 0)) for x in w] or [(0, 0, 0)], float).T:
        u = v * flip
        out += [u.sum(), u.sum() / root, u.max(), u.min(), abs(v).sum() / root]
    grams = w + [a + " " + b for a, b in zip(w, w[1:])]
    for v in np.array([scores.get(g, (0, 0)) for g in grams] or [(0, 0)], float).T:
        out += [v.sum(), v.sum() / root, v.max(), v.min()]
    return out


class Senses:
    """Words as points, near each other when tweets use them alike (PPMI, then SVD). A tweet is their average."""

    def words(self, s):
        return [re.sub(r"(.)\1{2,}", r"\1\1", x) for x in rules.parse(s)[1]]

    def fit(self, texts, size=150, window=5):
        lines = [self.words(s) for s in texts]
        count = collections.Counter(x for s in lines for x in s)
        vocab = [w for w, c in count.most_common() if c >= 5]
        self.at, n = {w: i for i, w in enumerate(vocab)}, len(vocab)
        ids = np.fromiter((self.at.get(x, -1) for s in lines for x in s + ["\n"] * window), np.int32)
        C = csr_matrix((n, n))
        for d in range(1, window + 1):
            a, b = ids[:-d], ids[d:]
            ok = (a >= 0) & (b >= 0)
            X = coo_matrix((np.full(ok.sum(), 1 / d), (a[ok], b[ok])), shape=(n, n)).tocsr()
            C = C + X + X.T
        total = np.asarray(C.sum(1)).ravel()
        C = C.tocoo()
        pmi = np.log(C.data / (total[C.row] * (total ** .75 / (total ** .75).sum())[C.col]))
        ok = pmi > 0
        U, s, _ = randomized_svd(csr_matrix((pmi[ok], (C.row[ok], C.col[ok])), shape=(n, n)), size, n_iter=3, random_state=0)
        rare = np.log(len(texts) / np.array([count[w] for w in vocab]))
        self.V = normalize(U * s ** .5) * rare[:, None]
        return self

    def __call__(self, texts):
        out = np.zeros((len(texts), self.V.shape[1]))
        for row, s in zip(out, texts):
            ids = [self.at[x] for x in self.words(s) if x in self.at]
            if ids:
                row += self.V[ids].sum(0)
        return normalize(out)
