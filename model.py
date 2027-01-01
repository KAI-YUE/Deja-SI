"""Two shallow steps. Step 1 scores any phrase; step 2 weighs the scores of a sentence's clauses."""
import os
import random
from functools import lru_cache

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

import knowledge
import rules


def words(s):
    return rules.tokens(s, sentiment_tags=True)


@lru_cache(None)
def numbers(s):
    return np.array(rules.summary(s), np.float32), np.array(knowledge.summary(s), np.float32)


# (C, weight of the corpus numbers)
SCORERS = [(.03, .5), (.01, 1)]


class Scorer:
    """Logistic regression over words, word pairs, letter groups, the rules and the corpus numbers.

    Each word column is scaled by how unevenly it falls between the two classes (Wang and Manning 2012).
    """

    def __init__(self, C, corpus_weight):
        self.C, self.corpus_weight = C, corpus_weight

    def features(self, texts, y=None):
        parts = []
        for i, (f, size) in enumerate(((words, 1), (rules.letters, .35))):
            if y is not None:
                self.vec.append(CountVectorizer(analyzer=f, binary=True, min_df=2, dtype=np.float64).fit(texts))
            X = self.vec[i].transform(texts)
            if y is not None:
                good, bad = (1 + np.asarray(X[y == c].sum(0)).ravel() for c in (1, 0))
                self.tilt.append(size * np.log(good / good.sum() / (bad / bad.sum())))
            parts.append(X @ diags(self.tilt[i]))
        pair = [numbers(s) for s in texts]
        N = [np.array([p[k] for p in pair], float) for k in (0, 1)]
        if y is not None:
            self.scale = [x.std(0) + 1e-9 for x in N]
        parts += [csr_matrix(x / d * w) for x, d, w in zip(N, self.scale, (.5, self.corpus_weight))]
        return hstack(parts).tocsr()

    def fit(self, texts, y):
        self.vec, self.tilt = [], []
        self.lr = LogisticRegression(C=self.C, max_iter=80, tol=2e-3).fit(self.features(texts, y), y)
        return self

    def __call__(self, texts):
        return self.lr.decision_function(self.features(texts))


def clause_view(sentences, scorers):
    """Per sentence: its own score, and the first, last, best, worst and average clause."""
    cut = [rules.pieces(s) for s in sentences]
    texts = sorted({x for s, (a, b) in zip(sentences, cut) for x in [s] + a + b})
    at = {x: i for i, x in enumerate(texts)}
    scores = [f(texts) for f in scorers]
    rows = []
    for s, (clauses, spans) in zip(sentences, cut):
        size = np.array([len(x.split()) for x in clauses])
        row = []
        for v in scores:
            q = v[[at[x] for x in clauses]]
            t = np.tanh(q / 2)
            row += [v[at[s]], q[0], q[-1], q.max(), q.min(), t.mean(), (t * size).sum() / size.sum(),
                    (t > 0).mean(), q[np.argmax(size)]] + [v[at[x]] for x in spans]
        rows.append(np.concatenate([row, *numbers(s)]))
    return np.array(rows, float)


def full_sentences(texts):
    """The phrases that are not part of a longer phrase, and which of them each phrase comes from."""
    known, owner = set(texts), {}
    full = []
    for s in sorted(known, key=lambda s: (-len(s.split()), s)):
        if s in owner:
            continue
        w = s.split()
        for a in range(len(w)):
            for b in range(a + 1, len(w) + 1):
                p = " ".join(w[a:b])
                if p in known:
                    owner.setdefault(p, set()).add(len(full))
        full.append(s)
    return full, owner


def split_by_sentence(rows, k=5, seed=0):
    """k ways to hold out whole sentences together with the phrases found only in them."""
    full, owner = full_sentences([s for s, _ in rows])
    label = dict(rows)
    r = random.Random(seed)
    part = [r.randrange(k) for _ in full]
    return [([(s, y) for s, y in rows if any(part[i] != j for i in owner[s])],
             [(s, label[s]) for s, p in zip(full, part) if p == j and len(s.split()) >= 4]) for j in range(k)]


def _fit(spec, rows):
    texts, y = zip(*rows)
    return Scorer(*spec).fit(texts, np.array(y))


def _view(sentences, scorers):
    return clause_view(sentences, scorers)


class Model:
    def fit(self, rows, jobs=6):
        folds = split_by_sentence(rows, seed=1)
        sets = [rows] + [train for train, _ in folds]
        fitted = Parallel(jobs)(delayed(_fit)(spec, r) for r in sets for spec in SCORERS)
        n = len(SCORERS)
        self.scorers = fitted[:n]
        # Step 2 learns from sentences the scorers did not see.
        views = Parallel(jobs)(delayed(_view)([s for s, _ in held], fitted[n * (j + 1):n * (j + 2)])
                               for j, (_, held) in enumerate(folds))
        X, y = np.vstack(views), np.array([y for _, held in folds for _, y in held])
        self.mean, self.std = X.mean(0), X.std(0) + 1e-9
        self.lr = LogisticRegression(C=.03, max_iter=500).fit((X - self.mean) / self.std, y)
        return self

    def score(self, sentences):
        return self.lr.decision_function((clause_view(sentences, self.scorers) - self.mean) / self.std)


def read(path):
    """GLUE table: sentence, tab, label."""
    lines = open(path, encoding="utf8").read().split("\n")[1:]
    return [(s.strip(), int(y)) for s, y in (x.split("\t") for x in lines if x)]
