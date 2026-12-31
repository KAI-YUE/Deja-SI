"""Two shallow steps. Step 1 scores any phrase; step 2 weighs the scores of a sentence's clauses."""
import os
import random

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

import rules


def plain(s):
    return rules.tokens(s)


def with_phrases(s):
    return rules.tokens(s, phrases=True)


def with_tags(s):
    return rules.tokens(s, sentiment_tags=True)


# (word features, letter groups too?, C, how much more long phrases count)
SCORERS = [(plain, False, 1, 0), (with_phrases, True, .1, 0), (with_tags, True, .3, .5)]


class Scorer:
    """Logistic regression over words, word pairs and the hand-written rules."""

    def __init__(self, words, use_letters, C, length_power):
        self.words, self.use_letters, self.C, self.power = words, use_letters, C, length_power

    def features(self, texts, fit=False):
        parts = []
        for i, f in enumerate([self.words] + [rules.letters] * self.use_letters):
            if fit:
                self.vec.append(CountVectorizer(analyzer=f, binary=True, min_df=2, dtype=np.float64).fit(texts))
            parts.append(self.vec[i].transform(texts) * (.35 if i else 1))
        r = np.array([rules.summary(s) for s in texts], float)
        if fit:
            self.scale = r.std(0) + 1e-9
        return hstack(parts + [csr_matrix(r / self.scale)]).tocsr()

    def fit(self, texts, y):
        self.vec = []
        w = np.array([min(len(s.split()), 20) for s in texts], float) ** self.power
        self.lr = LogisticRegression(C=self.C, max_iter=120, tol=2e-3)
        self.lr.fit(self.features(texts, fit=True), y, sample_weight=w / w.mean())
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
        rows.append(row + rules.summary(s))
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
