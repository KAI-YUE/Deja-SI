"""Two shallow steps: four logistic regressions see a tweet in different ways, a fifth weighs their scores."""
import hashlib
import os
import re

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

import knowledge
import rules

# Weight of each block, C, and whether columns are scaled by how unevenly they fall between classes.
VIEWS = [({"tokens": 1, "letters": .4, "rules": .5, "imdb": .5, "senses": 3}, .01, False),
         ({"tokens": 1, "letters": .35, "rules": .5, "imdb": .5}, .03, True),
         ({"scaled": 5, "letters": .3, "rules": .5, "imdb": .5, "senses": 3}, .02, False),
         ({"letters": 1, "imdb": .5, "senses": 3}, .01, False)]


class Blocks:
    """Turns tweets into columns."""

    def fit(self, texts):
        self.count = {k: CountVectorizer(analyzer=f, binary=True, min_df=m, dtype=np.float64).fit(texts)
                      for k, f, m in (("tokens", rules.tokens, 2), ("letters", rules.letters, 4))}
        self.tfidf = TfidfTransformer(sublinear_tf=True).fit(self.count["tokens"].transform(texts))
        self.senses = knowledge.Senses().fit(texts)
        self.std = {k: np.array([f(s) for s in texts], float).std(0) + 1e-9
                    for k, f in (("rules", rules.summary), ("imdb", knowledge.summary))}
        return self

    def __call__(self, texts):
        X = {k: v.transform(texts).tocsr() for k, v in self.count.items()}
        X["scaled"] = normalize(self.tfidf.transform(X["tokens"])).tocsr()
        for k, f in (("rules", rules.summary), ("imdb", knowledge.summary)):
            X[k] = csr_matrix(np.array([f(s) for s in texts], float) / self.std[k])
        X["senses"] = csr_matrix(self.senses(texts))
        return X


def fit_one(X, rows, y, view, c):
    """One class against the other two. Returns a weight per column, and a constant."""
    weights, C, tilt = view
    parts, scale = [], []
    for k, w in weights.items():
        A = X[k][rows]
        d = np.full(A.shape[1], float(w))
        if tilt and k in ("tokens", "letters"):
            a, b = (1 + np.asarray(A[(y == c) == side].sum(0)).ravel() for side in (True, False))
            d *= np.log(a / a.sum() / (b / b.sum()))
        parts.append(A @ diags(d))
        scale.append(d)
    m = LogisticRegression(C=C, solver="liblinear", dual=True, class_weight="balanced", tol=.05, max_iter=60, random_state=0)
    m.fit(hstack(parts).tocsr(), y == c)
    return m.coef_.ravel() * np.concatenate(scale), m.intercept_[0]


def group(s):
    """A number that is equal for tweets with the same words, so that copies stay together."""
    words = re.findall(r"[a-z0-9]+", re.sub(r"http\S*|@\w+", "", s.lower()))
    return int(hashlib.md5(" ".join(words).encode()).hexdigest(), 16)


class Model:
    def fit(self, texts, y, jobs=14):
        y = np.asarray(y)
        self.blocks = Blocks().fit(texts)
        X = self.blocks(texts)
        part = np.array([group(s) // 7 % 5 for s in texts])
        sets = [np.arange(len(y))] + [np.where(part != j)[0] for j in range(5)]
        todo = [(i, v, c) for i in range(6) for v in range(len(VIEWS)) for c in range(3)]
        done = Parallel(jobs)(delayed(fit_one)(X, sets[i], y[sets[i]], VIEWS[v], c) for i, v, c in todo)
        n = 3 * len(VIEWS)
        self.first = done[:n]
        # Step 2 learns from tweets the first step did not see.
        S = np.zeros((len(y), n))
        for j in range(5):
            out = part == j
            S[out] = self.scores({k: x[out] for k, x in X.items()}, done[n * (j + 1):n * (j + 2)])
        self.mean, self.std = S.mean(0), S.std(0)
        self.second = LogisticRegression(C=.05, max_iter=300, class_weight="balanced").fit((S - self.mean) / self.std, y)
        return self

    def scores(self, X, models):
        whole = [hstack([X[k] for k in weights]).tocsr() for weights, _, _ in VIEWS]
        return np.array([whole[i // 3] @ w + b for i, (w, b) in enumerate(models)]).T

    def predict(self, texts):
        return self.second.predict((self.scores(self.blocks(texts), self.first) - self.mean) / self.std)


def read(name):
    texts = open(f"data/{name}_text.txt", encoding="utf8").read().split("\n")
    y = [int(x) for x in open(f"data/{name}_labels.txt").read().split()]
    return texts[:len(y)], np.array(y)


def recall(guess, y):
    """The official score: the share of each class that is found, averaged over the three classes."""
    return 100 * np.mean([(guess[y == c] == c).mean() for c in range(3)])
