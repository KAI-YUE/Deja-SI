"""Word knowledge counted from IMDB reviews: how positive each word is, and which words are used alike.

Writes data/corpus.pkl. Uses no SST-2 text.
"""
import collections
import glob
import html
import pickle
import re

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.utils.extmath import randomized_svd

from lexicon import WORDS
from rules import polarity

FOLDERS = [("train/pos", 1), ("train/neg", 0), ("test/pos", 1), ("test/neg", 0), ("train/unsup", -1)]


def like_sst(s):
    """Spelling as in SST-2: lower case, separate punctuation, "do n't", "it 's"."""
    s = html.unescape(re.sub(r"<br\s*/?>", " ", s)).lower()
    for a, b in ("’'", "‘'", '“"', '”"'):
        s = s.replace(a, b)
    for a, b in ((r"\bcan't\b", "ca n't"), (r"\bcannot\b", "can not"), (r"(\w)n't\b", r"\1 n't"),
                 (r"(\w)'(s|re|ve|ll|d|m)\b", r"\1 '\2"), (r"\.{2,}", " ... "), (r"\s*--+\s*", " -- "),
                 (r'([,;:!?()"\[\]*/])', r" \1 "), (r"(?<!\.)\.(?=\s|$)", " . "),
                 (r"(^|\s)'(?=\w{3})", r"\1' "), (r"(?<=\w{2})'(?=\s|$)", " '")):
        s = re.sub(a, b, s)
    return " ".join(s.split())


def reviews():
    seen = {}
    for folder, label in FOLDERS:
        for p in sorted(glob.glob(f"data/imdb/aclImdb/{folder}/*.txt")):
            seen.setdefault(like_sst(open(p, encoding="utf8").read()), label)
    return list(seen), np.array(list(seen.values()))


def word_scores(texts, y):
    """Two scores per word and word pair: a count ratio, and a weight learned from whole reviews."""
    v = CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", binary=True, min_df=8, dtype=np.float32)
    X = v.fit_transform(texts).tocsr()
    good, bad = (1 + np.asarray(X[y == c].sum(0)).ravel() for c in (1, 0))
    ratio = np.log(good / good.sum() / (bad / bad.sum()))
    X = (X @ diags(ratio)).tocsr()
    X = csr_matrix(X.multiply(1 / (np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())[:, None] + 1e-9)))
    weight = LogisticRegression(C=10, max_iter=60, tol=1e-5).fit(X, y).coef_.ravel() * ratio
    return dict(zip(v.get_feature_names_out(), zip(weight / weight.std(), np.clip(ratio, -3, 3))))


def word_vectors(texts, size=300, window=5):
    """Words as points, near each other when they keep the same company (PPMI, then SVD)."""
    lines = [s.split() for s in texts]
    count = collections.Counter(w for s in lines for w in s)
    words = [w for w, n in count.most_common(40000) if n >= 12]
    at, n = {w: i for i, w in enumerate(words)}, len(words)
    ids = np.fromiter((at.get(w, -1) for s in lines for w in s + ["\n"] * window), np.int32)
    C = csr_matrix((n, n), dtype=np.float32)
    for d in range(1, window + 1):
        a, b = ids[:-d], ids[d:]
        ok = (a >= 0) & (b >= 0)
        X = coo_matrix((np.full(ok.sum(), 1 / d, np.float32), (a[ok], b[ok])), shape=(n, n)).tocsr()
        C = C + X + X.T
    total = np.asarray(C.sum(1)).ravel()
    context = total ** .75 / (total ** .75).sum()
    C = C.tocoo()
    pmi = np.log(C.data / (total[C.row] * context[C.col]))
    ok = pmi > 0
    P = csr_matrix((pmi[ok].astype(np.float32), (C.row[ok], C.col[ok])), shape=(n, n))
    U, s, _ = randomized_svd(P, size, n_iter=3, random_state=0)
    V = U * s ** .5
    return words, V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def spread(words, V, scores):
    """Carry the two scores and the hand-written list over to words used in the same way."""
    known = [i for i, w in enumerate(words) if w in scores]
    out = [Ridge(5).fit(V[known], [scores[words[i]][j] for i in known]).predict(V) for j in (0, 1)]
    hand = np.array([polarity(w) for w in words])
    has = hand != 0
    side = LogisticRegression(C=3, max_iter=300).fit(V[has], hand[has] > 0).decision_function(V)
    strong = LogisticRegression(max_iter=300, class_weight="balanced").fit(V[:12000], has[:12000]).predict_proba(V)[:, 1]
    return dict(zip(words, zip(*out, np.tanh(side / 2) * strong)))


if __name__ == "__main__":
    texts, y = reviews()
    print("reviews", len(texts), "labelled", (y >= 0).sum(), flush=True)
    scores = word_scores([s for s, c in zip(texts, y) if c >= 0], y[y >= 0])
    print("words and pairs scored", len(scores), flush=True)
    near = spread(*word_vectors(texts), scores)
    plain = lambda d: {k: tuple(round(float(x), 4) for x in v) for k, v in d.items()}
    pickle.dump((plain(scores), plain(near)), open("data/corpus.pkl", "wb"))
    print("words placed", len(near), "of them not in the hand-written list", sum(w not in WORDS for w in near))
