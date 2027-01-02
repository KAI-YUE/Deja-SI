"""One yes-or-no question per label, answered by small decision trees. No neural network."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from lightgbm import LGBMClassifier

COMMON, REPEATS = 1000, 3


def trees(positives, seed):
    size = dict(num_leaves=31, min_child_samples=60) if positives >= COMMON else dict(num_leaves=15, min_child_samples=30)
    return LGBMClassifier(n_estimators=300, learning_rate=.04, subsample=.7, subsample_freq=1, colsample_bytree=.15,
                          reg_lambda=5, n_jobs=1, verbose=-1, random_state=seed, **size)


def fit_and_score(x, y, asked, threads=8):
    """Learn every label from x and y, and return its probability for the traces in `asked`."""
    def one(job):
        label, seed = job
        known = y[:, label]
        if known.sum() < 5:
            return np.zeros(len(asked))
        return trees(known.sum(), seed).fit(x, known).predict_proba(asked)[:, 1]
    jobs = [(label, seed) for label in range(y.shape[1]) for seed in range(REPEATS)]
    with ThreadPoolExecutor(threads) as pool:
        out = np.array(list(pool.map(one, jobs)))
    return out.reshape(y.shape[1], REPEATS, -1).mean(1).T
