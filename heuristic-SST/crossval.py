"""Five-fold check on whole training sentences. Uses train.tsv only."""
import sys
import time

import numpy as np

from model import Model, read, split_by_sentence
from rules import summary

if __name__ == "__main__":
    start, results = time.time(), []
    for i, (train, held) in enumerate(split_by_sentence(read("data/SST-2/train.tsv"))):
        if len(sys.argv) > 1 and i != int(sys.argv[1]):
            continue
        s, y = zip(*held)
        y = np.array(y)
        m = Model().fit(train, jobs=5)
        words = np.array([summary(x)[0] for x in s])
        results.append([100 * ((m.score(s) > 0) == y).mean(), 100 * np.where(words == 0, .5, (words > 0) == y).mean()])
        print(f"fold {i}: {len(y)} sentences, model {results[-1][0]:.2f}, rules without training {results[-1][1]:.2f}, "
              f"{time.time() - start:.0f} s", flush=True)
    print("mean", np.round(np.mean(results, 0), 2))
