"""Five-fold check on the training tweets. Copies of a tweet stay in one fold."""
import sys
import time

import numpy as np

from model import Model, group, read, recall

if __name__ == "__main__":
    texts, y = read("train")
    fold, start, results = np.array([group(s) % 5 for s in texts]), time.time(), []
    for k in range(5):
        if len(sys.argv) > 1 and k != int(sys.argv[1]):
            continue
        m = Model().fit([s for s, f in zip(texts, fold) if f != k], y[fold != k])
        results.append(recall(m.predict([s for s, f in zip(texts, fold) if f == k]), y[fold == k]))
        print(f"fold {k}: {(fold == k).sum()} tweets, average recall {results[-1]:.2f}, {time.time() - start:.0f} s", flush=True)
    print(f"mean {np.mean(results):.2f}")
