"""Train on the training tweets, then score the validation and test tweets."""
import csv
import hashlib
import json
import os

import numpy as np

from model import Model, read, recall

if __name__ == "__main__":
    model = Model().fit(*read("train"))
    out = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in ("lexicon.py", "rules.py", "knowledge.py", "model.py")}
    os.makedirs("results/v1", exist_ok=True)
    for name in ("val", "test"):
        texts, y = read(name)
        guess = model.predict(texts)
        r = np.random.default_rng(0)
        runs = [recall(guess[i], y[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(5000))]
        out[name] = {"tweets": len(y), "average_recall": round(float(recall(guess, y)), 2),
                     "interval_95": [round(float(x), 1) for x in np.percentile(runs, [2.5, 97.5])],
                     "recall_negative_neutral_positive": [round(float(100 * (guess[y == c] == c).mean()), 1) for c in range(3)],
                     "accuracy": round(float(100 * (guess == y).mean()), 2)}
        print(name, out[name], flush=True)
        with open(f"results/v1/{name}.tsv", "w", newline="") as f:
            csv.writer(f, delimiter="\t").writerows([("label", "guess")] + list(zip(y.tolist(), guess.tolist())))
    json.dump(out, open("results/v1/results.json", "w"), indent=1)
