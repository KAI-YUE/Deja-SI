"""Train on train.tsv, then score the GLUE validation set and the original Stanford test set."""
import csv
import hashlib
import json

import numpy as np

from model import Model, read
from rules import summary

O = "data/SST-2/original/"


def stanford_test():
    """The 1,821 labelled test sentences of the Stanford Sentiment Treebank (neutral ones removed)."""
    def table(name, sep):
        return [x.rstrip("\n").split(sep) for x in open(O + name, encoding="utf8")]
    ids = dict(table("dictionary.txt", "|"))
    value = {i: float(v) for i, v in table("sentiment_labels.txt", "|")[1:]}
    split = dict(table("datasetSplit.txt", ",")[1:])
    out, missing = [], 0
    for i, s in table("datasetSentences.txt", "\t")[1:]:
        if split[i] != "2":
            continue
        try:
            s = s.encode("latin1").decode("utf8")
        except UnicodeError:
            pass
        s = s.replace("-LRB-", "(").replace("-RRB-", ")")
        if s not in ids:
            missing += 1
            continue
        v = value[ids[s]]
        if v <= .4 or v > .6:
            out.append((s.lower().strip(), int(v > .6)))
    print("test sentences", len(out), "not found", missing)
    return out


def report(name, y, score, words):
    ok = (score > 0) == y
    r = np.random.default_rng(0)
    lo, hi = np.percentile([ok[r.integers(0, len(ok), len(ok))].mean() for _ in range(10000)], [2.5, 97.5])
    base = np.where(words == 0, .5, (words > 0) == y).mean()
    out = {"sentences": len(y), "correct": int(ok.sum()), "accuracy": round(float(100 * ok.mean()), 2),
           "interval_95": [round(float(100 * lo), 1), round(float(100 * hi), 1)], "rules_without_training": round(float(100 * base), 2),
           "always_positive": round(float(100 * y.mean()), 2)}
    print(name, out)
    return out


if __name__ == "__main__":
    model = Model().fit(read("data/SST-2/train.tsv"))
    results = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in ("lexicon.py", "rules.py", "knowledge.py", "corpus.py", "model.py")}
    for name, rows in (("glue_validation", read("data/SST-2/dev.tsv")), ("stanford_test", stanford_test())):
        s, y = zip(*rows)
        score, words = model.score(s), np.array([summary(x)[0] for x in s])
        results[name] = report(name, np.array(y), score, words)
        with open(f"results/v2/{name}.tsv", "w", newline="") as f:
            csv.writer(f, delimiter="\t").writerows([("label", "score")] + [(b, round(float(v), 6)) for b, v in zip(y, score)])
    json.dump(results, open("results/v2/results.json", "w"), indent=1)
