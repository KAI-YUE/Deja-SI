"""Learn from folds 1-8 and score one fold. Fold 9 is for development. Fold 10 is the test.

python evaluate.py 9 | 10 [TASK ...]
"""
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

from data import HERE, TASKS, labels, readings, records
from model import fit_and_score

VERSION, NETWORKS = "v1", ["wang-0", "xresnet101-0"]


def auc(y, p):
    """Mean over labels of the chance that a trace with the label scores above one without it."""
    n, m = y.sum(0), (1 - y).sum(0)
    ok = (n > 0) & (m > 0)
    ranks = rankdata(p[:, ok], axis=0)
    return ((ranks * y[:, ok]).sum(0) - n[ok] * (n[ok] + 1) / 2) / (n[ok] * m[ok])


def resample(y, systems, rounds=1000):
    """Each system's mean AUC on the same redrawn sets of traces."""
    r, out = np.random.default_rng(0), {k: [] for k in systems}
    for _ in range(rounds):
        i = r.integers(0, len(y), len(y))
        for name, p in systems.items():
            out[name].append(auc(y[i], p[i]).mean())
    return {k: np.array(v) for k, v in out.items()}


def score(task, fold_asked, rows, x):
    fold = np.array([int(r["strat_fold"]) for r in rows])
    names, y, kept = labels(rows, task)
    learn, asked = kept & (fold <= 8), kept & (fold == fold_asked)
    systems = {"program": fit_and_score(x[learn], y[learn], x[asked])}
    for net in NETWORKS:
        saved = f"{HERE}/data/rival-{task}-{net}.npz"
        if os.path.exists(saved):
            systems[net] = np.load(saved)[f"fold{fold_asked}"]
    truth, draws = y[asked].astype(int), None
    draws = resample(truth, systems)
    result = {"traces": int(asked.sum()), "labels": len(names)}
    for name, p in systems.items():
        result[name] = {"auc": round(auc(truth, p).mean(), 4),
                        "range": [round(v, 4) for v in np.quantile(draws[name], [.05, .95])]}
        if name != "program":
            gap = draws["program"] - draws[name]
            result[name]["program_ahead_by"] = [round(v, 4) for v in np.quantile(gap, [.025, .5, .975])]
    seen = truth.any(0) & ~truth.all(0)
    result["by_label"] = {n: round(v, 3) for n, v in zip(np.array(names)[seen], auc(truth, systems["program"]))}
    return result


if __name__ == "__main__":
    fold_asked, tasks = int(sys.argv[1]), sys.argv[2:] or TASKS
    rows = records()
    x = readings(rows)
    folder = f"{HERE}/results/{VERSION}-fold{fold_asked}"
    os.makedirs(folder, exist_ok=True)
    for task in tasks:
        result = score(task, fold_asked, rows, x)
        json.dump(result, open(f"{folder}/{task}.json", "w"), indent=1)
        print(f"{task:12s}", {k: v["auc"] if "program" in k else (v["auc"], v["program_ahead_by"])
                              for k, v in result.items() if isinstance(v, dict) and "auc" in v}, flush=True)
