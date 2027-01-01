"""The test: fresh attempts that no policy, trained or written, has met. Usage: python evaluate.py SEED [COUNT] [WORKERS]"""
import glob
import json
import os
import sys
from functools import partial

from runs import program, score, script
from task import HERE, KINDS


def network(path, env):
    from rival import load
    return load(env, path)


if __name__ == "__main__":
    seed, count, workers = (list(map(int, sys.argv[1:])) + [200, 12][len(sys.argv) - 2:])
    saved = sorted(glob.glob(f"{HERE}/data/*_*_[0-9].pt"))
    policies = dict(script=script, program=program)
    policies.update({os.path.basename(path)[:-3]: partial(network, path) for path in saved})
    table = {}
    for name, policy in policies.items():
        row = score({name: policy}, KINDS, seed * 10 ** 5, count, workers)[name]
        table[name] = {kind: sum(wins) for kind, wins in row.items()}
        print(name, table[name], "of", count, flush=True)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    json.dump(dict(seed=seed, count=count, success=table), open(f"{HERE}/results/seed{seed}.json", "w"), indent=1)
