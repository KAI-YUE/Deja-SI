"""Record 100 successful attempts for the networks to learn from, as the paper does.
Usage: python demos.py original | mixed"""
import sys

import numpy as np

from runs import program, script


def record(job):
    from task import KINDS, STEPS, Handover
    which, first = job
    env, out = Handover(["original"] if which == "original" else list(KINDS)), []
    for case in range(first, first + 12):
        seen = env.reset(case)
        policy = (script if which == "original" else program)(env)
        obs, acs = [seen], []
        for _ in range(STEPS):
            acs.append(np.clip(policy(seen), -1, 1))
            seen, _, _, info = env.step(acs[-1])
            obs.append(seen)
        if info["is_success"]:
            out.append((obs, acs))
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    which = sys.argv[1]
    with ProcessPoolExecutor(6) as pool:
        good = sum(pool.map(record, [(which, 2 * 10 ** 6 + 12 * i) for i in range(12)]), [])[:100]
    assert len(good) == 100
    np.savez_compressed(f"data/demos_{which}.npz", obs=np.array([g[0] for g in good], dtype=object),
                        acs=np.array([g[1] for g in good]))
