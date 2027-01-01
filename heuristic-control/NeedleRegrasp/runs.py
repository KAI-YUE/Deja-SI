"""Run a policy on many attempts, split over processes."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"


def attempts(job):
    from task import STEPS, Handover
    make, kind, cases = job
    env, out = Handover([kind]), []
    for case in cases:
        seen = env.reset(case)
        policy = make(env)
        for _ in range(STEPS):
            seen, _, _, info = env.step(policy(seen))
        out.append(bool(info["is_success"]))
    return out


def script(env):
    return env.get_oracle_action


def program(env):
    from program import Program
    return Program()


def score(policies, kinds, first, count, workers=12, part=8):
    jobs = [(make, kind, range(i, min(i + part, first + count))) for make in policies.values() for kind in kinds
            for i in range(first, first + count, part)]
    with ProcessPoolExecutor(workers) as pool:
        done = iter(pool.map(attempts, jobs))
        each = len(range(0, count, part))
        return {name: {kind: sum((next(done) for _ in range(each)), []) for kind in kinds} for name in policies}


if __name__ == "__main__":
    from task import KINDS
    first, count, workers = map(int, sys.argv[1:4])  # practice cases start at 1,000,000
    for name, row in score(dict(script=script, program=program), KINDS, first, count, workers).items():
        print(name, {kind: f"{sum(r)}/{len(r)}" for kind, r in row.items()}, flush=True)
