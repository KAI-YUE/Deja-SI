"""Scores a player on attempts numbered SEED, SEED + 1, ... Usage: python evaluate.py TASK SEED [COUNT]"""
import json
import os
import sys

import envpool
import numpy as np

from program import PLAYERS

TASKS = dict(reach="FetchReach-v4", push="FetchPush-v4", pick="FetchPickAndPlace-v4", slide="FetchSlide-v4")
# EnvPool 1.4.0 starts FetchSlide in the wrong place. This is the official start.
# https://github.com/sail-sg/envpool/issues/467
OPTIONS = dict(slide=dict(initial_slide0=.05))
STEPS, AT_ONCE = 50, 100  # an arm takes about 15 MB


def play(task, seeds, **settings):
    env = envpool.make_gymnasium(TASKS[task], num_envs=len(seeds), seed=seeds, num_threads=8,
                                 max_episode_steps=STEPS, **OPTIONS.get(task, {}))
    seen, _ = env.reset()
    player, total = PLAYERS[task](**settings), np.zeros(len(seeds))
    for t in range(STEPS):
        seen, reward, _, _, info = env.step(np.clip(player(seen, t), -1, 1).astype(np.float32))
        total += reward
    env.close()
    return total, info["is_success"] > .5


def score(task, seed, count, **settings):
    seeds = list(range(seed, seed + count))
    parts = [play(task, seeds[k:k + AT_ONCE], **settings) for k in range(0, count, AT_ONCE)]
    return [np.concatenate(x) for x in zip(*parts)]


if __name__ == "__main__":
    task, seed, count = sys.argv[1], int(sys.argv[2]), int((sys.argv + [1000])[3])
    total, success = score(task, seed, count)
    result = dict(task=TASKS[task], seed=seed, count=count, mean=round(total.mean(), 3),
                  standard_error=round(total.std(ddof=1) / count ** .5, 3), success=round(float(success.mean()), 4))
    print(result)
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/{task}_{seed}.json", "w") as f:
        json.dump(dict(result, returns=total.astype(int).tolist()), f)
