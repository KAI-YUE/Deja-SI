"""Every player drives the same hours on every map.

python evaluate.py dev|test [PLAYER ...]     players: program wave pressure idqn0 ... idqn4
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = {"dev": range(200, 206), "test": range(1001, 1021)}
PLAYERS = ["program", "wave", "pressure"] + [f"idqn{i}" for i in range(5)]
VERSION, AT_ONCE = "v1", 10


def drive(name, player, seeds):
    from program import Program
    from rivals import Network, Rule
    from world import World
    if player.startswith("idqn"):
        world, who = World(name, "IDQN", "drq"), Network(f"{HERE}/data/networks/IDQN-{name}-{player[4:]}")
    else:
        world, who = World(name), Program() if player == "program" else Rule(player)
    delays = []
    for seed in seeds:
        delay, cars = world.hour(who, seed)
        delays.append(round(delay, 3))
    world.close()
    print("@@" + json.dumps(delays), flush=True)


def ask(job):
    done = subprocess.run([sys.executable, "-B", __file__, "drive", *job], capture_output=True, text=True)
    found = [line for line in done.stdout.splitlines() if line.startswith("@@")]
    if not found:
        raise RuntimeError(f"{job}: {done.stderr[-800:]}")
    print(job[0], job[1], np.round(np.mean(json.loads(found[0][2:])), 2), flush=True)
    return json.loads(found[0][2:])


if __name__ == "__main__":
    if sys.argv[1] == "drive":
        drive(sys.argv[2], sys.argv[3], map(int, sys.argv[4].split(",")))
        sys.exit()
    maps = ["ingolstadt21", "ingolstadt7", "cologne8", "cologne3", "cologne1", "ingolstadt1"]
    seeds, players = list(SEEDS[sys.argv[1]]), sys.argv[2:] or PLAYERS
    half = len(seeds) // 2
    parts = [",".join(map(str, seeds[:half])), ",".join(map(str, seeds[half:]))]
    # the biggest map takes hours to train on, so only the first three runs are used there
    skip = {("ingolstadt21", "idqn3"), ("ingolstadt21", "idqn4")}
    jobs = [(m, p, part) for m in maps for p in players for part in parts if (m, p) not in skip]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        answers = list(pool.map(ask, jobs))
    result = {m: {} for m in maps}
    for (m, p, _), delays in zip(jobs, answers):
        result[m].setdefault(p, []).extend(delays)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    json.dump({"seeds": seeds, "seconds_of_delay_per_car": result},
              open(f"{HERE}/results/{VERSION}-{sys.argv[1]}.json", "w"), indent=1)
