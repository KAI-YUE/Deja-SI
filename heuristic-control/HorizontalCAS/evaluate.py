"""Fly every system through the same encounters. Usage: python evaluate.py SEED [COUNT]"""
import json
import os
import sys

import torch

from encounters import KINDS, WEATHER, fly, starts
from opponents import HERE, Networks, Table
from program import HIT, SPEED, guard, has_escape, program

if __name__ == "__main__":
    seed, n = int(sys.argv[1]), int((sys.argv + [10000])[2])
    networks = Networks()
    systems = {"table": Table(), "networks": networks, "networks with guard": lambda *s: guard(networks(*s), *s),
               "program": program}
    result = {}
    for k, kind in enumerate(KINDS):
        start = starts(kind, n, seed + k)
        x, y, p, tau = [a.double() for a in start]
        zero = torch.zeros_like(x)
        way_out = has_escape(x, y, zero, SPEED * torch.cos(p), SPEED * torch.sin(p), zero.long(), tau, HIT)
        for weather, (noise, veer) in WEATHER.items():
            for name, system in systems.items():
                nearest, alert, cost = fly(system, start, seed + 100 + k, noise, veer)
                hit = nearest < HIT
                r = dict(hits=int(hit.sum()), hits_with_way_out=int((hit & way_out).sum()), way_out=int(way_out.sum()),
                         alert_seconds=round(alert.mean().item(), 1), penalty=round(cost.mean().item(), 4),
                         median_nearest=round(nearest.median().item()))
                result[f"{kind}/{weather}/{name}"] = r
                print(f"{kind:15s}{weather:9s}{name:20s}", *r.values(), sep="\t", flush=True)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    json.dump(dict(seed=seed, encounters_each=n, results=result), open(f"{HERE}/results/seed{seed}.json", "w"), indent=1)
