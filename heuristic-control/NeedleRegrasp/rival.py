"""The neural opponent: DEX (ICRA 2023), trained with its authors' code and settings.
Usage: python rival.py original|mixed SEED [dex|memory]   trains for 100,000 steps, under an hour alone

`memory` is the same method, but the network is also given the last step's view and its last two actions.
The program remembers what it sent, and late commands can't be noticed without that."""
import sys
import time
import types

import numpy as np
import torch
import yaml

from task import HERE, KINDS, STEPS, Handover


def module(name, **content):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(content)


class Alone:
    """Their code can spread over machines. Here each training run is one process."""
    Get_rank = staticmethod(lambda: 0)
    Get_size = staticmethod(lambda: 1)
    Bcast = staticmethod(lambda *a, **k: None)

    @staticmethod
    def Allreduce(x, out, op=None):
        out[...] = x


sys.path.insert(0, f"{HERE}/data/DEX")
module("mpi4py", MPI=types.SimpleNamespace(COMM_WORLD=Alone, SUM=None))
quiet = types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
module("dex.components.logger", logger=quiet, Logger=None, WandBLogger=None)

from dex.agents.dex import DEX  # noqa: E402
from dex.modules.replay_buffer import HerReplayBuffer, get_buffer_sampler  # noqa: E402
from dex.utils.general_utils import AttrDict, set_seed_everywhere  # noqa: E402
from dex.utils.rl_utils import ReplayCache  # noqa: E402


def same_sum_faster(self, obs, obs_demo, action_demo):
    """`compute_propagated_actions` of DEX without its loop over the batch."""
    near, at = torch.cdist(obs, obs_demo).topk(self.k, dim=1, largest=False)
    return (torch.softmax(-near, 1)[:, :, None] * action_demo[at]).sum(1)


slow_sum, DEX.compute_propagated_actions = DEX.compute_propagated_actions, same_sum_faster


class View:
    """What the network is shown. With memory, recent steps are added to the observation."""

    def __init__(self, memory):
        self.memory, self.size = memory, 35 + memory * 55

    def start(self, seen):
        self.last, self.acts = seen["observation"], [np.zeros(10), np.zeros(10)]
        return self.show(seen)

    def next(self, seen, act):
        self.acts = [self.acts[1], np.array(act, float)]
        return self.show(seen)

    def show(self, seen):
        now = seen["observation"]
        if self.memory:
            seen = {**seen, "observation": np.concatenate([now, now - self.last, *self.acts])}
        self.last = now
        return seen


def build(env, which, device):
    config = yaml.safe_load(open(f"{HERE}/data/DEX/dex/configs/agent/dex.yaml"))
    config = AttrDict({k: float(v) if isinstance(v, str) and v[:1].isdigit() else v for k, v in config.items()})
    config.sampler, config.device = AttrDict(config.sampler), device
    shape = AttrDict(obs=View(which == "memory").size, achieved_goal=3, goal=3, act=10, max_timesteps=STEPS, max_action=1.,
                     act_rand_sampler=env.action_space.sample)
    sampler = get_buffer_sampler(env, config.sampler)
    return DEX(shape, sampler, config), shape, sampler


def train(kinds, seed, which, steps=100_000):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.zeros(1, device=device)  # take the graphics card before the simulator does, or the driver may refuse
    env = Handover(list(KINDS) if kinds == "mixed" else ["original"])
    env.case = 10 ** 7 * (seed + 1)
    agent, shape, sampler = build(env, which, device)
    own, demo = [HerReplayBuffer(buffer_size=100_000, env_params=shape, batch_size=128, sampler=sampler)
                 for _ in range(2)]
    view = View(which == "memory")
    shown = np.load(f"{HERE}/data/demos_{kinds}.npz", allow_pickle=True)
    for buffer in (own, demo):
        cache = ReplayCache(STEPS)
        for obs, acs in zip(shown["obs"], shown["acs"]):
            cache.store_obs(view.start(obs[0]))
            for i in range(STEPS):
                cache.store_transition(view.next(obs[i + 1], acs[i]), acs[i], i == STEPS - 1)
            episode = cache.pop()
            buffer.store_episode(episode)
            if buffer is demo:
                agent.update_normalizer(episode)
    set_seed_everywhere(seed)
    env.action_space.seed(seed)
    start, wins, cache = time.time(), [], ReplayCache(STEPS)
    for episode in range(steps // STEPS):
        seen = view.start(env.reset())
        cache.store_obs(seen)
        for i in range(STEPS):
            act = env.action_space.sample() if episode * STEPS < 1000 else agent.get_action(seen, noise=True)
            seen, _, _, info = env.step(act)
            seen = view.next(seen, act)
            cache.store_transition(seen, act, i == STEPS - 1)
        wins.append(float(info["is_success"]))
        roll = cache.pop()
        own.store_episode(roll)
        agent.update_normalizer(roll)
        if episode * STEPS >= 1000:
            agent.update(own, demo)
        if episode % 50 == 49 or episode == 4:
            print(episode + 1, "attempts, recent success", round(np.mean(wins[-50:]), 2), "after",
                  round(time.time() - start), "s", flush=True)
        if episode % 400 == 399:
            torch.save(dict(net=agent.state_dict(), o=agent.o_norm, g=agent.g_norm, which=which),
                       f"{HERE}/data/{which}_{kinds}_{seed}.pt")


def load(env, path):
    torch.set_num_threads(1)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    agent, _, _ = build(env, saved["which"], "cpu")
    agent.load_state_dict(saved["net"])
    agent.o_norm, agent.g_norm = saved["o"], saved["g"]
    view, last = View(saved["which"] == "memory"), []

    def policy(seen):
        shown = view.next(seen, last[-1]) if last else view.start(seen)
        last.append(agent.get_action(shown, noise=False))
        return last[-1]
    return policy


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), (sys.argv + ["dex"])[3])
