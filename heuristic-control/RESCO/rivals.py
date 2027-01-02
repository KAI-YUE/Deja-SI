"""The other players: RESCO's two rules, and networks trained with RESCO. Uses RESCO (GPL-3.0)."""
import glob
import io
import zipfile

import numpy as np


class Rule:
    """RESCO's "max wave" and "max pressure".

    In the version used here they pass the number of a pair of directions where the number of a
    phase is expected, and stop with an error on four of the six maps. Here the numbers are
    translated, as in the version 1.0 that goes with the paper.
    """

    def __init__(self, kind):
        self.state = {"wave": "wave", "pressure": "mplight"}[kind]

    def start(self, signals):
        from resco_benchmark.config.config import config
        from resco_benchmark.mdp_options import states
        number = lambda d: config.directions[d] if isinstance(d, str) else d
        self.look = getattr(states, self.state)
        self.pairs = [(number(a), number(b)) for a, b in config["phase_pairs"]]
        self.valid = {}
        for name in signals:
            table = (config["pair_to_act_map"] or {}).get(name)
            if table is None:
                table = {i: i for i in range(len(self.pairs))}
            # one entry of ingolstadt21 is written "5:1" instead of "5: 1"
            self.valid[name] = dict(map(int, pair.split(":")) if act is None else (int(pair), int(act))
                                    for pair, act in table.items())

    def act(self, signals, seen):
        out = {}
        for name, values in self.look(signals).items():
            values = np.asarray(values).ravel()[0 if self.state == "wave" else 1:]
            size = [values[a] + values[b] for a, b in self.pairs]
            out[name] = self.valid[name][max(self.valid[name], key=lambda pair: size[pair])]
        return out


class Network:
    """A finished RESCO run of IDQN: one network for each light, now without random actions."""

    def __init__(self, folder):
        self.file = glob.glob(f"{folder}/**/git_FINAL/*.zip", recursive=True)[0]

    def start(self, signals):
        import torch
        from resco_benchmark.agents.action_value.pfrl_dqn import build_q_network
        from resco_benchmark.utils.utils import compute_safe_id
        torch.set_num_threads(1)
        self.nets = {}
        with zipfile.ZipFile(self.file) as run:
            for name in signals:
                place = next(n for n in run.namelist() if n.endswith(f"agt_{compute_safe_id(name)}.pt"))
                weights = torch.load(io.BytesIO(run.read(place)), map_location="cpu", weights_only=False)["model_state_dict"]
                last = weights[[k for k in weights if k.endswith("bias")][-1]]
                self.nets[name] = weights, len(last)
        self.build, self.ready = build_q_network, False

    def act(self, signals, seen):
        import torch
        if not self.ready:
            for name, (weights, actions) in self.nets.items():
                net = self.build(np.asarray(seen[name]).shape, actions)
                net.load_state_dict(weights)
                self.nets[name] = net
            self.ready = True
        with torch.no_grad():
            return {name: int(net(torch.tensor(np.asarray(seen[name], np.float32))[None]).greedy_actions)
                    for name, net in self.nets.items()}
