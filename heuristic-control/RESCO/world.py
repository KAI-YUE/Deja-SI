"""One map of the RESCO benchmark with a chosen seed. Uses RESCO (GPL-3.0), which is fetched, not included.

One process can hold one map, because the simulator and RESCO's settings are global.
"""
import fcntl
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESCO = os.path.realpath(f"{HERE}/data/RESCO/resco_benchmark")
MAPS = ["ingolstadt1", "ingolstadt7", "ingolstadt21", "cologne1", "cologne3", "cologne8"]


class World:
    def __init__(self, name, agent="MAXWAVE", state="wave"):
        """`flow:0` is the traffic of the original paper. RESCO's present default changes where cars enter."""
        self.folder, self.seed = tempfile.mkdtemp(prefix="resco"), 0
        arguments, sys.argv = sys.argv, ["main.py", "@" + name, "@" + agent, "log_dir:" + self.folder, "flow:0"]
        os.chdir(RESCO)
        sys.path.insert(0, os.path.dirname(RESCO))
        screen = os.dup(1)
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        try:
            with open(f"{tempfile.gettempdir()}/resco.lock", "w") as lock:  # its settings file dislikes crowds
                fcntl.flock(lock, fcntl.LOCK_EX)
                from resco_benchmark.config.config import config
            from resco_benchmark.mdp_options import rewards, states
            from resco_benchmark.multi_signal import MultiSignal
            config.route, config.network = (os.path.join(RESCO, str(p)) for p in (config.route, config.network))
            world = self

            class Seeded(MultiSignal):
                def build_sumo_cmd(self):
                    command = list(super().build_sumo_cmd())
                    i = command.index("--random")
                    command[i:i + 2] = ["--seed", str(world.seed)]
                    return command

            self.config, self.env = config, Seeded(getattr(states, state), rewards.wait)
        finally:
            os.dup2(screen, 1)
            sys.argv, sys.stdout, sys.stderr = arguments, sys.__stdout__, sys.__stderr__  # RESCO redirects them

    def hour(self, player, seed):
        """Mean delay in seconds per car over one hour, and the number of cars.

        Counts cars that had not arrived, and time spent waiting to enter the map.
        """
        self.seed = int(seed)
        seen, _ = self.env.reset()
        player.start(self.env.signals)
        done = False
        while not done:
            seen, _, done, _, _ = self.env.step(player.act(self.env.signals, seen))
        self.env.sumo_close()
        self.env.sumo_cmd = None
        file = f"{self.config.run_path}tripinfo_{self.env.cumulative_episode}.xml"
        trips = [t for t in ET.parse(file).getroot() if t.tag == "tripinfo"]
        os.remove(file)
        self.env.sumo_start()  # RESCO expects a running simulation when it resets
        return float(np.mean([float(t.get("timeLoss")) + float(t.get("departDelay")) for t in trips])), len(trips)

    def close(self):
        self.env.close()
        shutil.rmtree(self.folder, ignore_errors=True)
