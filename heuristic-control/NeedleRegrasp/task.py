"""SurRoL's NeedleRegrasp, unchanged or with a disturbance. One hand passes a suture needle to the other."""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f"{HERE}/stand_ins", f"{HERE}/data/SurRoL"]
warnings.filterwarnings("ignore")

import pybullet as p  # noqa: E402
import surrol.tasks.needle_regrasp_bimanual as original  # noqa: E402

STEPS = 50  # the limit SurRoL registers; success is judged at the last step
MM = 5e-3  # one millimetre in the simulator, which is scaled up five times

# slip: the needle turns in the jaws by this many degrees, once, at a random early moment
# sight: the needle is seen this many millimetres off, the same way for the whole attempt
# late: commands are carried out this many steps late
KINDS = {"original": {}, "slip 20": dict(slip=20), "slip 40": dict(slip=40), "sight": dict(sight=2),
         "late": dict(late=1), "all three": dict(slip=20, sight=1, late=1)}


class Handover(original.NeedleRegrasp):
    _max_episode_steps = STEPS

    def __init__(self, kinds=("original",)):
        self.kinds, self.case, self.off = list(kinds), 0, np.zeros(3)
        self.slip = self.late = 0
        super().__init__()

    def reset(self, case=None):
        self.case = self.case + 1 if case is None else case
        dice = np.random.default_rng([self.case, 77])
        self.kind = self.kinds[dice.integers(len(self.kinds))]
        want = {"slip": 0, "sight": 0, "late": 0, **KINDS[self.kind]}
        self.late, self.slip = want["late"], want["slip"] * dice.choice([-1, 1])
        off = dice.normal(size=3)
        self.off = off / np.linalg.norm(off) * want["sight"] * MM
        self.slip_at, self.clock, self.queue = int(dice.integers(3, 21)), 0, []
        np.random.seed(self.case % 2 ** 32)
        return super().reset()

    def _sample_goal_callback(self):
        """The built-in script plans its path here, so it must see the needle where the others do."""
        true = original.get_link_pose
        original.get_link_pose = lambda body, link: (
            tuple(np.array(true(body, link)[0]) + self.off * (body == self.obj_id)), true(body, link)[1])
        try:
            super()._sample_goal_callback()
        finally:
            original.get_link_pose = true

    def _get_obs(self):
        seen = super()._get_obs()
        for start in (14, 17, 20, 23, 29):  # every entry that holds a place on the needle
            seen["observation"][start:start + 3] += self.off
        seen["achieved_goal"] += self.off
        return seen

    def _turn_needle(self):
        """Turn the needle in its own plane about the jaws that hold it. False if nothing holds it."""
        if self._contact_constraint is None:
            return False
        hand = self.psm1 if self._activated == 0 else self.psm2
        tip = np.array(original.get_link_pose(hand.body, hand.TIP_LINK_INDEX)[0])
        place, facing = p.getBasePositionAndOrientation(self.obj_id)
        axis = np.array(p.getMatrixFromQuaternion(facing)).reshape(3, 3)[:, 2]
        turn = p.getQuaternionFromAxisAngle(axis.tolist(), np.deg2rad(self.slip))
        matrix = np.array(p.getMatrixFromQuaternion(turn)).reshape(3, 3)
        p.removeConstraint(self._contact_constraint)
        self._contact_constraint = None
        p.resetBasePositionAndOrientation(self.obj_id, tip + matrix @ (np.array(place) - tip),
                                          p.multiplyTransforms([0, 0, 0], turn, [0, 0, 0], facing)[1])
        self._step_callback()  # the hand grips it again
        return True

    def step(self, action):
        self.clock += 1
        self.queue.append(np.array(action, float))
        wait = np.array([0, 0, 0, 0, -1, 0, 0, 0, 0, 1.])
        action = self.queue.pop(0) if len(self.queue) > self.late else wait
        if self.slip and self.clock >= self.slip_at and self._turn_needle():
            self.slip = 0
        seen, _, done, info = super().step(action)
        info["is_success"] = self._is_success(seen["achieved_goal"] - self.off, self.goal)
        return seen, self.compute_reward(seen["achieved_goal"], self.goal, info), done, info
