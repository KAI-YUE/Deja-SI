"""The whole program. It looks at the needle at every step and uses only what the networks see."""
import numpy as np

MM = 5e-3  # one millimetre in the simulator
TIP = np.array([10.2, 0, 0]) * MM  # from the wrist to the jaws
LEVEL = np.deg2rad(-30)  # pitch of the receiving hand
BEHIND, AROUND = np.array([-2.7, 0, 0]) * MM, np.array([4, 0, 0]) * MM  # receiving jaws, from the needle point


def toward(gap):
    return (gap / (20 * MM)).clip(-.5, .5)


def turn(angle):
    return np.clip(angle / np.deg2rad(15), -1, 1)


class Program:
    def __init__(self):
        self.phase, self.wait, self.meet = "approach", 0, None
        self.first, self.late, self.sent = None, 0, []

    def __call__(self, seen):
        o, goal = seen["observation"], seen["desired_goal"]
        giver, taker, pitch = o[0:3] + TIP, o[7:10] + TIP, o[11]
        end, held = o[23:26], o[29:32]  # where the taker should grip, and where the giver holds
        across = held - end
        tilt = np.arctan2(-across[2], across[1])
        seen_reach = taker - end

        # Commands may be late. Until the hand first moves, count; then add what is still on its way.
        if self.first is None:
            self.first = taker
        elif self.late == len(self.sent) - 1 and np.abs(taker - self.first).max() < .5 * MM:
            self.late += 1
        for a in self.sent[len(self.sent) - self.late:]:
            end, held = end + a[0:3] * 10 * MM, held + a[0:3] * 10 * MM
            taker, pitch = taker + a[5:8] * 10 * MM, pitch + a[8] * np.deg2rad(15)
            tilt = tilt - a[3] * np.deg2rad(15)
        if self.meet is None:
            self.meet = np.array([held[0], -np.linalg.norm(across) / 2, held[2]])
        reach = taker - end
        missed = max(np.abs(reach[1:]).max(), np.abs(seen_reach[1:]).max()) > 1.5 * MM
        a = np.zeros(10)
        a[4], a[9], a[8] = -1, 1, turn(LEVEL - pitch)
        if self.phase != "carry":
            a[0:3], a[3] = toward(self.meet - end), turn(tilt)

        if self.phase == "approach":
            a[5:8] = toward(BEHIND - reach)
            if missed and abs(reach[1]) < 12 * MM and abs(reach[2]) < 20 * MM and reach[0] > -1.5 * MM:
                a[:] = [0, 0, 0, 0, -1, -.5, 0, 0, 0, 1]  # the needle moved inside the jaws: back straight out
            if (np.abs(reach - BEHIND).max() < .6 * MM and abs(tilt) < .05 and abs(LEVEL - pitch) < .05
                    and np.abs(self.meet - end).max() < MM):
                self.phase = "surround"
        elif self.phase == "surround":
            a[5:8] = toward(AROUND - reach)
            if missed or abs(tilt) > .1:
                self.phase = "approach"
            elif abs(reach[0] - AROUND[0]) < .4 * MM:
                self.phase, self.wait = "close", 0
        elif self.phase == "close":
            a[9] = -1
            self.wait += 1
            if missed:
                self.phase = "approach"
            elif self.wait > 1 + self.late:
                self.phase, self.wait = "carry", 0
        else:
            a[4], a[9] = 1, -1
            self.wait += 1
            if self.wait < 10:  # open and pull straight back, and only then aside, or the needle comes along
                a[0:3] = [-1, 0, 0] if self.wait < 4 else [-.5, .5, 0]
            if self.wait > 5:
                a[5:8] = toward(goal - end)
        self.sent.append(a)
        return a
