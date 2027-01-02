"""The four players. Each sees a batch of public observations and the step number, and returns one action per arm.

An observation holds the hand (0:3), the object (3:6), the fingers (9:11), the object's velocity relative to the
hand (14:17) and the hand's velocity (20:23). Velocities are in metres per step. Lengths are in metres.
"""
import os
from itertools import combinations_with_replacement

import numpy as np

STEP = .0326  # how far the hand moves in one step at full command
TABLE = .42  # height of the hand when the fingers are down


def unit(a):
    return np.clip(a, -1, 1)


class Hand:
    """Tracks how far the hand moved beyond what was asked for."""

    def drift(self, hand, t):
        if t == 0:
            self.before, self.sent = hand.copy(), np.zeros((len(hand), 3))
        extra = np.clip(hand - self.before - STEP * self.sent, -.03, .03) * (t > 0)
        self.before = hand.copy()
        return extra


class Reach:
    def __call__(self, seen, t):
        hand = seen["observation"][:, :3]
        action = np.zeros((len(hand), 4))
        action[:, :3] = (seen["desired_goal"] - hand) / STEP
        return action


class Push(Hand):
    """Go behind the cube, lower the closed fingers, push, and let go early enough for the cube to slide the rest."""
    LOOK = .7561  # steps to look ahead along the cube's motion
    BEHIND, CORNER = .05067, .5662  # where to start pushing; further back when the corner faces us
    BOX, SKIM, RISE = .04106, .04777, .05367  # half-width the hand keeps clear of: in the air, on the table, rising
    HIGH, CLEAR, DIVE, LOW = .48619, .46685, .46959, .4406  # heights
    DROP = .04931  # start going down this close to the starting point
    NEAR, CONE = .01643, .57  # what counts as being behind the cube
    SIDE = .27304  # how hard to steer back onto the line
    FRICTION, EXTRA, DONE = .00936, .00453, .034
    TILT = .00951  # the push may be this far off centre if the hand gets there sooner

    def __init__(self, **other):
        self.__dict__.update(other)

    def __call__(self, seen, t):
        o, goal = seen["observation"], seen["desired_goal"][:, :2]
        n, hand, now = len(o), o[:, :3], o[:, 3:5]
        cube = now + (o[:, 14:17] + o[:, 20:23])[:, :2] * self.LOOK
        drift = self.drift(hand, t)
        way = goal - cube
        far = np.linalg.norm(way, axis=1)
        way = self.shortcut(way / np.maximum(far, 1e-6)[:, None], far, hand[:, :2] - cube)

        reach = hand[:, :2] - cube
        along = (reach * way).sum(1)
        side = reach - along[:, None] * way
        off = np.linalg.norm(side, axis=1)
        corner = 1 / np.maximum(np.abs(way).max(1), .7)
        start = cube - way * (self.BEHIND * (1 + self.CORNER * (corner - 1)))[:, None]
        action = np.zeros((n, 4))
        action[:, :2] = (start - hand[:, :2] - drift[:, :2]) / STEP

        def over(where, width):
            return (np.abs(where - now) < width).all(1)

        behind = (along < -self.NEAR) & (off < -along * self.CONE)
        above = over(hand[:, :2], self.BOX)
        push = behind & (hand[:, 2] < self.LOW)
        close = np.abs(start - hand[:, :2]).max(1) < self.DROP
        next_above = over(hand[:, :2] + unit(action[:, :2]) * STEP + drift[:, :2], self.BOX)
        down = behind & (~above | push) | close & ~next_above & (~above | (hand[:, 2] > self.DIVE))

        # Stay on the table when the cube is not in the way.
        blocked, place = np.zeros(n, bool), hand[:, :2].copy()
        for _ in range(12):
            place = place + np.clip(start - place, -STEP, STEP)
            blocked |= over(place, self.SKIM)
        down |= ~blocked & ~above
        action[:, 2] = (np.where(down, TABLE, self.HIGH) - hand[:, 2]) / STEP

        # Never touch the cube by accident.
        rising = (hand[:, 2] < self.CLEAR) & (action[:, 2] > .5)
        width = np.where(rising, self.RISE, self.BOX)[:, None]
        touch = (~push & (hand[:, 2] + unit(action[:, 2]) * STEP < self.CLEAR)
                 & over(hand[:, :2] + unit(action[:, :2]) * STEP, width))
        action[touch, :2] = 0
        action[touch & above, 2] = 1

        speed = np.sqrt(2 * self.FRICTION * np.maximum(far + self.EXTRA, 0)) / STEP
        v = way * np.minimum(speed, 1.42)[:, None] - side * self.SIDE / STEP
        v /= np.maximum(np.abs(v).max(1), 1)[:, None]
        action[push, :2] = v[push]
        action[far < self.DONE, :3] = 0
        self.sent = unit(action[:, :3])
        return action

    def shortcut(self, straight, far, reach):
        """Of nine slightly tilted pushes, take the one whose start is nearest."""
        widest = np.arcsin(np.minimum(.8, self.TILT / np.maximum(far, 1e-6)))
        across = np.c_[-straight[:, 1], straight[:, 0]]
        free = (reach * straight).sum(1) > -np.abs((reach * across).sum(1)) * 1.2
        way, best = straight.copy(), np.full(len(far), 9.)
        for f in np.linspace(-1, 1, 9):
            c, s = np.cos(widest * f), np.sin(widest * f)
            tilted = np.c_[c * straight[:, 0] - s * straight[:, 1], s * straight[:, 0] + c * straight[:, 1]]
            cost = np.abs(-tilted * self.BEHIND - reach).max(1) + 1e-3 * abs(f)
            better = free & (cost < best)
            best[better], way[better] = cost[better], tilted[better]
        return way


class Pick:
    """Slide the open fingers around the cube from the side or above, close on arrival, and carry it to the goal."""
    LONG, WIDE = .2, .04629  # the open fingers fit from any distance along x, but only this close along y
    HOVER, SLOPE, BASE = .06086, .86212, .04447  # height to keep until they fit
    GRAB = .00434  # grip a little above the cube's centre
    AHEAD, NEAR, NEAR_Z = 1.60013, .02073, .02387  # close when the cube will be this near
    GRIP, KEEP = .02749, .04008  # the cube is held when the fingers stop here and it is still this near
    SHORT = .02412  # stop this far before the goal's centre

    def __init__(self, **other):
        self.__dict__.update(other)

    def __call__(self, seen, t):
        o, goal = seen["observation"], seen["desired_goal"]
        cube, reach = o[:, 3:6], o[:, :3] - o[:, 3:6]
        reach[:, 2] -= self.GRAB
        action = np.zeros((len(o), 4))
        action[:, 3] = 1
        action[:, :2] = -reach[:, :2] / STEP
        gap = np.maximum(np.maximum(np.abs(reach[:, 0]) - self.LONG, np.abs(reach[:, 1]) - self.WIDE), 0)
        height = np.where(gap > 0, np.minimum(self.HOVER, gap * self.SLOPE + self.BASE), 0)
        action[:, 2] = (height - reach[:, 2]) / STEP

        soon = np.abs(reach + unit(action[:, :3]) * STEP * self.AHEAD)
        close = (soon[:, :2].max(1) < self.NEAR) & (soon[:, 2] < self.NEAR_Z)
        held = close & (o[:, 9:11].mean(1) < self.GRIP) & (np.abs(reach).max(1) < self.KEEP)
        way = goal - cube
        way = way * np.maximum(1 - self.SHORT / np.maximum(np.linalg.norm(way, axis=1), 1e-6), 0)[:, None]
        action[close, 3] = -1
        action[held, :3] = (way / STEP)[held]
        return action


# Sliding. Friction takes the same speed from the puck at every step, from the faster axis first and then from both.
FRICTION = .00158


def coast(v):
    """Where a puck launched at v stops."""
    x = np.abs(v)
    hi, lo, first = x.max(1), x.min(1), x[:, 0] >= x[:, 1]
    a, b = (hi ** 2 + lo ** 2) / (2 * FRICTION), hi * lo / FRICTION
    return np.where(first[:, None], np.c_[a, b], np.c_[b, a]) * np.sign(v)


def launch(way):
    """The velocity that stops exactly there: the inverse of coast."""
    x = np.abs(way)
    hi, lo, first = x.max(1), x.min(1), x[:, 0] >= x[:, 1]
    r, s = np.sqrt(2 * FRICTION * (hi + lo)), np.sqrt(2 * FRICTION * (hi - lo))
    return np.where(first[:, None], np.c_[(r + s) / 2, (r - s) / 2], np.c_[(r - s) / 2, (r + s) / 2]) * np.sign(way)


def cubic(*features):
    """All products of up to three features."""
    f = np.stack(np.broadcast_arrays(*features), -1)
    terms = [np.prod(f[..., list(k)], axis=-1) for d in (1, 2, 3) for k in
             combinations_with_replacement(range(f.shape[-1]), d)]
    return np.stack([np.ones(f.shape[:-1])] + terms, -1)


with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "formulas.npz")) as saved:
    FITTED = {name: saved[name] for name in saved}


def grid(*axes):
    return [x.ravel() for x in np.meshgrid(*axes, indexing="ij")]


FLAT = grid(np.linspace(.35, 1, 40), np.linspace(-1, 1, 41))  # hand commands to choose from: main, side
RISING = grid(np.linspace(.3, 1, 15), np.linspace(-1, 1, 21), np.linspace(.2, 1, 3))  # main, side, up
TOUCH = np.array([.038, .042])  # hand to puck centre when they meet, along x and y


def flat_hit(axis, sign, gap, off, hand, drift=(0, 0)):
    """Launch velocity for every flat command. gap: hand to puck along the hit. off: hand's sideways offset."""
    side = 1 if off >= 0 else -1
    centred = abs(off) < .0145
    name = f"flat {'xy'[axis]} " + ("centre" if centred else "right" if axis == 0 or side > 0 else "left")
    m = 1 if centred else side
    main, across = FLAT[0] + drift[axis] * sign / STEP, FLAT[1] + drift[1 - axis] / STEP
    x, y = (hand[0] - 1.) * 5, (hand[1] - .75) * 5
    if axis == 0:  # mirrored, so that the offset is always positive
        shape = across * m, (off * m - .025) / .01, x, y * m
    else:
        shape = across, (off - m * .025) / .01, x, y * sign
    terms = cubic((gap - .055) / .02, (main - .7) * 2, *shape)
    v = np.zeros((len(main), 2))
    v[:, axis] = terms @ FITTED[name][0] * sign * STEP
    v[:, 1 - axis] = terms @ FITTED[name][1] * (m if axis == 0 else 1) * STEP
    return v


def rising_hit(gap, off, hand):
    """Launch velocity for every forward hit that also lifts the hand."""
    edge = abs(off) > .0145
    m = np.sign(off) if edge else 1.
    main, across, up = RISING
    terms = cubic((gap - .043) / .004, (main - .85) / .15, across * m, (off * m - .022 * edge) / .01,
                  (hand[2] - .42) / .002, up * 2.5 - 1.5, (hand[0] - .95) * 5, (hand[1] - .75) * 5 * m)
    fitted = FITTED["rising edge" if edge else "rising centre"]
    return np.c_[terms @ fitted[0], terms @ fitted[1] * m] * STEP


class Slide(Hand):
    """Choose where to touch the puck, stand there, hit once with the command whose predicted stop is best, and lift."""
    OFFSETS = np.r_[np.linspace(-.033, -.016, 6), np.linspace(-.012, .012, 7), np.linspace(.016, .033, 6)]
    EXTRA = .005  # aim slightly beyond the goal
    GAP, GAP_RISING = .014, .005  # room left between hand and puck before the hit
    BOX, BOX_RISING = .045, .036  # half-width the hand keeps clear of
    HIGH, CLEAR = .478, .466
    NEAR = .04  # start going down this close to the starting point
    CALM, SURE, WAIT = .003, .02, 4  # hit when the hand is this still and the predicted miss this small, or after waiting
    AWAY = 5  # steps to stay away after a hit

    def __init__(self, **other):
        self.__dict__.update(other)

    def __call__(self, seen, t):
        o, goal = seen["observation"], seen["desired_goal"][:, :2]
        n, hand, puck = len(o), o[:, :3], o[:, 3:5]
        every = np.arange(n)
        drift = self.drift(hand, t)
        if t == 0:
            self.axis, self.sign, self.off, self.rising = np.zeros(n, int), np.ones(n), np.zeros(n), np.zeros(n, bool)
            self.planned, self.still, self.since = np.zeros((n, 2)), np.zeros(n, int), np.full(n, 99)
        v = (o[:, 14:17] + o[:, 20:23])[:, :2]
        speed = np.linalg.norm(v, axis=1)
        far = np.linalg.norm(goal - puck, axis=1)
        way = (goal - puck) * (1 + self.EXTRA / np.maximum(far, .05))[:, None]
        stale = (t == 0) | (np.linalg.norm(way - self.planned, axis=1) > .01) & (speed < .002)
        for k in np.flatnonzero(stale):
            self.plan(k, puck[k], way[k])

        axis, other, sign = self.axis, 1 - self.axis, self.sign
        start = puck.copy()
        start[every, axis] -= sign * (TOUCH[axis] + np.where(self.rising, self.GAP_RISING, self.GAP))
        start[every, other] += self.off
        box = np.c_[np.where(self.rising, self.BOX_RISING, self.BOX), np.full(n, self.BOX)]
        action = np.zeros((n, 4))
        action[:, :2] = (start - hand[:, :2] - drift[:, :2]) / STEP
        error = np.abs(start - hand[:, :2]).max(1)
        above = (np.abs(hand[:, :2] - puck) < box).all(1)
        ready = (hand[:, 2] < .43) & (error < .03)
        down = (error < self.NEAR) & ~above | ready
        action[:, 2] = (np.where(down, TABLE, self.HIGH) - hand[:, 2]) / STEP
        after = hand[:, :2] + unit(action[:, :2]) * STEP + drift[:, :2]
        touch = (hand[:, 2] + unit(action[:, 2]) * STEP < self.CLEAR) & (np.abs(after - puck) < box).all(1) & ~ready
        action[touch, :2] = -drift[touch, :2] / STEP
        action[touch & above, 2] = 1

        gap = (puck[every, axis] - hand[every, axis]) * sign
        room = gap - TOUCH[axis]
        self.still = np.where(ready & (error < .01), self.still + 1, 0)
        fits = (room > np.where(self.rising, .001, .006)) & (room < np.where(self.rising, .010, .024))
        calm = np.linalg.norm(o[:, 20:23], axis=1) < self.CALM
        hit = np.zeros(n, bool)
        for k in np.flatnonzero(ready & (speed <= .002) & fits & calm & (far > .045)):
            command, miss = self.choose(k, gap[k], hand[k], puck[k], way[k], drift[k])
            if miss <= self.SURE or self.still[k] >= self.WAIT:
                action[k], hit[k] = command, True

        self.since = np.where(hit, 0, self.since + 1)
        good = np.linalg.norm(goal - puck - coast(v), axis=1) < .05
        rest = ~hit & ((self.since <= self.AWAY) | np.where(speed > .002, good, far < .045))
        action[rest, :2] = -drift[rest, :2] / STEP
        action[rest, 2] = (self.HIGH - hand[rest, 2]) / STEP
        self.sent = unit(action[:, :3])
        return action

    def plan(self, k, puck, way):
        """Hit along the axis that needs more speed, at the offset with the smallest predicted miss."""
        v = launch(way[None])[0]
        axis = int(np.abs(v).argmax())
        sign = np.sign(v[axis]) or 1.
        rising = axis == 0 and sign > 0
        cost = []
        for off in self.OFFSETS:
            gap = TOUCH[axis] + (self.GAP_RISING if rising else self.GAP)
            hand = np.r_[puck, TABLE]
            hand[axis] -= sign * gap
            hand[1 - axis] += off
            v = rising_hit(gap, off, hand) if rising else flat_hit(axis, sign, gap, off, hand)
            across = (RISING if rising else FLAT)[1]
            cost.append((np.linalg.norm(coast(v) - way, axis=1) + .006 * np.abs(across)).min() + .3 * abs(off))
        self.axis[k], self.sign[k], self.rising[k] = axis, sign, rising
        self.off[k], self.planned[k] = self.OFFSETS[np.argmin(cost)], way

    def choose(self, k, gap, hand, puck, way, drift):
        """The best command from where the hand really stands."""
        axis, sign = self.axis[k], self.sign[k]
        off = hand[1 - axis] - puck[1 - axis]
        if self.rising[k]:
            v, commands = rising_hit(gap, off, hand), RISING
        else:
            v, commands = flat_hit(axis, sign, gap, off, hand, drift), FLAT
        miss = np.linalg.norm(coast(v) - way, axis=1) + .006 * np.abs(commands[1])
        if not self.rising[k]:
            miss = miss + (gap > TOUCH[axis] + .9 * commands[0] * STEP)  # too slow to get there in one step
        best = miss.argmin()
        command = np.zeros(4)
        if self.rising[k]:
            command[:3] = [c[best] for c in commands]
        else:
            command[axis], command[1 - axis] = commands[0][best] * sign, commands[1][best]
            command[2] = (TABLE - hand[2]) / STEP
        return command, miss[best]


PLAYERS = dict(reach=Reach, push=Push, pick=Pick, slide=Slide)
