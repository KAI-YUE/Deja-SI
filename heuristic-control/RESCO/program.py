"""A traffic light that serves, every five seconds, the phase that clears the most waiting per second.

For each phase it asks: if I give green for the next 5 to 40 seconds, how many cars get through,
what is each one worth, and how much time is lost in switching? It measures how fast every lane
really empties, because a left turn through oncoming traffic is often much slower than it looks.
No neural network and no training. The same numbers are used on every map.
"""
import libsumo
import numpy as np

CAR = 7.5  # metres of road taken by one waiting car
HORIZONS = np.array([5., 10, 15, 20, 30, 40])
SETTINGS = dict(
    rate=0.461,       # cars per second from a lane that has nobody to give way to
    switch=3.78,      # seconds lost when the phase changes
    soft=0.53,        # speed of a lane that must give way, compared with a free one
    coming=0.449,     # worth of a car that is still driving, compared with a waiting one
    patience=0.0318,  # extra worth of a car for each second the lane has waited
    most=3.32,        # limit of that extra worth
    rush=1.16,        # extra worth of a lane where somebody has waited more than 90 seconds
    short=2.86,       # extra worth of a lane that is full to its end
    near=0.555,       # how much driving cars count in that
    spill=0.94,       # how strongly to avoid lanes whose next road is full
    room=1.22,        # free places a next road must have, in cars
    entering=0.21,    # how much driving cars count in that
    stay=1.11,        # preference for the phase that is already green
    learn=0.388,      # how fast to believe a measured speed
    forget=0.0285,    # how fast to return to the usual one
)


def leads_to(lane, known, depth=0):
    """The watched lane a car reaches from here while it has no choice of road."""
    if lane in known:
        return {lane}
    onward = [link[0] for link in libsumo.lane.getLinks(lane)]
    return leads_to(onward[0], known, depth + 1) if len(onward) == 1 and depth < 5 else set()


class Junction:
    """What the map says about one light: which lanes go in which phase, and where they lead."""

    def __init__(self, signal, known):
        self.lanes = list(signal.lanes)
        self.length = np.array([signal.lane_lengths[lane] for lane in self.lanes])
        controlled, own = libsumo.trafficlight.getControlledLinks(signal.signal_id), {}
        for i, links in enumerate(controlled):
            for link in links:
                own.setdefault(link[0], []).append(i)
        links = [self.find(lane, own) for lane in self.lanes]
        phases = [signal.green_phases[i] for i in range(len(signal.green_phases))]
        share = lambda phase, sign, which: np.mean([phase[i] == sign for i in which]) if which else 0
        self.free = np.array([[share(p, "G", which) for which in links] for p in phases])      # nobody to give way to
        self.giving_way = np.array([[share(p, "g", which) for which in links] for p in phases])
        self.exits = []
        for lane in self.lanes:
            ways = []
            for link in libsumo.lane.getLinks(lane):
                road = link[0].rsplit("_", 1)[0]
                beside = [f"{road}_{i}" for i in range(libsumo.edge.getLaneNumber(road))]
                reached = set().union(*[leads_to(b, known) for b in beside]) - {lane}
                if reached:
                    ways.append(sorted(reached))
            self.exits.append(ways)

    def find(self, lane, own, depth=0):
        """The light's links that cars in this lane will use, possibly after another short lane."""
        if lane in own:
            return own[lane]
        return [] if depth > 3 else [i for link in libsumo.lane.getLinks(lane) for i in self.find(link[0], own, depth + 1)]


class Program:
    def __init__(self, **settings):
        self.__dict__.update({**SETTINGS, **settings})

    def start(self, signals):
        known = {lane for s in signals.values() for lane in s.lanes}
        self.junctions = {name: Junction(s, known) for name, s in signals.items()}
        self.phase = dict.fromkeys(signals, 0)
        self.queue_before = dict.fromkeys(signals)
        self.usual = {n: self.rate * (j.free + self.soft * j.giving_way) for n, j in self.junctions.items()}
        self.speed = {n: r.copy() for n, r in self.usual.items()}  # cars per second, by phase and lane

    def act(self, signals, _=None):
        seen = {lane: s.observation.lanes[lane] for s in signals.values() for lane in s.lanes}
        full = {lane: min((seen[lane].queued + self.entering * seen[lane].approaching + self.room) * CAR / max(metres, 7), 1)
                for j in self.junctions.values() for lane, metres in zip(j.lanes, j.length)}
        return {name: self.choose(name, s, seen, full) for name, s in signals.items()}

    def choose(self, name, signal, seen, full):
        j, now = self.junctions[name], self.phase[name]
        lanes = [seen[lane] for lane in j.lanes]
        queued = np.array([v.queued for v in lanes], float)
        coming = np.array([v.approaching for v in lanes], float)
        left = np.array([v.departed for v in lanes], float)
        waits = [[car.wait for car in v.vehicles.values()] for v in lanes]
        worth = self.worth(j, queued, coming, waits, full)
        self.watch(name, signal, queued, left)
        cars = queued + self.coming * coming
        through = np.minimum(cars, self.speed[name] * HORIZONS[:, None, None]) * (self.usual[name] > 0)
        lost = np.full((len(HORIZONS), len(j.free)), self.switch)
        lost[:, now] = 0
        gain = ((through * worth).sum(2) / (HORIZONS[:, None] + lost)).max(0)
        gain[now] *= self.stay
        gain = gain.round(9)  # so that ties always break the same way
        if gain.max() > 0:
            self.phase[name] = int(gain.argmax())
        return self.phase[name]

    def worth(self, j, queued, coming, waits, full):
        """The value of getting one car through, lane by lane."""
        total, longest = np.array([sum(w) for w in waits]), np.array([max(w, default=0) for w in waits])
        waited = np.minimum(1 + self.patience * total / np.maximum(queued + coming, 1), self.most)
        forgotten = 1 + self.rush * np.maximum(longest / 90 - 1, 0)
        crowded = 1 + self.short * np.minimum((queued + self.near * coming) * CAR / np.maximum(j.length, 15), 1)
        ahead = np.array([np.mean([min(full[e] for e in way) for way in ways]) if ways else 0. for ways in j.exits])
        blocked = 1 - self.spill * np.clip((ahead - .6) / .4, 0, 1)
        return waited * forgotten * crowded * blocked

    def watch(self, name, signal, queued, left):
        """Learn how fast each lane empties under the green it has now, and slowly forget."""
        speed, usual, phase, before = self.speed[name], self.usual[name], signal.current_phase, self.queue_before[name]
        speed += self.forget * (usual - speed)
        if signal.next_phase in (None, phase) and before is not None and signal.time_in_phase >= 5:
            seen = (usual[phase] > 0) & (before >= 1) & (left < before + 1)
            speed[phase, seen] += self.learn * (np.minimum(left[seen] / 5, .6) - speed[phase, seen])
        self.queue_before[name] = queued
