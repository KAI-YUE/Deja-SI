"""Random encounters, flown in the public system's own model: one step a second, and the advice
is followed one second after it is given."""
import numpy as np
import torch

from opponents import CHANCE, TURN, penalty
from program import DEVICE, RATE, SPEED

# flying straight they would pass this close (ft), after this many seconds, and start at least this far apart
KINDS = {"head for a hit": (0, 500, 20, 60, 3000), "seen late": (0, 500, 10, 20, 1500),
         "pass by": (2000, 8000, 20, 60, 3000)}
# random turns as in the public model (0 or 1), and a steady turn of the other aircraft in degrees a second
WEATHER = {"straight": (0, 0), "random": (1, 0), "turning": (1, 1.5)}


def starts(kind, n, seed):
    low, high, soon, late, far = KINDS[kind]
    g, m = np.random.default_rng(seed), 2 * n
    p, when = g.uniform(-np.pi, np.pi, m), g.uniform(soon, late, m)
    miss = g.uniform(low, high, m) * g.choice([-1, 1], m)
    dx, dy = SPEED * np.cos(p) - SPEED, SPEED * np.sin(p)
    v = np.hypot(dx, dy) + 1e-9
    x, y, tau = -dx * when - dy / v * miss, -dy * when + dx / v * miss, np.floor(g.uniform(0, when))
    keep = np.flatnonzero(np.hypot(x, y) >= far)[:n]
    assert len(keep) == n
    return [torch.tensor(a[keep], device=DEVICE, dtype=torch.float32) for a in (x, y, p, tau)]


def fly(policy, start, seed, noise, veer, seconds=80):
    x, y, p, tau = start
    n, g = len(x), torch.Generator(DEVICE).manual_seed(seed)
    q = torch.zeros(n, dtype=torch.long, device=DEVICE)
    nearest, alert, cost = torch.full((n,), 1e9, device=DEVICE), torch.zeros(n, device=DEVICE), torch.zeros(n, device=DEVICE)
    chance = torch.tensor(np.cumsum(CHANCE, 1), device=DEVICE, dtype=torch.float32)
    turn = torch.tensor(TURN, device=DEVICE, dtype=torch.float32)
    side = torch.where(torch.rand(n, generator=g, device=DEVICE) < .5, 1., -1.) * veer * np.pi / 180
    for _ in range(seconds):
        a = policy(x, y, p, q, tau)
        alert += a > 0
        cost += sum(penalty(torch.hypot(x, y), torch.atan2(y, x), p, q, a, tau == 0, torch))
        dice = torch.rand((2, n), generator=g, device=DEVICE)
        own = turn[q, (dice[0][:, None] > chance[q]).sum(1).clamp(max=2)]
        own = RATE[q] + noise * (own - RATE[q])
        other = noise * turn[0, (dice[1][:, None] > chance[0]).sum(1).clamp(max=2)] + side
        dx, dy = SPEED * torch.cos(p) - SPEED, SPEED * torch.sin(p)
        t = (-(x * dx + y * dy) / (dx * dx + dy * dy + 1e-9)).clamp(0, 1)
        nearest = torch.where(tau == 0, torch.minimum(nearest, torch.hypot(x + t * dx, y + t * dy)), nearest)
        x, y = x + dx, y + dy
        x, y = x * torch.cos(own) + y * torch.sin(own), y * torch.cos(own) - x * torch.sin(own)
        p = p + other - own
        p = torch.atan2(torch.sin(p), torch.cos(p))
        q, tau = a, (tau - 1).clamp(min=0)
    return nearest, alert, cost
