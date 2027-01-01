"""The whole program: plan, then pass the plan's first advice through the guard.

Positions are in feet, seen from the own aircraft, which flies along x. `p` is the heading of the
other aircraft, `q` the advice being followed, `tau` the seconds until both are at the same height.
Advice: 0 clear, 1 weak left, 2 weak right, 3 strong left, 4 strong right.
"""
import math

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPEED, HIT = 200., 500.
RATE = torch.tensor([0, 1.5, -1.5, 3, -3], device=DEVICE) * math.pi / 180
TURNS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 36, 42]
AHEAD = 45


def plan(x, y, p, q, tau):
    """Try `turn for k seconds, then fly straight` for every advice, and take the cheapest."""
    wx, wy = SPEED * torch.cos(p), SPEED * torch.sin(p)
    x, y, heading = x + wx - SPEED, y + wy, RATE[q]  # the coming second is already decided
    second = torch.arange(AHEAD + 1, device=x.device)[:, None].float()
    side = torch.where(q > 0, 2 * (q % 2) - 1, 0)
    costs = []
    for a in range(5):
        for k in TURNS if a else [0]:
            h = heading + RATE[a] * second.clamp(max=k)
            vx, vy = wx - SPEED * torch.cos(h), wy - SPEED * torch.sin(h)
            X, Y = x + torch.cumsum(vx, 0) - vx, y + torch.cumsum(vy, 0) - vy
            t = (-(X * vx + Y * vy) / (vx * vx + vy * vy + 1e-6)).clamp(min=0)
            t[:-1] = t[:-1].clamp(max=1)
            distance = torch.where(tau <= second + 1, torch.hypot(X + t * vx, Y + t * vy), 1e9)
            nearest, when = distance.min(0)
            spare = nearest - HIT
            cost = 400 * torch.where(spare > 0, torch.exp(-spare.clamp(min=0) / (600 + 20 * (when + 1.))),
                                     1 - spare / HIT)
            cost += 100 * torch.exp(-(distance - HIT).clamp(min=0) / 700).sum(0)  # time spent nearby
            if a:
                cost += (1.3 if a > 2 else 1.) * k + 3. * (q != a) + 15. * (side == 1 - 2 * (a % 2))
            costs.append(cost)
    best = torch.stack(costs, 1).argmin(1)
    return torch.where(best == 0, 0, (best - 1) // len(TURNS) + 1)


def has_escape(x, y, h, wx, wy, q, tau, keep):
    """`hasEscape` of lean/Guard.lean: a strong turn of up to 60 s, then straight on, stays `keep` apart."""
    found = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    n = torch.arange(62, device=x.device)[:, None]
    left = (tau - n).clamp(min=0)
    for rate in (RATE[3], RATE[4]):
        H = torch.cat([h[None], h + RATE[q].double() + n[:61] * rate.double()])
        u, v = wx - SPEED * torch.cos(H), wy - SPEED * torch.sin(H)
        X, Y = x + torch.cumsum(u, 0) - u, y + torch.cumsum(v, 0) - v
        closing, speed, side = X * u + Y * v, u * u + v * v, (X * v - Y * u) ** 2
        second = torch.where(closing >= 0, X * X + Y * Y > keep ** 2, torch.where(
            speed <= -closing, (X + u) ** 2 + (Y + v) ** 2 > keep ** 2, side > keep ** 2 * speed)) | (left > 0)
        A, B = X + left * u, Y + left * v
        straight = torch.where(A * u + B * v >= 0, A * A + B * B > keep ** 2, (A * v - B * u) ** 2 > keep ** 2 * speed)
        found |= (torch.cummin(second[:-1].byte(), 0).values.bool() & straight[1:]).any(0)
    return found


def guard(wish, x, y, p, q, tau, keep=HIT):
    """`advise` of lean/Guard.lean: follow the wish if a way out is left, otherwise take a way out."""
    x, y, p = x.double(), y.double(), p.double()
    wx, wy = SPEED * torch.cos(p), SPEED * torch.sin(p)
    advice, done = wish.clone(), torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for a in (wish, 0, 3, 4):
        a = a if torch.is_tensor(a) else torch.full_like(wish, a)
        good = ~done & has_escape(x + wx - SPEED, y + wy, RATE[q].double(), wx, wy, a, (tau - 1).clamp(min=0), keep)
        advice, done = torch.where(good, a, advice), done | good
    return advice


def program(*state):
    return guard(guard(plan(*state), *state, keep=700.), *state)
