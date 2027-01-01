"""The public system: its decision table, computed again from its definition, and its 40 networks."""
import os

import numpy as np
import scipy.sparse as sparse
import torch

from program import DEVICE, SPEED

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = [0, 5, 10, 15, 20, 30, 40, 60]
RANGE = np.array([0, 25, 50, 75, 100, 150, 200, 300, 400, 500, 510, 750, 1000, 1500, 2000, 3000, 4000, 5000, 7000,
                  9000, 11000, 13000, 15000, 17000, 19000, 21000, 25000, 30000, 35000, 40000, 48000, 56000.])
ANGLE = np.linspace(-np.pi, np.pi, 41)
DEGREE = np.pi / 180
CHANCE = np.array([[.34, .33, .33]] + [[.5, .25, .25]] * 4)
TURN = np.array([[0, 1.5, -1.5], [1.5, 2, 1.25], [-1.5, -1.25, -2], [3, 4, 2], [-3, -2, -4]]) * DEGREE


def corners(r, t, p):
    """The eight grid points around each state, and their weights."""
    at, part = [], []
    for grid, v in ((RANGE, r), (ANGLE, t), (ANGLE, p)):
        v = np.clip(v, grid[0], grid[-1])
        i = np.clip(np.searchsorted(grid, v, "right") - 1, 0, len(grid) - 2)
        at.append(i)
        part.append((v - grid[i]) / (grid[i + 1] - grid[i]))
    for c in range(8):
        bit = [c >> j & 1 for j in range(3)]
        yield (at[0] + bit[0] + 32 * (at[1] + bit[1] + 41 * (at[2] + bit[2])),
               np.prod([part[j] if bit[j] else 1 - part[j] for j in range(3)], 0))


def wrap(a):
    return np.where(a > np.pi, a - 2 * np.pi, np.where(a < -np.pi, a + 2 * np.pi, a))


def penalty(r, t, p, q, a, level, xp=np):
    """What the public system charges for one second: for being near, and for the advice."""
    x, y, dx, dy = r * xp.cos(t), r * xp.sin(t), SPEED * xp.cos(p) - SPEED, SPEED * xp.sin(p)
    v = dx * dx + dy * dy
    when = -(x * dx + y * dy) / (v + 1e-300 if xp is np else v + 1e-9)
    nearest = xp.where(when > 0, xp.hypot(x + dx * when, y + dy * when), r)
    near = xp.where(level, xp.exp(-(r - 500).clip(0) / 500), 0.)
    f = xp.where(q > 0, .1, 1.)
    alert = 5e-4 * f + xp.where(a > 2, 2e-3 * f, 0.) + xp.where(
        (q > 0) & (q % 2 != a % 2), 5e-2, xp.where(a > q, 1e-3, xp.where(a < q, 2e-4, 0.)))
    return near, xp.where(a > 0, alert, 1e-2 * xp.exp(-nearest / 500) * xp.exp(-when.clip(0) / 10) / f)


def solve():
    p, t, r = [a.ravel() for a in np.meshgrid(ANGLE, ANGLE, RANGE, indexing="ij")]
    n = len(r)
    x, y = r * np.cos(t) + SPEED * np.cos(p) - SPEED, r * np.sin(t) + SPEED * np.sin(p)
    moves = []
    for q in range(5):
        m = sparse.csr_matrix((n, n))
        for i in range(3):
            for j in range(3):
                own, other = TURN[q, i], TURN[0, j]
                for to, w in corners(np.hypot(x, y), wrap(np.arctan2(y, x) - own), wrap(p + other - own)):
                    m = m + sparse.csr_matrix((w * CHANCE[q, i] * CHANCE[0, j], (np.arange(n), to)), (n, n))
        moves.append(m)
    gain = {level: -np.stack([[sum(penalty(r, t, p, np.array(q), np.array(a), level)) for a in range(5)]
                              for q in range(5)]) for level in (True, False)}
    value, table = np.zeros((5, n)), np.zeros((61, 5, 5, n), np.float32)
    for step in range(-99, 61):
        new = gain[step <= 0] + np.stack([(moves[q] @ value.T).T for q in range(5)])
        value = new.max(1)
        if step >= 0:
            table[step] = new
    return table, (r * np.cos(t), r * np.sin(t), p)


class Table:
    def __init__(self):
        self.table, self.grid = solve()

    def __call__(self, x, y, p, q, tau):
        x, y, p, q, tau = [v.cpu().numpy() for v in (x, y, p, q, tau)]
        q, tau = q.astype(int), tau.astype(int)
        total = sum(self.table[tau, q, :, i] * w[:, None]
                    for i, w in corners(np.hypot(x, y), np.arctan2(y, x), p))
        return torch.as_tensor(total.argmax(1), device=DEVICE)


class Networks:
    def __init__(self):
        folder = f"{HERE}/data/HorizontalCAS/networks"
        self.nets = [[self.read(f"{folder}/HCAS_rect_v6_pra{q}_tau{u:02d}_25HU_3000.nnet") for u in SAVED]
                     for q in range(5)]

    @staticmethod
    def read(path):
        def row(line):
            return [float(v) for v in line.strip().strip(",").split(",")]
        lines = [row(line) for line in open(path) if not line.startswith("//")]
        sizes, mean, width, at, layers = [int(v) for v in lines[1]], lines[5][:3], lines[6][:3], 7, []
        for size in sizes[1:]:
            layers.append([torch.tensor(lines[at + s * size:at + (s + 1) * size], device=DEVICE) for s in (0, 1)])
            at += 2 * size
        return torch.tensor(mean, device=DEVICE), torch.tensor(width, device=DEVICE), layers

    def __call__(self, x, y, p, q, tau):
        out = torch.zeros(len(x), dtype=torch.long, device=DEVICE)
        k = torch.searchsorted(torch.tensor(SAVED, device=DEVICE), tau.long(), right=True) - 1
        for i in range(5):
            for j in range(8):
                at = torch.nonzero((q == i) & (k == j))[:, 0]
                if len(at):
                    mean, width, layers = self.nets[i][j]
                    v = (torch.stack([x[at], y[at], p[at]], 1).float() - mean) / width
                    for n, (w, b) in enumerate(layers):
                        v = v @ w.T + b[:, 0]
                        v = v.clamp(min=0) if n < len(layers) - 1 else v
                    out[at] = v.argmax(1)
        return out
