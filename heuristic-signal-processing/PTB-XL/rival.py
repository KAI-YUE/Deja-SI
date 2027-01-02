"""Our opponents: the benchmark's two strongest networks, trained by its recipe.

python rival.py TASK wang|xresnet101 [SEED]
Learns from folds 1-8 and writes its answers for folds 9 and 10 to data/rival-TASK-NET-SEED.npz.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data import HERE, labels, records, trace

CROP, BATCH, ROUNDS, RATE = 250, 128, 50, 1e-2


def conv(i, o, k, stride=1):
    return nn.Conv1d(i, o, k, stride, (k - 1) // 2, bias=False)


def layer(i, o, k, stride=1, act=True, zero=False):
    c, norm = conv(i, o, k, stride), nn.BatchNorm1d(o)
    nn.init.kaiming_normal_(c.weight)
    nn.init.constant_(norm.weight, 0. if zero else 1.)
    return nn.Sequential(c, norm, *([nn.ReLU()] if act else []))


class Basic(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.main = nn.Sequential(conv(i, o, 5, stride), nn.BatchNorm1d(o), nn.ReLU(), conv(o, o, 3), nn.BatchNorm1d(o))
        self.skip = nn.Sequential(conv(i, o, 1, stride), nn.BatchNorm1d(o)) if stride > 1 else nn.Identity()

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


class Bottleneck(nn.Module):
    def __init__(self, i, width, stride):
        super().__init__()
        o = 4 * width
        self.main = nn.Sequential(layer(i, width, 1), layer(width, width, 5, stride), layer(width, o, 1, act=False, zero=True))
        pool = [nn.AvgPool1d(2, ceil_mode=True)] if stride > 1 else []
        self.skip = nn.Sequential(*pool, *([layer(i, o, 1, act=False)] if i != o else []))

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


class Head(nn.Module):
    def __init__(self, n, classes):
        super().__init__()
        self.main = nn.Sequential(nn.BatchNorm1d(2 * n), nn.Dropout(.25), nn.Linear(2 * n, 128), nn.ReLU(),
                                  nn.BatchNorm1d(128), nn.Dropout(.5), nn.Linear(128, classes))

    def forward(self, x):
        return self.main(torch.cat([x.amax(2), x.mean(2)], 1))


def network(kind, classes):
    if kind == "wang":
        return nn.Sequential(conv(12, 128, 7), nn.BatchNorm1d(128), nn.ReLU(),
                             Basic(128, 128, 1), Basic(128, 128, 2), Basic(128, 128, 2), Head(128, classes))
    parts, i = [layer(12, 32, 5, 2), layer(32, 32, 5), layer(32, 64, 5), nn.MaxPool1d(3, 2, 1)], 64
    for stage, (blocks, width) in enumerate(zip((3, 4, 23, 3), (64, 128, 256, 512))):
        for b in range(blocks):
            parts.append(Bottleneck(i, width, 2 if b == 0 and stage > 0 else 1))
            i = 4 * width
    return nn.Sequential(*parts, Head(i, classes))


def train(kind, x, y, seed, rounds=ROUNDS):
    torch.manual_seed(seed)
    net, steps = network(kind, y.shape[1]).cuda(), len(x) // BATCH
    adam = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=1e-2, betas=(.95, .99))
    plan = torch.optim.lr_scheduler.OneCycleLR(adam, RATE, total_steps=steps * rounds, pct_start=.3, div_factor=25,
                                               final_div_factor=1e4, base_momentum=.85, max_momentum=.95)
    scale = torch.amp.GradScaler()
    for _ in range(rounds):
        order = torch.randperm(len(x), device="cuda")
        for step in range(steps):
            i = order[step * BATCH:(step + 1) * BATCH]
            at = torch.randint(0, x.shape[2] - CROP + 1, (len(i), 1), device="cuda") + torch.arange(CROP, device="cuda")
            crops = x[i].gather(2, at[:, None].expand(-1, 12, -1))
            with torch.autocast("cuda"):
                loss = F.binary_cross_entropy_with_logits(net(crops), y[i])
            adam.zero_grad(set_to_none=True)
            scale.scale(loss).backward()
            scale.step(adam)
            scale.update()
            plan.step()
    return net.eval()


@torch.no_grad()
def answer(net, x):
    """The highest probability over seven overlapping crops, as in the benchmark."""
    out = []
    for part in x.split(256):
        with torch.autocast("cuda"):
            crops = [torch.sigmoid(net(part[:, :, a:a + CROP]).float()) for a in range(0, x.shape[2] - CROP + 1, CROP // 2)]
        out.append(torch.stack(crops).amax(0).cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    task, kind, seed = sys.argv[1], sys.argv[2], int((sys.argv + ["0"])[3])
    rows = records()
    fold = np.array([int(r["strat_fold"]) for r in rows])
    _, y, kept = labels(rows, task)
    x = np.stack([trace(r["filename_lr"]) for r in rows]).astype(np.float32)
    learn = kept & (fold <= 8)
    x = (x - x[learn].mean()) / x[learn].std()
    put = lambda chosen: torch.tensor(x[chosen]).permute(0, 2, 1).cuda()
    net = train(kind, put(learn), torch.tensor(y[learn], dtype=torch.float32).cuda(), seed)
    np.savez(f"{HERE}/data/rival-{task}-{kind}-{seed}.npz",
             **{f"fold{f}": answer(net, put(kept & (fold == f))) for f in (9, 10)})
