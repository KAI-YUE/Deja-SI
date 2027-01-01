"""The opponent: a small convolutional network with 1.5 million weights, trained on the same cut signs."""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import CLASSES, DEVICE, FOLDS, look_again, split

EPOCHS, BATCH = 12, 256


def prepare(x):
    x = torch.as_tensor(np.asarray(x), device=DEVICE).permute(0, 3, 1, 2).float()
    return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 4)


def network():
    def block(i, o, drop):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout(drop)]
    return nn.Sequential(*block(3, 32, .1), *block(32, 64, .2), *block(64, 128, .3), nn.Flatten(),
                         nn.Linear(128 * 36, 256), nn.ReLU(), nn.Dropout(.5), nn.Linear(256, CLASSES)).to(DEVICE)


def jitter(x):
    """The same turns, scales and shifts as in `model.altered`, drawn anew every time."""
    def within(a):
        return (torch.rand(len(x), device=DEVICE) * 2 - 1) * a
    turn, scale = within(.17), 1 + within(.12)
    move = torch.stack([torch.cos(turn) * scale, -torch.sin(turn) * scale, within(.12),
                        torch.sin(turn) * scale, torch.cos(turn) * scale, within(.12)], 1).view(-1, 2, 3)
    return F.grid_sample(x, F.affine_grid(move, x.shape, align_corners=False), padding_mode="border",
                         align_corners=False)


class Rival:
    """Five networks, each trained without one part, like the five models of `Reader`."""

    def fit(self, images, classes, signs):
        self.part, self.nets = split(classes, signs), []
        y = torch.tensor(classes, device=DEVICE)
        for k in range(FOLDS):
            start = time.time()
            torch.manual_seed(k)
            keep, net = torch.tensor(np.flatnonzero(self.part != k), device=DEVICE), network()
            x, steps = torch.as_tensor(images, device=DEVICE), len(keep) // BATCH
            tuner = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=5e-4)
            pace = torch.optim.lr_scheduler.OneCycleLR(tuner, 3e-3, total_steps=EPOCHS * steps)
            for _ in range(EPOCHS):
                order = keep[torch.randperm(len(keep), device=DEVICE)]
                for i in range(steps):
                    j = order[i * BATCH:(i + 1) * BATCH]
                    b = x[j].permute(0, 3, 1, 2).float()
                    b = (b - b.mean((1, 2, 3), keepdim=True)) / (b.std((1, 2, 3), keepdim=True) + 4)
                    with torch.autocast("cuda", enabled=DEVICE == "cuda"):
                        loss = F.cross_entropy(net(jitter(b)), y[j], label_smoothing=.05)
                    tuner.zero_grad()
                    loss.backward()
                    tuner.step()
                    pace.step()
            self.nets.append(net.eval())
            print("network", k, "trained in", round(time.time() - start), "s", flush=True)
        return self

    @torch.no_grad()
    def look(self, images, only=None):
        out = np.zeros((len(images), CLASSES), np.float32)
        for k, net in enumerate(self.nets):
            at = np.arange(len(images)) if only is None else np.flatnonzero(only == k)
            for i in range(0, len(at), 1000):
                j = at[i:i + 1000]
                out[j] += F.softmax(net(prepare([images[a] for a in j])), 1).cpu().numpy()
        return 2 * out / (FOLDS if only is None else 1) - 1

    def scores(self, images, only=None):
        return look_again(self.look, images, only)
