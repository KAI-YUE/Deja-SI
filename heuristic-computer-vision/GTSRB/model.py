"""Name a sign by how much it looks like signs already seen. No neural network.

PyTorch is used only to multiply and solve large matrices on a graphics card.
"""
import multiprocessing as mp

import cv2
import numpy as np
import torch

from features import describe

CLASSES, FOLDS, KEPT = 43, 5, 1200
WIDTH, RIDGE, EVEN_OUT, LENGTH = .06, .003, .4, 1.28
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Seen in a mirror, these signs are still the same sign or become another one.
MIRROR = {c: c for c in (11, 12, 13, 15, 17, 18, 22, 26, 30, 35)}
MIRROR.update({19: 20, 20: 19, 33: 34, 34: 33, 36: 37, 37: 36, 38: 39, 39: 38})

# Turns and shifts to try when the first look is not sure.
POSES = [(turn, dx, dy) for turn in (0, -16, 16)
         for dx, dy in ((0, 0), (3.5, 3.5), (3.5, -3.5), (-3.5, 3.5), (-3.5, -3.5))]
SURE, CAUTION = 1., .5


def parallel(job, items):
    with mp.get_context("fork").Pool(14) as pool:
        return np.array(pool.map(job, items, chunksize=200), np.float32)


def altered(task):
    """A training sign, slightly turned, scaled and shifted, and mirrored if asked."""
    image, index, kind = task
    r = np.random.default_rng([kind, index])
    if kind >= 10:
        image = image[:, ::-1]
    turn, scale = r.uniform(-.17, .17), 1 + r.uniform(-.12, .12)
    m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) * scale
    centre = np.array([23.5, 23.5])
    move = np.hstack([m, (centre + r.uniform(-3, 3, 2) - m @ centre)[:, None]])
    return describe(cv2.warpAffine(np.ascontiguousarray(image), move, (48, 48),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))


def posed(image, pose):
    move = cv2.getRotationMatrix2D((23.5, 23.5), pose[0], 1)
    move[:, 2] += pose[1:]
    return cv2.warpAffine(image, move, (48, 48), borderMode=cv2.BORDER_REPLICATE)


def split(classes, signs):
    """Five parts with all photos of one physical sign in the same part."""
    r, part = np.random.default_rng(0), np.zeros(len(classes), int)
    for c in range(CLASSES):
        ids, first = r.permutation(np.unique(signs[classes == c])), r.integers(FOLDS)
        for i, sign in enumerate(ids):
            part[signs == sign] = (i + first) % FOLDS
    return part


def alike(a, b):
    out = torch.empty((len(a), len(b)), device=DEVICE)
    for i in range(0, len(a), 2000):
        u = a[i:i + 2000]
        far = (u @ b.T).mul_(-2).add_(b.pow(2).sum(1)[None]).add_(u.pow(2).sum(1)[:, None])
        out[i:i + 2000] = far.clamp_(min=0).mul_(-WIDTH).exp_()
    return out


def certainty(scores):
    top = np.sort(scores, -1)
    return top[..., -1] - .5 * top[..., -2]


def look_again(look, images, only=None):
    """Look once. Where that is not sure, try the other poses and take a much surer one."""
    best = look(images, only)
    doubt = np.flatnonzero(certainty(best) < SURE)
    if len(doubt):
        poses = POSES[1:]
        new = look([posed(images[i], pose) for pose in poses for i in doubt],
                   None if only is None else np.tile(only[doubt], len(poses)))
        new = np.concatenate([best[None, doubt], new.reshape(len(poses), len(doubt), -1)])
        value = certainty(new)
        value[1:] -= CAUTION
        best[doubt] = new[value.argmax(0), np.arange(len(doubt))]
    return best


class Reader:
    """Five models. Each has seen the signs of four parts, so the fifth part tests it."""

    def fit(self, images, classes, signs):
        self.part = split(classes, signs)
        photo = np.zeros(len(classes), int)
        for sign in np.unique(signs):
            at = np.flatnonzero(signs == sign)
            photo[at] = np.arange(len(at))
        tasks = [(i, kind) for kind in (1, 2) for i in np.flatnonzero(photo % 3 == kind)]
        tasks += [(i, 10) for i in np.flatnonzero((photo % 3 == 1) & np.isin(classes, list(MIRROR)))]
        plain = parallel(describe, list(images))
        extra = parallel(altered, [(images[i], i, kind) for i, kind in tasks])
        self.learn_view(plain)
        plain, extra = self.view(plain), self.view(extra)
        use, source = np.flatnonzero(photo % 3 == 0), np.array([i for i, _ in tasks])
        label = np.r_[classes[use], [MIRROR[classes[i]] if kind >= 10 else classes[i] for i, kind in tasks]]
        pool, part = torch.cat([plain[use], extra]), np.r_[self.part[use], self.part[source]]
        target, self.models = 2 * torch.eye(CLASSES, device=DEVICE) - 1, []
        for k in range(FOLDS):
            keep = torch.tensor(np.flatnonzero(part != k), device=DEVICE)
            seen = pool[keep]
            table = alike(seen, seen)
            table.diagonal().add_(RIDGE)
            torch.linalg.cholesky(table, out=table)
            weight = torch.cholesky_solve(target[torch.tensor(label, device=DEVICE)[keep]], table)
            del table
            torch.cuda.empty_cache()
            self.models.append((seen, weight))
        return self

    def learn_view(self, x):
        """Keep the 1,200 directions in which signs differ most, and even out their sizes."""
        self.mean = x.mean(0)
        square = torch.zeros(x.shape[1], x.shape[1], device=DEVICE)
        for i in range(0, len(x), 5000):
            b = torch.tensor(x[i:i + 5000] - self.mean, device=DEVICE)
            square += b.T @ b
        size, way = torch.linalg.eigh(square / len(x))
        size, way = size.flip(0)[:KEPT], way.flip(1)[:, :KEPT]
        self.way = way * (size / size[0]).pow(-EVEN_OUT / 2)
        self.way *= LENGTH / self.view(x).pow(2).sum(1).mean().sqrt()

    def view(self, x):
        return torch.cat([torch.tensor(x[i:i + 5000] - self.mean, device=DEVICE) @ self.way
                          for i in range(0, len(x), 5000)])

    def look(self, images, only=None):
        """Scores from one look. `only` gives the one model to ask for each image."""
        x, out = self.view(parallel(describe, list(images))), np.zeros((len(images), CLASSES), np.float32)
        for k, (seen, weight) in enumerate(self.models):
            at = np.arange(len(x)) if only is None else np.flatnonzero(only == k)
            for i in range(0, len(at), 2000):
                j = at[i:i + 2000]
                out[j] += (alike(x[torch.tensor(j, device=DEVICE)], seen) @ weight).cpu().numpy()
        return out / (FOLDS if only is None else 1)

    def scores(self, images, only=None):
        return look_again(self.look, images, only)
