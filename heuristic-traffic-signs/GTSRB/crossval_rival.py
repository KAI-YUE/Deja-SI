"""The scores of `crossval.py` for the opponent."""
import threads  # noqa: F401
import numpy as np
import torch

import hard
from images import HERE, load
from rival import Rival

if __name__ == "__main__":
    images, classes, signs, _ = load("Training")
    rival = Rival().fit(images, classes, signs)
    torch.save([net.state_dict() for net in rival.nets], f"{HERE}/data/rival.pt")
    print("one look", round(100 * (rival.look(images, rival.part).argmax(1) == classes).mean(), 2), flush=True)
    some = np.random.default_rng(1).permutation(len(images))[:3000]
    for kind in [None, *hard.KINDS]:
        x = images[some] if kind is None else hard.harder(images[some], kind)
        right = [f(x, rival.part[some]).argmax(1) == classes[some] for f in (rival.look, rival.scores)]
        print(kind or "normal", *[round(100 * r.mean(), 1) for r in right], flush=True)
