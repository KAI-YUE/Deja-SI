"""Score each training sign with the model that has not seen it, normal and made harder."""
import time

import threads  # noqa: F401
import numpy as np

import hard
from images import load
from model import Reader

if __name__ == "__main__":
    images, classes, signs, _ = load("Training")
    start = time.time()
    reader = Reader().fit(images, classes, signs)
    print("trained in", round(time.time() - start), "s", flush=True)
    once = reader.look(images, reader.part).argmax(1)
    print("one look", round(100 * (once == classes).mean(), 2), flush=True)
    some = np.random.default_rng(1).permutation(len(images))[:3000]
    for kind in [None, *hard.KINDS]:
        x = images[some] if kind is None else hard.harder(images[some], kind)
        right = [f(x, reader.part[some]).argmax(1) == classes[some] for f in (reader.look, reader.scores)]
        print(kind or "normal", *[round(100 * r.mean(), 1) for r in right], flush=True)
