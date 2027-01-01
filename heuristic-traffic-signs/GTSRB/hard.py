"""Five ways to make a cut sign harder to read. The strengths were fixed before any result was seen."""
import cv2
import numpy as np


def dark(image, r):
    return image * .2 + r.normal(0, 3, image.shape)


def fog(image, r):
    return image * .25 + 150 + r.normal(0, 3, image.shape)


def blur(image, r):
    return cv2.GaussianBlur(image, (0, 0), 2.5)


def cover(image, r):
    image = image.copy()
    x, y = r.integers(6, 27, 2)
    image[y:y + 15, x:x + 15] = r.integers(0, 256, 3)
    return image


def tilt(image, r):
    turn = cv2.getRotationMatrix2D((23.5, 23.5), 20 * r.choice([-1, 1]), 1)
    turn[:, 2] += 4 * r.choice([-1, 1], 2)
    return cv2.warpAffine(image, turn, (48, 48), borderMode=cv2.BORDER_REPLICATE)


KINDS = dict(dark=dark, fog=fog, blur=blur, cover=cover, tilt=tilt)


def harder(images, kind, seed=0):
    out = [KINDS[kind](x.astype(np.float32), np.random.default_rng([seed, i])) for i, x in enumerate(images)]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
