"""What the program looks at in a sign: edges, colours, and a closer look at the middle."""
import cv2
import numpy as np

cv2.setNumThreads(1)
SIZE = 48


def cells(n):
    """Weights that share the 48 rows (or columns) out over n soft cells."""
    place = (np.arange(SIZE) + .5) * n / SIZE - .5
    return np.maximum(0, 1 - abs(place[None] - np.arange(n)[:, None])).astype(np.float32)


CELLS = {n: cells(n) for n in (4, 6, 8, 12)}


def shrink(plane, n):
    return CELLS[n] @ plane @ CELLS[n].T


def unit(values):
    values = np.ravel(values)
    return values / (np.linalg.norm(values) + 1e-6)


def slopes(plane):
    plane = plane.astype(np.float32)
    return [cv2.Sobel(plane, cv2.CV_32F, dx, dy, ksize=1, borderType=cv2.BORDER_REPLICATE)
            for dx, dy in ((1, 0), (0, 1))]


def edges(slope, n, directions):
    """How strong the edges are in each direction, in n x n cells.

    Each cell is measured against the four 2 x 2 blocks it lies in, so a dim sign gives
    nearly the same numbers as a bright one.
    """
    gx, gy = slope
    strength = np.sqrt(gx * gx + gy * gy)
    turn = (np.arctan2(gy, gx) / (2 * np.pi) * directions) % directions
    low, part = turn.astype(int) % directions, turn - np.floor(turn)
    maps, at = np.zeros((directions, SIZE * SIZE), np.float32), np.arange(SIZE * SIZE)
    maps[low.ravel(), at] = (strength * (1 - part)).ravel()
    maps[(low.ravel() + 1) % directions, at] += (strength * part).ravel()
    h = shrink(maps.reshape(directions, SIZE, SIZE), n)
    e = (h * h).sum(0)
    block = np.sqrt(e[:-1, :-1] + e[1:, :-1] + e[:-1, 1:] + e[1:, 1:]) + 2
    return unit([np.minimum(h[:, i:n - 1 + i, j:n - 1 + j] / block, .2) for i in (0, 1) for j in (0, 1)])


def even(gray):
    """Brightness compared with the surroundings."""
    gray = gray.astype(np.float32)
    mean = cv2.GaussianBlur(gray, (0, 0), 10)
    return (gray - mean) / (np.sqrt(cv2.GaussianBlur((gray - mean) ** 2, (0, 0), 10)) + 4)


def colours(image):
    """How red, blue and yellow each point is, whatever the light."""
    r, g, b = np.moveaxis(image.astype(np.float32) + 2, 2, 0)
    light = r + g + b
    return (np.clip(np.minimum(r - g, r - b) / light, 0, 1), np.clip((b - r) / light, 0, 1),
            np.clip(np.minimum(r, g) - b, 0, None) / light)


CLOSER = np.array([[30 / 48, 0, 9.2], [0, 30 / 48, 9.8]])


def middle(gray):
    """The picture or number inside the frame, enlarged, from its darkest to its brightest."""
    inside = cv2.warpAffine(gray.astype(np.float32), CLOSER, (SIZE, SIZE),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    low, high = np.percentile(inside, [4, 90])
    return np.clip((inside - low) / (high - low + 6), -.2, 1.2)


def describe(image):
    """All numbers for one sign. The factors say how much each kind counts."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    whole, tint, inner = slopes(gray), colours(image), middle(gray)
    close = slopes(inner * 100)
    return np.concatenate([
        edges(whole, 8, 12), .8 * edges(whole, 6, 12), .6 * edges(whole, 4, 16),
        .5 * np.concatenate([edges(slopes(c * 400), 6, 8) for c in tint[:2]]),
        .35 * 3 / 36 * np.concatenate([shrink(c, 8).ravel() for c in tint]),
        .6 * unit(shrink(even(gray), 12)),
        1.2 * edges(close, 8, 12), 1.2 * edges(close, 6, 12), .8 * unit(shrink(inner - inner.mean(), 12)),
    ]).astype(np.float32)
