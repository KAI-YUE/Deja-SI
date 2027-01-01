"""Read the signs out of the official archives, cut to the sign and scaled to one size."""
import csv
import io
import os
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 48
MARGIN = 0.06


def cut(image, box, size=SIZE):
    """The annotated sign with a small margin, as a square RGB image."""
    x1, y1, x2, y2 = box
    mx, my = MARGIN * (x2 - x1 + 1), MARGIN * (y2 - y1 + 1)
    w, h = (x2 - x1 + 1 + 2 * mx) / size, (y2 - y1 + 1 + 2 * my) / size
    move = np.array([[w, 0, x1 - mx + w / 2 - .5], [0, h, y1 - my + h / 2 - .5]])
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    if max(w, h) > 1.5:
        image = cv2.GaussianBlur(image, (0, 0), .4 * max(w, h))
    return cv2.warpAffine(image, move, (size, size), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def load(kind):
    """Images, classes (-1 if not given), signs (track ids) and the widths of one official set."""
    archive = zipfile.ZipFile(os.path.join(HERE, "data", f"GTSRB_Final_{kind}_Images.zip"))
    images, classes, tracks, widths = [], [], [], []
    for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
        folder = name.rsplit("/", 1)[0]
        for row in csv.DictReader(io.StringIO(archive.read(name).decode()), delimiter=";"):
            data = np.frombuffer(archive.read(f"{folder}/{row['Filename']}"), np.uint8)
            image = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            box = [int(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")]
            images.append(cut(image, box))
            widths.append(box[2] - box[0] + 1)
            label = int(row.get("ClassId") or -1)
            classes.append(label)
            tracks.append(label * 1000 + int(row["Filename"].split("_")[0]) if kind == "Training" else -1)
    return np.array(images), np.array(classes), np.array(tracks), np.array(widths)
