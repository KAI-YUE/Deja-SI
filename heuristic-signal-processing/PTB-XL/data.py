"""Load PTB-XL and its six label sets, by the benchmark's own rules."""
import ast
import csv
import glob
import os
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from features import measure

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["all", "diagnostic", "subclass", "superclass", "form", "rhythm"]


@lru_cache
def folder():
    return os.path.dirname(glob.glob(f"{HERE}/data/**/ptbxl_database.csv", recursive=True)[0])


def records():
    with open(f"{folder()}/ptbxl_database.csv") as file:
        return list(csv.DictReader(file))


def labels(rows, task):
    """Label names, a 0/1 table, and which traces have any label of this kind. The others are left out."""
    with open(f"{folder()}/scp_statements.csv") as file:
        codes = {r[""]: r for r in csv.DictReader(file)}
    kind = {"subclass": "diagnostic", "superclass": "diagnostic"}.get(task, task)
    column = {"subclass": "diagnostic_subclass", "superclass": "diagnostic_class"}.get(task)
    found = []
    for row in rows:
        said = ast.literal_eval(row["scp_codes"])
        if task != "all":
            said = [c for c in said if c in codes and codes[c][kind] not in ("", "0", "0.0")]
        found.append({codes[c][column] for c in said} if column else set(said))
    names = sorted(set().union(*found))
    table = np.array([[n in f for n in names] for f in found], np.int8)
    return names, table, table.any(1)


def trace(name):
    """One trace in millivolts: 1,000 samples of 12 leads, stored as thousandths."""
    return np.fromfile(f"{folder()}/{name}.dat", "<i2").reshape(-1, 12) / 1000


def read(name):
    f, shape = measure(trace(name))
    return np.r_[np.array(list(f.values()), np.float32), shape[::3].ravel()]


def readings(rows):
    """361 readings and 360 samples of the average beat for every trace, kept on disk."""
    saved = f"{HERE}/data/readings.npy"
    if not os.path.exists(saved):
        with Pool(8) as pool:
            np.save(saved, np.stack(pool.map(read, [r["filename_lr"] for r in rows], chunksize=100)))
    return np.load(saved)
