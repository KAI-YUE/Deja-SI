"""Train on all training signs, then score the official test photos, normal and made harder."""
import threads  # noqa: F401
import csv
import io
import json
import os
import zipfile

import numpy as np
import torch

import hard
from images import HERE, load
from model import Reader
from rival import Rival, network

VERSION = "v1"


def answers():
    archive = zipfile.ZipFile(f"{HERE}/data/GTSRB_Final_Test_GT.zip")
    name = next(n for n in archive.namelist() if n.endswith(".csv"))
    rows = csv.DictReader(io.StringIO(archive.read(name).decode()), delimiter=";")
    return np.array([int(r["ClassId"]) for r in sorted(rows, key=lambda r: r["Filename"])])


if __name__ == "__main__":
    train, classes, signs, _ = load("Training")
    test = load("Test")[0]
    reader, rival = Reader().fit(train, classes, signs), Rival()
    saved = f"{HERE}/data/rival.pt"
    if os.path.exists(saved):
        rival.nets = [network() for _ in range(5)]
        for net, state in zip(rival.nets, torch.load(saved, map_location="cpu")):
            net.load_state_dict(state)
            net.eval()
    else:
        rival.fit(train, classes, signs)
    del train
    guesses = {}
    for kind in ["normal", *hard.KINDS]:
        x = test if kind == "normal" else hard.harder(test, kind)
        for name, f in (("program", reader.scores), ("program_one_look", reader.look),
                        ("network", rival.look), ("network_looking_again", rival.scores)):
            guesses[f"{kind}/{name}"] = f(x).argmax(1)
        print(kind, "done", flush=True)
    truth, out = answers(), f"{HERE}/results/{VERSION}"
    os.makedirs(out, exist_ok=True)
    result = {k: {"correct": int((v == truth).sum()), "accuracy": round(100 * (v == truth).mean(), 2)}
              for k, v in guesses.items()}
    json.dump(result, open(f"{out}/results.json", "w"), indent=1)
    with open(f"{out}/guesses.csv", "w") as file:
        print("image", "class", *guesses, sep=",", file=file)
        for i, row in enumerate(zip(truth, *guesses.values())):
            print(f"{i:05d}", *row, sep=",", file=file)
    for k, v in result.items():
        print(f"{k:32s}{v['correct']:7d}{v['accuracy']:8.2f}")
