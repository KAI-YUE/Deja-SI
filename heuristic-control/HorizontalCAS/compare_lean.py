"""The guard in `program.py` against the guard compiled from Lean, on random states."""
import subprocess

import numpy as np
import torch

from opponents import HERE
from program import DEVICE, HIT, SPEED, guard, has_escape

if __name__ == "__main__":
    g, n = np.random.default_rng(5), 50000
    r, t = g.uniform(300, 9000, n), g.uniform(-np.pi, np.pi, n)
    s = np.stack([r * np.cos(t), r * np.sin(t), g.uniform(-18000, 18000, n), g.integers(0, 5, n),
                  g.integers(0, 30, n) * g.integers(0, 2, n), g.integers(0, 5, n)], 1).astype(int)
    out = subprocess.run([f"{HERE}/lean/.lake/build/bin/guard"], capture_output=True, text=True, check=True,
                         input="".join(" ".join(map(str, row)) + "\n" for row in s)).stdout
    lean = np.array(out.split(), int).reshape(-1, 2)
    x, y, p, q, tau, wish = [torch.tensor(c, device=DEVICE) for c in s.T]
    x, y, p = x.double(), y.double(), p.double() * np.pi / 18000
    escape = has_escape(x, y, 0 * x, SPEED * torch.cos(p), SPEED * torch.sin(p), q, tau, HIT).cpu().numpy()
    advice = guard(wish, x, y, p, q, tau).cpu().numpy()
    print("same way out:", (escape == lean[:, 0]).sum(), " same advice:", (advice == lean[:, 1]).sum(), " of", n)
