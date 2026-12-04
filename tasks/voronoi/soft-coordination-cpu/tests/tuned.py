"""Fixed NumPy control using component-wise periodic distance matrices."""

import numpy as np


def coordination(centers, probes, box, kappa):
    counts = np.zeros(len(centers), dtype=np.float64)
    block = max(1, 32768 // len(centers))
    for start in range(0, len(probes), block):
        points = probes[start:start + block]
        d2 = np.zeros((len(points), len(centers)))
        for axis, length in enumerate(box):
            d = points[:, axis, None] - centers[:, axis]
            d -= length * np.rint(d / length)
            d2 += d * d
        np.sqrt(d2, out=d2)
        d2 -= d2.min(axis=1, keepdims=True)
        d2 *= -kappa
        np.exp(d2, out=d2)
        d2 /= d2.sum(axis=1, keepdims=True)
        counts += d2.sum(axis=0)
    return counts
