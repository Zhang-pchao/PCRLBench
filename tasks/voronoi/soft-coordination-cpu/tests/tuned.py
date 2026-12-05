"""Independent NumPy tuned control using modulo minimum-image wrapping."""

import numpy as np


def coordination(centers, probes, box, kappa):
    nc = len(centers)
    counts = np.zeros(nc, dtype=np.float64)
    if len(probes) == 0:
        return counts
    block = max(1, 16384 // nc)
    half = 0.5 * box
    for start in range(0, len(probes), block):
        points = probes[start:start + block]
        d2 = np.zeros((len(points), nc), dtype=np.float64)
        for axis in range(3):
            length = float(box[axis])
            h = float(half[axis])
            d = points[:, axis:axis + 1] - centers[:, axis]
            d += h
            np.remainder(d, length, out=d)
            d -= h
            d *= d
            d2 += d
        np.sqrt(d2, out=d2)
        d2 -= d2.min(axis=1, keepdims=True)
        d2 *= -kappa
        np.exp(d2, out=d2)
        d2 /= d2.sum(axis=1, keepdims=True)
        counts += d2.sum(axis=0)
    return counts
