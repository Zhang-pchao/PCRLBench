"""Blocked component-wise evaluation of periodic soft Voronoi coordination."""

import numpy as np


def coordination(centers, probes, box, kappa):
    nc = len(centers)
    counts = np.zeros(nc, dtype=np.float64)
    if len(probes) == 0:
        return counts
    inv_box = 1.0 / box
    cx, cy, cz = centers[:, 0], centers[:, 1], centers[:, 2]
    bx, by, bz = float(box[0]), float(box[1]), float(box[2])
    ibx, iby, ibz = float(inv_box[0]), float(inv_box[1]), float(inv_box[2])
    # Bound temporary (block, nc) buffers independently of probe count.
    block = max(1, 16384 // nc)
    for start in range(0, len(probes), block):
        p = probes[start:start + block]
        dx = p[:, 0:1] - cx
        dx -= bx * np.rint(dx * ibx)
        d2 = dx * dx
        dy = p[:, 1:2] - cy
        dy -= by * np.rint(dy * iby)
        d2 += dy * dy
        dz = p[:, 2:3] - cz
        dz -= bz * np.rint(dz * ibz)
        d2 += dz * dz
        np.sqrt(d2, out=d2)
        d2 -= d2.min(axis=1, keepdims=True)
        d2 *= -kappa
        np.exp(d2, out=d2)
        d2 /= d2.sum(axis=1, keepdims=True)
        counts += d2.sum(axis=0)
    return counts
