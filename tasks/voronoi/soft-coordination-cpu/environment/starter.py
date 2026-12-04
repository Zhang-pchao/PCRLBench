"""Readable baseline. Coordinates and orthorhombic cell lengths are in nm."""

import numpy as np


def coordination(centers, probes, box, kappa):
    counts = np.zeros(len(centers), dtype=np.float64)
    for probe in probes:
        delta = probe - centers
        delta -= box * np.rint(delta / box)
        distance = np.sqrt(np.sum(delta * delta, axis=1))
        weights = np.exp(-kappa * (distance - distance.min()))
        counts += weights / weights.sum()
    return counts
