"""Chunked dense evaluation of the exact soft-assignment kernel."""

import numpy as np


def coordination(centers, probes, box, kappa):
    counts = np.zeros(len(centers), dtype=np.float64)
    # Bound temporary coordinate storage independently of the number of probes.
    block = max(1, 32768 // len(centers))
    for start in range(0, len(probes), block):
        delta = probes[start:start + block, None, :] - centers
        delta -= box * np.rint(delta / box)
        distance = np.sqrt(np.einsum("pca,pca->pc", delta, delta))
        distance -= distance.min(axis=1, keepdims=True)
        weights = np.exp(-kappa * distance)
        weights /= weights.sum(axis=1, keepdims=True)
        counts += weights.sum(axis=0)
    return counts
