"""Fixed count/scan/pack path. All scratch arrays stay on the selected device."""
from pathlib import Path
import cupy as cp
import numpy as np


def kernel(path):
    return cp.RawKernel(Path(path).read_text(), "compact", options=("--std=c++14",))


class Graph:
    def __init__(self, pos, box, ids, shifts, cutoff, capacity):
        self.rows, self.width = ids.shape
        self.inputs = tuple(map(cp.asarray, (pos, box, ids, shifts))) + (
            np.int32(self.width),
            np.float64(cutoff**2),
        )
        self.offsets = cp.zeros(self.rows + 1, dtype=cp.int64)
        self.counts = cp.zeros(self.rows, dtype=cp.int64)
        self.output = cp.full(capacity + 8, -1, dtype=cp.int32)
        self.capacity = capacity
        self.count_readbacks = 0

    def build(self, impl, legacy=False):
        args = self.inputs + (self.offsets, self.counts, self.output)
        impl((self.rows,), (32,), args + (np.int32(self.capacity), np.int32(0)))
        cp.cumsum(self.counts, out=self.offsets[1:])
        capacity = self.capacity
        if legacy:
            # The baseline reads the final offset to determine the valid output extent.
            capacity = min(capacity, int(self.offsets[-1].get()))
            self.count_readbacks += 1
        impl((self.rows,), (32,), args + (np.int32(capacity), np.int32(1)))
