import importlib.util
from pathlib import Path
import sys
import cupy as cp
import numpy as np


spec = importlib.util.spec_from_file_location("pcrl_cuda_graph", Path(sys.argv[1]).resolve())
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

pos = cp.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=cp.float64)
box = cp.asarray([3.0, 3.0, 3.0], dtype=cp.float64)
ids = cp.asarray([[0, 1], [0, -1]], dtype=cp.int32)
shifts = cp.zeros((2, 2, 3), dtype=cp.int32)
offsets = cp.full(3, -7, dtype=cp.int64)
counts = cp.full(2, -7, dtype=cp.int64)
output = cp.full(2 + 8, -1, dtype=cp.int32)
mod.build(pos, box, ids, shifts, 1.0, offsets, counts, output, 2)
assert offsets.get().tolist() == [0, 1, 2], offsets.get().tolist()
assert output[:2].get().tolist() == [1, 2], output[:2].get().tolist()
assert np.all(output[2:].get() == -1)
print("Practice graph passed.")
