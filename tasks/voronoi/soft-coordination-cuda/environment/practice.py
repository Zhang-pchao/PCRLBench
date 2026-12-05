import importlib.util
from pathlib import Path
import sys
import cupy as cp
import numpy as np


def load_module(path):
    spec = importlib.util.spec_from_file_location("pcrl_cuda_voronoi", Path(path).resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = load_module(sys.argv[1])
centers = cp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=cp.float64)
probes = cp.asarray([[0.5, 0.0, 0.0], [1.99, 0.0, 0.0]], dtype=cp.float64)
box = cp.asarray([2.0, 3.0, 4.0], dtype=cp.float64)
out = cp.full(2, cp.nan, dtype=cp.float64)
mod.occupancy(centers, probes, box, 3.0, out)
n = 0.5 + 1.0 / (1.0 + np.exp(-3.0 * 0.98))
np.testing.assert_allclose(out.get(), [n, 2.0 - n], atol=1e-10)
empty = cp.empty((0, 3), dtype=cp.float64)
out.fill(cp.nan)
mod.occupancy(centers, empty, box, 3.0, out)
np.testing.assert_array_equal(out.get(), [0.0, 0.0])
print("Two-center analytic and empty-probe CUDA checks passed.")
