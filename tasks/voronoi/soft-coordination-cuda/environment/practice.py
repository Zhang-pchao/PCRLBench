import sys
from pathlib import Path
import cupy as cp
import numpy as np
from cuda_task import build, launch

kernel = build(Path(sys.argv[1]))
centers = cp.asarray([[0., 0., 0.], [1., 0., 0.]])
probes = cp.asarray([[0.5, 0., 0.], [1.99, 0., 0.]])
out = cp.empty(2)
launch(kernel, (centers, probes, cp.asarray([2., 3., 4.]), 3.), out)
n = 0.5 + 1 / (1 + np.exp(-3 * 0.98))
np.testing.assert_allclose(out.get(), [n, 2-n], atol=1e-10)
print("Two-center analytic CUDA check passed.")
