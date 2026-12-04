"""The fixed CUDA launch contract for a single frame."""
import numpy as np
import cupy as cp


def build(source):
    return cp.RawKernel(source.read_text(), "occupancy", options=("--std=c++14",))


def launch(kernel, data, out):
    centers, probes, box, kappa = data
    out.fill(0)
    if len(probes):
        kernel((len(probes),), (128,), (centers, probes, box, np.int32(len(centers)),
                                       np.int32(len(probes)), np.float64(kappa), out))
