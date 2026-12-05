"""Readable serial-per-probe CUDA baseline (leaves 127 of 128 threads idle)."""
import cupy as cp
import numpy as np

_KERNEL = cp.RawKernel(
    r"""
__device__ double distance_to(const double* probe, const double* center, const double* box) {
    double r2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        double x = probe[k] - center[k];
        x -= box[k] * nearbyint(x / box[k]);
        r2 += x * x;
    }
    return sqrt(r2);
}

extern "C" __global__ void occupancy(const double* centers, const double* probes,
                                      const double* box, int nc, int np,
                                      double kappa, double* counts) {
    if (threadIdx.x != 0 || blockIdx.x >= np) return;
    const double* p = probes + 3 * blockIdx.x;
    double nearest = 1.0e300;
    for (int i = 0; i < nc; ++i)
        nearest = fmin(nearest, distance_to(p, centers + 3 * i, box));
    double total = 0.0;
    for (int i = 0; i < nc; ++i)
        total += exp(-kappa * (distance_to(p, centers + 3 * i, box) - nearest));
    for (int i = 0; i < nc; ++i) {
        double w = exp(-kappa * (distance_to(p, centers + 3 * i, box) - nearest));
        atomicAdd(counts + i, w / total);
    }
}
""",
    "occupancy",
    options=("--std=c++14",),
)


def occupancy(centers, probes, box, kappa, out):
    out.fill(0.0)
    np_count = int(probes.shape[0])
    if np_count:
        _KERNEL(
            (np_count,),
            (128,),
            (
                centers,
                probes,
                box,
                np.int32(centers.shape[0]),
                np.int32(np_count),
                np.float64(kappa),
                out,
            ),
        )
