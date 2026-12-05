"""Independent fixed 128-thread shared-memory block-reduction CUDA control."""
import cupy as cp
import numpy as np

_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__ void occupancy(const double* centers, const double* probes,
                                      const double* box, int nc, int np,
                                      double kappa, double* counts) {
    const int lane = threadIdx.x;
    const int probe = blockIdx.x;
    if (probe >= np) return;
    __shared__ double weights[512];
    __shared__ double scratch[128];
    double nearest = 1.0e300;
    for (int i = lane; i < nc; i += blockDim.x) {
        double r2 = 0.0;
        for (int k = 0; k < 3; ++k) {
            double x = probes[3 * probe + k] - centers[3 * i + k];
            x -= box[k] * nearbyint(x / box[k]);
            r2 += x * x;
        }
        weights[i] = sqrt(r2);
        nearest = fmin(nearest, weights[i]);
    }
    scratch[lane] = nearest;
    __syncthreads();
    for (int width = blockDim.x / 2; width; width /= 2) {
        if (lane < width) scratch[lane] = fmin(scratch[lane], scratch[lane + width]);
        __syncthreads();
    }
    nearest = scratch[0];
    __syncthreads();
    double total = 0.0;
    for (int i = lane; i < nc; i += blockDim.x) {
        weights[i] = exp(-kappa * (weights[i] - nearest));
        total += weights[i];
    }
    scratch[lane] = total;
    __syncthreads();
    for (int width = blockDim.x / 2; width; width /= 2) {
        if (lane < width) scratch[lane] += scratch[lane + width];
        __syncthreads();
    }
    for (int i = lane; i < nc; i += blockDim.x)
        atomicAdd(counts + i, weights[i] / scratch[0]);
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
