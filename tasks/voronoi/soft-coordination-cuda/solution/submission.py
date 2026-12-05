"""Warp-shuffle cooperative FP64 Voronoi kernel with 256-thread blocks."""
import cupy as cp
import numpy as np

_KERNEL = cp.RawKernel(
    r"""
__device__ __forceinline__ double warp_min(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmin(v, __shfl_down_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

extern "C" __global__ void occupancy(const double* __restrict__ centers,
                                      const double* __restrict__ probes,
                                      const double* __restrict__ box,
                                      int nc, int np, double kappa,
                                      double* __restrict__ counts) {
    const int probe = blockIdx.x;
    if (probe >= np) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const double px = probes[3 * probe + 0];
    const double py = probes[3 * probe + 1];
    const double pz = probes[3 * probe + 2];
    const double bx = box[0], by = box[1], bz = box[2];
    const double ibx = 1.0 / bx, iby = 1.0 / by, ibz = 1.0 / bz;

    __shared__ double dists[512];
    __shared__ double red[32];

    double local_min = 1.0e300;
    for (int i = tid; i < nc; i += blockDim.x) {
        double dx = px - centers[3 * i + 0];
        double dy = py - centers[3 * i + 1];
        double dz = pz - centers[3 * i + 2];
        dx -= bx * nearbyint(dx * ibx);
        dy -= by * nearbyint(dy * iby);
        dz -= bz * nearbyint(dz * ibz);
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        dists[i] = d;
        local_min = fmin(local_min, d);
    }
    double wmin = warp_min(local_min);
    if (lane == 0) red[warp] = wmin;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < nwarps) ? red[lane] : 1.0e300;
        v = warp_min(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const double nearest = red[0];

    double local_sum = 0.0;
    for (int i = tid; i < nc; i += blockDim.x) {
        double w = exp(-kappa * (dists[i] - nearest));
        dists[i] = w;
        local_sum += w;
    }
    double wsum = warp_sum(local_sum);
    if (lane == 0) red[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < nwarps) ? red[lane] : 0.0;
        v = warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const double inv_total = 1.0 / red[0];
    for (int i = tid; i < nc; i += blockDim.x) {
        atomicAdd(counts + i, dists[i] * inv_total);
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
        nc = int(centers.shape[0])
        threads = 128 if nc <= 128 else 256
        _KERNEL(
            (np_count,),
            (threads,),
            (
                centers,
                probes,
                box,
                np.int32(nc),
                np.int32(np_count),
                np.float64(kappa),
                out,
            ),
        )
