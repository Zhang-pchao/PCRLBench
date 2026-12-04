// Launch one block per probe. This serial baseline leaves 127 lanes idle.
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
        nearest = fmin(nearest, distance_to(p, centers + 3*i, box));
    double total = 0;
    for (int i = 0; i < nc; ++i)
        total += exp(-kappa * (distance_to(p, centers + 3*i, box) - nearest));
    for (int i = 0; i < nc; ++i) {
        double w = exp(-kappa * (distance_to(p, centers + 3*i, box) - nearest));
        atomicAdd(counts + i, w / total);
    }
}
