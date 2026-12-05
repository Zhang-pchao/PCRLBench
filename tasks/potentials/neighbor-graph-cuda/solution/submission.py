"""Device-resident warp-ballot neighbor compaction without host readbacks."""
import cupy as cp
import numpy as np

_KERNEL = cp.RawKernel(
    r"""
__device__ __forceinline__ bool keep(const double* __restrict__ pos,
                                     const double* __restrict__ box,
                                     const int* __restrict__ ids,
                                     const int* __restrict__ shifts,
                                     int center, int slot, double cutoff2,
                                     double cx, double cy, double cz,
                                     double bx, double by, double bz) {
    int j = ids[slot];
    if (j < 0) return false;
    int sx = shifts[3 * slot + 0];
    int sy = shifts[3 * slot + 1];
    int sz = shifts[3 * slot + 2];
    if (j == center && sx == 0 && sy == 0 && sz == 0) return false;
    double dx = pos[3 * j + 0] + sx * bx - cx;
    double dy = pos[3 * j + 1] + sy * by - cy;
    double dz = pos[3 * j + 2] + sz * bz - cz;
    return (dx * dx + dy * dy + dz * dz) < cutoff2;
}

extern "C" __global__ void compact_warp(const double* __restrict__ pos,
    const double* __restrict__ box, const int* __restrict__ ids,
    const int* __restrict__ shifts, int width, double cutoff2,
    long long* __restrict__ offsets, long long* __restrict__ counts,
    int* __restrict__ output, int capacity, int pack) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (!pack && row == 0 && lane == 0) offsets[0] = 0;
    const double cx = pos[3 * row + 0];
    const double cy = pos[3 * row + 1];
    const double cz = pos[3 * row + 2];
    const double bx = box[0], by = box[1], bz = box[2];
    const long long base = pack ? offsets[row] : 0;
    long long used = 0;
    for (int first = 0; first < width; first += 32) {
        int col = first + lane;
        int slot = row * width + col;
        bool valid = col < width && keep(pos, box, ids, shifts, row, slot, cutoff2, cx, cy, cz, bx, by, bz);
        unsigned mask = __ballot_sync(0xffffffffu, valid);
        if (pack && valid) {
            unsigned lower = (1u << lane) - 1u;
            long long at = base + used + __popc(mask & lower);
            if (at < capacity) output[at] = slot;
        }
        used += __popc(mask);
    }
    if (!pack && lane == 0) counts[row] = used;
}
""",
    "compact_warp",
    options=("--std=c++14",),
)


def build(pos, box, ids, shifts, cutoff2, offsets, counts, output, capacity):
    rows, width = int(ids.shape[0]), int(ids.shape[1])
    args = (pos, box, ids, shifts, np.int32(width), np.float64(cutoff2), offsets, counts, output, np.int32(capacity))
    _KERNEL((rows,), (32,), args + (np.int32(0),))
    cp.cumsum(counts, out=offsets[1:])
    _KERNEL((rows,), (32,), args + (np.int32(1),))
