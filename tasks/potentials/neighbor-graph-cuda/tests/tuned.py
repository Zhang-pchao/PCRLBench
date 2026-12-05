"""Independent 4-warp-per-block device-resident CUDA graph compaction control."""
import cupy as cp
import numpy as np

_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__ void compact_multiwarp(const double* __restrict__ pos,
    const double* __restrict__ box, const int* __restrict__ ids,
    const int* __restrict__ shifts, int rows, int width, double cutoff2,
    long long* __restrict__ offsets, long long* __restrict__ counts,
    int* __restrict__ output, int capacity, int pack) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (!pack && blockIdx.x == 0 && threadIdx.x == 0) offsets[0] = 0;
    if (row >= rows) return;
    const double cx = pos[3 * row + 0];
    const double cy = pos[3 * row + 1];
    const double cz = pos[3 * row + 2];
    const double bx = box[0], by = box[1], bz = box[2];
    const long long base = pack ? offsets[row] : 0;
    long long used = 0;
    for (int first = 0; first < width; first += 32) {
        int col = first + lane;
        int slot = row * width + col;
        bool valid = false;
        if (col < width) {
            int j = ids[slot];
            if (j >= 0) {
                int sx = shifts[3 * slot + 0];
                int sy = shifts[3 * slot + 1];
                int sz = shifts[3 * slot + 2];
                if (!(j == row && sx == 0 && sy == 0 && sz == 0)) {
                    double dx = pos[3 * j + 0] + sx * bx - cx;
                    double dy = pos[3 * j + 1] + sy * by - cy;
                    double dz = pos[3 * j + 2] + sz * bz - cz;
                    valid = (dx * dx + dy * dy + dz * dz) < cutoff2;
                }
            }
        }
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
    "compact_multiwarp",
    options=("--std=c++14",),
)


def build(pos, box, ids, shifts, cutoff2, offsets, counts, output, capacity):
    rows, width = int(ids.shape[0]), int(ids.shape[1])
    grid = (rows + 3) // 4
    args = (pos, box, ids, shifts, np.int32(rows), np.int32(width), np.float64(cutoff2), offsets, counts, output, np.int32(capacity))
    _KERNEL((grid,), (128,), args + (np.int32(0),))
    cp.cumsum(counts, out=offsets[1:])
    _KERNEL((grid,), (128,), args + (np.int32(1),))
