"""Legacy serial-per-row neighbor compaction with a synchronous host count readback."""
import cupy as cp
import numpy as np

_KERNEL = cp.RawKernel(
    r"""
__device__ bool keep(const double* pos, const double* box, const int* ids,
                     const int* shifts, int center, int slot, double cutoff2) {
    int j = ids[slot];
    if (j < 0) return false;
    bool same = (j == center);
    double norm2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        int image = shifts[3 * slot + k];
        same = same && (image == 0);
        double dx = pos[3 * j + k] + image * box[k] - pos[3 * center + k];
        norm2 += dx * dx;
    }
    return !same && norm2 < cutoff2;
}

extern "C" __global__ void compact_legacy(const double* pos, const double* box,
    const int* ids, const int* shifts, int width, double cutoff2,
    const long long* offsets, long long* counts, int* output, int capacity, int pack) {
    int row = blockIdx.x;
    if (threadIdx.x != 0) return;
    long long used = 0;
    for (int i = 0; i < width; ++i) {
        int slot = row * width + i;
        if (keep(pos, box, ids, shifts, row, slot, cutoff2)) {
            if (pack && offsets[row] + used < capacity) output[offsets[row] + used] = slot;
            ++used;
        }
    }
    if (!pack) counts[row] = used;
}
""",
    "compact_legacy",
    options=("--std=c++14",),
)


def build(pos, box, ids, shifts, cutoff2, offsets, counts, output, capacity):
    rows, width = int(ids.shape[0]), int(ids.shape[1])
    offsets[0] = 0
    _KERNEL(
        (rows,),
        (32,),
        (pos, box, ids, shifts, np.int32(width), np.float64(cutoff2), offsets, counts, output, np.int32(capacity), np.int32(0)),
    )
    cp.cumsum(counts, out=offsets[1:])
    # Legacy host readback stalls GPU execution and breaks CUDA stream capture.
    effective_cap = min(int(capacity), int(offsets[-1].get()))
    _KERNEL(
        (rows,),
        (32,),
        (pos, box, ids, shifts, np.int32(width), np.float64(cutoff2), offsets, counts, output, np.int32(effective_cap), np.int32(1)),
    )
