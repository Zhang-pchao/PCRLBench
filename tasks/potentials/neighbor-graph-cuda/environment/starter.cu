// Harness launches one warp per center. Each input slot is a directed image.
__device__ bool keep(const double* pos, const double* box, const int* ids,
                     const int* shifts, int center, int slot, double cutoff2) {
    int j = ids[slot];
    if (j < 0) return false;
    bool same = j == center;
    double norm2 = 0;
    for (int k=0; k<3; ++k) {
        int image = shifts[3*slot+k];
        same = same && image == 0;
        double dx = pos[3*j+k] + image*box[k] - pos[3*center+k];
        norm2 += dx*dx;
    }
    return !same && norm2 < cutoff2;
}

extern "C" __global__ void compact(const double* pos, const double* box, const int* ids,
    const int* shifts, int width, double cutoff2, const long long* offsets,
    long long* counts, int* output, int capacity, int pack) {
    int row = blockIdx.x;
    if (threadIdx.x != 0) return;
    long long used = 0;
    for (int i=0; i<width; ++i) {
        int slot = row*width+i;
        if (keep(pos,box,ids,shifts,row,slot,cutoff2)) {
            if (pack && offsets[row]+used < capacity) output[offsets[row]+used] = slot;
            ++used;
        }
    }
    if (!pack) counts[row] = used;
}
