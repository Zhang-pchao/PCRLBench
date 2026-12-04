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
    const int lane = threadIdx.x;
    long long used = 0;
    for (int first=0; first<width; first+=32) {
        int col = first+lane;
        int slot = row*width+col;
        bool valid = col < width && keep(pos,box,ids,shifts,row,slot,cutoff2);
        unsigned mask = __ballot_sync(0xffffffffu,valid);
        if (pack && valid) {
            unsigned lower = (1u << lane)-1u;
            long long at = offsets[row]+used+__popc(mask & lower);
            if (at < capacity) output[at] = slot;
        }
        used += __popc(mask);
    }
    if (!pack && lane==0) counts[row] = used;
}
