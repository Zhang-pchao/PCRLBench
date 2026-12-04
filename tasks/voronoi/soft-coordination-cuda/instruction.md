# Optimize periodic soft Voronoi assignment in CUDA

Submit a CUDA translation unit at `/workspace/submission.cu`. Preserve the `extern "C" __global__ void occupancy` interface in `/opt/pcrl/starter.cu`. Every launch has one 128-thread block per probe, an orthorhombic box and row-major FP64 xyz inputs in nm. The output is initially zero. There are 1–512 centers, including values exceeding the block size, and zero or more probes.

For each probe, distribute one unit over the centers in proportion to exp(−κd), using minimum-image Euclidean distances and nonnegative κ in nm⁻¹. Sum the assignments by center. Equal distances share occupancy. Coordinates may lie outside the primary cell. Handle underflow and preserve input order.

Try `python /opt/pcrl/practice.py /workspace/submission.cu`. The grader compares with a separate CPU reference and measures elapsed device time against the serial-per-probe GPU starter. Keep compilation and host transfers outside the measured interval. The task requires correct occupancies and a lower paired speed ratio bound of at least 1/1.10 at both sizes. A bound greater than 1.10 earns an improvement verdict.

The verifier also measures a fixed block-reduction CUDA control. The separate `meets_tuned_target` flag requires meeting the same margin against that control at both sizes. The binary task reward uses the starter gate.
