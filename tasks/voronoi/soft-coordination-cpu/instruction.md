# Optimize a periodic soft Voronoi coordination CV

Submit **/workspace/submission.py** defining `coordination(centers, probes, box, kappa)`. Use Python and NumPy. The evaluator calls your function once per frame. Return one finite floating-point occupancy per center, in input order.

Coordinates are float64 arrays with shapes `(C,3)` and `(P,3)`, in nm. The orthorhombic box contains three positive lengths in nm. Coordinates may lie outside the primary cell. There is at least one center. Zero probes is valid. The inverse length `kappa` is nonnegative in nm⁻¹. For each probe find its minimum-image distance to **every** center. Normalize the weights proportional to `exp(-kappa * distance)` over centers for that probe. Sum the normalized weights over probes. Exact ties share weight. Preserve precision even when all unshifted exponentials would underflow.

Use `/opt/pcrl/starter.py` as the readable CPU baseline. Try `python /opt/pcrl/practice.py /workspace/submission.py` while developing. Work from the inputs of each call. Use one CPU and keep intermediate memory within the task allocation.

The verifier checks occupancies against an independent implementation, including periodic images, atom reordering, ties and numerical extremes. It then compares your program and the fixed starter on fresh, matched frames at two scales. The cost includes Python startup, input decoding, kernel work and output encoding. You pass by meeting the numerical tolerance and the one-CPU performance requirement at both scales. The lower bound of the paired speed ratio (starter time / submission time) must reach 1/1.10. A lower bound above 1.10 records a verified improvement. Final times and verdicts are measured by the evaluator.

A second, fixed optimized NumPy control gives a separate stretch target. The report applies the same margin and interval to this control. This comparison concerns the CPU occupancy kernel. Engine-level PLUMED or LAMMPS throughput requires a matched engine experiment.
