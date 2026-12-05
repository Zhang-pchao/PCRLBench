# Periodic soft coordination

For probe h and center i, let d(h,i) be the Euclidean minimum-image distance in an orthorhombic cell. The soft assignment is w(h,i) = exp(−κ d(h,i)) / Σⱼ exp(−κ d(h,j)). The returned occupancy of center i is Σₕ w(h,i). Each probe contributes one unit in total and equal-distance centers share the contribution. Positions and box lengths use nm and κ uses nm⁻¹. This corresponds to the occupancy underlying PLUMED's VORONOI_COORDINATION with zero reference and linear power. [Published CV definitions](https://github.com/Zhang-pchao/GlycineTautomerism/tree/0f9f35eba8d82f609097d35a6613dc8bb6e8fe40/Voronoi_collective_variables) · [PLUMED action](https://www.plumed.org/doc-master/user-doc/html/VORONOI_COORDINATION/)

## Physics and cost

The verifier independently computes squared minimum-image distances component by component and uses log-domain normalization. It covers ties across periodic boundaries, far periodic translations, center/probe permutations, a single center, empty probe sets, κ = 0, strong localization and a 4,096-probe chunking case. The per-occupancy threshold is `atol=1e-9, rtol=1e-11` for float64 synthetic cases. An optional second reference invokes an installed PLUMED driver on six frames and compares all 18 site occupancies. The scope is the CV value; no derivatives or biased dynamics are scored.

| Workload | Frames per timed batch | Centers | Probes |
|---|---:|---:|---:|
| Small | 80 | 24 | 96 |
| Medium | 64 | 64 | 256 |

At each size the grader generates nine distinct batches from the recorded seed. Each arm runs in a fresh privilege-dropped subprocess pinned to one CPU with single-threaded BLAS. The subprocess imports NumPy and loads the candidate before signaling `PCRL_READY`; only then does the parent start `perf_counter_ns` and stream the batch bytes over stdin. This keeps Python/NumPy startup outside the clock while keeping the timer unspoofable in the parent.

For each comparator, sort the nine paired ratios of control time / submission time. Report the median and order statistics 2 and 8 (96.09% pointwise distribution-free coverage under independent continuous pairs). Passing (`passed = true`, reward 1) requires exact physics, a verified improvement over the starter (`low > 1.10`) and a lower ratio `≥ 1/1.25` against the independent tuned NumPy control at both scales; submitting the starter fails. `meets_tuned_target` records matching the tuned control within 10% (`low ≥ 1/1.10`) at both scales.
