# Periodic soft coordination

For probe h and center i, let d(h,i) be the Euclidean minimum-image distance in an orthorhombic cell. The soft assignment is w(h,i) = exp(−κ d(h,i)) / Σⱼ exp(−κ d(h,j)). The returned occupancy of center i is Σₕ w(h,i). Each probe contributes one unit in total and equal-distance centers share the contribution. Positions and box lengths use nm and κ uses nm⁻¹. This corresponds to the occupancy underlying PLUMED's VORONOI_COORDINATION with zero reference and linear power. Some historical inputs use negative LAMBDA in exp(LAMBDA × distance). [Published CV definitions](https://github.com/Zhang-pchao/GlycineTautomerism/tree/0f9f35eba8d82f609097d35a6613dc8bb6e8fe40/Voronoi_collective_variables) · [PLUMED action](https://www.plumed.org/doc-master/user-doc/html/VORONOI_COORDINATION/)

## Physics and cost

The verifier independently computes squared minimum-image distances component by component and uses log-domain normalization. It covers ties, periodic translations, center/probe permutations, a single center, empty probe sets, κ = 0 and strong localization. The visible two-center case also has an analytic solution. The per-occupancy threshold is `atol=1e-9, rtol=1e-11` for float64 synthetic cases. An optional second reference invokes an installed PLUMED driver on six frames and compares all 18 site occupancies. The scope is the CV value; no derivatives or biased dynamics are scored.

| Workload | Frames per timed program | Centers | Probes |
|---|---:|---:|---:|
| Small | 36 | 16 | 64 |
| Medium | 24 | 64 | 192 |

At each size the grader generates nine distinct batches from the recorded seed. It evaluates the submission, readable starter and tuned control on the same bytes. One unscored warm-up is followed by fresh Python processes, with balanced randomized order, one CPU affinity on Linux and single-threaded numerical libraries. The external wall clock covers process startup, input decoding, the calculation and output serialization. Data generation, reference evaluation and source staging are outside the clock. Every timed output is checked numerically.

For each comparator, sort the nine paired ratios of control time / submission time. Report the median and order statistics 2 and 8. Under independent continuous ratios this gives 96.09% distribution-free coverage for that scale's population median. Correlated machine load and cross-host variability warrant repeated runs. The interval is pointwise per comparator and size. The predeclared practical margin of 10% is a benchmark design choice.

| Evidence at one scale | Verdict |
|---|---|
| Lower bound > 1.10 | Improved |
| Lower bound ≥ 1/1.10 and the improvement criterion was not met | Competitive |
| Upper bound < 1/1.10 | Slower |
| Remaining intervals | Unresolved |

The official binary reward requires correct physics and a competitive or improved starter comparison at both sizes. `meets_tuned_target` records the stronger two-size target after both timing comparisons complete. If physics fails before timing completes, consult `failure` and `current_case`. The scorer returns measured errors and timings, so callers can audit borderline outcomes. A candidate within the margin and a candidate with unresolved performance are different outcomes.

## Repeat the checks

Run from the repository root in the NumPy environment described in the [main README](../../../README.md).

```sh
task=tasks/voronoi/soft-coordination-cpu
python -m unittest discover -s "$task/tests" -p 'test_*.py' -v
python "$task/tests/grade.py" --candidate "$task/solution/submission.py" \
  --environment "$task/environment" --seed 731 --report /tmp/pcrl-oracle.json
# Optional with a PLUMED build providing VORONOI_COORDINATION
python "$task/tests/check_plumed.py" --plumed plumed
```

The starter, oracle, tuned control, grader and coordinate generator are original benchmark implementations. All benchmark coordinates are synthetic. The tuned control uses component-wise NumPy arrays and the oracle uses blocked 3D displacements. The comparison measures complete Python workloads at the stated sizes. Prior engine speedups depend on build, atom count, parallel layout, neighbor settings and bias schedule.
