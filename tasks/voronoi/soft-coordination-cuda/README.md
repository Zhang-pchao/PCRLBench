# Soft Voronoi CUDA developer task

This synthetic, FP64 task targets device-resident occupancies. The starter uses one active lane per probe. The example solution cooperatively reduces the minimum and normalization within a block and accumulates the partial occupancy with FP64 atomics. The grader uses an independent NumPy reference and verifies both untimed and timed cases. It covers coincident centers, an empty probe set, strong localization, zero inverse length and the 512-center contract limit.

A timing sample is 16 launches including output zeroing. Kernel compilation, allocation and host/device copies precede the CUDA events. Each size has nine randomized paired batches. Sorted ratios 2 and 8 give a pointwise 96.09% median interval under independent continuous pairs. A missing device or broken runtime prevents grading. Use an NVIDIA GPU with native double atomics and a CUDA 12.6-compatible driver. On a GPU-enabled Harbor backend, the manifest requests one GPU. For a trusted native replay using CuPy 13.6:

```sh
task=tasks/voronoi/soft-coordination-cuda
python "$task/environment/practice.py" "$task/solution/submission.cu"
python "$task/tests/grade.py" --candidate "$task/solution/submission.cu" \
  --environment "$task/environment" --seed 73 --report gpu-report.json
```

This kernel is independently implemented for the benchmark. PLUMED also implements derivatives, virial, collective reductions and integration with its action scheduler. Engine-level claims require engine timing. [Original actions](https://github.com/plumed/plumed2/pull/1442) · [GPU assignment](https://github.com/plumed/plumed2/pull/1645) · [GPU reductions](https://github.com/plumed/plumed2/pull/1717)

## Native reference trial

On one RTX 3090 with seed 73, the largest absolute occupancy error on the six untimed edge cases was 3.11e−15. For 64 centers × 256 probes, starter time divided by example-solution time was 21.96 [20.81, 22.87]. For 383 × 1,024 it was 108.17 [108.05, 108.77]. Both comparisons use the deliberately serial-per-probe device starter including output zeroing. The starter itself passed the baseline gate; an empty kernel and a missing artifact failed. These are native CUDA calibration results. GPU Harbor-container qualification and blinded model trials are separate milestones.

The engineering revision additionally measures a fixed optimized in-task control in each paired batch. Report `passed` (basic) and `meets_tuned_target` (stretch) independently. In a new native seed-73 trial on RTX 3090, the starter attained only the basic gate, and the example solution attained both. Tuned/submission median ratios for the example were 0.987 and 1.001 at the two sizes. This comparator measures the exercise's fixed implementation.
