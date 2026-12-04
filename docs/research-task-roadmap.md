# Research tasks and evidence milestones

## Scientific decision and data-selection tasks

| Task | Public source or data basis | Independent grading target |
|---|---|---|
| [Frame selection](../tasks/active-learning/cv-frame-selection/) | A bounded adaptation of the merged DPGEN2 selector and guide; all graded rows generated independently. | Half-open trust window, named CV field alignment and region union, representative per cell, preserved IDs. A selected frame incurs a labeling decision; its force disagreement is an uncertainty proxy. |
| [Electrode bubble](../tasks/multiphase/oer-transfer-audit/) | Independent oxygen budgets from a prescribed current and explicit ON/OFF and grid controls. | Four-electron Faraday balance, signed differential gas response, numerical resolution, scope of a component check and censored events. |
| [Potential selection](../tasks/potentials/dpa4c-cost-evidence/) | Three rows from the pinned public OMol-0 validation card; alternative deployment scenarios generated independently. | Two predictive accuracy constraints and the requested cost boundary. A training-hours comparison, an implementation-parity check and an inference measurement answer separate questions. |

Each task runs on one CPU without training, CFD integration or remote APIs. The open development solution and cases can be inspected. A blind evaluation requires separate instances and repeat attempts recording model, harness, budget, errors and first-pass vs repaired results. Oracle runs qualify the task.

## Engineering tasks and measured boundaries

| Task | Submission | Independent evidence |
|---|---|---|
| [Workflow patch](../tasks/active-learning/dpgen2-selector-patch/) | Edit an importable selector consumed by a fixed caller | Validate old configurations, multiple real COLVAR files, frame identity, total budget, actual written XYZ and audit. A separate upstream comparison checks uncapped eligible IDs, times and CV values. |
| [CPU graph](../tasks/potentials/neighbor-graph-cpu/) | Repair periodic candidate-to-edge mapping | Compare to dense periodic image enumeration, including strict cutoff, row order, global capacity and per-center force. |
| [CUDA graph](../tasks/potentials/neighbor-graph-cuda/) | Compact edges with a count/scan/pack interface | Bound the output, retain full counts, check edge identities and sparse/dense latency on the same GPU. Compare explicit host edge-count reads. |
| [VOF volume](../tasks/multiphase/axisymmetric-vof-volume/) | Integrate an axisymmetric reconstructed gas region | Check exact volumes of annuli/frusta, both clipping orientations, unequal cell sizes and convergence toward a hemisphere. |

The Kokkos/OPES task evaluates configuration decisions on recorded engine measurements. The DPA4C cost task evaluates use of validation and deployment evidence. For source-level performance, use the graph pair. The original CPU and CUDA Voronoi tasks have separate starter and tuned targets. Cite the task revision and each verdict when comparing agents. Earlier grades can be replayed at [the six-task release](https://github.com/Zhang-pchao/PCRLBench/tree/87b1a8e3cb96f4a16f9982ed2962a2c470246244).

## Next milestones and stopping criteria

1. **Active learning.** The bounded workflow patch now checks multi-trajectory alignment, candidate eligibility and provenance. The separate pinned upstream check matched eligible frame IDs and audit fields in 13 uncapped inputs. A full-policy comparison would also require identical quota, grid and sampling rules. Downstream scientific utility needs a matched labeling budget, trainer and independent test set.
2. **Bubble transport.** The geometric diagnostic is runnable. A subsequent stationary-cap diffusion reference would test transport independently. For moving-system departure, establish source and wetting controls, convergence and a sufficiently long event window.
3. **DPA4C.** The isolated CUDA graph and the native [whole-step deployment experiment](../benchmarks/lammps/README.md) have different interventions. Attribution to a production graph-builder patch requires replacing that specific path in a matched LAMMPS binary with other model operations held fixed.
4. **Agents.** Run independent blind attempts at fixed budgets and report by task and resource class. Oracle acceptance calibrates the grader.
