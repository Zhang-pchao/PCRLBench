# Research tasks and evidence milestones

## Core engineering and physics tasks

| Task | Submission | Independent evidence |
|---|---|---|
| [Axisymmetric VOF volume](../tasks/multiphase/axisymmetric-vof-volume/) | Edit `volume.py` consumed by fixed caller | Closed-form volumes across 3 length scales (12 orders of magnitude in volume), empty/full/tangent cuts, all 8 plane-normal sign octants, and full-sphere `z ∈ [-R, R]` refinement. Both polygon triangulation and Green's theorem line integrals pass. |
| [Voronoi CPU](../tasks/voronoi/soft-coordination-cpu/) | Submit `submission.py` | Independent log-domain reference + optional PLUMED 2.11 check, far periodic images, equidistant periodic ties, 4,096-probe chunking. Framed-pipe ready handshake excludes Python/NumPy startup & teardown from parent-owned wall clock; starter fails, tuned gate required. |
| [Voronoi CUDA](../tasks/voronoi/soft-coordination-cuda/) | Edit `submission.py` (kernel + launch config) | Independent FP64 host reference including `np = 0`, far periodic images and ties; 8 rotated `NaN`-poisoned frames per batch prevent stateful caching; starter fails, independent `tuned.py` gate required. |
| [CUDA graph](../tasks/potentials/neighbor-graph-cuda/) | Edit `submission.py` (host orchestration + kernel) | Continuous FP64 geometry (`rc ± 1e-8`, `±1e-12`, `|shift| = 2`), permutation-invariant intra-row edge checks, **hardware CUDA Stream Capture** enforcing zero host readbacks/syncs, and kernel-bound timing on 4 rotated poisoned buffers (`16384×32` vs `16384×192`, `dense/sparse ~ 4×`); starter fails. |
| [DPGEN2 workflow patch](../tasks/active-learning/dpgen2-selector-patch/) | Edit `selector.py` consumed by fixed caller | Legacy path without COLVAR, real PLUMED comments/blank lines, isolated clock-drift vs non-monotonicity, header/column/infinity/extra-row errors, multi-trajectory XYZ/audit reconciliation, plus 13-case upstream parity check. |

## Auxiliary diagnostic and rule probes

| Task | Public source or data basis | Hardened grading checks |
|---|---|---|
| [CPU graph](../tasks/potentials/neighbor-graph-cpu/) | Periodic neighbor-adapter boundary | Continuous FP64 near-cutoff probes (`±1e-8`, rejecting FP32), `|shift| = 2`, out-of-box coordinates, intermediate capacities and harmonic forces. |
| [Kokkos / OPES tuning](../tasks/engine/kokkos-opes-tuning/) | Measured RTX 3090 LAMMPS/PLUMED tables | Single-block force/CV/bias/deposition counterfactuals in both `select` and `confirm` (including corrupted `baseline`), distinct `within_margin`, and both one-sided `unresolved` intervals. |
| [Frame selection](../tasks/active-learning/cv-frame-selection/) | Bounded DPGEN2 trust/coverage probe | Asymmetric non-zero-origin non-unit grids, distinct axis/region fields, duplicate/mismatched/nonfinite `frames` and ragged `colvar` rows. |
| [Electrode bubble](../tasks/multiphase/oer-transfer-audit/) | Independent synthetic oxygen budgets | Two-sided tight Faradaic residuals (`±0.002` vs `0.001` nmol), negative `coarse − fine`, `|fine|` vs `|coarse|` denominator discriminators, and 2-point / 4-point / split-run contact-hold schedules. |
| [Potential selection](../tasks/potentials/dpa4c-cost-evidence/) | Independent model cards & paired timings | Tight E/F parity bounds (`2e-5` / `2e-4`), empty `warm_ms`, partial missing training cost, lexical tie-break, and paired 9-sample `unresolved` verdict. |

`tools/check_grading_regressions.py` runs 42 targeted defect mutants and 3 valid alternative implementations across the seven stdlib CPU tasks in CI. Compare scores only with the exact task revision and separate core engineering tasks from auxiliary rule probes.

## Next milestones and stopping criteria

1. **Private unseen task families & blind baselines.** Build private held-out tasks (`Q01` quantum harmonic oscillator variances, `S02` static-bias free-energy reweighting) outside public GitHub using the `axisymmetric-vof-volume` template, then run blinded multi-model trials (with prompt/tool ablations) at fixed budgets.
2. **GPU container qualification.** Both CUDA `Dockerfile` images (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, `numpy==2.2.6`, `cupy-cuda12x==13.6.0`) are verified under network-isolated GPU containers (`--nv --containall --net --network none`, oracle + starter/readback/wrong/blank gates); Docker GPU Harbor runner parity remains desirable on Docker-GPU hosts.
3. **Engine-level attribution.** For DPA4C whole-step speedups, hold `compressed.pt2` and the LAMMPS binary fixed and swap only the neighbor-compaction path in `pair_deepmd_kokkos.cpp` across system sizes.
4. **Deeper physics coverage.** Extend Voronoi to analytical coordinate derivatives and virials checked against finite differences, and upgrade CPU neighbor-graph construction to raw-coordinate spatial cell lists and triclinic cells.
