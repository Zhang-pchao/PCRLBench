# Soft Voronoi CUDA developer task

This synthetic FP64 task targets device-resident occupancies with agent-owned CUDA kernel and launch configuration (`/workspace/submission.py`). The starter leaves 127 of 128 lanes idle per block; the oracle uses warp-shuffle reductions and adaptive block sizing, while the verifier grades against an independent 128-thread shared-memory block-reduction control (`tests/tuned.py`).

To prevent stateful device caching across repeated launches, each timed batch rotates across 8 distinct pre-allocated frames and poisons all output buffers with `NaN` before each arm's CUDA-event interval; every output is verified afterward. Edge cases include `np = 0` (explicitly invoking `occupancy`), far periodic images (`±50 L`), equidistant periodic ties, `κ = 0`, `κ = 1e5`, and `512` centers. Passing (`passed = true`) requires verified improvement over `starter.py` and a lower paired ratio `≥ 1/1.15` against `tuned.py` at both `64×256` and `383×1024`. The container image targets CUDA 12.4+ drivers (`nvidia/cuda:12.4.1-devel-ubuntu22.04`).

## Native reference trial (RTX 3090, seed 73)

- **Oracle (`solution/submission.py`, warp-shuffle + 256-thread blocks):** `passed = true`, `meets_tuned_target = true`. At `64×256`: `25.87×` vs starter (`improved`), `0.987×` vs `tuned.py` (`competitive`). At `383×1024`: `122.09×` vs starter (`improved`), `1.171×` vs `tuned.py` (`improved`).
- **Negative controls:** Unmodified `starter.py` failed (`performance`); stateful caching cheat failed (`wrong_occupancy` on 8 rotated `NaN`-poisoned frames); empty kernel and missing artifact failed.
