# Measuring a Kokkos / reactive Voronoi / OPES workflow

This collector times a real binary restart and a warm LAMMPS loop separately. It generates periodic O/H coordinates and velocities, uses two differentiable reactive Voronoi actions, deposits an OPES kernel every eight steps and saves a paired table for the [CPU policy task](../../tasks/engine/kokkos-opes-tuning/). All plans use Kokkos on one GPU. CPU and CUDA in the tables refer to the PLUMED Voronoi backend. Short trajectories test computational equivalence over the specified fixture. They provide no free-energy or sampling-efficiency estimate.

## Where the optimizations live

| Source | Change and evidence boundary |
|---|---|
| [LAMMPS fork PR #5](https://github.com/Zhang-pchao/lammps/pull/5) · open draft, inspected 2026-12-04 | Includes Kokkos host-field synchronization for PLUMED, current-step bias reporting, optional `read_restart ... atom/reserve N`, and atom-capacity growth changes. The earlier 16,384-atom allocation granularity affects memory capacity and work performed; it is not a fixed file-read delay. The PR reports workload-dependent performance, including effects with `read_data`. |
| [PLUMED #1442](https://github.com/plumed/plumed2/pull/1442) · merged | Establishes the reactive Voronoi actions, derivatives and neighbor-list machinery. |
| [PLUMED #1645](https://github.com/plumed/plumed2/pull/1645) · merged | Reuses soft assignment across actions and supports optional FP64 CUDA execution. |
| [PLUMED #1717](https://github.com/plumed/plumed2/pull/1717) · merged | Optimizes selected distance reductions on GPU. The author's RTX 3090 examples give 1.552 → 1.552 ms/step for 58 waters and 2.657 → 2.141 for 216 waters. These are upstream workloads with different sizes and histories from the fixtures below. |

## Replay on one GPU

Use one MPI rank, one OpenMP thread and an NVIDIA driver compatible with the chosen CUDA stack. The measured build reported LAMMPS 30 Sep 2026 Update 1, Kokkos 5.2.1 (double), PLUMED 2.11.0-dev and DeePMD-kit 3.2.1.dev105+gec584f906. Build with KOKKOS, CUDA and PLUMED, including the OPES and reactive Voronoi actions and the fork's restart keyword. For model runs enable GPU `deepmd/kk`. The binary, geometry and compiled model hashes travel with each table. Rebuilding on another host can change these hashes and the timings. [LAMMPS source revision](https://github.com/Zhang-pchao/lammps/commit/78b5482d5d42446ecbda400b33a4e6e830445bba) · [PLUMED source revision](https://github.com/plumed/plumed2/commit/f0aa24980231f8fee89ebc660ad77ee5c4241268)

The measured checkpoint is `DPA4C-Nano-OMol25-100M-v20260820.pt` (SHA-256 `22fcd55061ccdeeb80e17a8a7505098c28217dbe8ab86804596e74afcd8f0819`). Obtain it separately under its **CC BY-NC 4.0** terms. Use O/H atom ordering and the neutral singlet default for this checkpoint. The archive used here had SHA-256 `3db776dc695cf290afbfd7ba31e8b24732c82c94ac1d79796b3f515345ecb6ef`. [Pinned model card and checkpoint](https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/tree/2b2d3296e5401e5daac9ca9515fff0d790daf1c7)

From the repository root, with NumPy available, `lmp` on PATH and a fresh output location:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
python benchmarks/lammps/measure.py --cells 4 --seed 47 --output results/lj192

# Optional DeePMD trials with the public checkpoint
dp --pt-expt freeze -c DPA4C-Nano-OMol25-100M-v20260820.pt -o frozen --lower-kind graph
dp --pt-expt compress -i frozen.pt2 -o compressed.pt2
python benchmarks/lammps/measure.py --cells 3 --seed 53 --model compressed.pt2 --output results/dpa81
python benchmarks/lammps/measure.py --cells 4 --seed 47 --model compressed.pt2 --output results/dpa192
python benchmarks/lammps/check_inference.py --checkpoint DPA4C-Nano-OMol25-100M-v20260820.pt \
  --archive compressed.pt2 --output results/inference
```

Supply `--lmp` for an alternate executable and `--plugin` to the collector for a separately built PLUMED action library. The inference check additionally uses ASE 3.26, PyTorch and the DeePMD ASE calculator. It compares unbiased LAMMPS `run 0` against ASE for identical coordinates, cell and atom order. Across three 81-atom frames the maximum energy discrepancy was 8.91e−8 eV/atom (rounded up) and the maximum absolute force-component discrepancy was 1.70e−5 eV/Å. The same-model comparison tests export and interface agreement. It does not measure physical accuracy against electronic structure or ASE acceleration.

## Matched engine results

Each fixture generated a single restart. Twelve blocks each ran four plans in randomized order (144 timed trials across the three workloads). One extra CPU-CV trajectory per workload supplied the numerical reference. Plans have the same force model, initial conditions, timestep, 24 warm-up steps, 64 timed steps and output cadence. Each trajectory must preserve the printed CVs and bias, initial and terminal total forces, and 11 OPES depositions. The auto/reserve factor compares automatic atom capacity to an explicit reserve of 2,048. Both choices run the same executable.

| Workload on RTX 3090 | CPU CV + auto (ms/step) | CUDA CV + auto (ms/step) | Paired CPU/CUDA ratio [interval] |
|---|---:|---:|---|
| LJ, 192 atoms | 0.8365 | 0.3449 | 2.387 [2.196, 2.557] |
| DPA4C Nano, 81 atoms | 0.3939 | 0.4389 | 0.901 [0.894, 0.991] |
| DPA4C Nano, 192 atoms | 0.9712 | 0.5060 | 1.940 [1.878, 2.124] |

Times are per-arm medians on the final nine blocks. Ratios are medians of within-block ratios. Interval bounds are the second and eighth ordered ratios (pointwise 96.09% coverage for a continuous median with independent pairs). These repeats share a GPU and a restart. The interval describes within-session variation. At 81 atoms CUDA has a slower observed median; its interval crosses the predeclared practical regression boundary (1/1.10). The selector chose CPU on calibration. The startup timer covers `read_restart` in an already launched process; initialization, compilation and the whole job have different cost boundaries.

Run `export_records.py --task <development-task-directory> <measurements.json> ...` to rebuild the two compact task inputs. The command replaces both tables in the specified task. The first three chronological blocks are calibration. Confirmation uses the remaining nine. The published tables are development data.

## Next matched experiments

1. Compile old/new LAMMPS from pinned revisions with the same compiler and dependencies. Cross restart versus data input and small versus large systems. Measure capacity, read time and warm loop time separately. Qualify CV, forces, bias and deposition cadence for each arm.
2. Hold LAMMPS fixed and cross PLUMED revisions and CPU/CUDA backends; include workloads on both sides of the reduction crossover. Check derivatives and virial against a separate reference.
3. Compare DPA4 and DPA4C only after selecting compatible released checkpoints, a shared chemical domain, charge/spin and an independent accuracy target. Within ASE, compare uncached energy+force requests at fixed batch size, precision, synchronization and warm-up. Within LAMMPS, measure matched MD steps. Record cold-start/export cost separately.
4. Freeze new instances and run model-driven trials on a GPU-enabled isolated backend. Archive submission, model/harness versions, resource budget, errors, timing intervals and failure reasons. Treat this public suite as development material.

## Same-checkpoint whole-step deployment comparison

On one RTX 3090, the original frozen DPA4C Nano graph archive and its compressed derivative ran through the same `deepmd/kk` binary on the same synthetic 192-atom O/H input, one rank, one thread and no PLUMED bias. Each paired arm ran 24 warm-up and 64 measured NVE steps. On nine order-balanced pairs, per-arm medians were **2.11056 ms/step frozen** and **0.14057 ms/step compressed**. The median paired frozen/compressed ratio was **15.015 [14.813, 15.397]**. The maximum differences on the identical initial frame were 1.44e−7 eV/atom and 1.21e−5 eV/Å per force component. All 18 logs identified the Kokkos device neighbor path. These repeated starts exercise one geometry and checkpoint. Compression changes the model execution path as a whole. The standalone neighbor-graph submission is not linked into this binary.

Use the model preparation, environment and checkpoint from the replay section above. The original frozen archive in the measured run had SHA-256 `88fca20d273f6acb899acbacb90da163cb85af27970f13290b742b69f20e6227`.

```sh
python benchmarks/lammps/compare_deployment.py --frozen frozen.pt2 --compressed compressed.pt2 --output results/deployment
```
