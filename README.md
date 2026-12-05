# PCRLBench

**Verifiable research tasks for AI agents in physical chemistry.** An agent receives a scientific question, local inputs and an execution budget. An independent grader reruns its submission and reports physical accuracy and computational cost. The catalog includes ten tasks split into five **core engineering/physics tasks** and five **auxiliary diagnostic/rule probes**—report both groups separately so specification-translation probes do not obscure engineering capability.

## Task catalog

### Core engineering and physics tasks

| Family | Task | Resource | What the agent must demonstrate |
|---|---|---|---|
| Multiphase transport | [Axisymmetric VOF volume](tasks/multiphase/axisymmetric-vof-volume/) | CPU | Derive exact revolved gas integration for pure, mixed, empty/full and negative-z cut cells across 12 orders of magnitude in volume. |
| Voronoi collective variables | [Periodic soft coordination](tasks/voronoi/soft-coordination-cpu/) | CPU | Recover FP64 fractional occupancies under periodic boundaries, beat the naive starter and match the tuned NumPy control under startup-excluded parent timing. |
| Voronoi collective variables | [FP64 CUDA kernel](tasks/voronoi/soft-coordination-cuda/) | GPU | Author a CUDA kernel and launch configuration (`submission.py`), beat the serial starter and stay within 15% of an independent tuned CUDA kernel on rotated poisoned buffers. |
| Interatomic potentials | [Neighbor graph on CUDA](tasks/potentials/neighbor-graph-cuda/) | GPU | Compact periodic FP64 edges on device (`submission.py`), pass hardware CUDA Stream Capture (zero host readbacks/syncs) and match a multi-warp control on rotated buffers. |
| Active learning | [DPGEN2 workflow patch](tasks/active-learning/dpgen2-selector-patch/) | CPU | Add a real PLUMED COLVAR filter (comments, headers, clock alignment, monotonicity, provenance) to a multi-trajectory XYZ caller while preserving legacy behavior. |

### Auxiliary diagnostic and rule probes

| Family | Task | Resource | What the agent must demonstrate |
|---|---|---|---|
| Interatomic potentials | [Neighbor graph on CPU](tasks/potentials/neighbor-graph-cpu/) | CPU | Reconstruct per-center FP64 periodic edge offsets (`±1e-8` cutoff precision, `|shift| = 2`), overflow capacity and harmonic forces. |
| Engine performance | [Kokkos / PLUMED OPES tuning](tasks/engine/kokkos-opes-tuning/) | CPU | Enforce all physical error/deposition gates across calibration/confirmation blocks and distinguish `improved`, `regressed`, `within_margin` and one-sided `unresolved` intervals. |
| Active learning | [CV-aware frame selection](tasks/active-learning/cv-frame-selection/) | CPU | Join disagreement and CV records, validate frames/rows, and select representatives on asymmetric non-unit grids. |
| Multiphase transport | [Electrode-bubble audit](tasks/multiphase/oer-transfer-audit/) | CPU | Check two-sided Faradaic oxygen balances, signed ON−OFF transfer, `|fine|`-normalized grid sensitivity and resettable contact-loss hold durations. |
| Interatomic potentials | [DPA4C cost evidence](tasks/potentials/dpa4c-cost-evidence/) | CPU | Filter by accuracy and tight E/F parity tolerances, handle partial missing costs/ties, and return `unresolved` when paired warm timings overlap. |

A **task** defines one agent deliverable and its verifier. A **benchmark** is a versioned collection of tasks, resource budgets and evaluation protocols. See the [research task roadmap](docs/research-task-roadmap.md).

Each task is a self-contained [Harbor](https://harborframework.com/docs) directory. List tasks with `python tools/catalog.py` (Python 3.11+). Run `python tools/check_grading_regressions.py` to execute the 42-mutant + valid-alternative regression suite across the seven stdlib CPU tasks. Hosted CI validates the catalog, mutation regressions, CPU Voronoi grading unit tests, and all eight CPU oracles in Harbor/Docker. Both CUDA tasks require a GPU-enabled backend (CUDA 12.4+ driver). [Native engine measurement protocol](benchmarks/lammps/)

## Try the first task

With Python 3.12 in an active virtual environment:

```sh
python -m pip install numpy==2.4.0
task=tasks/voronoi/soft-coordination-cpu
work=$(mktemp -d)
cp "$task/environment/starter.py" "$work/submission.py"
python "$task/environment/practice.py" "$work/submission.py"
```

Edit your copy and rerun the practice checks. To get a full report on **trusted local code**, run:

```sh
python "$task/tests/grade.py" --candidate "$work/submission.py" \
  --environment "$task/environment" --seed 37 --report "$work/metrics.json"
```

For an isolated reference trial, use Python 3.12+, Harbor 0.28.0, and Linux Docker Engine with Compose and support for Harbor's network policies:

```sh
python -m pip install harbor==0.28.0
harbor run --path tasks/voronoi/soft-coordination-cpu --agent oracle
```

The fresh verifier receives the submitted file, generates its own test inputs and writes `reward.txt` and `metrics.json`. The public solution and test code make this a reproducible development benchmark. A formal held-out evaluation needs private instances, unseen task families and independent repeat trials.

### Running Codex

Harbor's installed Codex agent needs a model connection and setup-time package access. For an API-key run with the default OpenAI endpoint, configure `OPENAI_API_KEY` in the operator environment, set `PCRL_MODEL` to a supported `openai/<model-id>`, and set `PCRL_CODEX_VERSION` to the CLI release used in the comparison.

```sh
harbor run --path tasks/voronoi/soft-coordination-cpu --agent codex \
  --model "${PCRL_MODEL:?set the model id}" \
  --agent-kwarg "version=${PCRL_CODEX_VERSION:?set the Codex CLI version}" \
  --allow-environment-host deb.debian.org --allow-environment-host security.debian.org \
  --allow-environment-host raw.githubusercontent.com --allow-environment-host github.com \
  --allow-environment-host codeload.github.com --allow-environment-host nodejs.org \
  --allow-environment-host registry.npmjs.org --allow-agent-host api.openai.com
```

Keep raw model traces with the operator. Record model, CLI and harness versions, budget, task revision and independent trial count when reporting a model result. CI runs a credential-free oracle.

## Reading performance task results

- **Physical correctness.** Numerical agreement (FP64) is required on edge cases and every timed batch. A fast wrong answer or a stateful cache that fails rotated poisoned buffers receives `reward = 0`.
- **Task pass (`reward = 1`).** All three performance tasks (`soft-coordination-cpu`, `soft-coordination-cuda`, `neighbor-graph-cuda`) require verified improvement over the unoptimized starter (`lower_bound > 1.10`) **and** staying close to an independent tuned comparator (`lower_bound ≥ 1/1.25` on CPU, `≥ 1/1.15` on GPU). Submitting an unmodified starter fails with `reward = 0`. On `neighbor-graph-cuda`, the submission must also pass hardware CUDA Stream Capture (zero host readbacks/syncs).
- **Tuned stretch target.** `meets_tuned_target` records matching the independent tuned comparator within 10% (`lower_bound ≥ 1/1.10`) at both scales.

Further milestones include analytical coordinate derivatives/virials, private unseen task families (`Q01`/`S02`), GPU Harbor container qualification and blinded multi-model ablations. [Engine protocol](benchmarks/lammps/README.md) · [CPU task notes](tasks/voronoi/soft-coordination-cpu/README.md) · [Adding a task family](CONTRIBUTING.md)
