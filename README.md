# PCRLBench

**Verifiable research tasks for AI agents in physical chemistry.** An agent receives a scientific question, local inputs and an execution budget. An independent grader reruns its submission and reports physical accuracy and computational cost. The catalog includes ten tasks spanning implementation, numerical diagnostics, configuration tuning and scientific decisions.

## Task catalog

| Family | Task | What the agent must demonstrate |
|---|---|---|
| Voronoi collective variables | [Periodic soft coordination](tasks/voronoi/soft-coordination-cpu/) | Recover fractional occupancies under periodic boundaries and optimize the calculation at two workload sizes. |
| Voronoi collective variables | [FP64 CUDA kernel](tasks/voronoi/soft-coordination-cuda/) | Implement the device kernel, pass an independent numerical reference and compare with the same-GPU starter. |
| Engine performance | [Kokkos / PLUMED OPES tuning](tasks/engine/kokkos-opes-tuning/) | Select a physically qualified plan for each workload and defend its measured whole-step performance on confirmation blocks. |
| Active learning | [CV-aware frame selection](tasks/active-learning/cv-frame-selection/) | Join disagreement and CV records, apply both gates and select labeling candidates with reproducible coverage. |
| Multiphase transport | [Electrode-bubble audit](tasks/multiphase/oer-transfer-audit/) | Check oxygen inventories, signed ON−OFF transfer, grid sensitivity and sustained contact loss. |
| Interatomic potentials | [DPA4C cost evidence](tasks/potentials/dpa4c-cost-evidence/) | Select a model under energy and force error limits and identify missing deployment evidence. |
| Active learning | [DPGEN2 workflow patch](tasks/active-learning/dpgen2-selector-patch/) | Add a COLVAR filter to an existing labeling caller, preserve legacy behavior and reconcile the emitted XYZ frames and audit. |
| Interatomic potentials | [Neighbor graph on CPU](tasks/potentials/neighbor-graph-cpu/) | Reconstruct per-center edge offsets, periodic image identities, forces and retry capacity. |
| Interatomic potentials | [Neighbor graph on CUDA](tasks/potentials/neighbor-graph-cuda/) | Compact edges on device and compare sparse/dense latency and edge-count readbacks. |
| Multiphase transport | [Axisymmetric VOF volume](tasks/multiphase/axisymmetric-vof-volume/) | Integrate pure and mixed cells and verify a hemisphere under refinement. |

A **task** defines one agent deliverable and its verifier. A **benchmark** is a versioned collection of tasks, resource budgets and evaluation protocols. Cases within a task vary the evidence while preserving the submission contract. See the [research task roadmap](docs/research-task-roadmap.md).

Each task is a self-contained [Harbor](https://harborframework.com/docs) directory. List the installed tasks with `python tools/catalog.py` (Python 3.11+). Discovery reads hardware requirements from each manifest. Hosted CI validates the catalog and runs CPU oracles with Docker. Both CUDA tasks need a GPU-enabled backend. The engine policy task grades in seconds on a CPU using paired measurements collected on a GPU. [Native engine measurement protocol](benchmarks/lammps/)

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

The fresh verifier receives the submitted file, generates its own test inputs and writes `reward.txt` and `metrics.json`. The JSON includes physics errors, paired elapsed times, interval bounds, seed and verdicts for both baselines. The public solution and test code make this a reproducible development benchmark. A formal held-out evaluation needs private instances and independent repeat trials.

### Running Codex

Harbor's installed Codex agent needs a model connection and setup-time package access. For an API-key run with the default OpenAI endpoint, configure `OPENAI_API_KEY` in the operator environment, set `PCRL_MODEL` to a supported `openai/<model-id>`, and set `PCRL_CODEX_VERSION` to the CLI release used in the comparison. The following is the invocation template for Linux Docker and the supplied Debian image. Harbor uses separate setup, agent and verifier network policies.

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

## Reading the first CPU task result

- **Physical correctness.** Numerical agreement is required on the edge cases and on every timed workload. A fast wrong answer fails.
- **Task pass.** At both scales, the program must be correct and demonstrably within 10% of the readable starter's time, or faster. Timing uncertainty can leave the comparison unresolved.
- **Optimized target.** A separate field records whether the submission meets the same margin against the fixed optimized NumPy control. Exceeding that control on this task is evidence about this kernel and workload. A qualification against a PLUMED/LAMMPS implementation requires matched engine runs.

Further milestones include coordinate derivatives, neighbor-list accuracy and an old/new engine build comparison at matched accuracy. The roadmap and measurement boundaries are in the [engine protocol](benchmarks/lammps/README.md). [CPU task notes](tasks/voronoi/soft-coordination-cpu/README.md) · [Adding a task family](CONTRIBUTING.md)
