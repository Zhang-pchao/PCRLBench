# PCRLBench

**Verifiable research tasks for AI agents in physical chemistry.** An agent receives a scientific question, local inputs and an execution budget. An independent grader reruns its submission and reports physical accuracy and computational cost. The first release evaluates a periodic soft Voronoi collective variable on one CPU.

## Task catalog

| Family | Task | What the agent must demonstrate |
|---|---|---|
| Voronoi collective variables | [Periodic soft coordination](tasks/voronoi/soft-coordination-cpu/) | Recover fractional occupancies under periodic boundaries and optimize the calculation at two workload sizes. |

Each task is a self-contained [Harbor](https://harborframework.com/docs) directory. List the installed tasks with `python tools/catalog.py` (Python 3.11+). Adding a manifest in a new family automatically includes it in discovery and the oracle CI matrix.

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

## Reading a result

- **Physical correctness.** Numerical agreement is required on the edge cases and on every timed workload. A fast wrong answer fails.
- **Task pass.** At both scales, the program must be correct and demonstrably within 10% of the readable starter's time, or faster. Timing uncertainty can leave the comparison unresolved.
- **Optimized target.** A separate field records whether the submission meets the same margin against the fixed optimized NumPy control. Exceeding that control on this task is evidence about this kernel and workload. A qualification against a PLUMED/LAMMPS implementation requires matched engine runs.

The next Voronoi candidates are coordinate derivatives and forces, accuracy versus neighbor-list cost, and a matched PLUMED/LAMMPS integration benchmark. The first task uses newly generated coordinates and the public smooth-assignment definition. See the task notes for the formula, comparison protocol, PLUMED cross-check and sources. [Task notes](tasks/voronoi/soft-coordination-cpu/README.md) · [Adding a task family](CONTRIBUTING.md)
