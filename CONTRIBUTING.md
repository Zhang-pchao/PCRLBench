# Adding a benchmark

Choose a scientific family and create `tasks/<family>/<task-slug>/`. The identity is this relative path. The catalog discovers each `task.toml` recursively. Hosted CI runs CPU tasks. GPU tasks declare `environment.gpus` and require a separately provisioned GPU verifier.

| File | Contract |
|---|---|
| `instruction.md` | Define observables, units, allowed inputs, resource budget, submission path and evaluation criteria. Give the agent a quick local feedback command. |
| `task.toml` | Use [Harbor's task format](https://harborframework.com/docs). Declare artifacts, the available resources and network policy. Set metadata fields `name`, `domain` and `skills`. |
| `environment/Dockerfile` | Build the agent workspace from pinned dependencies and approved inputs. Keep it independent of the source checkout. |
| `solution/solve.sh` | Produce the expected type of artifact through the same interface available to the agent. State the basis of the reference. |
| `tests/test.sh` | Run a separate verifier, measure the submitted artifacts and write Harbor's reward and inspectable metrics. Treat infrastructure errors separately from incorrect submissions. |
| `README.md` | Document source and use rights, physical and statistical checks, assumptions, baseline identity, cost boundary and limits. |

Keep task-specific science and performance thresholds with the task. Reuse a shared implementation only when two tasks need the same contract. Start with a one-CPU development loop when the observable permits it. Introduce an engine or GPU task as its own resource class.

Before publishing a task:

1. Show that an independent reference agrees on known cases. Include a correct alternative, a blank submission and a scientifically plausible wrong answer.
2. For timing tasks, specify the reference implementation, hardware/thread budget, workload sizes, paired comparison, uncertainty and practical margin. Check that a slower physically correct implementation receives the intended verdict.
3. Record the oracle backend and hardware. Run Harbor on a compatible backend and report any pending container qualification. Confirm the agent environment excludes grader materials and that the verifier independently measures the submission.
4. Record the exact source of redistributed material. Use synthetic, author-owned or appropriately licensed assets. Keep private research notes, machine paths, credentials, hidden instances and raw evaluation traces outside the public checkout.
5. Run `python tools/catalog.py` and the task's documented checks. Add a link to the top-level README when introducing a new scientific family.
