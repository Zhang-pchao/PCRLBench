# Kokkos and OPES execution-plan selection

This CPU task asks an agent to write a reusable tuning policy for measured enhanced-sampling workloads. The expensive component is collected once on a GPU. The feedback loop reads a small JSON table and runs Python's standard library. The [measurement protocol](../../../benchmarks/lammps/README.md) identifies the sources, geometry, model, units, release status and scope of each timing claim.

Use three randomized blocks to choose an eligible plan. Freeze that choice before inspecting nine confirmation blocks. The independent verifier checks the returned plan, decision, paired ratio and interval, then changes the evidence to create regressions, an unresolved interval and a missing bias update. The deliberately changed records are controls. The two committed JSON tables contain only measured records. The calibration and confirmation partitions are public development examples; plan identifiers are shuffled during grading.

```sh
task=tasks/engine/kokkos-opes-tuning
python "$task/environment/practice.py" "$task/solution/policy.py"
python "$task/tests/grade.py" --candidate "$task/solution/policy.py" \
  --calibration "$task/environment/calibration.json" --confirmation "$task/tests/confirmation.json" \
  --seed 71 --report metrics.json
harbor run --path "$task" --agent oracle
```

The verifier awards one for satisfying all selection, physics and evidence requirements. An eligible choice can legitimately confirm as unresolved. The GPU backend applies only to the CV, and a selected plan is specific to the workload. See the [submission contract](instruction.md) for thresholds and units.
