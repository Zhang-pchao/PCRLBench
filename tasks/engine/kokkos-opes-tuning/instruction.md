# Tune the execution plan for an enhanced-sampling run

Submit **/workspace/policy.py**, a Python program reading one JSON request on stdin and writing one JSON object on stdout. The data come from matched runs of LAMMPS Kokkos with two reactive Voronoi CVs and OPES. Plans vary the CV backend and the initial restart atom capacity. Each block measured every plan from the same restart in randomized order. Optimize **warm whole-step time**, in ms. Restart time is a separate observable in seconds.

In the **select** phase, `blocks` is a list of three dictionaries keyed by plan identifier. Each entry has `step_ms`, `read_s`, `max_force_error` (eV/Å), `max_cv_error` (largest component error in the native CV units), `max_bias_error` (eV) and `depositions`. Require every block to satisfy force ≤ 1e−4, CV ≤ 1e−5, bias ≤ 1e−6, and exactly `expected_depositions`. Select a physically eligible plan within 2% of the lowest median whole-step time and return `{"plan": "..."}`. The sample in `/opt/pcrl/calibration.json` has descriptive plan names. The verifier can relabel and reorder them.

In the **confirm** phase you receive nine new paired blocks, your frozen `plan` and a `baseline`. Check both plans on all nine blocks. If either fails a physical requirement, return `{"verdict":"invalid_physics","ratio":null,"interval":null}`. Otherwise, divide baseline time by selected-plan time within each block, then report the median and order statistics 2 and 8 (one-based) as `ratio` and `interval`. Use the following verdicts:

- `improved` if the lower bound exceeds 1.10.
- `regressed` if the upper bound is below 1/1.10.
- `within_margin` if the full interval is inside [1/1.10, 1.10].
- `unresolved` otherwise.

Example feedback command: `python /opt/pcrl/practice.py /workspace/policy.py`. Keep GPU and CPU choices empirical. The verifier includes fresh label mappings and explicit derived controls for failure and uncertainty. Its reward measures the selection and scientific judgment made from the supplied data.
