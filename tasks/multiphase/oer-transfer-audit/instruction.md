# Audit an oxygen transfer claim

Read a JSON list of cases on stdin in `/workspace/answer.py` and print a list of verdict objects in input order. Use `python /workspace/answer.py < /opt/pcrl/example.json` for feedback. Inputs are synthetic inventories for a seeded bubble in a closed control volume. The prescribed-current ON and zero-current OFF arms share initial conditions within each grid. Supersaturation allows gas to grow even in OFF.

For each arm calculate the expected oxygen input in nmol as η I T × 10⁹ / (4 F), F = 96485 C/mol. The sum of gas and liquid inventory changes must match the input to absolute tolerance 0.001 nmol. At each resolution the response is ON minus OFF gas change. Return the fine response as signed `fine_pmol`, rounded to the nearest whole pmol.

Return `transfer` equal to `invalid_inventory` if any of the four balances fails; otherwise `below_resolution` if |fine response| ≤ min_signal_nmol. For remaining cases use |coarse − fine| / |fine|. Return `grid_sensitive` above 5%, or `within_two_grid_gate` otherwise. This gate applies only to the paired response. Separately classify the supplied local component relative error as `local`: `pass` at ≤5%, else `fail`.

`contact` is a time-ordered list of [seconds, contact radius in m] for the fine ON arm. Report `event`: `observed` only if consecutive recorded zero radii span at least `hold_s`; a positive sample resets that interval. Otherwise return `censored` for the observed window. This operational event label describes only the supplied prescribed simulation. The practice output is `[{"fine_pmol":320,"transfer":"within_two_grid_gate","local":"pass","event":"censored"}]`.
