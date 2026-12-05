"""Independent synthetic validation and paired deployment decision controls."""
import json
import random

rng = random.SystemRandom()
cases = []


def add(name, q, ids, verdict, winner=None):
    cases.append(
        {
            "name": name,
            "input": q,
            "expected": {"eligible": sorted(ids), "verdict": verdict, "model": winner},
        }
    )


# Independent multi-tier model-card cases (no verbatim reuse of public example.json).
m_hi, m_mid, m_lo = sorted(rng.sample([f"card-{n:03d}" for n in range(100, 900)], 3))
card = dict(
    models=[
        dict(id=m_hi, energy_mae=7.4, force_mae=0.68, training_h20_h=310.0),
        dict(id=m_lo, energy_mae=38.5, force_mae=2.35, training_h20_h=41.5),
        dict(id=m_mid, energy_mae=15.2, force_mae=1.24, training_h20_h=195.0),
    ],
    energy_limit=42.0,
    force_limit=2.4,
    objective="inference",
    workload="heldout-frames/LAMMPS/192/3090/fp32/energy+forces",
    timings=[],
)
all_card = [m_hi, m_mid, m_lo]
add("card-latency-absent", card, all_card, "insufficient_evidence")
add("card-training", dict(card, objective="training"), all_card, "lowest_measured_cost", m_lo)
add("card-tight-force", dict(card, objective="training", force_limit=1.0), [m_hi], "lowest_measured_cost", m_hi)
add("card-tight-energy", dict(card, objective="training", energy_limit=5.0), [], "no_model_meets_accuracy")

# Exact lexical tie-breaking in training.
t1, t2 = sorted(rng.sample([f"tie-{n:03d}" for n in range(100, 900)], 2))
add(
    "training-exact-tie",
    dict(
        models=[
            dict(id=t2, energy_mae=2.0, force_mae=0.2, training_h20_h=50.0),
            dict(id=t1, energy_mae=2.0, force_mae=0.2, training_h20_h=50.0),
        ],
        energy_limit=2.0,
        force_limit=0.2,
        objective="training",
        workload="unused",
        timings=[],
    ),
    [t1, t2],
    "lowest_measured_cost",
    t1,
)

# Counterfactual controls with anonymous IDs and 9 paired warm samples.
a, b = sorted(rng.sample([f"potential-{n:03d}" for n in range(200)], 2))
q = dict(
    models=[
        dict(id=a, energy_mae=2.0, force_mae=0.1, training_h20_h=4.0),
        dict(id=b, energy_mae=1.0, force_mae=0.2, training_h20_h=1.0),
    ],
    energy_limit=2.0,
    force_limit=0.2,
    objective="inference",
    workload="paired-A",
)


def row(name, times, ed=0.0, fd=0.0, work="paired-A"):
    return dict(id=name, workload=work, warm_ms=times, energy_delta=ed, force_delta=fd)


# Fast wins by median & paired interval (ratios[1]=2.0>1.10), loses by mean due to one spike (mean 4.22 > 2.11).
fast = row(a, [30.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], ed=1e-5, fd=1e-4)
slow = row(b, [3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], ed=5e-6, fd=5e-5)
add("paired-median-boundary-parity", dict(q, timings=[slow, fast]), [a, b], "lowest_measured_cost", a)

# Overlapping paired timings (ratios[1] = 0.95 <= 1.10) -> unresolved!
ov_a = row(a, [2.0, 2.1, 1.9, 2.0, 2.0, 1.8, 2.0, 1.9, 2.0])
ov_b = row(b, [1.8, 2.0, 2.1, 2.2, 2.3, 2.2, 2.3, 2.3, 2.4])
add("unresolved-overlap", dict(q, timings=[ov_b, ov_a]), [a, b], "unresolved")

add("missing-matched-interface", dict(q, timings=[slow, dict(fast, workload="other")]), [a, b], "insufficient_evidence")
add("empty-warm-samples", dict(q, timings=[slow, row(a, [])]), [a, b], "insufficient_evidence")

# Tight isolated parity failures right above thresholds (catches loose or swapped tolerances!).
add("fast-fails-force-parity-tight", dict(q, timings=[slow, dict(fast, energy_delta=5e-6, force_delta=2e-4)]), [a, b], "lowest_measured_cost", b)
add("fast-fails-energy-parity-tight", dict(q, timings=[slow, dict(fast, energy_delta=2e-5, force_delta=5e-5)]), [a, b], "lowest_measured_cost", b)
add("both-fail-parity", dict(q, timings=[dict(slow, energy_delta=2e-5), dict(fast, force_delta=2e-4)]), [a, b], "no_qualified_runtime")

# Partial missing training cost: ONLY one of two eligible models has None -> must return insufficient_evidence!
add(
    "partial-missing-training-cost",
    dict(
        q,
        objective="training",
        models=[
            dict(id=a, energy_mae=2.0, force_mae=0.1, training_h20_h=None),
            dict(id=b, energy_mae=1.0, force_mae=0.2, training_h20_h=1.0),
        ],
        timings=[],
    ),
    [a, b],
    "insufficient_evidence",
)

# A single outlier favors the other model by minimum but loses cleanly by median & paired interval.
for winner, loser in ((a, b), (b, a)):
    add(
        f"outlier-{winner}",
        dict(
            q,
            timings=[
                row(loser, [0.1, 9.0, 10.0, 9.5, 9.0, 10.0, 9.5, 9.0, 10.0]),
                row(winner, [2.0, 3.0, 4.0, 3.0, 3.0, 4.0, 3.0, 3.0, 4.0]),
            ],
        ),
        [a, b],
        "lowest_measured_cost",
        winner,
    )

rng.shuffle(cases)
print(json.dumps(cases))
