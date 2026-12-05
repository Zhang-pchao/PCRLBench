"""Use dense enumeration on continuous FP64 geometry before mapping edges to input slots."""
import itertools
import json
import math
import random

rng = random.SystemRandom()
cases = []

for scale, (cutoff, box, shift_lim) in enumerate(
    (
        (1.75, [3.1, 4.3, 5.2], 1),
        (2.85, [2.3, 3.7, 4.1], 2),   # box[0] < cutoff -> tests |shift| = 2 and multi-image self edges!
        (4.15, [2.9, 3.9, 4.8], 2),
    )
):
    # Continuous float64 coordinates including outside [0, box) and near-cutoff FP64 probes.
    # Near-cutoff pairs sit at cutoff +/- 1e-8 so FP32 rounding misclassifies them.
    coords = [
        [0.123456789123, -0.456789123456, 0.789123456789],
        [0.123456789123 + cutoff - 1e-8, -0.456789123456, 0.789123456789],
        [0.123456789123 + cutoff + 1e-8, -0.456789123456, 0.789123456789],
        [0.123456789123, -0.456789123456 + cutoff, 0.789123456789],  # exact cutoff -> excluded
        [
            rng.uniform(-box[0], 2 * box[0]),
            rng.uniform(-box[1], 2 * box[1]),
            rng.uniform(-box[2], 2 * box[2]),
        ],
    ]
    rng.shuffle(coords)
    images = list(itertools.product(range(-shift_lim, shift_lim + 1), repeat=3))
    edges = {}
    c2 = cutoff * cutoff
    for i, center in enumerate(coords):
        for j, target in enumerate(coords):
            for shift in images:
                disp = [target[k] + box[k] * shift[k] - center[k] for k in range(3)]
                if (i != j or any(shift)) and sum(x * x for x in disp) < c2:
                    edges[(i, j, *shift)] = disp
    rows = []
    offsets = [0]
    slots = []
    forces = []
    for i in range(len(coords)):
        row = [[j, *im] for j in range(len(coords)) for im in images]
        rng.shuffle(row)
        row += [[-1, 0, 0, 0]]
        if scale == 1 and i == 0:
            row = [[-1, 0, 0, 0]] * len(row)
        f = [0.0, 0.0, 0.0]
        for col, key in enumerate(row):
            d = edges.get((i, *key))
            if d is not None:
                slots.append(i * len(row) + col)
                f = [a + b for a, b in zip(f, d)]
        rows.append(row)
        forces.append(f)
        offsets.append(len(slots))
    caps = sorted({0, len(slots) // 2, max(0, len(slots) - 1), len(slots), len(slots) + 9})
    for cap in caps:
        c = dict(pos=coords, box=box, rows=rows, cutoff=cutoff, capacity=cap)
        cases.append(
            dict(
                name=f"geometry-{scale}-cap-{cap}",
                input=c,
                expected=dict(
                    offsets=offsets,
                    slots=slots[:cap],
                    force=forces if cap >= len(slots) else None,
                ),
            )
        )

print(json.dumps(cases))
