"""Use dense enumeration before mapping geometric edges to input slots."""
import itertools
import json
import math
import random

rng = random.SystemRandom()
cases = []
for scale, cutoff in enumerate((1.0, 2.25, 4.125)):
    coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.75, 0.25, 0.0],
        [0.5, 0.5, 0.5],
        [0.0, 1.0, 0.0],
    ]
    rng.shuffle(coords)
    box = [3.0, 4.0, 5.0]
    images = list(itertools.product(range(-1, 2), repeat=3))
    edges = {}
    for i, center in enumerate(coords):
        for j, target in enumerate(coords):
            for shift in images:
                point = [a + b * s for a, b, s in zip(target, box, shift)]
                if (i != j or any(shift)) and math.dist(center, point) < cutoff:
                    edges[(i, j, *shift)] = [b - a for a, b in zip(center, point)]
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
    for cap in [0, max(0, len(slots) - 1), len(slots), len(slots) + 9]:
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
