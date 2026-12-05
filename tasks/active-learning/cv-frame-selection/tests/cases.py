"""Construct labeled boundary, join and coverage examples independently of the solver."""
import copy
import json
import random

rng = random.SystemRandom()
cases = []
for i in range(4):
    q, d, aux = rng.sample(["cv_a", "gap", "distance", "coord", "progress"], 3)
    labels = rng.sample(["t", q, d, aux], 4)
    ids = sorted(rng.sample([f"f{n:04d}" for n in range(1000)], 9))
    # Asymmetric, non-zero-origin, non-unit grid:
    # q in [-1.5, 2.5) with 4 cells (width 1.0); d in [10.0, 16.0) with 3 cells (width 2.0).
    # Positions 0,1,2 share cell (0,0), 1 and 2 tie. 3 sits on exact cell edge (-0.5, 11.0).
    # 4 is in second region cell (3,2); 5 hits upper region edge; 6 and 7 miss trust gate;
    # 8 passes trust and aux gate but misses both (q, d) regions.
    values = [
        (-1.5, 10.0, 0.2, 0.05),
        (-1.25, 10.5, 0.3, 0.08),
        (-1.0, 11.0, 0.4, 0.08),
        (-0.5, 11.0, 0.5, 0.07),
        (2.0, 15.0, 0.6, 0.09),
        (2.5, 15.0, 0.6, 0.08),
        (-1.25, 10.5, 0.2, 0.10),
        (-1.25, 10.5, 0.2, 0.04),
        (0.0, 15.0, 0.2, 0.07),
    ]
    frames = [[key, t, v[3]] for t, (key, v) in enumerate(zip(ids, values))]
    rows = [
        [{"t": t, q: x, d: y, aux: a}[k] for k in labels]
        for t, (x, y, a, _) in enumerate(values)
    ]
    rng.shuffle(frames)
    rng.shuffle(rows)
    request = dict(
        fields=labels,
        frames=frames,
        colvar=rows,
        trust=[0.05, 0.10],
        axes=[q, d],
        grid=[[-1.5, 2.5, 4], [10.0, 16.0, 3]],
        regions=[
            {q: [-1.5, 0.5], d: [10.0, 12.0], aux: [0.0, 1.0]},
            {q: [-1.4, -0.8], d: [10.0, 11.5]},
            {q: [1.5, 2.5], d: [14.0, 16.0]},
        ],
    )
    target = {"trusted": 7, "eligible": 5, "selected": [ids[1], ids[3], ids[4]]}
    cases.append(dict(name=f"coverage-{i}", input=request, expected=target))

    bad = copy.deepcopy(request)
    bad["colvar"][0][labels.index("t")] = bad["colvar"][1][labels.index("t")]
    cases.append(dict(name=f"duplicate-colvar-time-{i}", input=bad, expected={"error": "invalid_input"}))

    bad = copy.deepcopy(request)
    bad["fields"][labels.index(d)] = "unused"
    cases.append(dict(name=f"missing-field-{i}", input=bad, expected={"error": "invalid_input"}))

    empty = dict(request, trust=[0.2, 0.3])
    cases.append(dict(name=f"empty-{i}", input=empty, expected={"trusted": 0, "eligible": 0, "selected": []}))

# Isolated invalid-input controls covering frames, ragged rows, and missing required labels.
bad = copy.deepcopy(request)
bad["frames"][0][1] = bad["frames"][1][1]
cases.append(dict(name="duplicate-frame-time", input=bad, expected={"error": "invalid_input"}))

bad = copy.deepcopy(request)
bad["frames"][0][1] = 999
cases.append(dict(name="mismatched-time-set", input=bad, expected={"error": "invalid_input"}))

bad = copy.deepcopy(request)
bad["frames"][0][2] = float("inf")
cases.append(dict(name="nonfinite-frame-disagreement", input=bad, expected={"error": "invalid_input"}))

bad = copy.deepcopy(request)
bad["frames"][0][1] = float("inf")
cases.append(dict(name="nonfinite-frame-time", input=bad, expected={"error": "invalid_input"}))

bad = copy.deepcopy(request)
bad["colvar"][0].append(0.0)
cases.append(dict(name="ragged-colvar-row", input=bad, expected={"error": "invalid_input"}))

bad = copy.deepcopy(request)
bad["fields"][labels.index("t")] = "other_t"
cases.append(dict(name="missing-time-field", input=bad, expected={"error": "invalid_input"}))

bad = copy.deepcopy(request)
bad["regions"] = [{aux: [0.0, 1.0]}]
bad["fields"][labels.index(q)] = "other_q"
cases.append(dict(name="missing-axis-field", input=bad, expected={"error": "invalid_input"}))

# Generate independent labeled cells on asymmetric, non-zero-origin, non-unit dyadic grids
# so both (v - lo) * n / (hi - lo) and (v - lo) / ((hi - lo) / n) agree exactly.
for i in range(4):
    nx = rng.choice([2, 4])
    ny = rng.choice([3, 5])
    dx = rng.choice([0.5, 0.25, 2.0])
    dy = rng.choice([1.5, 0.75, 4.0])
    if dx == dy and nx == ny:
        dy *= 2.0
    lox = rng.choice([-3.0, -1.5, 2.5])
    loy = rng.choice([-4.0, 5.0, 12.0])
    hix = lox + nx * dx
    hiy = loy + ny * dy
    occupied = rng.sample([(x, y) for x in range(nx) for y in range(ny)], rng.randint(2, nx * ny))
    coords, frames, winners = [], [], []

    def append(x, y, score):
        key = f"run{i}-{len(frames):04d}"
        coords.append([y, len(frames), x])
        frames.append([key, len(frames), score])
        return key

    for x, y in occupied:
        winners.append(append(lox + (x + 0.25) * dx, loy + (y + 0.25) * dy, 0.095))
        for _ in range(rng.randint(0, 3)):
            append(lox + (x + 0.75) * dx, loy + (y + 0.75) * dy, 0.075)
    inside = len(frames)
    append(hix, loy, 0.06)
    append(lox, loy, 0.10)
    rng.shuffle(coords)
    rng.shuffle(frames)
    request = dict(
        fields=["cv2", "t", "cv1"],
        frames=frames,
        colvar=coords,
        trust=[0.05, 0.10],
        axes=["cv1", "cv2"],
        grid=[[lox, hix, nx], [loy, hiy, ny]],
        regions=[{"cv1": [lox, hix], "cv2": [loy, hiy]}],
    )
    cases.append(
        dict(
            name=f"generated-cells-{i}",
            input=request,
            expected=dict(trusted=inside + 1, eligible=inside, selected=sorted(winners)),
        )
    )

# A valid JSON number outside binary64 range occurs in an auxiliary column.
bad = copy.deepcopy(request)
bad["fields"].append("aux")
for row in bad["colvar"]:
    row.append(0.0)
bad["colvar"][0][-1] = float("inf")
cases.append(dict(name="nonfinite-unused-COLVAR", input=bad, expected={"error": "invalid_input"}))
print(json.dumps(cases).replace("Infinity", "1e999"))
