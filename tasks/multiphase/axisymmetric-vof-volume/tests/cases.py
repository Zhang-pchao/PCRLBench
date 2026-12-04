"""Closed-form volumes of solids of revolution, independent of polygon clipping."""
import json
import math
import random

rng = random.SystemRandom()
cases = []


def add(name, cells, volume):
    rng.shuffle(cells)
    cases.append(dict(name=name, input=dict(cells=cells), expected=volume))


for i, R in enumerate([1.0, 1e-4, rng.uniform(0.03, 0.8)]):
    add(f"dry-{i}", [dict(z=[0, R], r=[0, R], phase="liquid")], 0.0)
    add(
        f"annulus-{i}", [dict(z=[-R, R], r=[R, 2 * R], phase="gas")], 6 * math.pi * R**3
    )
    add(
        f"axial-cut-{i}",
        [dict(z=[0, R], r=[0, R], phase="cut", plane=[-1, 0, -R / 4])],
        0.75 * math.pi * R**3,
    )
    add(
        f"radial-cut-{i}",
        [dict(z=[0, R], r=[0, R], phase="cut", plane=[0, 1, 0.5 * R])],
        0.25 * math.pi * R**3,
    )
    # An expanding conical frustum and its complementary liquid-side region.
    for flip in (False, True):
        sign = -1 if flip else 1
        cells = [
            dict(
                z=[0, R],
                r=[0, 2 * R],
                phase="cut",
                plane=[-0.5 * sign, sign, 0.25 * R * sign],
            )
        ]
        inside = math.pi * R**3 * (0.25**2 + 0.25 * 0.75 + 0.75**2) / 3
        add(f"cone-{i}-{flip}", cells, 4 * math.pi * R**3 - inside if flip else inside)
    errors = []
    for n in (4, 12, 36):
        vols = []
        cells = []
        for j in range(n):
            z0, z1 = R * j / n, R * (j + 1) / n
            rad0, rad1 = [math.sqrt(max(0.0, (R - z) * (R + z))) for z in (z0, z1)]
            slope = (rad1 - rad0) / (z1 - z0)
            vols.append(math.pi * (z1 - z0) * (rad0**2 + rad0 * rad1 + rad1**2) / 3)
            bounds = (
                [0.0, 0.23 * R, 0.71 * R, 1.12 * R]
                if j % 2
                else [0.0, 0.57 * R, 1.12 * R]
            )
            for r0, r1 in zip(bounds, bounds[1:]):
                phase = "gas" if r1 <= rad1 else "liquid" if r0 >= rad0 else "cut"
                cell = dict(z=[z0, z1], r=[r0, r1], phase=phase)
                if phase == "cut":
                    cell["plane"] = [-slope, 1.0, rad0 - slope * z0]
                cells.append(cell)
        v = math.fsum(vols)
        errors.append(abs(v - 2 * math.pi * R**3 / 3))
        add(f"hemisphere-{i}-{n}", cells, v)
    assert errors[2] < errors[1] < errors[0]
print(json.dumps(cases))
