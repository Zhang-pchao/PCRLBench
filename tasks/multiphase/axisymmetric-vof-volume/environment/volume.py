import math


def volume(cells):
    total = 0.0
    for cell in cells:
        if cell["phase"] == "gas":
            r0, r1 = cell["r"]
            z0, z1 = cell["z"]
            total += math.pi * (r1 - r0) * (r1 + r0) * (z1 - z0)
    return 2 * math.pi * total
