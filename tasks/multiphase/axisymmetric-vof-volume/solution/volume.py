import math


def clipped(points, plane):
    a, b, c = plane
    result = []
    prev = points[-1]
    v = a * prev[0] + b * prev[1] - c
    for cur in points:
        w = a * cur[0] + b * cur[1] - c
        if (v <= 0) != (w <= 0):
            t = v / (v - w)
            result.append(tuple(x + t * (y - x) for x, y in zip(prev, cur)))
        if w <= 0:
            result.append(cur)
        prev, v = cur, w
    return result


def volume(cells):
    terms = []
    for cell in cells:
        if cell["phase"] == "liquid":
            continue
        z0, z1 = cell["z"]
        r0, r1 = cell["r"]
        if cell["phase"] == "gas":
            terms.append(math.pi * (z1 - z0) * (r1 - r0) * (r1 + r0))
            continue
        points = clipped([(z0, r0), (z1, r0), (z1, r1), (z0, r1)], cell["plane"])
        # Triangulate the clipped convex polygon. Radius is linear, so the
        # mean of the three vertex radii integrates the cylindrical weight.
        for j in range(1, len(points) - 1):
            a, b, c = points[0], points[j], points[j + 1]
            twice_area = abs(
                (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            )
            terms.append(math.pi * twice_area * (a[1] + b[1] + c[1]) / 3)
    return math.fsum(terms)
