import json
import math
import sys


def select(case):
    names = case["fields"]
    rows = case["colvar"]
    frames = case["frames"]
    axes = case["axes"]
    fields = {name for region in case["regions"] for name in region}
    if not (fields | set(axes) | {"t"}).issubset(names):
        return {"error": "invalid_input"}
    if any(len(row) != len(names) or not all(map(math.isfinite, row)) for row in rows):
        return {"error": "invalid_input"}
    by_time = {row[names.index("t")]: dict(zip(names, row)) for row in rows}
    times = {t for _, t, _ in frames}
    if (len(by_time) != len(rows) or len(times) != len(frames) or times != set(by_time)
            or not all(math.isfinite(t) and math.isfinite(d) for _, t, d in frames)):
        return {"error": "invalid_input"}
    trusted = eligible = 0
    cells = {}
    for frame_id, t, deviation in frames:
        if not case["trust"][0] <= deviation < case["trust"][1]:
            continue
        trusted += 1
        row = by_time[t]
        if not any(all(lo <= row[k] < hi for k, (lo, hi) in r.items()) for r in case["regions"]):
            continue
        eligible += 1
        cell = tuple(math.floor((row[k] - lo) * n / (hi - lo))
                     for k, (lo, hi, n) in zip(axes, case["grid"]))
        cells[cell] = min(cells.get(cell, (float("inf"), "")), (-deviation, frame_id))
    return {"trusted": trusted, "eligible": eligible, "selected": sorted(v[1] for v in cells.values())}


print(json.dumps([select(case) for case in json.load(sys.stdin)]))
