import math


def read_colvar(stream, config):
    fields = None
    rows = []
    try:
        for line in (stream["dir"] / "COLVAR").read_text().splitlines():
            tokens = line.split()
            if tokens[:2] == ["#!", "FIELDS"]:
                if fields is not None and fields != tokens[2:]:
                    raise ValueError("inconsistent header")
                fields = tokens[2:]
            elif tokens and not tokens[0].startswith("#"):
                values = list(map(float, tokens))
                if (
                    fields is None
                    or len(values) != len(fields)
                    or not all(map(math.isfinite, values))
                ):
                    raise ValueError("invalid row")
                rows.append(dict(zip(fields, values)))
    except OSError as exc:
        raise ValueError("missing COLVAR") from exc
    required = {"time"} | set(config["conditions"])
    if (
        not fields
        or len(set(fields)) != len(fields)
        or not required.issubset(fields)
        or len(rows) != stream["count"]
    ):
        raise ValueError("header or length mismatch")
    for index, row in enumerate(rows):
        if index and row["time"] <= rows[index - 1]["time"]:
            raise ValueError("nonmonotone time")
        if (
            abs(row["time"] - (config["start"] + index * config["step"]))
            > config["atol"]
        ):
            raise ValueError("time mismatch")
    return rows


def select(trajectories, cv_filter, budget):
    if cv_filter is None:
        return [
            {"trajectory": i, "frame": frame}
            for i, stream in enumerate(trajectories)
            for frame, deviation in stream["candidates"]
        ][:budget]
    eligible = []
    for i, stream in enumerate(trajectories):
        rows = read_colvar(stream, cv_filter)
        for frame, deviation in stream["candidates"]:
            row = rows[frame]
            if all(
                lo <= row[key] < hi for key, (lo, hi) in cv_filter["conditions"].items()
            ):
                entry = {
                    "trajectory": i,
                    "frame": frame,
                    "time": row["time"],
                    "cv": {key: row[key] for key in cv_filter["conditions"]},
                }
                eligible.append((-deviation, i, frame, entry))
    return [entry for _, _, _, entry in sorted(eligible)[:budget]]
