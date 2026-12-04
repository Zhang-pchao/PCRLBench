import copy
import json
import random

rng = random.SystemRandom()
cases = []
for trial in range(4):
    key = rng.choice(["distance", "angle", "progress"])
    streams = []
    for i in range(2):
        fields = rng.sample([key, "time", "other"], 3)
        lines = ["#! FIELDS " + " ".join(fields)]
        for j, x in enumerate([0.0, 0.2, 0.8, 1.0]):
            row = {key: x, "time": j * 0.5 + 1e-7, "other": 8}
            lines.append(" ".join(str(row[f]) for f in fields))
        streams.append(
            dict(
                xyz=[f"1\ns{i}f{j}\nH {trial} {i} {j}\n" for j in range(4)],
                candidates=[[3, 0.99], [1, 0.09 - i * 0.01], [2, 0.06 + i * 0.04]],
                colvar="\n".join(lines),
            )
        )
    config = dict(start=0.0, step=0.5, atol=1e-6, conditions={key: [0.0, 1.0]})
    req = dict(trajectories=streams, cv_filter=config, budget=3)
    ids = [(1, 2), (0, 1), (1, 1)]
    records = [
        dict(
            trajectory=i,
            frame=j,
            time=j * 0.5 + 1e-7,
            cv={key: [0.0, 0.2, 0.8, 1.0][j]},
        )
        for i, j in ids
    ]

    def add(label, c, expected):
        cases.append(dict(name=f"{label}-{trial}", input=c, expected=expected))

    add(
        "rank-and-align",
        req,
        dict(audit=records, xyz="".join(streams[i]["xyz"][j] for i, j in ids)),
    )
    repeated = copy.deepcopy(req)
    arm = repeated["trajectories"][1]
    lines = arm["colvar"].splitlines()
    lines.insert(2, lines[0])
    arm["colvar"] = "\n".join(lines)
    add("identical-header", repeated, cases[-1]["expected"])
    old = [dict(xyz=s["xyz"], candidates=s["candidates"]) for s in streams]
    add(
        "legacy-no-files",
        dict(trajectories=old, budget=2),
        dict(
            audit=[{"trajectory": 0, "frame": 3}, {"trajectory": 0, "frame": 1}],
            xyz=old[0]["xyz"][3] + old[0]["xyz"][1],
        ),
    )
    for mode in ("time", "nonfinite", "missing", "header", "short"):
        bad = copy.deepcopy(req)
        arm = bad["trajectories"][-1]
        lines = arm["colvar"].splitlines()
        if mode == "missing":
            del arm["colvar"]
        else:
            if mode == "time":
                lines[2], lines[3] = lines[3], lines[2]
            if mode == "short":
                lines.pop()
            if mode == "nonfinite":
                lines[1] = lines[1].replace("8", "nan")
            if mode == "header":
                lines[0] = lines[0].replace(key, "absent")
            arm["colvar"] = "\n".join(lines)
        bad["budget"] = 0
        add(mode, bad, {"error": "invalid_input"})
# Label decisions before writing files; candidates span duplicate local IDs,
# dissimilar trajectory lengths, ties, multiple conditions and varying budgets.
for trial in range(5):
    streams, eligible = [], []
    names = rng.sample(["bond", "gap", "coordination", "cv_x"], 2)
    step, start = rng.choice([0.125, 0.25]), rng.choice([0.0, 2.0])
    for i in range(3):
        count = rng.randrange(5, 14)
        marks = [
            rng.choice(["keep", "keep", "reject-a", "reject-b"]) for _ in range(count)
        ]
        fields = rng.sample(["time", *names], 3)
        lines = ["#! FIELDS " + " ".join(fields)]
        xyz = []
        candidates = []
        for frame, mark in enumerate(marks):
            v1 = 1.0 if mark == "reject-a" else rng.choice([0.0, 0.25, 0.75])
            v2 = -2.0 if mark == "reject-b" else rng.choice([-1.0, -0.5])
            t = start + frame * step
            row = {"time": t, names[0]: v1, names[1]: v2}
            lines.append(" ".join(str(row[k]) for k in fields))
            atoms = 1 + (i + frame) % 3
            xyz.append(
                f"{atoms}\ntrial{trial}-s{i}-f{frame}\n"
                + "".join(f"H {i} {frame} {k}\n" for k in range(atoms))
            )
            if frame % 4 != 3:
                d = rng.choice([0.06, 0.075, 0.09])
                candidates.append([frame, d])
                if mark == "keep":
                    eligible.append(
                        (
                            d,
                            dict(
                                trajectory=i,
                                frame=frame,
                                time=t,
                                cv={names[0]: v1, names[1]: v2},
                            ),
                        )
                    )
        rng.shuffle(candidates)
        streams.append(dict(xyz=xyz, candidates=candidates, colvar="\n".join(lines)))
    budget = [0, 1, 3, 7, 100][trial]
    config = dict(
        start=start,
        step=step,
        atol=1e-7,
        conditions={names[0]: [0.0, 1.0], names[1]: [-1.0, 0.0]},
    )
    chosen = sorted(eligible, key=lambda v: (-v[0], v[1]["trajectory"], v[1]["frame"]))[
        :budget
    ]
    records = [r for _, r in chosen]
    cases.append(
        dict(
            name=f"multi-window-budget-{trial}",
            input=dict(trajectories=streams, cv_filter=config, budget=budget),
            expected=dict(
                audit=records,
                xyz="".join(
                    streams[r["trajectory"]]["xyz"][r["frame"]] for r in records
                ),
            ),
        )
    )
print(json.dumps(cases))
