"""Run the submitted module through the unchanged public caller."""
import importlib.util
import json
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location("submission", sys.argv[1])
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)

import tempfile


def read_frames(path):
    """Read standard XYZ blocks once; atom counts may vary between frames."""
    with path.open() as stream:
        while header := stream.readline():
            atoms = int(header)
            if atoms < 0:
                raise ValueError("negative XYZ atom count")
            lines = [stream.readline() for _ in range(atoms + 1)]
            if not all(lines):
                raise ValueError("truncated XYZ frame")
            yield header + "".join(lines)


def run(case):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        streams = []
        for i, item in enumerate(case["trajectories"]):
            prefix = root / str(i)
            prefix.mkdir()
            frames = item["xyz"]
            (prefix / "frames.xyz").write_text("".join(frames))
            if "colvar" in item:
                (prefix / "COLVAR").write_text(item["colvar"])
            streams.append(
                {"dir": prefix, "count": len(frames), "candidates": item["candidates"]}
            )
        try:
            records = submission.select(streams, case.get("cv_filter"), case["budget"])
        except ValueError:
            return {"error": "invalid_input"}
        # Existing writer resolves trajectories locally; equal frame numbers can occur.
        requested = {}
        for record in records:
            requested.setdefault(record["trajectory"], set()).add(record["frame"])
        selected = {
            (i, n): frame
            for i, ids in requested.items()
            for n, frame in enumerate(read_frames(streams[i]["dir"] / "frames.xyz"))
            if n in ids
        }
        with (root / "selected.xyz").open("w") as output:
            for record in records:
                output.write(selected[record["trajectory"], record["frame"]])
        (root / "audit.json").write_text(json.dumps(records, allow_nan=False))
        return {
            "xyz": (root / "selected.xyz").read_text(),
            "audit": json.loads((root / "audit.json").read_text()),
        }


print(json.dumps([run(c) for c in json.load(sys.stdin)]))
