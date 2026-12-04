"""Split completed native measurement tables into calibration and confirmation blocks."""
import argparse
import json
import math
from pathlib import Path


def split(path):
    record = json.loads(path.read_text())
    keys = ("step_ms", "read_s", "max_force_error", "max_cv_error", "max_bias_error", "depositions")
    blocks = [{} for _ in range(12)]
    for row in record["samples"]:
        i = row["block"]
        name = row["backend"].lower() + "_" + row["capacity"]
        if not 0 <= i < len(blocks) or name in blocks[i]:
            raise ValueError("invalid or duplicate block/plan")
        entry = {k: row[k] for k in keys}
        if not all(math.isfinite(v) and v >= 0 for v in entry.values()) or entry["step_ms"] <= 0:
            raise ValueError("invalid numerical measurement")
        blocks[i][name] = entry
    ids = {"cpu_auto", "cpu_reserve", "cuda_auto", "cuda_reserve"}
    if any(set(b) != ids for b in blocks):
        raise ValueError("each of twelve blocks must contain all four plans")
    meta = {key:record[key] for key in ("model", "atoms", "warmup", "steps", "pace", "seed",
                                         "geometry_sha256", "model_sha256", "binary_sha256")}
    reserves = {row["reserve"] for row in record["samples"] if row["capacity"] == "reserve"}
    if len(reserves) != 1 or not all(isinstance(v, int) and v > 0 for v in reserves):
        raise ValueError("reserve capacity must be fixed within a workload")
    meta["reserve_atoms"] = reserves.pop()
    meta["name"] = f"{record['model']}-{record['atoms']}"
    meta["depositions"] = (record["warmup"] + record["steps"]) // record["pace"]
    return dict(meta, blocks=blocks[:3]), dict(meta, blocks=blocks[3:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    parts = [split(p) for p in args.records]
    names = [cal["name"] for cal, _ in parts]
    if len(set(names)) != len(names):
        raise ValueError("duplicate workload")
    for i, rel in enumerate(("environment/calibration.json", "tests/confirmation.json")):
        (args.task / rel).write_text(json.dumps([pair[i] for pair in parts], separators=(",", ":")) + "\n")
