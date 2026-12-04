"""Compare common eligibility and provenance against the original upstream selector."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-file", type=Path, required=True)
    args = parser.parse_args()
    sha = hashlib.sha256(args.upstream_file.read_bytes()).hexdigest()
    if sha != "23008e59e40e72deef3b867bced9ab779f07cd388452ecfe0e41f215b2e743b5":
        raise ValueError("expected plumed_cv_filter.py from DPGEN2 merge 1f21e7c")
    upstream = load("pcrl_upstream", args.upstream_file).PlumedCVFilter
    task = (
        Path(__file__).resolve().parents[2]
        / "tasks/active-learning/dpgen2-selector-patch"
    )
    implementation = load("pcrl_oracle", task / "solution/selector.py")
    cases = json.loads(
        subprocess.check_output([sys.executable, task / "tests/cases.py"])
    )
    count = 0
    for item in cases:
        q = item["input"]
        if not q.get("cv_filter") or "error" in item["expected"]:
            continue
        cfg = q["cv_filter"]
        clock = {k: cfg[k] for k in ("start", "step", "atol")}
        oracle = upstream(
            [cfg["conditions"]],
            sampling={"mode": "random", "seed": 73},
            time_alignment=clock,
        )
        with tempfile.TemporaryDirectory() as tmp:
            streams = []
            for i, t in enumerate(q["trajectories"]):
                d = Path(tmp, str(i))
                d.mkdir()
                (d / "COLVAR").write_text(t["colvar"])
                streams.append(
                    dict(dir=d, count=len(t["xyz"]), candidates=t["candidates"])
                )
            files = [s["dir"] / "COLVAR" for s in streams]
            sizes = [s["count"] for s in streams]
            ids = [[j for j, _ in s["candidates"]] for s in streams]
            dev = [
                np.array([dict(s["candidates"]).get(j, 0.0) for j in range(s["count"])])
                for s in streams
            ]
            _, rec, _ = oracle.select_candidate_ids_with_audit(
                files, sizes, ids, None, dev
            )
            actual = implementation.select(streams, cfg, sum(sizes))
            a = {
                (r["trajectory"], r["frame"], r["time"], tuple(sorted(r["cv"].items())))
                for r in actual
            }
            b = {
                (
                    r["traj_idx"],
                    r["frame_idx"],
                    r["time"],
                    tuple(sorted((k, r["cv_" + k]) for k in cfg["conditions"])),
                )
                for r in rec
            }
            if a != b or len(a) != len(actual) or len(b) != len(rec):
                raise AssertionError(item["name"])
            count += 1
    print(
        f"{count} unbudgeted multi-trajectory inputs matched upstream IDs, times and CV fields"
    )


if __name__ == "__main__":
    main()
