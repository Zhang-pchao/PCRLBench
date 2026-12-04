"""Discover Harbor tasks from their manifests. Requires Python 3.11+."""

import argparse
import json
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def discover():
    rows = []
    for manifest in sorted((ROOT / "tasks").rglob("task.toml")):
        directory = manifest.parent
        config = tomllib.loads(manifest.read_text())
        meta = config["metadata"]
        for item in ("instruction.md", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh"):
            if not (directory / item).is_file():
                raise ValueError(f"{directory.relative_to(ROOT)} is missing {item}")
        rows.append({"path": directory.relative_to(ROOT).as_posix(), "name": meta["name"],
                     "domain": meta["domain"], "skills": meta["skills"]})
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", action="store_true", help="emit compact task paths for CI")
    args = cli.parse_args()
    tasks = discover()
    if args.json:
        print(json.dumps([task["path"] for task in tasks]))
    else:
        for task in tasks:
            print(f"{task['path']}  {task['name']}  ({', '.join(task['skills'])})")
