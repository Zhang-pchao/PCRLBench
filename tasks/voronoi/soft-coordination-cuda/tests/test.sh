#!/bin/sh
set -eu
mkdir -p /logs/verifier
python /tests/grade.py --environment /opt/pcrl --candidate /workspace/submission.cu --report /logs/verifier/metrics.json
python -c 'import json, pathlib; d=pathlib.Path("/logs/verifier"); (d/"reward.txt").write_text(str(int(json.loads((d/"metrics.json").read_text())["passed"]))+"\n")'
