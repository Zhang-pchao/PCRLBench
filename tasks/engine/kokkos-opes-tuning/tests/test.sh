#!/bin/sh
set -eu
mkdir -p /logs/verifier
chmod go-rwx /tests /logs/verifier
python /tests/grade.py --candidate /workspace/policy.py --calibration /opt/pcrl/calibration.json \
  --confirmation /tests/confirmation.json --report /logs/verifier/metrics.json --drop-privileges
python -c 'import json, pathlib; d=pathlib.Path("/logs/verifier"); (d/"reward.txt").write_text(str(int(json.loads((d/"metrics.json").read_text())["passed"]))+"\n")'
