#!/bin/sh
set -eu
mkdir -p /logs/verifier
chmod go-rwx /tests /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/metrics.json
python /tests/grade.py --environment /opt/pcrl --candidate /workspace/submission.py \
  --drop-privileges --report /logs/verifier/metrics.json
python -c 'import json, pathlib; d = pathlib.Path("/logs/verifier"); (d/"reward.txt").write_text(str(int(json.loads((d/"metrics.json").read_text())["passed"])) + "\n")'
