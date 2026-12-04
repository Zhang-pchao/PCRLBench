#!/bin/sh
# cases.py emits a JSON list of input/expected pairs. Only inputs go to the candidate.
set -eu
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
cd /logs/verifier
python /tests/cases.py > cases.json
python -c 'import json; print(json.dumps([c["input"] for c in json.load(open("cases.json"))]).replace("Infinity", "1e999"))' > inputs.json
status=0
if test -f /workspace/answer.py && ! test -L /workspace/answer.py; then
  install -m 0444 /workspace/answer.py /tmp/pcrl-answer.py
  (ulimit -f 2048; cd /tmp; timeout 20s su -s /bin/sh nobody -c 'python -I -B /tmp/pcrl-answer.py') < inputs.json > answers.json || status=$?
else
  status=127
fi
python - "$status" <<'PY'
import json
import sys
from pathlib import Path
cases = json.loads(Path("cases.json").read_text())
try:
    answers = json.loads(Path("answers.json").read_text())
except (OSError, ValueError, UnicodeError):
    answers = None
valid = int(sys.argv[1]) == 0 and isinstance(answers, list) and len(answers) == len(cases)
checks = {c["name"]: valid and a == c["expected"]
          for c, a in zip(cases, answers if valid else [None] * len(cases))}
passed = valid and all(checks.values())
Path("metrics.json").write_text(json.dumps({"execution_status": int(sys.argv[1]), "valid_output": valid,
                                          "checks": checks, "passed": passed}, indent=2))
Path("reward.txt").write_text(str(int(passed)) + "\n")
PY
