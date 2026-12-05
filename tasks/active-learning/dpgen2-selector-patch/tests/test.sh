#!/bin/sh
set -eu
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
cd /logs/verifier
python /tests/cases.py > cases.json
python -c 'import json; print(json.dumps([c["input"] for c in json.load(open("cases.json"))]))' > inputs.json
status=127
if test -f /workspace/selector.py && ! test -L /workspace/selector.py; then
  install -m 0444 /workspace/selector.py /tmp/pcrl-submission.py
  status=0
  (cd /tmp; ulimit -f 4096; timeout 40s su -s /bin/sh nobody -c 'python -IB /opt/pcrl/driver.py /tmp/pcrl-submission.py') < inputs.json > answers.json || status=$?
fi
python - "$status" <<'PY'
import json, math, sys
from pathlib import Path
cases = json.loads(Path("cases.json").read_text())
try:
    answers = json.loads(Path("answers.json").read_text())
except (ValueError, OSError, UnicodeError):
    answers = None

def agrees(actual, expected, allow_extra_audit_keys=False):
    if isinstance(expected, float):
        return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=2e-9, abs_tol=1e-30)
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        if allow_extra_audit_keys and "cv" in expected:
            if not expected.keys() <= actual.keys():
                return False
        elif actual.keys() != expected.keys():
            return False
        return all(
            agrees(actual[k], v, allow_extra_audit_keys=(k == "audit"))
            for k, v in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(agrees(a, e, allow_extra_audit_keys=allow_extra_audit_keys) for a, e in zip(actual, expected))
        )
    return type(actual) is type(expected) and actual == expected

valid = sys.argv[1] == "0" and isinstance(answers, list) and len(answers) == len(cases)
checks = {c["name"]: valid and agrees(a, c["expected"]) for c, a in zip(cases, answers if valid else [None] * len(cases))}
passed = valid and all(checks.values())
Path("metrics.json").write_text(json.dumps(dict(exit_code=int(sys.argv[1]), passed=passed, checks=checks), indent=2))
Path("reward.txt").write_text(str(int(passed)) + "\n")
PY
