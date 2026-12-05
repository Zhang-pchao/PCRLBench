#!/bin/sh
set -eu
mkdir -p /logs/verifier /tmp/pcrl-cupy-cache
chmod 700 /tests /logs/verifier
chmod 777 /tmp/pcrl-cupy-cache
if test -f /workspace/submission.py && ! test -L /workspace/submission.py; then
  install -m 0444 /workspace/submission.py /tmp/pcrl-submission.py
else
  rm -f /tmp/pcrl-submission.py
fi
if [ "$(id -u)" = "0" ]; then
  install -m 0444 /tests/grade.py /tmp/pcrl-grade.py
  install -m 0444 /tests/tuned.py /tmp/pcrl-tuned.py
  touch /tmp/pcrl-metrics.json
  chown nobody:nogroup /tmp/pcrl-metrics.json || chown nobody:nobody /tmp/pcrl-metrics.json
  timeout 160s su -s /bin/sh nobody -c 'CUPY_CACHE_DIR=/tmp/pcrl-cupy-cache python -IB /tmp/pcrl-grade.py --environment /opt/pcrl --candidate /tmp/pcrl-submission.py --report /tmp/pcrl-metrics.json' || true
  cp /tmp/pcrl-metrics.json /logs/verifier/metrics.json
else
  CUPY_CACHE_DIR=/tmp/pcrl-cupy-cache timeout 160s python -IB /tests/grade.py --environment /opt/pcrl --candidate /tmp/pcrl-submission.py --report /logs/verifier/metrics.json
fi
python -c 'import json, pathlib; d=pathlib.Path("/logs/verifier"); (d/"reward.txt").write_text(str(int(json.loads((d/"metrics.json").read_text())["passed"]))+"\n")'
