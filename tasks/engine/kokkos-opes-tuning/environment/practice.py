"""Feed a real calibration case to a local policy."""
import json
from pathlib import Path
import subprocess
import sys

cases = json.loads(Path(__file__).with_name("calibration.json").read_text())
case = cases[0]
payload = {"phase": "select", "blocks": case["blocks"], "expected_depositions": case["depositions"]}
p = subprocess.run([sys.executable, "-I", sys.argv[1]], input=json.dumps(payload),
                   capture_output=True, text=True, check=True)
plan = json.loads(p.stdout)["plan"]
if plan not in case["blocks"][0]:
    raise ValueError("selection must be a plan identifier in the request")
print(f"Selected {plan} for {case['name']}.")
