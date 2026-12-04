"""Check that three previously accepted scientific errors are rejected."""
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1] / "tasks"
MUTATIONS = (
    (
        "active-learning/cv-frame-selection",
        "not all(map(math.isfinite, row))",
        "False",
        {"nonfinite-unused-COLVAR"},
    ),
    (
        "multiphase/oer-transfer-audit",
        "for a in arms.values():",
        'for a in [arms["off"]]:',
        {"broken-balance-coarse-on", "broken-balance-fine-on"},
    ),
    (
        "potentials/dpa4c-cost-evidence",
        'median(row["warm_ms"])',
        'min(row["warm_ms"])',
        set(),
    ),
)


def main():
    for slug, correct, incorrect, required in MUTATIONS:
        directory = ROOT / slug
        cases = json.loads(
            subprocess.check_output([sys.executable, directory / "tests/cases.py"])
        )
        requests = json.dumps([case["input"] for case in cases]).replace(
            "Infinity", "1e999"
        )
        source = (directory / "solution/answer.py").read_text()
        if source.count(correct) != 1:
            raise ValueError(f"update the regression mutation for {slug}")
        for variant in (source, source.replace(correct, incorrect)):
            answers = json.loads(
                subprocess.check_output(
                    [sys.executable, "-IB", "-c", variant], input=requests, text=True
                )
            )
            failed = {
                case["name"]
                for case, answer in zip(cases, answers, strict=True)
                if answer != case["expected"]
            }
            expected = required or {
                c["name"] for c in cases if c["name"].startswith("outlier-")
            }
            if (
                not expected
                or (variant == source and failed)
                or (variant != source and not expected.issubset(failed))
            ):
                raise AssertionError((slug, variant == source, failed))
        print(f"{slug}: oracle passed, mutation rejected in {sorted(failed)}")


if __name__ == "__main__":
    main()
