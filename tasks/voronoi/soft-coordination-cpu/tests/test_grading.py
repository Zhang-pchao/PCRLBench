"""Regression checks for physical signs, tolerances and performance verdicts."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from cases import reference
from grade import error, performance, SubmissionError


class Calibration(unittest.TestCase):
    def test_two_center_analytic(self):
        data = {
            "box": np.array([[2., 3., 4.]]), "kappa": np.array([3.]),
            "centers": np.array([[[0., 0., 0.], [1., 0., 0.]]]),
            "probes": np.array([[[1.99, 0., 0.], [0.5, 0., 0.]]]),
        }
        n = 0.5 + 1 / (1 + np.exp(-3 * 0.98))
        np.testing.assert_allclose(reference(data), [[n, 2 - n]], atol=1e-13)

    def test_errors(self):
        expected = np.array([[0.5, 0.5]])
        for actual in [np.array([[1., 0.]]), np.array([[np.nan, 0.]]), np.array([1.])]:
            with self.assertRaises(SubmissionError):
                error(actual, expected)

    def test_missing_and_wrong_submissions(self):
        task = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrong = root / "wrong.py"
            wrong.write_text("import numpy as np\ndef coordination(c, p, box, kappa):\n"
                             "    return np.full(len(c), len(p) / len(c))\n")
            report = root / "report.json"
            for path, reason in [(root / "absent.py", "missing_or_invalid_submission"),
                                 (wrong, "occupancy_error")]:
                subprocess.run([sys.executable, str(task / "tests/grade.py"), "--environment",
                                str(task / "environment"), "--candidate", str(path), "--report",
                                str(report), "--seed", "37"], check=True, capture_output=True)
                record = json.loads(report.read_text())
                self.assertFalse(record["passed"])
                self.assertTrue(record["failure"].startswith(reason))

    def test_paired_decisions(self):
        for ratios, expected in [([1.3] * 9, "improved"), ([1.] * 9, "competitive"),
                                 ([0.8] * 9, "slower"), ([0.8] * 4 + [1.3] * 5, "unresolved")]:
            pairs = [{"starter_s": r, "submission_s": 1.} for r in ratios]
            self.assertEqual(performance(pairs)["decision"], expected)
