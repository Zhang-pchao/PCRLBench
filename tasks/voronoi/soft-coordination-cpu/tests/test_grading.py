"""Regression checks for physical signs, tolerances, starter rejection and overhead."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from cases import batch, encode, reference
from grade import error, invoke, performance, SubmissionError


class Calibration(unittest.TestCase):
    def test_two_center_analytic(self):
        data = {
            "box": np.array([[2.0, 3.0, 4.0]]),
            "kappa": np.array([3.0]),
            "centers": np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
            "probes": np.array([[[1.99, 0.0, 0.0], [0.5, 0.0, 0.0]]]),
        }
        n = 0.5 + 1 / (1 + np.exp(-3 * 0.98))
        np.testing.assert_allclose(reference(data), [[n, 2 - n]], atol=1e-13)

    def test_errors(self):
        expected = np.array([[0.5, 0.5]])
        for actual in [np.array([[1.0, 0.0]]), np.array([[np.nan, 0.0]]), np.array([1.0])]:
            with self.assertRaises(SubmissionError):
                error(actual, expected)

    def test_missing_wrong_and_starter_submissions_fail(self):
        task = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrong = root / "wrong.py"
            wrong.write_text(
                "import numpy as np\ndef coordination(c, p, box, kappa):\n"
                "    return np.full(len(c), len(p) / len(c))\n"
            )
            report = root / "report.json"
            for path, reason in [
                (root / "absent.py", "missing_or_invalid_submission"),
                (wrong, "occupancy_error"),
                (task / "environment/starter.py", "performance_criterion"),
            ]:
                subprocess.run(
                    [
                        sys.executable,
                        str(task / "tests/grade.py"),
                        "--environment",
                        str(task / "environment"),
                        "--candidate",
                        str(path),
                        "--report",
                        str(report),
                        "--seed",
                        "37",
                    ],
                    check=True,
                    capture_output=True,
                )
                record = json.loads(report.read_text())
                self.assertFalse(record["passed"])
                self.assertTrue(record["failure"].startswith(reason), record)

    def test_empty_probes_int_list_accepted_and_noop_overhead_small(self):
        task = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            int_empty = root / "int_empty.py"
            int_empty.write_text(
                "import numpy as np\ndef coordination(c, p, box, kappa):\n"
                "    if len(p) == 0: return [0] * len(c)\n"
                "    return np.zeros(len(c), dtype=np.float64)\n"
            )
            out, _ = invoke(
                task / "environment/worker.py",
                int_empty,
                encode(batch(np.random.default_rng(7), 2, 3, 0)),
                root,
                {},
            )
            np.testing.assert_array_equal(out, np.zeros((2, 3)))

            payload = encode(batch(np.random.default_rng(731), 64, 64, 256))
            noop_t = sorted(
                invoke(task / "environment/worker.py", int_empty, payload, root, {})[1]
                for _ in range(3)
            )[1]
            tuned_t = sorted(
                invoke(task / "environment/worker.py", task / "tests/tuned.py", payload, root, {})[1]
                for _ in range(3)
            )[1]
            self.assertLess(noop_t / tuned_t, 0.25, (noop_t, tuned_t))

    def test_paired_decisions(self):
        for ratios, expected in [
            ([1.3] * 9, "improved"),
            ([1.0] * 9, "competitive"),
            ([0.8] * 9, "slower"),
            ([0.8] * 4 + [1.3] * 5, "unresolved"),
        ]:
            pairs = [{"starter_s": r, "submission_s": 1.0} for r in ratios]
            self.assertEqual(performance(pairs)["decision"], expected)
