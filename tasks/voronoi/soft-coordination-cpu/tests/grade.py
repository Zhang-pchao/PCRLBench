"""Trusted grader. The submission executes in a separate interpreter."""

import argparse
import io
import json
import os
from pathlib import Path
import platform
import random
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from cases import batch, encode, physics_cases, reference


SCALES = {"small": (36, 16, 64), "medium": (24, 64, 192)}
PAIRS = 9
ATOL = 1e-9
RTOL = 1e-11
MARGIN = 1.10


class SubmissionError(Exception):
    pass


def invoke(worker, path, payload, directory, credentials):
    # Fresh process for each arm. The evaluator owns the clock and input bytes.
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    started = time.perf_counter_ns()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(worker), str(path)],
            input=payload, capture_output=True, cwd=directory, env=env,
            timeout=20, **credentials,
        )
    except subprocess.TimeoutExpired as exc:
        raise SubmissionError("worker_timeout") from exc
    elapsed = (time.perf_counter_ns() - started) * 1e-9
    if proc.returncode:
        raise SubmissionError(f"worker_exit_{proc.returncode}")
    try:
        result = np.load(io.BytesIO(proc.stdout), allow_pickle=False)
        if not isinstance(result, np.ndarray) or result.dtype != np.float64:
            raise ValueError("floating array required")
    except (OSError, ValueError, EOFError) as exc:
        raise SubmissionError("invalid_output") from exc
    return result, elapsed


def error(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise SubmissionError("shape_or_nonfinite")
    delta = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        raise SubmissionError(f"occupancy_error:{delta:.6g}")
    return delta


def performance(pairs, comparator="starter"):
    ratios = sorted(p[comparator + "_s"] / p["submission_s"] for p in pairs)
    if len(ratios) != PAIRS:
        raise ValueError("the order-statistic interval requires nine pairs")
    low, high = ratios[1], ratios[-2]
    if low > MARGIN:
        decision = "improved"
    elif low >= 1 / MARGIN:
        decision = "competitive"
    elif high < 1 / MARGIN:
        decision = "slower"
    else:
        decision = "unresolved"
    return {"decision": decision, "median_speed_ratio": statistics.median(ratios),
            "ratio_interval": [low, high], "interval_coverage": 0.9609375}


def evaluate(args, report):
    if not args.candidate.is_file() or args.candidate.is_symlink():
        raise SubmissionError("missing_or_invalid_submission")
    if args.candidate.stat().st_size > 1024 * 1024:
        raise SubmissionError("submission_size")
    generator = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    credentials = {}
    if args.drop_privileges:
        import pwd
        guest = pwd.getpwnam("nobody")
        credentials = {"user": guest.pw_uid, "group": guest.pw_gid, "extra_groups": []}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        candidate = args.candidate
        tuned = Path(__file__).with_name("tuned.py")
        active = directory / "kernel.py"
        directory.chmod(0o755)
        worker = args.environment / "worker.py"
        starter = args.environment / "starter.py"

        def measure(path, payload):
            # Expose only the current arm. Grader sources stay outside the worker directory.
            if active.exists():
                active.unlink()
            shutil.copyfile(path, active)
            active.chmod(0o444)
            return invoke(worker, active, payload, directory, credentials)

        for label, data in physics_cases(generator):
            report["current_case"] = label
            output, _ = measure(candidate, encode(data))
            report["execution"] = "ran"
            report["physics"][label] = error(output, reference(data))
        report["physics_passed"] = True

        warm = encode(batch(generator, 2, 12, 20))
        for fixed in (starter, tuned):
            try:
                measure(fixed, warm)
            except SubmissionError as exc:
                raise RuntimeError("fixed control failed its warm-up") from exc
        measure(candidate, warm)
        for scale, shape in SCALES.items():
            observations = []
            arms = {"starter": starter, "tuned": tuned, "submission": candidate}
            orders = []
            for _ in range(PAIRS // 3):
                names = list(arms)
                order_rng.shuffle(names)
                orders.extend(names[i:] + names[:i] for i in range(3))
            order_rng.shuffle(orders)
            for i, names in enumerate(orders):
                report["current_case"] = f"{scale}/{i + 1}"
                data = batch(generator, *shape)
                target = reference(data)
                payload = encode(data)
                row = {"order": names}
                for name in names:
                    path = arms[name]
                    try:
                        output, row[name + "_s"] = measure(path, payload)
                        error(output, target)
                    except SubmissionError as exc:
                        if name != "submission":
                            raise RuntimeError(f"fixed {name} failed the verifier reference") from exc
                        raise
                observations.append(row)
            report["performance"][scale] = {
                "starter": performance(observations), "tuned": performance(observations, "tuned"),
                "observations": observations,
            }
        report.pop("current_case")
    report["passed"] = all(m["starter"]["decision"] in {"competitive", "improved"}
                           for m in report["performance"].values())
    report["meets_tuned_target"] = all(
        m["tuned"]["decision"] in {"competitive", "improved"} for m in report["performance"].values()
    )
    if not report["passed"]:
        report["failure"] = "performance_criterion"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--environment", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--drop-privileges", action="store_true")
    args = parser.parse_args()
    args.environment = args.environment.resolve()
    args.seed = secrets.randbits(32) if args.seed is None else args.seed
    report = {"seed": args.seed, "execution": "no_valid_output", "physics": {},
              "physics_passed": False, "performance": {}, "passed": False,
              "python": platform.python_version(), "numpy": np.__version__,
              "architecture": platform.machine()}
    try:
        evaluate(args, report)
    except SubmissionError as exc:
        report["failure"] = str(exc)
        # A timed workload is also a correctness test.
        report["physics_passed"] = False
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "failure": report.get("failure"),
                      "physics_passed": report["physics_passed"],
                      "performance": {k: {c: v[c]["decision"] for c in ("starter", "tuned")}
                                      for k, v in report["performance"].items()}}))


if __name__ == "__main__":
    main()
