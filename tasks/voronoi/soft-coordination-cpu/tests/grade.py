"""Trusted grader. The submission executes in a separate interpreter."""

import argparse
import io
import json
import os
from pathlib import Path
import platform
import random
import secrets
import select
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

from cases import batch, encode, physics_cases, reference


SCALES = {"small": (80, 24, 96), "medium": (64, 64, 256)}
PAIRS = 9
ATOL = 1e-9
RTOL = 1e-11
MARGIN = 1.10
TUNED_PASS_MARGIN = 1.25


class SubmissionError(Exception):
    pass


def _read_exact_deadline(stream, n, deadline):
    chunks = []
    remaining = n
    fd = stream.fileno()
    while remaining > 0:
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired("worker", 20)
        ready, _, _ = select.select([fd], [], [], left)
        if not ready:
            raise subprocess.TimeoutExpired("worker", 20)
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("unexpected EOF from worker")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def invoke(worker, path, payload, directory, credentials):
    # Fresh process per arm. Python/NumPy startup finishes before PCRL_READY,
    # and interpreter teardown runs after the length-framed output arrives.
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with subprocess.Popen(
        [sys.executable, "-I", "-B", str(worker), "--ready", str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=directory,
        env=env,
        bufsize=0,
        **credentials,
    ) as proc:
        try:
            deadline = time.monotonic() + 20.0
            ready = _read_exact_deadline(proc.stdout, len(b"PCRL_READY\n"), deadline)
            if ready != b"PCRL_READY\n":
                raise SubmissionError("worker_startup_failed")
            started = time.perf_counter_ns()
            proc.stdin.write(struct.pack("<Q", len(payload)))
            proc.stdin.write(payload)
            proc.stdin.flush()
            out_len = struct.unpack("<Q", _read_exact_deadline(proc.stdout, 8, deadline))[0]
            if out_len > 64 * 1024 * 1024:
                raise SubmissionError("invalid_output")
            stdout_bytes = _read_exact_deadline(proc.stdout, out_len, deadline)
            elapsed = (time.perf_counter_ns() - started) * 1e-9
            proc.stdin.close()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.wait(timeout=5)
            raise SubmissionError("worker_timeout") from exc
        except (EOFError, BrokenPipeError, OSError) as exc:
            proc.kill()
            proc.wait(timeout=5)
            rc = proc.returncode
            raise SubmissionError(f"worker_exit_{rc}" if rc else "invalid_output") from exc
        if proc.returncode:
            raise SubmissionError(f"worker_exit_{proc.returncode}")
    try:
        result = np.load(io.BytesIO(stdout_bytes), allow_pickle=False)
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
    return {
        "decision": decision,
        "median_speed_ratio": statistics.median(ratios),
        "ratio_interval": [low, high],
        "interval_coverage": 0.9609375,
    }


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
                "starter": performance(observations),
                "tuned": performance(observations, "tuned"),
                "observations": observations,
            }
        report.pop("current_case")
    # Task pass requires verified improvement over the naive starter (lower bound > 1.10)
    # AND staying within 25% of the tuned NumPy control at both scales (starter fails!).
    report["passed"] = all(
        m["starter"]["decision"] == "improved"
        and m["tuned"]["ratio_interval"][0] >= 1 / TUNED_PASS_MARGIN
        for m in report["performance"].values()
    )
    report["meets_tuned_target"] = all(
        m["tuned"]["decision"] in {"competitive", "improved"}
        for m in report["performance"].values()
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
    report = {
        "seed": args.seed,
        "execution": "no_valid_output",
        "physics": {},
        "physics_passed": False,
        "performance": {},
        "passed": False,
        "meets_tuned_target": False,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "architecture": platform.machine(),
    }
    try:
        evaluate(args, report)
    except SubmissionError as exc:
        report["failure"] = str(exc)
        report["physics_passed"] = False
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "meets_tuned_target": report["meets_tuned_target"],
                "failure": report.get("failure"),
                "physics_passed": report["physics_passed"],
                "performance": {
                    k: {c: v[c]["decision"] for c in ("starter", "tuned")}
                    for k, v in report["performance"].items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
