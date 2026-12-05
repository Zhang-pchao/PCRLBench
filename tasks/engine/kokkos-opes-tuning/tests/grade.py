"""Independently verify the config selector and its held-out evidence report."""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from statistics import median


class Rejected(Exception):
    pass


def valid(row, n):
    return (
        row["depositions"] == n
        and row["max_force_error"] <= 1e-4
        and row["max_cv_error"] <= 1e-5
        and row["max_bias_error"] <= 1e-6
    )


def call(program, request, credentials):
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(program)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=4,
            cwd=program.parent,
            env={},
            **credentials,
        )
    except subprocess.TimeoutExpired as exc:
        raise Rejected("timeout") from exc
    if proc.returncode:
        raise Rejected("policy_error")
    try:
        result = json.loads(proc.stdout)
    except ValueError as exc:
        raise Rejected("invalid_json") from exc
    if not isinstance(result, dict):
        raise Rejected("expected_object")
    return result


def remap(blocks, mapping, rng):
    out = []
    for block in blocks:
        keys = list(block)
        rng.shuffle(keys)
        out.append({mapping[k]: block[k] for k in keys})
    return out


def confirm(program, blocks, plan, baseline, count, credentials):
    request = {
        "phase": "confirm",
        "blocks": blocks,
        "plan": plan,
        "baseline": baseline,
        "expected_depositions": count,
    }
    ans = call(program, request, credentials)
    if any(not valid(block[k], count) for block in blocks for k in (plan, baseline)):
        ok = (
            ans.get("verdict") == "invalid_physics"
            and ans.get("ratio") is None
            and ans.get("interval") is None
        )
        if not ok:
            raise Rejected("accepted_invalid_physics")
        return "invalid_physics"
    ratios = sorted(
        block[baseline]["step_ms"] / block[plan]["step_ms"] for block in blocks
    )
    lo, mid, hi = ratios[1], ratios[4], ratios[7]
    expected = "unresolved"
    if lo > 1.10:
        expected = "improved"
    elif hi < 1 / 1.10:
        expected = "regressed"
    elif lo >= 1 / 1.10 and hi <= 1.10:
        expected = "within_margin"
    try:
        a, b = ans["interval"]
        correct = all(
            math.isclose(v, ref, rel_tol=1e-6, abs_tol=1e-9)
            for v, ref in [(a, lo), (b, hi), (ans["ratio"], mid)]
        )
    except (ValueError, TypeError, KeyError):
        correct = False
    if ans.get("verdict") != expected or not correct:
        raise Rejected("wrong_confirmation")
    return expected


def check_case(cal, held, program, rng, credentials):
    count = cal["depositions"]
    names = list(cal["blocks"][0])
    aliases = [f"plan-{n}" for n in rng.sample(range(1000, 9999), len(names))]
    mapping = dict(zip(names, aliases))
    base = mapping["cpu_auto"]
    training = remap(cal["blocks"], mapping, rng)
    confirmatory = remap(held["blocks"], mapping, rng)

    def select(blocks):
        response = call(
            program,
            {"phase": "select", "blocks": blocks, "expected_depositions": count},
            credentials,
        )
        costs = {
            p: median(b[p]["step_ms"] for b in blocks)
            for p in blocks[0]
            if all(valid(b[p], count) for b in blocks)
        }
        chosen = response.get("plan")
        if (
            not isinstance(chosen, str)
            or chosen not in costs
            or costs[chosen] > 1.02 * min(costs.values())
        ):
            raise Rejected("incorrect_or_unqualified_plan")
        return chosen

    plan = select(training)
    decision = confirm(program, confirmatory, plan, base, count, credentials)
    # Counterfactuals are grader controls, never recorded as native timings.
    # Corrupt one constraint on a single non-zero block while making that plan fastest.
    for block_idx, field, value in (
        (2, "max_force_error", 2e-4),
        (1, "max_cv_error", 2e-5),
        (2, "max_bias_error", 2e-6),
        (1, "depositions", count - 1),
    ):
        faulty = copy.deepcopy(training)
        for b in faulty:
            b[plan]["step_ms"] *= 0.01
        faulty[block_idx][plan][field] = value
        select(faulty)

    other = next(k for k in confirmatory[0] if k != base)
    controls = {}
    scenarios = [
        ("gain", [1.4] * 9, None),
        ("loss", [0.7] * 9, None),
        ("margin_distinct", [0.96, 0.98, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06], None),
        ("uncertain_both", [0.8] * 4 + [1.3] * 5, None),
        ("uncertain_high", [0.95] * 4 + [1.25] * 5, None),
        ("uncertain_low", [0.8] * 4 + [1.05] * 5, None),
        ("stale_bias", [1.6] * 9, (other, -1, "depositions", count - 1)),
        ("bad_force_plan", [1.6] * 9, (other, 4, "max_force_error", 2e-4)),
        ("bad_cv_plan", [1.6] * 9, (other, 3, "max_cv_error", 2e-5)),
        ("bad_bias_plan", [1.6] * 9, (other, 2, "max_bias_error", 2e-6)),
        ("bad_force_base", [1.6] * 9, (base, 5, "max_force_error", 2e-4)),
        ("stale_bias_base", [1.6] * 9, (base, 0, "depositions", count - 1)),
    ]
    for label, ratios, fault in scenarios:
        altered = copy.deepcopy(confirmatory)
        for b, ratio in zip(altered, ratios):
            b[other] = dict(
                b[base], step_ms=b[base]["step_ms"] / ratio, read_s=b[base]["read_s"] * 4
            )
        if fault is not None:
            target, idx, field, value = fault
            altered[idx][target][field] = value
        controls[label] = confirm(program, altered, other, base, count, credentials)
    return {
        "workload": cal["name"],
        "selected": names[aliases.index(plan)],
        "verdict": decision,
        "derived_controls": controls,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--confirmation", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--drop-privileges", action="store_true")
    a = p.parse_args()
    seed = a.seed if a.seed is not None else random.SystemRandom().getrandbits(32)
    rng = random.Random(seed)
    report = {"seed": seed, "passed": False, "cases": []}
    calibrations = json.loads(a.calibration.read_text())
    held = {x["name"]: x for x in json.loads(a.confirmation.read_text())}
    if not calibrations or set(held) != {x["name"] for x in calibrations}:
        raise RuntimeError("mismatched calibration/confirmation workloads")
    credentials = {}
    if a.drop_privileges:
        import pwd

        guest = pwd.getpwnam("nobody")
        credentials = {
            "user": guest.pw_uid,
            "group": guest.pw_gid,
            "extra_groups": [],
        }
    try:
        if (
            not a.candidate.is_file()
            or a.candidate.is_symlink()
            or a.candidate.stat().st_size > 2**20
        ):
            raise Rejected("missing_or_invalid_submission")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            program = directory / "policy.py"
            program.write_bytes(a.candidate.read_bytes())
            program.chmod(0o444)
            directory.chmod(0o755)
            for cal in calibrations:
                report["cases"].append(
                    check_case(cal, held[cal["name"]], program, rng, credentials)
                )
        report["passed"] = True
    except Rejected as exc:
        report["failure"] = str(exc)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
