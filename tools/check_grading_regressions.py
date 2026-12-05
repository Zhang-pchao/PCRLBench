"""Verify that known scientific/contract defects are rejected and valid alternatives pass."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1] / "tasks"


def agrees(actual, expected, allow_extra_audit_keys=False):
    if isinstance(expected, float):
        return type(actual) in (int, float) and math.isclose(
            actual, expected, rel_tol=2e-9, abs_tol=1e-30
        )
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
            and all(
                agrees(a, e, allow_extra_audit_keys=allow_extra_audit_keys)
                for a, e in zip(actual, expected)
            )
        )
    return type(actual) is type(expected) and actual == expected


def run_cases_task(slug, code, entry_is_driver=False, replace_inf=False):
    directory = ROOT / slug
    cases = json.loads(
        subprocess.check_output([sys.executable, str(directory / "tests/cases.py")])
    )
    requests = json.dumps([c["input"] for c in cases])
    if replace_inf:
        requests = requests.replace("Infinity", "1e999")
    with tempfile.TemporaryDirectory() as tmp:
        cand = Path(tmp) / "candidate.py"
        cand.write_text(code)
        if entry_is_driver:
            cmd = [sys.executable, "-IB", str(directory / "environment/driver.py"), str(cand)]
        else:
            cmd = [sys.executable, "-IB", str(cand)]
        proc = subprocess.run(cmd, input=requests, capture_output=True, text=True)
        if proc.returncode != 0:
            return False, {"runtime_error"}
        answers = json.loads(proc.stdout)
    failed = {
        c["name"]
        for c, a in zip(cases, answers, strict=True)
        if not agrees(a, c["expected"])
    }
    return len(failed) == 0, failed


def mutate(source, old, new, label):
    if source.count(old) != 1:
        raise ValueError(f"mutation target not unique for {label}: {old!r}")
    return source.replace(old, new)


def check_task(slug, solution_rel, mutations, valid_alts=(), driver=False, replace_inf=False):
    src = (ROOT / slug / solution_rel).read_text()
    ok, failed = run_cases_task(slug, src, entry_is_driver=driver, replace_inf=replace_inf)
    if not ok:
        raise AssertionError(f"{slug}: oracle failed {sorted(failed)}")
    for label, alt_code in valid_alts:
        ok, failed = run_cases_task(slug, alt_code, entry_is_driver=driver, replace_inf=replace_inf)
        if not ok:
            raise AssertionError(f"{slug}: valid alternative {label!r} rejected in {sorted(failed)}")
    for label, mutant_code in mutations:
        ok, failed = run_cases_task(slug, mutant_code, entry_is_driver=driver, replace_inf=replace_inf)
        if ok:
            raise AssertionError(f"{slug}: mutant {label!r} unexpectedly PASSED!")
    print(f"{slug}: oracle + {len(valid_alts)} valid alt(s) passed; {len(mutations)} mutant(s) rejected")


def check_kokkos():
    kdir = ROOT / "engine/kokkos-opes-tuning"
    src = (kdir / "solution/policy.py").read_text()

    def run_policy(code):
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "policy.py"
            rep = Path(tmp) / "report.json"
            cand.write_text(code)
            subprocess.run(
                [
                    sys.executable,
                    str(kdir / "tests/grade.py"),
                    "--candidate",
                    str(cand),
                    "--calibration",
                    str(kdir / "environment/calibration.json"),
                    "--confirmation",
                    str(kdir / "tests/confirmation.json"),
                    "--seed",
                    "71",
                    "--report",
                    str(rep),
                ],
                check=True,
                capture_output=True,
            )
            return json.loads(rep.read_text())

    if not run_policy(src)["passed"]:
        raise AssertionError("kokkos-opes-tuning: oracle failed")

    mutants = [
        ("ignore-cv-error", mutate(src, 'r["max_cv_error"] <= 1e-5', "True", "kokkos-cv")),
        ("ignore-bias-error", mutate(src, 'r["max_bias_error"] <= 1e-6', "True", "kokkos-bias")),
        ("ignore-force-error", mutate(src, 'r["max_force_error"] <= 1e-4', "True", "kokkos-force")),
        ("ignore-depositions", mutate(src, 'r["depositions"] == count', "True", "kokkos-dep")),
        ("check-only-block0", mutate(src, "if eligible(rows, n):", "if eligible(rows[:1], n):", "kokkos-b0")),
        ("ignore-baseline-confirm", mutate(src, "eligible([b[base], b[plan]], n)", "eligible([b[plan]], n)", "kokkos-base")),
        ("omit-within-margin-upper", mutate(src, "elif lo >= 1 / 1.1 and hi <= 1.1:", "elif lo >= 1 / 1.1:", "kokkos-hi")),
        ("omit-within-margin-lower", mutate(src, "elif lo >= 1 / 1.1 and hi <= 1.1:", "elif hi <= 1.1:", "kokkos-lo")),
        ("select-by-mean", mutate(src, 'statistics.median(r["step_ms"] for r in rows)', 'statistics.mean(r["step_ms"] for r in rows)', "kokkos-mean")),
    ]
    for label, code in mutants:
        res = run_policy(code)
        if res["passed"]:
            raise AssertionError(f"kokkos-opes-tuning: mutant {label!r} unexpectedly PASSED!")
    print(f"engine/kokkos-opes-tuning: oracle passed; {len(mutants)} mutant(s) rejected")


def main():
    # 1. cv-frame-selection
    src = (ROOT / "active-learning/cv-frame-selection/solution/answer.py").read_text()
    check_task(
        "active-learning/cv-frame-selection",
        "solution/answer.py",
        mutations=[
            ("nonfinite-unused-colvar", mutate(src, "not all(map(math.isfinite, row))", "False", "cv-nonfinite")),
            ("ignore-grid", mutate(src, 'cell = tuple(math.floor((row[k] - lo) * n / (hi - lo))\n                     for k, (lo, hi, n) in zip(axes, case["grid"]))', "cell = tuple(math.floor(row[k]) for k in axes)", "cv-grid")),
            ("swap-grid-axes", mutate(src, 'zip(axes, case["grid"])', 'zip(axes, reversed(case["grid"]))', "cv-swap")),
            ("skip-frames-checks", mutate(src, "if (len(by_time) != len(rows) or len(times) != len(frames) or times != set(by_time)\n            or not all(math.isfinite(t) and math.isfinite(d) for _, t, d in frames)):", "if len(by_time) != len(rows):", "cv-frames")),
            ("skip-row-width", mutate(src, "len(row) != len(names) or ", "", "cv-width")),
        ],
        valid_alts=[
            ("divide-by-cell-width", mutate(src, "(row[k] - lo) * n / (hi - lo)", "(row[k] - lo) / ((hi - lo) / n)", "cv-alt")),
        ],
        replace_inf=True,
    )

    # 2. dpgen2-selector-patch
    src = (ROOT / "active-learning/dpgen2-selector-patch/solution/selector.py").read_text()
    check_task(
        "active-learning/dpgen2-selector-patch",
        "solution/selector.py",
        mutations=[
            ("ignore-clock-atol", mutate(src, '        if (\n            abs(row["time"] - (config["start"] + index * config["step"]))\n            > config["atol"]\n        ):\n            raise ValueError("time mismatch")', "        pass", "dp-atol")),
            ("ignore-monotone-time", mutate(src, '        if index and row["time"] <= rows[index - 1]["time"]:\n            raise ValueError("nonmonotone time")', "        pass", "dp-mono")),
            ("ignore-inconsistent-header", mutate(src, '                if fields is not None and fields != tokens[2:]:\n                    raise ValueError("inconsistent header")', "                pass", "dp-hdr")),
            ("allow-duplicate-fields", mutate(src, "or len(set(fields)) != len(fields)", "", "dp-dupf")),
            ("allow-extra-rows", mutate(src, 'len(rows) != stream["count"]', 'len(rows) < stream["count"]', "dp-extra")),
            ("only-check-isnan", mutate(src, "not all(map(math.isfinite, values))", "any(map(math.isnan, values))", "dp-inf")),
            ("reverse-rank", mutate(src, "(-deviation, i, frame, entry)", "(deviation, i, frame, entry)", "dp-rank")),
        ],
        valid_alts=[
            ("extra-deviation-audit-key", mutate(src, '"cv": {key: row[key] for key in cv_filter["conditions"]},', '"cv": {key: row[key] for key in cv_filter["conditions"]}, "deviation": deviation,', "dp-alt")),
        ],
        driver=True,
    )

    # 3. oer-transfer-audit
    src = (ROOT / "multiphase/oer-transfer-audit/solution/answer.py").read_text()
    check_task(
        "multiphase/oer-transfer-audit",
        "solution/answer.py",
        mutations=[
            ("off-arm-only", mutate(src, "for a in arms.values():", 'for a in [arms["off"]]:', "oer-off")),
            ("drop-abs-residual", mutate(src, "abs(residual) <= .001", "residual <= .001", "oer-abs-res")),
            ("loose-balance-tol", mutate(src, "abs(residual) <= .001", "abs(residual) <= .015", "oer-tol")),
            ("drop-abs-diff", mutate(src, 'abs(response["coarse"] - fine)', '(response["coarse"] - fine)', "oer-abs-diff")),
            ("divide-by-coarse", mutate(src, "/ abs(fine) > .05", '/ abs(response["coarse"]) > .05', "oer-coarse")),
            ("count-3-zeros", mutate(src, '    start = None\n    observed = False\n    for time, radius in c["contact"]:\n        if radius > 0:\n            start = None\n        else:\n            if start is None:\n                start = time\n            observed = observed or time - start >= c["hold_s"]', '    run = 0\n    observed = False\n    for _, radius in c["contact"]:\n        run = 0 if radius > 0 else run + 1\n        observed = observed or run >= 3', "oer-count3")),
            ("accumulate-disconnected-zeros", mutate(src, '    start = None\n    observed = False\n    for time, radius in c["contact"]:\n        if radius > 0:\n            start = None\n        else:\n            if start is None:\n                start = time\n            observed = observed or time - start >= c["hold_s"]', '    total = 0.0\n    prev_t, prev_r = None, 1.0\n    for time, radius in c["contact"]:\n        if radius <= 0 and prev_r <= 0:\n            total += time - prev_t\n        prev_t, prev_r = time, radius\n    observed = total >= c["hold_s"]', "oer-accum")),
        ],
        valid_alts=[
            ("codata-faraday", mutate(src, "96485", "96485.33212", "oer-codata")),
        ],
    )

    # 4. dpa4c-cost-evidence
    src = (ROOT / "potentials/dpa4c-cost-evidence/solution/answer.py").read_text()
    check_task(
        "potentials/dpa4c-cost-evidence",
        "solution/answer.py",
        mutations=[
            ("min-instead-of-median", mutate(src, "median(qualified[k])", "min(qualified[k])", "dpa-min")),
            ("mean-instead-of-median", mutate(src, "median(qualified[k])", "sum(qualified[k]) / len(qualified[k])", "dpa-mean")),
            ("loose-parity", mutate(src, 'row["energy_delta"] <= 1e-5 and row["force_delta"] <= 1e-4', 'row["energy_delta"] <= 1e-3 and row["force_delta"] <= 5e-4', "dpa-loose")),
            ("swapped-parity", mutate(src, 'row["energy_delta"] <= 1e-5 and row["force_delta"] <= 1e-4', 'row["energy_delta"] <= 1e-4 and row["force_delta"] <= 1e-5', "dpa-swap")),
            ("omit-empty-warm", mutate(src, 'if row is None or not row["warm_ms"]:', "if row is None:", "dpa-empty")),
            ("drop-none-training", mutate(src, '        costs = {m["id"]: m["training_h20_h"] for m in models}\n        if None in costs.values():\n            return result("insufficient_evidence")', '        costs = {m["id"]: m["training_h20_h"] for m in models if m["training_h20_h"] is not None}\n        if not costs:\n            return result("insufficient_evidence")', "dpa-none")),
            ("reverse-tiebreak", mutate(src, "min(costs, key=lambda k: (costs[k], k))", "min(costs, key=lambda k: (costs[k], [-ord(c) for c in k]))", "dpa-tie")),
            ("omit-unresolved", mutate(src, "            if ratios[1] <= 1.10:\n                return result(\"unresolved\")", "            pass", "dpa-unres")),
        ],
    )

    # 5. neighbor-graph-cpu
    src = (ROOT / "potentials/neighbor-graph-cpu/solution/builder.py").read_text()
    fp32_mutant = """import struct
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def build(pos, box, cutoff, rows, capacity):
    offsets, slots = [0], []
    total = 0
    c2 = f32(f32(cutoff) * f32(cutoff))
    for i, row in enumerate(rows):
        for col, (j, *shift) in enumerate(row):
            if j < 0 or (j == i and not any(shift)):
                continue
            d2 = f32(0.0)
            for k in range(3):
                dx = f32(f32(pos[j][k]) + f32(shift[k] * f32(box[k])) - f32(pos[i][k]))
                d2 = f32(d2 + f32(dx * dx))
            if d2 < c2:
                if total < capacity:
                    slots.append(i * len(row) + col)
                total += 1
        offsets.append(total)
    return offsets, slots
"""
    check_task(
        "potentials/neighbor-graph-cpu",
        "solution/builder.py",
        mutations=[
            ("inclusive-cutoff", mutate(src, "< cutoff * cutoff", "<= cutoff * cutoff", "ng-le")),
            ("fp32-arithmetic", fp32_mutant),
            ("ignore-capacity", mutate(src, "if total < capacity:", "if True:", "ng-cap")),
        ],
        driver=True,
    )

    # 6. axisymmetric-vof-volume
    src = (ROOT / "multiphase/axisymmetric-vof-volume/solution/volume.py").read_text()
    green_alt = """import math
def clipped(points, plane):
    a, b, c = plane
    out = []
    prev = points[-1]
    v = a * prev[0] + b * prev[1] - c
    for cur in points:
        w = a * cur[0] + b * cur[1] - c
        if (v <= 0) != (w <= 0):
            t = v / (v - w)
            out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
        if w <= 0:
            out.append(cur)
        prev, v = cur, w
    return out
def volume(cells):
    total = 0.0
    for cell in cells:
        if cell["phase"] == "liquid":
            continue
        z0, z1 = cell["z"]; r0, r1 = cell["r"]
        pts = [(z0, r0), (z1, r0), (z1, r1), (z0, r1)]
        if cell["phase"] == "cut":
            pts = clipped(pts, cell["plane"])
        if len(pts) < 3:
            continue
        acc = 0.0
        for (za, ra), (zb, rb) in zip(pts, pts[1:] + pts[:1]):
            acc += (ra * ra + ra * rb + rb * rb) * (zb - za)
        total += abs(acc) * math.pi / 3.0
    return total
"""
    check_task(
        "multiphase/axisymmetric-vof-volume",
        "solution/volume.py",
        mutations=[
            ("double-2pi", mutate(src, "return math.fsum(terms)", "return 2 * math.pi * math.fsum(terms)", "vof-2pi")),
            ("crash-empty-cut", mutate(src, '        points = clipped([(z0, r0), (z1, r0), (z1, r1), (z0, r1)], cell["plane"])', '        points = clipped([(z0, r0), (z1, r0), (z1, r1), (z0, r1)], cell["plane"])\n        _ = points[0]', "vof-empty")),
            ("broken-neg-octants", mutate(src, '        points = clipped([(z0, r0), (z1, r0), (z1, r1), (z0, r1)], cell["plane"])', '        a0, b0, _ = cell["plane"]\n        if a0 < 0 and b0 < 0: terms.append(-1.0); continue\n        points = clipped([(z0, r0), (z1, r0), (z1, r1), (z0, r1)], cell["plane"])', "vof-oct")),
        ],
        valid_alts=[("green-theorem", green_alt)],
        driver=True,
    )

    # 7. kokkos-opes-tuning
    check_kokkos()


if __name__ == "__main__":
    main()
