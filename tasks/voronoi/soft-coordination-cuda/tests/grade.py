"""Independent host reference and paired CUDA-event timing."""
import argparse
import json
from pathlib import Path
import random
import sys

import cupy as cp
from cupy.cuda.compiler import CompileException
import numpy as np


def frame(rng, centers, probes, kappa):
    box = rng.uniform(2, 4, 3)
    c = rng.uniform(-2, 2, (centers, 3)) * box
    p = rng.uniform(-2, 2, (probes, 3)) * box
    if centers > 2:
        c[1] = c[0]
    return c, p, box, kappa


def expected(data):
    c, p, box, k = data
    d = (p[:, None, :] - c + box / 2) % box - box / 2
    logits = -k * np.linalg.norm(d, axis=-1)
    logits -= logits.max(axis=1, keepdims=True)
    return np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)).sum(axis=0)


def device_data(data):
    c, p, box, k = data
    return cp.asarray(c), cp.asarray(p), cp.asarray(box), k


def matched(output, ref):
    values = output.get()
    if not np.all(np.isfinite(values)) or not np.allclose(values, ref, rtol=1e-11, atol=1e-9):
        raise ValueError("wrong_occupancy")
    return float(np.max(np.abs(values - ref)))


def comparison(pairs, control):
    ratios = sorted(p[control]/p["candidate"] for p in pairs)
    lo, hi = ratios[1], ratios[-2]
    decision = ("improved" if lo > 1.10 else "competitive" if lo >= 1/1.10
                else "slower" if hi < 1/1.10 else "unresolved")
    return {"median_ratio": ratios[4], "interval": [lo,hi], "decision": decision}


def evaluate(args, report):
    sys.path.insert(0, str(args.environment.resolve()))
    from cuda_task import build, launch

    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    report["gpu"] = properties["name"].decode()
    report["driver"] = cp.cuda.runtime.driverGetVersion()
    if not args.candidate.is_file() or args.candidate.is_symlink():
        raise ValueError("missing_submission")
    rng = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    baseline = build(args.environment / "starter.cu")
    tuned = build(Path(__file__).with_name("tuned.cu"))
    tuned.compile()
    candidate = build(args.candidate)
    baseline.compile()
    candidate.compile()
    for n, h, k in ((1, 3, 2.), (13, 0, 3.), (5, 13, 0.), (131, 47, 1.e5),
                    (67, 89, 7.), (512, 37, 4.)):
        host = frame(rng, n, h, k)
        out = cp.empty(n, dtype=cp.float64)
        launch(candidate, device_data(host), out)
        report["errors"].append(matched(out, expected(host)))
    for n, h in [(64, 256), (383, 1024)]:
        pairs = []
        for _batch in range(9):
            host = frame(rng, n, h, rng.uniform(1, 20))
            ref = expected(host)
            data = device_data(host)
            out = cp.empty(n, dtype=cp.float64)
            row = {}
            arms = [("starter", baseline), ("candidate", candidate), ("tuned", tuned)]
            order_rng.shuffle(arms)
            for name, kernel in arms:
                launch(kernel, data, out)
                if name != "candidate" and not np.allclose(out.get(), ref, rtol=1e-11, atol=1e-9):
                    raise RuntimeError("invalid fixed GPU baseline")
                matched(out, ref)
                begin, end = cp.cuda.Event(), cp.cuda.Event()
                begin.record()
                for _ in range(16):
                    launch(kernel, data, out)
                end.record()
                end.synchronize()
                row[name] = cp.cuda.get_elapsed_time(begin, end) / 16
                matched(out, ref)
            pairs.append(row)
        report["timing"][f"{n}x{h}"] = {
            "pairs_ms": pairs, **comparison(pairs, "starter"), "tuned": comparison(pairs, "tuned")}
    report["meets_tuned_target"] = all(
        v["tuned"]["decision"] in ("competitive", "improved") for v in report["timing"].values())
    report["physics_passed"] = True
    report["passed"] = all(v["decision"] in ("competitive", "improved") for v in report["timing"].values())
    if not report["passed"]:
        report["failure"] = "performance"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = random.SystemRandom().getrandbits(32)
    report = {"seed": args.seed, "cupy": cp.__version__, "errors": [], "timing": {},
              "physics_passed": False, "passed": False, "meets_tuned_target": False}
    try:
        evaluate(args, report)
    except (ValueError, CompileException) as exc:
        report["failure"] = "compile_error" if isinstance(exc, CompileException) else str(exc)
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["passed"], report.get("failure", ""))


if __name__ == "__main__":
    main()
