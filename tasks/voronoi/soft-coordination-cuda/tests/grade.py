"""Independent host reference, rotated-buffer anti-caching, and paired CUDA-event timing."""
import argparse
import importlib.util
import json
from pathlib import Path
import random

import cupy as cp
from cupy.cuda.compiler import CompileException
import numpy as np


TUNED_PASS_MARGIN = 1.15
ROTATED_FRAMES = 8


def load_occupancy(path, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, path.resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "occupancy") or not callable(mod.occupancy):
        raise ValueError("missing_occupancy_callable")
    return mod.occupancy


def frame(rng, centers, probes, kappa, far_images=False):
    box = rng.uniform(2.0, 4.0, 3)
    span = 50.0 if far_images else 2.0
    c = rng.uniform(-span, span, (centers, 3)) * box
    p = rng.uniform(-span, span, (probes, 3)) * box
    if centers > 2:
        c[1] = c[0]
    return c, p, box, float(kappa)


def tie_frame():
    box = np.array([2.1, 2.5, 3.1], dtype=np.float64)
    c = np.array([[0.01, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.0, 1.0]], dtype=np.float64)
    p = np.array([[2.09, 0.0, 0.0], [0.505, 0.0, 0.0], [1.555, 0.0, 0.0]], dtype=np.float64)
    return c, p, box, 10.0


def expected(data):
    c, p, box, k = data
    if len(p) == 0:
        return np.zeros(len(c), dtype=np.float64)
    d = (p[:, None, :] - c + box / 2.0) % box - box / 2.0
    logits = -k * np.linalg.norm(d, axis=-1)
    logits -= logits.max(axis=1, keepdims=True)
    return np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)).sum(axis=0)


def device_data(data):
    c, p, box, k = data
    return cp.asarray(c, dtype=cp.float64), cp.asarray(p, dtype=cp.float64), cp.asarray(box, dtype=cp.float64), float(k)


def matched(output, ref):
    values = output.get()
    if values.shape != ref.shape or not np.all(np.isfinite(values)) or not np.allclose(values, ref, rtol=1e-11, atol=1e-9):
        raise ValueError("wrong_occupancy")
    return float(np.max(np.abs(values - ref)))


def comparison(pairs, control):
    ratios = sorted(p[control] / p["candidate"] for p in pairs)
    lo, hi = ratios[1], ratios[-2]
    decision = (
        "improved"
        if lo > 1.10
        else "competitive"
        if lo >= 1.0 / 1.10
        else "slower"
        if hi < 1.0 / 1.10
        else "unresolved"
    )
    return {"median_ratio": ratios[4], "interval": [lo, hi], "decision": decision}


def evaluate(args, report):
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    report["gpu"] = properties["name"].decode()
    report["driver"] = cp.cuda.runtime.driverGetVersion()
    if not args.candidate.is_file() or args.candidate.is_symlink():
        raise ValueError("missing_submission")
    rng = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    baseline = load_occupancy(args.environment / "starter.py", "pcrl_vor_starter")
    tuned = load_occupancy(Path(__file__).with_name("tuned.py"), "pcrl_vor_tuned")
    candidate = load_occupancy(args.candidate, "pcrl_vor_candidate")

    # Edge cases including np=0 (on NaN-poisoned output), far periodic images, and periodic tie.
    edge_frames = [
        frame(rng, 1, 3, 2.0),
        frame(rng, 13, 0, 3.0),
        frame(rng, 5, 13, 0.0),
        frame(rng, 131, 47, 1.0e5),
        frame(rng, 67, 89, 7.0, far_images=True),
        frame(rng, 512, 37, 4.0),
        tie_frame(),
    ]
    for host in edge_frames:
        data = device_data(host)
        out = cp.full(len(host[0]), cp.nan, dtype=cp.float64)
        candidate(*data, out)
        report["errors"].append(matched(out, expected(host)))

    # Warm up fixed controls and candidate once outside timing.
    warm_host = frame(rng, 16, 32, 5.0)
    warm_ref = expected(warm_host)
    warm_dev = device_data(warm_host)
    for name, fn in (("starter", baseline), ("tuned", tuned), ("candidate", candidate)):
        out = cp.full(16, cp.nan, dtype=cp.float64)
        fn(*warm_dev, out)
        matched(out, warm_ref)

    for n, h in [(64, 256), (383, 1024)]:
        pairs = []
        for _batch in range(9):
            # Rotate across ROTATED_FRAMES distinct device buffers per batch to defeat stateful caching.
            hosts = [frame(rng, n, h, rng.uniform(1.0, 20.0)) for _ in range(ROTATED_FRAMES)]
            refs = [expected(item) for item in hosts]
            devs = [device_data(item) for item in hosts]
            outs = [cp.full(n, cp.nan, dtype=cp.float64) for _ in range(ROTATED_FRAMES)]
            row = {}
            arms = [("starter", baseline), ("candidate", candidate), ("tuned", tuned)]
            order_rng.shuffle(arms)
            for name, fn in arms:
                for o in outs:
                    o.fill(cp.nan)
                cp.cuda.get_current_stream().synchronize()
                begin, end = cp.cuda.Event(), cp.cuda.Event()
                begin.record()
                for d, o in zip(devs, outs):
                    fn(*d, o)
                end.record()
                end.synchronize()
                row[name] = cp.cuda.get_elapsed_time(begin, end) / ROTATED_FRAMES
                for o, r in zip(outs, refs):
                    if name != "candidate" and not np.allclose(o.get(), r, rtol=1e-11, atol=1e-9):
                        raise RuntimeError(f"invalid fixed GPU baseline: {name}")
                    matched(o, r)
            pairs.append(row)
        report["timing"][f"{n}x{h}"] = {
            "pairs_ms": pairs,
            **comparison(pairs, "starter"),
            "tuned": comparison(pairs, "tuned"),
        }
    report["physics_passed"] = True
    report["meets_tuned_target"] = all(
        v["tuned"]["decision"] in ("competitive", "improved") for v in report["timing"].values()
    )
    # Require beating the serial starter AND staying within 15% of the independent tuned kernel.
    report["passed"] = all(
        v["decision"] == "improved" and v["tuned"]["interval"][0] >= 1.0 / TUNED_PASS_MARGIN
        for v in report["timing"].values()
    )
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
    report = {
        "seed": args.seed,
        "cupy": cp.__version__,
        "errors": [],
        "timing": {},
        "physics_passed": False,
        "passed": False,
        "meets_tuned_target": False,
    }
    try:
        evaluate(args, report)
    except (ValueError, CompileException, RuntimeError, TypeError, AttributeError, SyntaxError, ImportError, NameError, IndexError, KeyError, ZeroDivisionError) as exc:
        report["failure"] = "compile_error" if isinstance(exc, CompileException) else str(exc)[:300]
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["passed"], report.get("failure", ""))


if __name__ == "__main__":
    main()
