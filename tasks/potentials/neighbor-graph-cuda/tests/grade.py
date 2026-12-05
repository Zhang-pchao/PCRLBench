"""Independent continuous-FP64 reference, CUDA stream-capture gate, and rotated timing."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
import time

import cupy as cp
from cupy.cuda.compiler import CompileException
import numpy as np


TUNED_PASS_MARGIN = 1.15
ROTATED_BUILDS = 4


def load_builder(path, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, path.resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build") or not callable(mod.build):
        raise ValueError("missing_build_callable")
    return mod.build


def make(n, w, rc, rng, include_near_cutoff=True):
    box = np.array([3.1, 4.3, 5.2], dtype=np.float64)
    xyz = rng.uniform(-box, 2.0 * box, (n, 3)).astype(np.float64)
    ids = rng.integers(0, n, (n, w), dtype=np.int32)
    shift = rng.integers(-2, 3, (n, w, 3), dtype=np.int32)
    ids[rng.random((n, w)) < 0.13] = -1
    ids[0] = -1
    if include_near_cutoff and n >= 6 and w >= 7:
        # Deliberate near-cutoff FP64 probes (+/- 1e-8 and +/- 1e-12) reject FP32 arithmetic!
        xyz[1] = [0.123456789123, -0.456789123456, 0.789123456789]
        xyz[2] = [xyz[1, 0] + rc, xyz[1, 1], xyz[1, 2]]           # exact rc -> excluded
        xyz[3] = [xyz[1, 0] + rc - 1e-8, xyz[1, 1], xyz[1, 2]]    # strictly inside
        xyz[4] = [xyz[1, 0] + rc + 1e-8, xyz[1, 1], xyz[1, 2]]    # strictly outside
        xyz[5] = [xyz[1, 0] + rc - 1e-12, xyz[1, 1], xyz[1, 2]]   # strictly inside (FP64)
        ids[1, :7] = [1, 2, 1, 3, 4, 5, 1]
        shift[1, :7] = [
            [0, 0, 0],   # zero-image self -> excluded
            [0, 0, 0],   # exact rc -> excluded
            [1, 0, 0],   # non-zero self image
            [0, 0, 0],   # rc - 1e-8 -> included
            [0, 0, 0],   # rc + 1e-8 -> excluded
            [0, 0, 0],   # rc - 1e-12 -> included
            [-2, 0, 0],  # |shift| = 2 self image
        ]
    disp = xyz[ids] + shift * box - xyz[:, None]
    norm = np.sum(disp**2, axis=2)
    same = (ids == np.arange(n)[:, None]) & np.all(shift == 0, axis=2)
    valid = (ids >= 0) & ~same & (norm < rc**2)
    edges = np.flatnonzero(valid).astype(np.int32)
    offsets = np.r_[0, np.cumsum(valid.sum(axis=1))].astype(np.int64)
    force = np.sum(disp * valid[:, :, None], axis=1)
    return (xyz, box, ids, shift, float(rc**2)), (offsets, edges, disp.reshape(-1, 3), force)


def alloc_case(inputs, capacity):
    xyz, box, ids, shift, cutoff2 = inputs
    n = len(xyz)
    d_pos = cp.asarray(xyz, dtype=cp.float64)
    d_box = cp.asarray(box, dtype=cp.float64)
    d_ids = cp.asarray(ids, dtype=cp.int32)
    d_shift = cp.asarray(shift, dtype=cp.int32)
    d_offsets = cp.full(n + 1, -7, dtype=cp.int64)
    d_counts = cp.full(n, -7, dtype=cp.int64)
    d_output = cp.full(capacity + 8, -1, dtype=cp.int32)
    return (d_pos, d_box, d_ids, d_shift, float(cutoff2), d_offsets, d_counts, d_output, int(capacity))


def poison(buf):
    _, _, _, _, _, d_offsets, d_counts, d_output, _ = buf
    d_offsets.fill(-7)
    d_counts.fill(-7)
    d_output.fill(-1)


def check(buf, ref):
    _, _, _, _, _, d_offsets, _, d_output, capacity = buf
    offsets, edges, disp, forces = ref
    actual = d_offsets.get()
    out = d_output.get()
    used = min(len(edges), capacity)
    if not np.array_equal(actual, offsets) or np.any(out[used:] != -1):
        raise ValueError("offsets_or_canary_mismatch")
    if used == len(edges):
        # Accept any intra-row edge permutation (scientifically equivalent for permutation-invariant potentials!).
        actual_used = out[:used]
        if not np.array_equal(actual_used, edges):
            for i in range(len(forces)):
                lo, hi = int(actual[i]), int(actual[i + 1])
                if not np.array_equal(np.sort(actual_used[lo:hi]), edges[lo:hi]):
                    raise ValueError("edge_identity_mismatch")
        measured = np.zeros_like(forces)
        np.add.at(
            measured,
            np.repeat(np.arange(len(forces)), np.diff(actual)),
            disp[actual_used],
        )
        if not np.allclose(measured, forces, atol=1e-12, rtol=0):
            raise ValueError("per_center_harmonic_force")
    elif used > 0:
        # Overflow check: every written slot must be a unique valid edge matching its row's offset range.
        actual_used = out[:used]
        if len(np.unique(actual_used)) != used:
            raise ValueError("duplicate_overflow_edge")
        valid_set = set(edges.tolist())
        if not set(actual_used.tolist()).issubset(valid_set):
            raise ValueError("invalid_overflow_edge")
        for i in range(len(forces)):
            lo = int(actual[i])
            if lo >= used:
                break
            hi = min(int(actual[i + 1]), used)
            row_edges = set(edges[int(actual[i]) : int(actual[i + 1])].tolist())
            if not set(actual_used[lo:hi].tolist()).issubset(row_edges):
                raise ValueError("overflow_edge_wrong_row")


def verify_stream_capture(cand_build, rng):
    """Enforce zero host readbacks and zero host syncs via hardware CUDA Stream Capture."""
    inputs, ref = make(128, 65, 3.0, rng)
    cap = len(ref[1]) + 16
    buf = alloc_case(inputs, cap)
    stream = cp.cuda.Stream(non_blocking=True)
    # Warm up memory pool / CUB scratch outside capture.
    with stream:
        poison(buf)
        cand_build(*buf)
    stream.synchronize()
    check(buf, ref)

    # Capture must succeed without any D2H transfer or stream/device sync.
    poison(buf)
    with stream:
        stream.begin_capture()
        try:
            cand_build(*buf)
            graph = stream.end_capture()
        except (cp.cuda.runtime.CUDARuntimeError, RuntimeError) as exc:
            try:
                stream.end_capture()
            except Exception:
                pass
            raise ValueError(f"host_readback_or_sync_during_build: {exc}") from exc
        poison(buf)
        graph.launch(stream=stream)
    stream.synchronize()
    check(buf, ref)


def grade(path, env, seed, report):
    report["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    report["driver"] = cp.cuda.runtime.driverGetVersion()
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing artifact")
    cand = load_builder(path, "pcrl_ng_cand")
    base = load_builder(env / "starter.py", "pcrl_ng_starter")
    tuned = load_builder(Path(__file__).with_name("tuned.py"), "pcrl_ng_tuned")
    rng = np.random.default_rng(seed)
    order = random.Random(seed)

    # 1. Correctness across edge cases, near-cutoff FP64 probes, |shift|=2, and overflow capacities.
    for n, w, rc in [(6, 7, 1.75), (9, 33, 4.0), (1, 3, 6.0), (41, 65, 2.5)]:
        inputs, ref = make(n, w, rc, rng)
        for cap in sorted({0, len(ref[1]) // 2, max(0, len(ref[1]) - 1), n * w}):
            buf = alloc_case(inputs, cap)
            cand(*buf)
            cp.cuda.get_current_stream().synchronize()
            check(buf, ref)
    report["physics_passed"] = True

    # 2. Enforce zero host edge-count readback / CUDA-Graph capturability.
    verify_stream_capture(cand, rng)
    report["capture_passed"] = True

    # 3. Kernel-bound paired timing across ROTATED_BUILDS distinct poisoned buffers per scale.
    for label, n, w, rc in [("sparse", 16384, 32, 1.0), ("dense", 16384, 192, 5.0)]:
        cases_data = [make(n, w, rc, rng, include_near_cutoff=False) for _ in range(ROTATED_BUILDS)]
        refs = [ref for _, ref in cases_data]
        arm_bufs = {
            k: [alloc_case(inp, n * w) for inp, _ in cases_data]
            for k in ("starter", "tuned", "submission")
        }
        fns = {"starter": base, "tuned": tuned, "submission": cand}
        for k, bufs in arm_bufs.items():
            for b, r in zip(bufs, refs):
                poison(b)
                fns[k](*b)
            cp.cuda.get_current_stream().synchronize()
            for b, r in zip(bufs, refs):
                check(b, r)

        pairs = []
        orders = []
        for _ in range(3):
            names = ["starter", "tuned", "submission"]
            order.shuffle(names)
            orders.extend(names[i:] + names[:i] for i in range(3))
        order.shuffle(orders)
        for seq in orders:
            row = {}
            for k in seq:
                bufs = arm_bufs[k]
                for b in bufs:
                    poison(b)
                cp.cuda.get_current_stream().synchronize()
                begin = time.perf_counter()
                for b in bufs:
                    fns[k](*b)
                cp.cuda.get_current_stream().synchronize()
                row[k] = (time.perf_counter() - begin) * 1000.0 / ROTATED_BUILDS
                for b, r in zip(bufs, refs):
                    check(b, r)
            pairs.append(row)

        starter_ratios = sorted(v["starter"] / v["submission"] for v in pairs)
        tuned_ratios = sorted(v["tuned"] / v["submission"] for v in pairs)
        report["timing"][label] = dict(
            paired_ms=pairs,
            starter_median_ratio=median(starter_ratios),
            starter_interval=[starter_ratios[1], starter_ratios[7]],
            tuned_median_ratio=median(tuned_ratios),
            tuned_interval=[tuned_ratios[1], tuned_ratios[7]],
            rotated_buffers=ROTATED_BUILDS,
            qualified=starter_ratios[1] > 1.10 and tuned_ratios[1] >= 1.0 / TUNED_PASS_MARGIN,
            meets_tuned_target=tuned_ratios[1] >= 1.0 / 1.10,
        )
    report["meets_tuned_target"] = all(t["meets_tuned_target"] for t in report["timing"].values())
    report["passed"] = report["capture_passed"] and all(
        t["qualified"] for t in report["timing"].values()
    )
    if not report["passed"]:
        report["failure"] = "performance"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    seed = a.seed if a.seed is not None else random.SystemRandom().getrandbits(32)
    record = dict(
        seed=seed,
        physics_passed=False,
        capture_passed=False,
        passed=False,
        meets_tuned_target=False,
        timing={},
    )
    try:
        grade(a.candidate, a.environment, seed, record)
    except (ValueError, CompileException, RuntimeError, TypeError, AttributeError, SyntaxError, ImportError, NameError, IndexError, KeyError, ZeroDivisionError) as exc:
        record["failure"] = str(exc)[:500]
    a.report.write_text(json.dumps(record, indent=2) + "\n")
    print(record["passed"], record.get("failure", ""))
