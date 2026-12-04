"""Independent geometry, sparse/dense controls and paired graph-build latency."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import cupy as cp
import numpy as np
from cupy.cuda.compiler import CompileException


def make(n, w, rc, rng):
    xyz = rng.integers(0, 24, (n, 3)).astype("d") / 8
    box = np.array([3.0, 4.0, 5.0])
    ids = rng.integers(0, n, (n, w), dtype="i")
    shift = rng.integers(-1, 2, (n, w, 3), dtype="i")
    ids[rng.random((n, w)) < 0.13] = -1
    ids[0] = -1
    if n >= 3 and w >= 5:
        xyz[1] = [0, 0, 0]
        xyz[2] = [rc, 0, 0]
        ids[1, :4] = [1, 2, 1, 2]
        shift[1, :4] = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]]
    disp = xyz[ids] + shift * box - xyz[:, None]
    norm = np.sum(disp**2, axis=2)
    same = (ids == np.arange(n)[:, None]) & np.all(shift == 0, axis=2)
    valid = (ids >= 0) & ~same & (norm < rc**2)
    edges = np.flatnonzero(valid)
    offsets = np.r_[0, np.cumsum(valid.sum(axis=1))]
    force = np.sum(disp * valid[:, :, None], axis=1)
    return (xyz, box, ids, shift, rc), (offsets, edges, disp.reshape(-1, 3), force)


def check(g, ref):
    offsets, edges, disp, forces = ref
    actual = g.offsets.get()
    out = g.output.get()
    used = min(len(edges), g.capacity)
    if (
        not np.array_equal(actual, offsets)
        or not np.array_equal(out[:used], edges[:used])
        or np.any(out[used:] != -1)
    ):
        raise ValueError("edge identity, offsets or capacity")
    if used == len(edges):
        measured = np.zeros_like(forces)
        np.add.at(
            measured,
            np.repeat(np.arange(len(forces)), np.diff(actual)),
            disp[out[:used]],
        )
        if not np.allclose(measured, forces, atol=1e-12, rtol=0):
            raise ValueError("per-center harmonic force")


def grade(path, env, seed, report):
    sys.path.insert(0, str(env.resolve()))
    from graph import Graph, kernel

    report["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing artifact")
    cand, base = kernel(path), kernel(env / "starter.cu")
    rng = np.random.default_rng(seed)
    order = random.Random(seed)
    for n, w, rc in [(4, 5, 1.0), (7, 33, 4.0), (1, 3, 6.0), (41, 65, 2.0)]:
        inputs, ref = make(n, w, rc, rng)
        for cap in {0, max(0, len(ref[1]) - 1), n * w}:
            g = Graph(*inputs, cap)
            g.build(cand)
            check(g, ref)
    report["physics_passed"] = True
    for label, w, rc in [("sparse", 32, 1.0), ("dense", 128, 5.0)]:
        inputs, ref = make(2048, w, rc, rng)
        graphs = {k: Graph(*inputs, 2048 * w) for k in ("baseline", "submission")}
        kernels = {"baseline": base, "submission": cand}
        for k, g in graphs.items():
            g.build(kernels[k], k == "baseline")
            check(g, ref)
            g.count_readbacks = 0
        pairs = []
        orders = [False, True] * 4 + [bool(order.getrandbits(1))]
        order.shuffle(orders)
        for reverse in orders:
            row = {}
            for k in (
                ("baseline", "submission")
                if not reverse
                else ("submission", "baseline")
            ):
                cp.cuda.get_current_stream().synchronize()
                begin = time.perf_counter()
                for _ in range(8):
                    graphs[k].build(kernels[k], k == "baseline")
                cp.cuda.get_current_stream().synchronize()
                row[k] = (time.perf_counter() - begin) * 1000 / 8
            pairs.append(row)
        for k, g in graphs.items():
            check(g, ref)
        ratios = sorted(v["baseline"] / v["submission"] for v in pairs)
        counts = {k: g.count_readbacks for k, g in graphs.items()}
        report["timing"][label] = dict(
            paired_ms=pairs,
            median_ratio=median(ratios),
            interval=[ratios[1], ratios[7]],
            edge_count_readbacks=counts,
            builds_per_arm=72,
            qualified=ratios[1] >= 1 / 1.1
            and counts == {"baseline": 72, "submission": 0},
        )
    report["passed"] = all(t["qualified"] for t in report["timing"].values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    seed = a.seed if a.seed is not None else random.SystemRandom().getrandbits(32)
    record = dict(seed=seed, physics_passed=False, passed=False, timing={})
    try:
        grade(a.candidate, a.environment, seed, record)
    except (ValueError, CompileException) as exc:
        record["failure"] = str(exc)[:500]
    a.report.write_text(json.dumps(record, indent=2) + "\n")
