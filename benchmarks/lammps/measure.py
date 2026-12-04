"""Collect matched LAMMPS/Kokkos + PLUMED OPES trials on one NVIDIA GPU.

Run with an enabled LAMMPS binary on PATH. All coordinates are synthetic.
Use a fresh output directory. Archive a SHA-256-bound table for offline grading.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_water(path, cells, seed):
    rng = np.random.default_rng(seed)
    length = cells * 3.4
    origins = np.indices((cells,) * 3).reshape(3, -1).T * 3.4 + 1.2
    origins += rng.uniform(-0.07, 0.07, origins.shape)
    rotations = []
    for _ in origins:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotations.append(q)
    h1 = origins + np.array(rotations)[:, 0] * 0.957
    h2 = origins + np.array(rotations)[:, 0] * -0.239 + np.array(rotations)[:, 1] * 0.927
    coords = np.concatenate([origins, h1, h2]) % length
    lines = ["PCRLBench synthetic periodic O/H geometry", "", f"{len(coords)} atoms",
             "2 atom types", ""]
    lines.extend(f"0 {length} {axis}lo {axis}hi" for axis in "xyz")
    lines.extend(["", "Masses", "", "1 15.999", "2 1.008", "", "Atoms # atomic", ""])
    for i, (x, y, z) in enumerate(coords):
        lines.append(f"{i+1} {1 if i < len(origins) else 2} {x:.14f} {y:.14f} {z:.14f}")
    path.write_text("\n".join(lines) + "\n")


def run_engine(binary, directory, script):
    (directory / "in.lmp").write_text(script)
    with (directory / "console.log").open("w") as stream:
        subprocess.run([binary, "-k", "on", "g", "1", "-sf", "kk", "-in", "in.lmp"],
                       cwd=directory, stdout=stream, stderr=subprocess.STDOUT, check=True)


def plumed_input(n, backend, plugin):
    prefix = f"LOAD FILE={plugin}\n" if plugin else ""
    groups = f"CENTERS=1-{n} ASSIGNED={n+1}-{3*n} KAPPA=4 BACKEND={backend}"
    return ("UNITS LENGTH=A TIME=ps ENERGY=eV\n" + prefix
            + f"q: VORONOI_COORDINATION {groups} REFERENCE=2 POWER=2\n"
            + f"d: VORONOI_DISTANCE {groups} REFERENCE=2 GROUP1=1-{n}\n"
            + "b: OPES_METAD ARG=q,d SIGMA=0.05,0.1 TEMP=300 PACE=8 BARRIER=0.2 FILE=KERNELS\n"
            + "PRINT ARG=q,d,b.bias STRIDE=4 FILE=COLVAR FMT=%22.14e\n")


def force_data(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    return np.loadtxt(lines[start + 1:], ndmin=2)[:, 1:]


def validate_schedule(cv, kernels, total_steps):
    for times, start, stride in ((cv[:, 0], 0, 4), (kernels[:, 0], 8, 8)):
        expected = np.arange(start, total_steps + 1, stride) * 0.0001
        if times.shape != expected.shape or not np.allclose(times, expected, atol=1e-10, rtol=0):
            raise ValueError("unexpected observation or OPES deposition time")


def measure(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    binary = shutil.which(args.lmp)
    if not binary:
        raise FileNotFoundError(args.lmp)
    model = args.model.resolve() if args.model else None
    plugin = args.plugin.resolve() if args.plugin else None
    n = args.cells ** 3
    write_water(out / "water.data", args.cells, args.seed)
    pre = "units metal\natom_style atomic\natom_modify map yes\nboundary p p p\n"
    if model:
        forces = f'pair_style deepmd "{model}"\npair_coeff * * O H\n'
    else:
        forces = "pair_style lj/cut 4.0\npair_coeff * * 0.0002 1.0\n"
    run_engine(binary, out, pre + "read_data water.data\n" + forces +
               "velocity all create 100 73923 mom yes rot no\nwrite_restart state.restart\n")
    configs = [(b, r) for b in ("CPU", "CUDA") for r in ("auto", "reserve")]
    trace = {"protocol": "kokkos-opes-v1", "units": {"step": "ms", "restart": "s"},
             "cells": args.cells, "atoms": 3*n, "warmup": args.warmup, "steps": args.steps,
             "pace": 8, "seed": args.seed, "model": "DPA4C" if model else "LJ",
             "model_sha256": sha256(model) if model else None, "binary_sha256": sha256(binary),
             "geometry_sha256": sha256(out / "water.data"), "samples": []}
    ref_forces = ref_final_forces = ref_cv = None
    rng = random.Random(args.seed)
    # Always establish an independent CPU-backend trajectory before randomizing timing order.
    order = [(-1, "CPU", "auto")]
    for rep in range(args.pairs):
        arms = configs.copy()
        rng.shuffle(arms)
        order.extend((rep, *arm) for arm in arms)
    for rep, backend, policy in order:
        directory = out / f"{rep}-{backend}-{policy}"
        directory.mkdir()
        reserve = "" if policy == "auto" else f" atom/reserve {args.reserve}"
        (directory / "plumed.dat").write_text(plumed_input(n, backend, plugin))
        program = (pre + 'variable t0 timer\nread_restart ../state.restart' + reserve +
                   '\nvariable t1 timer\nprint "PCRL_READ $(v_t1-v_t0:%.9f)"\n' + forces +
                   "neighbor 1.0 bin\nneigh_modify every 1 delay 0 check yes\ntimestep 0.0001\n"
                   "fix int all nve\nfix cv all plumed plumedfile plumed.dat outfile plumed.log\n"
                   "fix_modify cv energy yes\nthermo 100000\nthermo_style custom step pe ke f_cv\n"
                   "run 0\nwrite_dump all custom initial.dump id fx fy fz modify sort id format float %.15g\n"
                   f"run {args.warmup} pre no\nrun {args.steps} pre no\n"
                   "write_dump all custom final.dump id fx fy fz modify sort id format float %.15g\n")
        run_engine(binary, directory, program)
        log = (directory / "log.lammps").read_text()
        loops = re.findall(r"Loop time of ([\d.eE+-]+) on .*? for (\d+) steps", log)
        if not loops or int(loops[-1][1]) != args.steps:
            raise ValueError(f"incomplete timed loop: {directory}")
        plog = (directory / "plumed.log").read_text()
        if f"selected {backend}" not in plog or "Action OPES_METAD" not in plog:
            raise ValueError(f"missing selected backend or OPES: {directory}")
        cv = np.loadtxt(directory / "COLVAR", ndmin=2)
        force = force_data(directory / "initial.dump")
        final_forces = force_data(directory / "final.dump")
        kernels = np.loadtxt(directory / "KERNELS", ndmin=2)
        validate_schedule(cv, kernels, args.warmup + args.steps)
        if (not np.isfinite(cv).all() or not np.isfinite(force).all() or
                not np.isfinite(kernels).all() or not np.isfinite(final_forces).all() or
                force.shape != (3*n, 3) or final_forces.shape != force.shape):
            raise ValueError(f"missing bias updates or nonfinite physics: {directory}")
        if rep == -1:
            ref_forces, ref_final_forces, ref_cv = force, final_forces, cv
            continue
        if cv.shape != ref_cv.shape or not np.array_equal(cv[:, 0], ref_cv[:, 0]):
            raise ValueError("observation schedule differs from reference")
        trace["samples"].append({
            "block": rep, "backend": backend, "capacity": policy, "reserve": args.reserve if reserve else None,
            "step_ms": float(loops[-1][0]) * 1000 / args.steps,
            "read_s": float(re.search(r"^PCRL_READ ([\d.eE+-]+)", log, re.M)[1]),
            "max_force_error": float(max(np.max(abs(force - ref_forces)),
                                         np.max(abs(final_forces - ref_final_forces)))),
            "max_cv_error": float(np.max(abs(cv[:, 1:-1] - ref_cv[:, 1:-1]))),
            "max_bias_error": float(np.max(abs(cv[:, -1] - ref_cv[:, -1]))),
            "depositions": len(kernels)})
    (out / "measurements.json").write_text(json.dumps(trace, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--model", type=Path, help="target-compatible DPA4C archive, O/H type map")
    parser.add_argument("--plugin", type=Path, help="optional separately built PLUMED CUDA plugin")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cells", type=int, default=4)
    parser.add_argument("--reserve", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=24)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=739)
    options = parser.parse_args()
    if min(options.cells, options.reserve, options.pairs) < 1 or options.warmup < 8 or options.steps < 16:
        parser.error("positive sizes and enough steps for multiple depositions are required")
    measure(options)
