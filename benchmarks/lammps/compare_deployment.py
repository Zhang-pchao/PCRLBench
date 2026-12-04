"""Measure whole-step DPA4C deployment latency and initial E/F parity on one GPU."""
import argparse
import json
from pathlib import Path
import random
import re
import shutil
from statistics import median

import numpy as np

from measure import force_data, run_engine, sha256, write_water


def run_arm(binary, work, archive):
    work.mkdir()
    run_engine(
        binary,
        work,
        f"""units metal
atom_style atomic
atom_modify map yes
boundary p p p
read_data ../water.data
pair_style deepmd "{archive}"
pair_coeff * * O H
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
velocity all create 100 73923 mom yes rot no
timestep 0.0001
fix integrator all nve
thermo 100000
thermo_style custom step pe
run 0
print "$(pe:%.15g)" file energy.txt screen no
write_dump all custom initial.dump id fx fy fz modify sort id format float %.15g
run 24 pre no
run 64 pre no
""",
    )
    log = (work / "log.lammps").read_text()
    if "pair deepmd/kk" not in log or "full/bin/kk/device" not in log:
        raise ValueError("expected the Kokkos device neighbor-list path")
    loops = re.findall(r"Loop time of ([\d.eE+-]+) on .*? for (\d+) steps", log)
    if not loops or loops[-1][1] != "64":
        raise ValueError("missing complete timed loop")
    ms = float(loops[-1][0]) * 1000 / 64
    forces = force_data(work / "initial.dump")
    energy = float((work / "energy.txt").read_text())
    if not (
        ms > 0 and np.isfinite(ms) and np.isfinite(forces).all() and np.isfinite(energy)
    ):
        raise ValueError("invalid engine measurement")
    return ms, energy, forces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmp", default="lmp")
    args = parser.parse_args()
    binary = shutil.which(args.lmp)
    if not binary:
        raise FileNotFoundError(args.lmp)
    models = {k: getattr(args, k).resolve() for k in ("frozen", "compressed")}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_water(out / "water.data", 4, 47)
    report = {
        "atoms": 192,
        "geometry_sha256": sha256(out / "water.data"),
        "binary_sha256": sha256(binary),
        "model_sha256": {k: sha256(p) for k, p in models.items()},
        "pairs": [],
    }
    order = [False, True] * 4 + [False]
    random.Random(93).shuffle(order)
    for i, reverse in enumerate(order):
        arms = {}
        for k in reversed(models) if reverse else models:
            arms[k] = run_arm(binary, out / f"{i}-{k}", models[k])
        ft, fe, ff = arms["frozen"]
        ct, ce, cf = arms["compressed"]
        if ff.shape != cf.shape or ff.shape != (192, 3):
            raise ValueError("unexpected force shapes")
        report["pairs"].append(
            dict(
                frozen_ms=ft,
                compressed_ms=ct,
                error_eV_atom=abs(fe - ce) / 192,
                error_eV_A=float(np.max(np.abs(ff - cf))),
            )
        )
    pairs = report["pairs"]
    ratios = sorted(p["frozen_ms"] / p["compressed_ms"] for p in pairs)
    report.update(
        physics_passed=all(
            p["error_eV_atom"] <= 1e-5 and p["error_eV_A"] <= 1e-4 for p in pairs
        ),
        median_ratio=median(ratios),
        interval=[ratios[1], ratios[-2]],
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}))


if __name__ == "__main__":
    main()
