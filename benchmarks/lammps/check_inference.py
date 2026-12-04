"""Compare unbiased LAMMPS and ASE energies/forces on identical coordinates."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from ase.io import read
from deepmd.calculator import DP

from measure import force_data, run_engine, sha256, write_water


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="DPA4C OMol PyTorch checkpoint")
    parser.add_argument("--archive", type=Path, required=True, help="compressed graph for deepmd/kk")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lmp", default="lmp")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    binary = shutil.which(args.lmp)
    if binary is None:
        raise FileNotFoundError(args.lmp)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive = args.archive.resolve()
    calc = DP(model=str(args.checkpoint.resolve()))
    results = []
    for seed in (73, 91, 127):
        work = out / str(seed)
        work.mkdir()
        write_water(work / "water.data", 3, seed)
        atoms = read(work / "water.data", format="lammps-data", atom_style="atomic",
                     Z_of_type={1: 8, 2: 1})
        atoms.info["charge_spin"] = np.array([0, 1])
        atoms.calc = calc
        times = []
        for rep in range(6):
            calc.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            energy = atoms.get_potential_energy()
            forces = atoms.get_forces()
            torch.cuda.synchronize()
            if rep:
                times.append((time.perf_counter() - start) * 1000)
        script = ('units metal\natom_style atomic\natom_modify map yes\nboundary p p p\n'
                  'read_data water.data\n' + f'pair_style deepmd "{archive}"\n'
                  'pair_coeff * * O H\nthermo_style custom step pe\nrun 0\n'
                  'print "$(pe:%.15g)" file energy.txt screen no\n'
                  'write_dump all custom forces.dump id fx fy fz modify sort id format float %.15g\n')
        run_engine(binary, work, script)
        delta_e = abs(float(energy) - float((work / "energy.txt").read_text())) / len(atoms)
        delta_f = float(np.max(abs(forces - force_data(work / "forces.dump"))))
        results.append({"seed": seed, "atoms": len(atoms), "energy_error_eV_per_atom": delta_e,
                        "force_error_eV_per_A": delta_f, "ase_uncached_ms": times})
    report = {"checkpoint_sha256": sha256(args.checkpoint), "archive_sha256": sha256(archive),
              "gpu": torch.cuda.get_device_name(), "frames": results}
    (out / "inference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
