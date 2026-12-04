"""Optional cross-check against a PLUMED build with VORONOI_COORDINATION."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cases import batch, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plumed", default="plumed")
    args = parser.parse_args()
    binary = shutil.which(args.plumed)
    if not binary:
        parser.error("PLUMED is required for this optional comparison")
    data = batch(np.random.default_rng(738), 6, 3, 5)
    box = [2.1, 2.5, 3.1]
    data["box"][:] = box
    data["kappa"][:] = 10
    # Make one probe straddle a boundary and one lie exactly between centers.
    data["centers"][0] = [[0.01, 0, 0], [1, 0, 0], [0.2, 1, 1]]
    data["probes"][0, :2] = [[2.09, 0, 0], [0.505, 0, 0]]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with (root / "frames.xyz").open("w") as stream:
            for centers, probes in zip(data["centers"], data["probes"]):
                stream.write("8\nSynthetic frame in nm\n")
                for element, atoms in [("O", centers), ("H", probes)]:
                    for x, y, z in atoms:
                        stream.write(f"{element} {x:.16g} {y:.16g} {z:.16g}\n")
        lines = [
            f"c{i}: VORONOI_COORDINATION CENTERS=1-3 ASSIGNED=4-8 KAPPA=10 REFERENCE=0 SELECT={i} POWER=1"
            for i in (1, 2, 3)
        ]
        lines.append("PRINT ARG=c1,c2,c3 FILE=occupancies STRIDE=1 FMT=%20.15f")
        (root / "plumed.dat").write_text("\n".join(lines) + "\n")
        subprocess.run([binary, "driver", "--ixyz", "frames.xyz", "--plumed", "plumed.dat",
                        "--length-units", "nm", "--box", ",".join(map(str, box))],
                       cwd=root, check=True)
        actual = np.loadtxt(root / "occupancies")[:, 1:]
    expected = reference(data)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-11)
    print(f"{actual.size} occupancies matched, max abs error {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    main()
