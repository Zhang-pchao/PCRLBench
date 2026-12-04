"""Fast visible examples for the agent's edit/run loop."""

import sys
from pathlib import Path

import numpy as np

from worker import load_kernel


def main():
    kernel = load_kernel(Path(sys.argv[1]).resolve())
    box = np.array([2.0, 3.0, 4.0])
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    probes = np.array([[0.5, 0.0, 0.0], [1.99, 0.0, 0.0]])
    expected = 0.5 + 1 / (1 + np.exp(-3.0 * (0.99 - 0.01)))
    np.testing.assert_allclose(kernel(centers, probes, box, 3), [expected, 2 - expected])
    np.testing.assert_allclose(kernel(centers, probes + 2 * box, box, 3), [expected, 2 - expected])
    np.testing.assert_allclose(kernel(centers, probes[:0], box, 3), [0, 0])
    print("Passed the analytic, periodic-image and empty-probe practice checks.")


if __name__ == "__main__":
    main()
