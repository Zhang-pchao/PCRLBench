"""Run a submitted kernel on a batch. The parent measures elapsed time."""

import importlib.util
import sys

import numpy as np


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("pcrl_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.coordination


def main():
    import io

    kernel = load_kernel(sys.argv[1])
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as batch:
        frames = zip(batch["centers"], batch["probes"], batch["box"], batch["kappa"])
        output = []
        for centers, probes, box, kappa in frames:
            result = np.asarray(kernel(centers, probes, box, float(kappa)))
            if result.shape != (len(centers),) or result.dtype.kind != "f":
                raise ValueError("expected a floating vector of shape (number of centers,)")
            output.append(result.astype(np.float64))
    stream = io.BytesIO()
    np.save(stream, np.stack(output), allow_pickle=False)
    sys.stdout.buffer.write(stream.getvalue())


if __name__ == "__main__":
    main()
