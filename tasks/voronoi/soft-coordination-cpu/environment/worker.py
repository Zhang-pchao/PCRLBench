"""Run a submitted kernel on a batch. The parent owns the wall clock."""

import importlib.util
import io
import struct
import sys

import numpy as np


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("pcrl_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.coordination


def _read_exact(stream, n):
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("unexpected EOF on worker pipe")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _run_batch(kernel, payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as batch:
        frames = zip(batch["centers"], batch["probes"], batch["box"], batch["kappa"])
        output = []
        for centers, probes, box, kappa in frames:
            result = np.asarray(kernel(centers, probes, box, float(kappa)))
            if result.shape != (len(centers),) or result.dtype.kind not in ("f", "i", "u"):
                raise ValueError("expected a real numeric vector of shape (number of centers,)")
            output.append(result.astype(np.float64))
    stream = io.BytesIO()
    np.save(stream, np.stack(output), allow_pickle=False)
    return stream.getvalue()


def main():
    args = sys.argv[1:]
    framed = False
    if args and args[0] == "--ready":
        framed = True
        args = args[1:]
    kernel = load_kernel(args[0])
    if not framed:
        sys.stdout.buffer.write(_run_batch(kernel, sys.stdin.buffer.read()))
        return
    # Warm up interpreter and NumPy lazy paths before signaling readiness.
    dummy_c = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    dummy_p = np.array([[0.5, 0.0, 0.0]], dtype=np.float64)
    dummy_b = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    kernel(dummy_c, dummy_p, dummy_b, 1.0)
    sys.stdout.buffer.write(b"PCRL_READY\n")
    sys.stdout.buffer.flush()
    size = struct.unpack("<Q", _read_exact(sys.stdin.buffer, 8))[0]
    payload = _read_exact(sys.stdin.buffer, size)
    result_bytes = _run_batch(kernel, payload)
    sys.stdout.buffer.write(struct.pack("<Q", len(result_bytes)))
    sys.stdout.buffer.write(result_bytes)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
