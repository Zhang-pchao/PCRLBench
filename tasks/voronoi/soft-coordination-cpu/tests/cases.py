"""Independent reference and parameterized synthetic frames in nanometres."""

import io

import numpy as np


def batch(rng, frames, centers, probes):
    box = rng.uniform(1.7, 4.5, (frames, 3))
    return {
        "centers": rng.uniform(-1, 2, (frames, centers, 3)) * box[:, None, :],
        "probes": rng.uniform(-1, 2, (frames, probes, 3)) * box[:, None, :],
        "box": box,
        "kappa": rng.uniform(0.5, 24, frames),
    }


def encode(data):
    stream = io.BytesIO()
    np.savez(stream, **data)
    return stream.getvalue()


def reference(data):
    # Accumulate squared distances one Cartesian component at a time.
    # Modulo and logaddexp normalization are independent of the starter.
    lengths = data["box"][:, None, None, :]
    sq = 0.0
    for axis in range(3):
        axis_lengths = lengths[..., axis]
        d = data["probes"][:, :, None, axis] - data["centers"][:, None, :, axis]
        d = (d + axis_lengths / 2) % axis_lengths - axis_lengths / 2
        sq = sq + d * d
    logits = -data["kappa"][:, None, None] * np.sqrt(sq)
    logits -= logits.max(axis=-1, keepdims=True)
    log_z = np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    return np.exp(logits - log_z).sum(axis=1)


def physics_cases(rng):
    ordinary = batch(rng, 4, 7, 13)
    yield "general", ordinary
    image = dict(ordinary)
    image["probes"] = ordinary["probes"] + ordinary["box"][:, None, :] * [17, -23, 41]
    yield "periodic_images", image
    permuted = dict(ordinary)
    permuted["centers"] = ordinary["centers"][:, ::-1, :]
    permuted["probes"] = ordinary["probes"][:, ::-1, :]
    yield "atom_order", permuted
    # Equidistant non-coincident centers straddling a periodic boundary.
    tie = {
        "box": np.array([[2.1, 2.5, 3.1]]),
        "centers": np.array([[[0.01, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.0, 1.0]]]),
        "probes": np.array([[[2.09, 0.0, 0.0], [0.505, 0.0, 0.0], [1.555, 0.0, 0.0]]]),
        "kappa": np.array([10.0]),
    }
    yield "equidistant_periodic_tie", tie
    extremes = batch(rng, 3, 3, 5)
    extremes["centers"][:, 1] = extremes["centers"][:, 0]
    extremes["kappa"] = np.array([0.0, 7.0, 1e5])
    yield "coincident_and_extreme", extremes
    yield "single_center", batch(rng, 2, 1, 5)
    yield "empty_probes", batch(rng, 2, 3, 0)
    # Multi-chunk probe count exercising blocked accumulation (>16 chunks at block=256).
    yield "large_probes_chunked", batch(rng, 1, 64, 4096)
