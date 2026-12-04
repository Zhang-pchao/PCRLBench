import sys
import numpy as np
from graph import Graph, kernel

g = Graph(
    np.array([[0.0, 0, 0], [0.5, 0, 0]]),
    np.ones(3) * 3,
    np.array([[0, 1], [0, -1]], dtype="i"),
    np.zeros((2, 2, 3), dtype="i"),
    1.0,
    2,
)
g.build(kernel(sys.argv[1]))
assert g.offsets.get().tolist() == [0, 1, 2] and g.output[:2].get().tolist() == [1, 2]
print("Practice graph passed.")
