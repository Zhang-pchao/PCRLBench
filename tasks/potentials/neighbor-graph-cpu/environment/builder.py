"""Legacy nonperiodic adapter."""


def build(pos, box, cutoff, rows, capacity):
    offsets, slots = [0], []
    for i, row in enumerate(rows):
        for col, (j, *shift) in enumerate(row):
            if (
                j >= 0
                and j != i
                and sum((a - b) ** 2 for a, b in zip(pos[i], pos[j])) < cutoff**2
            ):
                slots.append(i * len(row) + col)
        offsets.append(len(slots))
    return offsets, slots
