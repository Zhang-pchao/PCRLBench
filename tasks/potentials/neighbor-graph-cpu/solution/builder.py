def build(pos, box, cutoff, rows, capacity):
    offsets, slots = [0], []
    total = 0
    for i, row in enumerate(rows):
        for col, (j, *shift) in enumerate(row):
            if j < 0 or (j == i and not any(shift)):
                continue
            d = [pos[j][k] + shift[k] * box[k] - pos[i][k] for k in range(3)]
            if sum(x * x for x in d) < cutoff * cutoff:
                if total < capacity:
                    slots.append(i * len(row) + col)
                total += 1
        offsets.append(total)
    return offsets, slots
