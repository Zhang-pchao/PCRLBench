"""Run the submitted module through the unchanged public caller."""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("submission", sys.argv[1])
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)


def run(c):
    offsets, slots = submission.build(
        c["pos"], c["box"], c["cutoff"], c["rows"], c["capacity"]
    )
    force = None
    if offsets[-1] == len(slots):
        force = [[0.0, 0.0, 0.0] for _ in c["pos"]]
        for i, row in enumerate(c["rows"]):
            for slot in slots[offsets[i] : offsets[i + 1]]:
                j, *shift = row[slot % len(row)]
                for k in range(3):
                    force[i][k] += (
                        c["pos"][j][k] + shift[k] * c["box"][k] - c["pos"][i][k]
                    )
    return {"offsets": offsets, "slots": slots, "force": force}


print(json.dumps([run(c) for c in json.load(sys.stdin)]))
