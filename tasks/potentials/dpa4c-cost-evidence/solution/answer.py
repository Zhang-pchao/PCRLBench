import json
from statistics import median
import sys


def decide(q):
    models = [
        m
        for m in q["models"]
        if m["energy_mae"] <= q["energy_limit"] and m["force_mae"] <= q["force_limit"]
    ]
    ids = sorted(m["id"] for m in models)

    def result(verdict, model=None):
        return {"eligible": ids, "verdict": verdict, "model": model}

    if not ids:
        return result("no_model_meets_accuracy")
    if q["objective"] == "training":
        costs = {m["id"]: m["training_h20_h"] for m in models}
        if None in costs.values():
            return result("insufficient_evidence")
        return result("lowest_measured_cost", min(costs, key=lambda k: (costs[k], k)))

    rows = {r["id"]: r for r in q["timings"] if r["workload"] == q["workload"]}
    qualified = {}
    for name in ids:
        row = rows.get(name)
        if row is None or not row["warm_ms"]:
            return result("insufficient_evidence")
        if row["energy_delta"] <= 1e-5 and row["force_delta"] <= 1e-4:
            qualified[name] = row["warm_ms"]
    if not qualified:
        return result("no_qualified_runtime")
    winner = min(qualified, key=lambda k: (median(qualified[k]), k))
    if len(qualified) > 1 and len(qualified[winner]) >= 9:
        best_times = qualified[winner]
        for rival, rival_times in qualified.items():
            if rival == winner:
                continue
            ratios = sorted(r / w for r, w in zip(rival_times, best_times, strict=True))
            if ratios[1] <= 1.10:
                return result("unresolved")
    return result("lowest_measured_cost", winner)


print(json.dumps([decide(q) for q in json.load(sys.stdin)]))
