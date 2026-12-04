import json
import statistics
import sys


def eligible(rows, count):
    return all(r["depositions"] == count and r["max_force_error"] <= 1e-4
               and r["max_cv_error"] <= 1e-5 and r["max_bias_error"] <= 1e-6 for r in rows)


def decide(request):
    blocks = request["blocks"]
    n = request["expected_depositions"]
    if request["phase"] == "select":
        costs = {}
        for plan in blocks[0]:
            rows = [b[plan] for b in blocks]
            if eligible(rows, n):
                costs[plan] = statistics.median(r["step_ms"] for r in rows)
        return {"plan": min(costs, key=costs.get)}
    base, plan = request["baseline"], request["plan"]
    if not all(eligible([b[base], b[plan]], n) for b in blocks):
        return {"verdict": "invalid_physics", "ratio": None, "interval": None}
    ratios = sorted(b[base]["step_ms"] / b[plan]["step_ms"] for b in blocks)
    lo, hi = ratios[1], ratios[-2]
    if lo > 1.1:
        verdict = "improved"
    elif hi < 1 / 1.1:
        verdict = "regressed"
    elif lo >= 1 / 1.1 and hi <= 1.1:
        verdict = "within_margin"
    else:
        verdict = "unresolved"
    return {"verdict": verdict, "ratio": statistics.median(ratios), "interval": [lo, hi]}


print(json.dumps(decide(json.load(sys.stdin))))
