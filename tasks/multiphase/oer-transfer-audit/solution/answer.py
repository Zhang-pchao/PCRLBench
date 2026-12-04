import json
import sys


def audit(c):
    valid = True
    response = {}
    for grid in ("coarse", "fine"):
        arms = c[grid]
        for a in arms.values():
            source = c["efficiency"] * a["current_A"] * c["duration_s"] * 1e9 / (4 * 96485)
            residual = a["gas_change_nmol"] + a["liquid_change_nmol"] - source
            valid = valid and abs(residual) <= .001
        response[grid] = arms["on"]["gas_change_nmol"] - arms["off"]["gas_change_nmol"]
    fine = response["fine"]
    if not valid:
        transfer = "invalid_inventory"
    elif abs(fine) <= c["min_signal_nmol"]:
        transfer = "below_resolution"
    elif abs(response["coarse"] - fine) / abs(fine) > .05:
        transfer = "grid_sensitive"
    else:
        transfer = "within_two_grid_gate"
    start = None
    observed = False
    for time, radius in c["contact"]:
        if radius > 0:
            start = None
        else:
            if start is None:
                start = time
            observed = observed or time - start >= c["hold_s"]
    return {"fine_pmol":round(fine * 1000), "transfer":transfer,
            "local":"pass" if c["local_flux_error"] <= .05 else "fail",
            "event":"observed" if observed else "censored"}


print(json.dumps([audit(c) for c in json.load(sys.stdin)]))
