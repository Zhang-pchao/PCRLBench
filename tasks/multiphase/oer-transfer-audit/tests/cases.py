"""Build independent oxygen inventories from exact integer pmol balances."""
from copy import deepcopy
import json
import random

rng = random.SystemRandom()
cases = []
# Each tuple: (fine_pmol, coarse_minus_fine_pmol, corrupt_delta_nmol, expected_transfer)
# Includes negative coarse-fine diffs, boundary |coarse-fine|/|fine| vs /|coarse|,
# exact min_signal boundary (10 pmol), and exact 5% boundary (10/200 = 0.05).
specs = [
    (200, 40, 0.0, "grid_sensitive"),
    (-200, -40, 0.0, "grid_sensitive"),
    (200, -12, 0.0, "grid_sensitive"),       # |diff|/|fine|=6%>5%, while |diff|/|coarse|=6.38%
    (200, 11, 0.0, "grid_sensitive"),        # |diff|/|fine|=5.5%>5%, while |diff|/|coarse|=5.21%
    (200, 10.5, 0.0, "grid_sensitive"),      # |diff|/|fine|=5.25%>5%, while |diff|/|coarse|=4.988%<=5%!
    (200, -9.8, 0.0, "within_two_grid_gate"),# |diff|/|fine|=4.9%<=5%, while |diff|/|coarse|=5.15%>5%!
    (-200, 4, 0.0, "within_two_grid_gate"),
    (200, 9.6, 0.0, "within_two_grid_gate"), # tight below 5% (4.8%)
    (0, 0, 0.0, "below_resolution"),
    (10, 50, 0.0, "below_resolution"),       # exact min_signal_nmol=0.010 boundary -> below_resolution
    (-5, 50, 0.0, "below_resolution"),
    (200, 4, 0.002, "invalid_inventory"),    # tight violation (2x tol, rejects 15x loose tol)
    (200, 4, -0.002, "invalid_inventory"),   # negative deficit (catches missing abs())
    (0, 50, -0.002, "invalid_inventory"),    # invalid_inventory takes precedence over below_resolution
]
# Discriminating contact schedules (times are dyadic fractions of seconds; hold_s = 0.25 * seconds):
# 0: single zero at end -> censored
# 1: 2 consecutive zeros spanning 0.375 >= 0.25 -> observed (catches count>=3 bug!)
# 2: 4 consecutive zeros spanning 0.1875 < 0.25 -> censored (catches count>=3 bug!)
# 3: two separated multi-point zero runs each spanning 0.1875 (sum 0.375 >= 0.25) -> censored (catches non-resetting sum!)
# 4: exact hold_s boundary span 0.25 == 0.25 -> observed
schedules = [
    ([(0.0, 1), (0.5, 1), (1.0, 0)], "censored"),
    ([(0.0, 1), (0.375, 0), (0.75, 0)], "observed"),
    ([(0.0, 1), (0.5, 0), (0.5625, 0), (0.625, 0), (0.6875, 0)], "censored"),
    ([(0.0, 1), (0.125, 0), (0.3125, 0), (0.5, 1), (0.625, 0), (0.8125, 0)], "censored"),
    ([(0.0, 1), (0.5, 0), (0.75, 0)], "observed"),
]

for i, (change, difference, corrupt, label) in enumerate(specs):
    scale = rng.choice([1, 2]) if abs(change) >= 200 and difference == int(difference) else 1
    change_v = change * scale
    diff_v = difference * scale
    source = rng.randint(800, 1800)
    seconds = rng.choice([0.5, 1.0, 2.0])
    eta = rng.choice([0.65, 0.8, 1.0])
    current = source * 4 * 96485 * 1e-12 / (seconds * eta)
    # Add small valid residual (within 0.0005 < 0.001 nmol) on non-corrupt cases to test boundary cleanly.
    jitter = rng.choice([-0.0004, 0.0, 0.0004]) if corrupt == 0.0 else 0.0
    case = dict(
        duration_s=seconds,
        efficiency=eta,
        min_signal_nmol=0.010,
        hold_s=seconds * 0.25,
        local_flux_error=rng.choice([0.02, 0.05, 0.08]),
    )
    for grid, delta in (("fine", change_v), ("coarse", change_v + diff_v)):
        off = 0 if (change == 10 and grid == "fine") else rng.randint(240, 440)
        on = off + delta
        case[grid] = {
            "off": {
                "current_A": 0,
                "gas_change_nmol": off / 1000,
                "liquid_change_nmol": -off / 1000 + jitter,
            },
            "on": {
                "current_A": current,
                "gas_change_nmol": on / 1000,
                "liquid_change_nmol": (source - on) / 1000 - jitter,
            },
        }
    if corrupt != 0.0:
        case[rng.choice(["fine", "coarse"])][rng.choice(["on", "off"])]["liquid_change_nmol"] += corrupt
    sched, event_label = schedules[i % len(schedules)]
    case["contact"] = [[t * seconds, r * 1e-4] for t, r in sched]
    expected = dict(
        fine_pmol=round(change_v),
        transfer=label,
        local="fail" if case["local_flux_error"] > 0.05 else "pass",
        event=event_label,
    )
    cases.append(dict(name=f"paired-budget-{i}", input=case, expected=expected))

# Challenge every arm individually with BOTH positive surplus and negative deficit.
for grid in ("coarse", "fine"):
    for state in ("on", "off"):
        for sign_name, delta_nmol in (("pos", 0.002), ("neg", -0.002)):
            altered = deepcopy(cases[0])
            altered["name"] = f"broken-balance-{grid}-{state}-{sign_name}"
            altered["input"][grid][state]["liquid_change_nmol"] += delta_nmol
            altered["expected"]["transfer"] = "invalid_inventory"
            cases.append(altered)

print(json.dumps(cases))
