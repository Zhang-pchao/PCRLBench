"""Build independent oxygen inventories from exact integer pmol balances."""
import json
import random

rng = random.SystemRandom()
cases = []
for i,(change, difference, corrupt, label) in enumerate([
        (200,40,False,"grid_sensitive"), (-200,4,False,"within_two_grid_gate"),
        (0,0,False,"below_resolution"), (5,50,False,"below_resolution"),
        (200,4,True,"invalid_inventory"), (0,50,True,"invalid_inventory"),
        (-200,40,False,"grid_sensitive"), (200,4,False,"within_two_grid_gate")]):
    # Vary absolute uptake and background independently of the ON-OFF signal.
    scale = rng.choice([1, 2, 3]) if abs(change) >= 100 else 1
    change *= scale
    difference *= scale
    source = rng.randint(800,1800)
    seconds = rng.choice([.5,1,2])
    eta = rng.choice([.65,.8,1])
    current = source * 4 * 96485 * 1e-12 / (seconds * eta)
    case = dict(duration_s=seconds,efficiency=eta,min_signal_nmol=.010,
                hold_s=seconds*.30,local_flux_error=rng.choice([.02,.05,.08]))
    for grid,delta in (("fine",change),("coarse",change+difference)):
        off = rng.randint(240,440)
        on = off+delta
        case[grid] = {
            "off":{"current_A":0,"gas_change_nmol":off/1000,"liquid_change_nmol":-off/1000},
            "on":{"current_A":current,"gas_change_nmol":on/1000,
                  "liquid_change_nmol":(source-on)/1000}}
    if corrupt:
        case[rng.choice(["fine","coarse"])]["off"]["liquid_change_nmol"] += .02
    schedules = [[(0,1),(.4,1),(1,0)], [(0,1),(.5,0),(.9,0),(1,0)],
                 [(0,1),(.3,0),(.4,1),(.8,0),(1,0)]]
    index = (i + len(cases)//3) % len(schedules)
    case["contact"] = [[t*seconds,r*1e-4] for t,r in schedules[index]]
    expected = dict(fine_pmol=change,transfer=label,local="fail" if case["local_flux_error"] > .05 else "pass",
                    event="observed" if index==1 else "censored")
    cases.append(dict(name=f"paired-budget-{i}",input=case,expected=expected))
# Challenge each arm in isolation, including both current-carrying arms.
from copy import deepcopy
for grid in ("coarse","fine"):
    for state in ("on","off"):
        altered = deepcopy(cases[0])
        altered["name"] = f"broken-balance-{grid}-{state}"
        altered["input"][grid][state]["liquid_change_nmol"] += .02
        altered["expected"]["transfer"] = "invalid_inventory"
        cases.append(altered)
print(json.dumps(cases))
