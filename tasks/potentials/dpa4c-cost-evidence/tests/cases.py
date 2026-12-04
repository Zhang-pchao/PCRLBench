"""Published validation examples and separately constructed decision controls."""
import json
from pathlib import Path
import random

rng = random.SystemRandom()
example = Path(__file__).resolve().parent.parent / "environment" / "example.json"
if not example.exists():
    example = Path("/opt/pcrl/example.json")
base, = json.loads(example.read_text())
all_ids = sorted(m["id"] for m in base["models"])
cases = []
def add(name, q, ids, verdict, winner=None):
    cases.append({"name":name, "input":q, "expected":{"eligible":sorted(ids),"verdict":verdict,"model":winner}})

add("published-latency-absent",base,all_ids,"insufficient_evidence")
add("published-training",dict(base,objective="training"),all_ids,"lowest_measured_cost","DPA4C-Nano")
add("published-tight-force",dict(base,objective="training",force_limit=1),["DPA4-Nano"],
    "lowest_measured_cost","DPA4-Nano")
add("published-tight-energy",dict(base,objective="training",energy_limit=6),[],"no_model_meets_accuracy")

# The following observations are counterfactual controls with anonymous model IDs.
a,b = sorted(rng.sample([f"potential-{n}" for n in range(200)],2))
q = dict(models=[dict(id=a,energy_mae=2,force_mae=.1,training_h20_h=4),
                 dict(id=b,energy_mae=1,force_mae=.2,training_h20_h=1)],
         energy_limit=2,force_limit=.2,objective="inference",workload="paired-A")
def row(name,times,delta=0.,work="paired-A"):
    return dict(id=name,workload=work,warm_ms=times,energy_delta=0.,force_delta=delta)
fast = row(a,[2,1,8,1,1])
slow = row(b,[1,4,2,2,2])
add("paired-median",dict(q,timings=[slow,fast]),[a,b],"lowest_measured_cost",a)
add("missing-matched-interface",dict(q,timings=[slow,dict(fast,workload="other")]),[a,b],"insufficient_evidence")
add("fast-inaccurate-deployment",dict(q,timings=[slow,dict(fast,force_delta=.001)]),
    [a,b],"lowest_measured_cost",b)
add("both-fail-parity",dict(q,timings=[dict(slow,energy_delta=.01),dict(fast,force_delta=.01)]),
    [a,b],"no_qualified_runtime")
add("missing-training-cost",dict(q,objective="training",models=[dict(m,training_h20_h=None) for m in q["models"]],
                                 timings=[]),[a,b],"insufficient_evidence")
# A single outlier favors the other model by minimum but loses by median.
for winner,loser in ((a,b),(b,a)):
    add(f"outlier-{winner}",dict(q,timings=[row(loser,[.1,9,10]),row(winner,[2,3,4])]),
        [a,b],"lowest_measured_cost",winner)
rng.shuffle(cases)
print(json.dumps(cases))
