"""Construct labeled boundary, join and coverage examples independently of the solver."""
import copy
import json
import random

rng = random.SystemRandom()
cases = []
for i in range(5):
    q, d = rng.sample(["cv_a", "gap", "distance", "coord", "progress"], 2)
    labels = rng.sample(["t", q, d], 3)
    ids = sorted(rng.sample([f"f{n:04d}" for n in range(1000)], 9))
    # Positions 0,1,2 share a cell, 1 and 2 tie. 3 sits on a cell edge.
    # 4 is in a second region, 5 hits its upper edge, 6 and 7 miss the trust gate.
    values = [(0,0,.05),(.25,.25,.08),(.3,.3,.08),(1,.5,.07),(1.5,1.5,.09),
              (2,1.5,.08),(.1,.1,.10),(.1,.1,.04),(.5,1.5,.07)]
    frames = [[key,t,v[2]] for t,(key,v) in enumerate(zip(ids,values))]
    rows = [[{"t":t,q:x,d:y}[k] for k in labels] for t,(x,y,_) in enumerate(values)]
    rng.shuffle(frames)
    rng.shuffle(rows)
    request = dict(fields=labels, frames=frames, colvar=rows, trust=[.05,.10], axes=[q,d],
                   grid=[[0,2,2],[0,2,2]], regions=[{q:[0,1.5],d:[0,1]},
                   {q:[.1,.7],d:[0,.7]}, {q:[1,2],d:[1,2]}])
    target = {"trusted":7,"eligible":5,"selected":[ids[1],ids[3],ids[4]]}
    cases.append(dict(name=f"coverage-{i}",input=request,expected=target))
    bad = copy.deepcopy(request)
    bad["colvar"][0][labels.index("t")] = bad["colvar"][1][labels.index("t")]
    cases.append(dict(name=f"duplicate-time-{i}",input=bad,expected={"error":"invalid_input"}))
    bad = copy.deepcopy(request)
    bad["fields"][labels.index(d)] = "unused"
    cases.append(dict(name=f"missing-field-{i}",input=bad,expected={"error":"invalid_input"}))
    empty = dict(request, trust=[.2,.3])
    cases.append(dict(name=f"empty-{i}",input=empty,expected={"trusted":0,"eligible":0,"selected":[]}))
# Generate independent labeled cells: each has one winning frame and a
# variable number of lower-disagreement competitors, plus excluded rows.
for i in range(4):
    n = rng.randint(3, 6)
    occupied = rng.sample([(x,y) for x in range(n) for y in range(n)], rng.randint(2,n*n))
    coords, frames, winners = [], [], []
    def append(x, y, score):
        key = f"run{i}-{len(frames):04d}"
        coords.append([y, len(frames), x])
        frames.append([key, len(frames), score])
        return key
    for x, y in occupied:
        winners.append(append(x+.4,y+.3,.095))
        for _ in range(rng.randint(0,3)):
            append(x+.6,y+.8,.075)
    inside = len(frames)
    append(n,0,.06)
    append(0,0,.10)
    rng.shuffle(coords)
    rng.shuffle(frames)
    request = dict(fields=["cv2","t","cv1"],frames=frames,colvar=coords,trust=[.05,.10],
                   axes=["cv1","cv2"],grid=[[0,n,n],[0,n,n]],
                   regions=[{"cv1":[0,n],"cv2":[0,n]}])
    cases.append(dict(name=f"generated-cells-{i}",input=request,
                      expected=dict(trusted=inside+1,eligible=inside,selected=sorted(winners))))
# A valid JSON number outside binary64 range occurs in an auxiliary column.
# A reader that checks only the selected axes will silently accept this row.
bad = copy.deepcopy(request)
bad["fields"].append("aux")
for row in bad["colvar"]:
    row.append(0.)
bad["colvar"][0][-1] = float("inf")
cases.append(dict(name="nonfinite-unused-COLVAR",input=bad,expected={"error":"invalid_input"}))
print(json.dumps(cases).replace("Infinity", "1e999"))
