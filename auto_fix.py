"""Find problem rooms, redraw them with edit.py, keep a change only if the plan improves.
python auto_fix.py outputs/design_4.json
python auto_fix.py outputs/design_4.json --weights runs/detect/train/weights/best.pt
"""
import argparse, json, os, shutil, subprocess, sys
from shapely.geometry import Polygon
from shapely.ops import unary_union
import check

HERE = os.path.dirname(os.path.abspath(__file__))

def analyse(path):
    """Returns (penalty, problem room numbers, readable report). Lower penalty is better."""
    d = json.load(open(path)); s = d["scale"]
    polys = [Polygon(r).buffer(0) for _, r in d["rooms"]]
    issues = check.find_issues(d)
    closed = unary_union(polys).buffer(5, join_style=2).buffer(-5, join_style=2)   # ignore wall gaps
    free = Polygon(d["outline"]).difference(closed)
    holes = [g for g in getattr(free, "geoms", [free]) if g.area / s**2 > 1.5]
    over = sum(a.intersection(b).area for i, a in enumerate(polys) for b in polys[i+1:]) / s**2
    unused = sum(g.area for g in holes) / s**2
    others = [x for x in issues if x["issue"] != "overlap"]
    bad = [x["room"] for x in issues]
    for h in holes:   # the two rooms with the longest edge next to each hole
        near = sorted(range(len(polys)), key=lambda i: -polys[i].intersection(h.buffer(0.4 * s)).area)
        bad += [i + 1 for i in near[:2]]
    report = {"overlap_m2": round(over, 1), "unused_m2": round(unused, 1),
              "other_issues": [f"room {x['room']} {x['issue']}" for x in others]}
    return 3 * over + unused + 3 * len(others), list(dict.fromkeys(bad)), report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("file"); p.add_argument("--weights"); p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--model", default="/floorplan/best.pt"); p.add_argument("--n", type=int, default=32)
    a = p.parse_args()
    base = a.file[:-5]; current = base + "_fixed.json"; trial = base + "_trial"
    shutil.copy(a.file, current)
    hints = []
    if a.weights:
        hints = [x["room"] for x in check.predict(current, a.weights) if x["confidence"] >= 0.5]
    print("before:", analyse(current)[2])
    for n in range(a.rounds):
        score, bad, _ = analyse(current)
        if score == 0: break
        bad = list(dict.fromkeys(bad + hints))
        groups = [[r] for r in bad] + [[x, y] for i, x in enumerate(bad) for y in bad[i+1:]]
        best = None
        for g in groups[:12]:
            cmd = [sys.executable, os.path.join(HERE, "edit.py"), current, "--redo", ",".join(map(str, g)),
                   "--out", trial, "--model", a.model, "--n", str(a.n)]
            if subprocess.run(cmd, capture_output=True).returncode: continue
            new = analyse(trial + ".json")[0]
            if new < score - 0.2 and (best is None or new < best[0]):
                best = (new, g)
                shutil.copy(trial + ".json", base + "_best.json"); shutil.copy(trial + ".png", base + "_fixed.png")
        if not best: break
        shutil.move(base + "_best.json", current); hints = []
        print(f"round {n+1}: redrew rooms {best[1]}, penalty {score:.1f} -> {best[0]:.1f}")
    print("after:", analyse(current)[2])
    print("result:", current)
    for f in (trial + ".json", trial + ".png"):
        if os.path.exists(f): os.remove(f)

if __name__ == "__main__":
    main()