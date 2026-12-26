"""Check floor plan JSON, and build/use a YOLO issue detector.
python check.py report design_1.json          exact geometry check -> design_1_fixes.json
python check.py gen     --count 1500          make unfiltered plans in gen/ to learn from
python check.py dataset gen                   images + YOLO labels in yolo/
python check.py predict design_1.json --weights runs/detect/train/weights/best.pt
"""
import argparse, glob, json, os, pickle, random
from shapely.geometry import Polygon
from shapely.ops import unary_union
import floorplan as fp

ISSUES = ["overlap", "too_small", "cut_off", "narrow"]
MIN_AREA = {"living": 12, "kitchen": 5, "bedroom": 9, "bathroom": 2.8, "balcony": 2}   # m²

def find_issues(d):
    s = d["scale"]
    rooms = [(fp.ROOMS[t], Polygon(r).buffer(0)) for t, r in d["rooms"]]
    living = unary_union([p for n, p in rooms if n == "living"])
    out = []
    for i, (name, p) in enumerate(rooms):
        def add(issue, detail):
            out.append({"room": i + 1, "type": name, "issue": issue, "detail": detail})
        for j, (other, q) in enumerate(rooms):
            a = p.intersection(q).area / s**2
            if i != j and a > 0.2: add("overlap", f"{a:.1f} m² with room {j + 1} ({other})")
        area = p.area / s**2
        if area < MIN_AREA.get(name, 0): add("too_small", f"{area:.1f} m², minimum {MIN_AREA[name]}")
        if name in ("bedroom", "kitchen") and not living.is_empty and p.distance(living) > 0.4 * s:
            add("cut_off", "does not touch the living room")
        x0, y0, x1, y1 = p.bounds
        side = min(x1 - x0, y1 - y0) / s
        if side < 1.2: add("narrow", f"only {side:.1f} m wide")
    return out

def render(d, path):   # fixed 640 px canvas, so YOLO boxes are easy to compute
    from PIL import Image, ImageDraw
    colors = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd"]
    im = Image.new("RGB", (640, 640), "white"); g = ImageDraw.Draw(im, "RGBA")
    px = lambda pts: [(20 + x * 600 / 255, 20 + y * 600 / 255) for x, y in pts]
    for t, r in d["rooms"]:
        g.polygon(px(r), fill=colors[t] + "b0"); g.line(px(r + r[:1]), fill="black", width=3)
    g.line(px(d["outline"] + d["outline"][:1]), fill="black", width=6)
    x, y = px([d["door"]])[0]; g.rectangle([x - 8, y - 8, x + 8, y + 8], fill="red")
    im.save(path)

def gen(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = fp.LayoutGPT().to(dev).eval()
    m.load_state_dict(torch.load(a.model, map_location=dev)["model"])
    plans = pickle.load(open("plans.pkl", "rb"))["val"]
    os.makedirs("gen", exist_ok=True)
    for k in range(a.count):
        e = random.choice(plans)
        for rooms in fp.generate(m, e, [t for t, _ in e["rooms"]], 1, 1.0, dev):
            s = 255 / 12   # ResPlan encoding drops real size; assume the longest side is 12 m
            json.dump({"outline": e["outline"], "door": e["door"], "scale": s, "rooms": rooms},
                      open(f"gen/{k}.json", "w"))

def dataset(folder):
    files = glob.glob(f"{folder}/*.json"); random.shuffle(files)
    for k, f in enumerate(files):
        d = json.load(open(f)); part = "val" if k % 10 == 0 else "train"
        for sub in ("images", "labels"): os.makedirs(f"yolo/{sub}/{part}", exist_ok=True)
        render(d, f"yolo/images/{part}/{k}.png")
        lines = set()
        for x in find_issues(d):
            xs, ys = zip(*d["rooms"][x["room"] - 1][1])
            box = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
            cx, cy, w, h = [v * 600 / 255 for v in box]
            lines.add(f"{ISSUES.index(x['issue'])} {(cx+20)/640:.5f} {(cy+20)/640:.5f} {w/640:.5f} {h/640:.5f}")
        open(f"yolo/labels/{part}/{k}.txt", "w").write("\n".join(sorted(lines)))
    open("yolo/data.yaml", "w").write(
        f"path: {os.path.abspath('yolo')}\ntrain: images/train\nval: images/val\nnames: {ISSUES}\n")
    print(len(files), "images written to yolo/")

def predict(path, weights):
    from ultralytics import YOLO
    d = json.load(open(path)); render(d, "check.png")
    found = []
    for b in YOLO(weights)("check.png", verbose=False)[0].boxes:
        cx, cy, w, h = b.xywh[0].tolist()
        hit = Polygon([(cx-w/2, cy-h/2), (cx+w/2, cy-h/2), (cx+w/2, cy+h/2), (cx-w/2, cy+h/2)])
        def iou(i):
            q = Polygon([(20 + x * 600 / 255, 20 + y * 600 / 255) for x, y in d["rooms"][i][1]]).envelope
            return hit.intersection(q).area / hit.union(q).area
        i = max(range(len(d["rooms"])), key=iou)
        found.append({"room": i + 1, "type": fp.ROOMS[d["rooms"][i][0]],
                      "issue": ISSUES[int(b.cls)], "confidence": round(float(b.conf), 2)})
    return found

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["report", "gen", "dataset", "predict"]); p.add_argument("path", nargs="?")
    p.add_argument("--count", type=int, default=1500); p.add_argument("--model", default="/floorplan/best.pt")
    p.add_argument("--weights", default="runs/detect/train/weights/best.pt")
    a = p.parse_args()
    if a.cmd == "gen": gen(a)
    elif a.cmd == "dataset": dataset(a.path)
    else:
        issues = find_issues(json.load(open(a.path))) if a.cmd == "report" else predict(a.path, a.weights)
        res = {"file": a.path, "needs_fix": bool(issues), "issues": issues}
        json.dump(res, open(a.path.replace(".json", "_fixes.json"), "w"), indent=2)
        print(json.dumps(res, indent=2))
