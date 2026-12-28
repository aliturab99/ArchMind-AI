"""Requirements JSON -> layouts from your model -> check every requirement -> drawing.


"""
import argparse, itertools, json, os, subprocess, sys
from shapely.geometry import Polygon
import floorplan as fp
from clean import clean, warnings
from planner import load_model
from quality import candidates
from postprocess import build_plot_environment

TYPES = {"living": "living", "kitchen": "kitchen", "bedroom": "bedroom", "bathroom": "bathroom", "bath": "bathroom",
         "balcony": "balcony", "storage": "storage", "store": "storage", "laundry": "storage",
         "garage": "parking", "parking": "parking", "car_parking": "parking",
         "dining": "living", "garden": "garden",
         "drawing_room": "living", "lounge": "living"}
FT = 0.3048
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "floorplan", "best.pt"
)

def read_request(req):
    wanted, notes = [], []
    rooms = list(req["rooms"])
    baths_for = {r.get("attached_to") for r in rooms if r["room_type"] in ("bath", "bathroom")}
    for r in req["rooms"]:          # "attached_bath": true without its own bathroom entry
        if r["room_type"] == "bedroom" and r.get("attached_bath") and r["id"] not in baths_for:
            rooms.append({"id": f"bath_{r['id']}", "room_type": "bath", "count": 1, "attached_to": r["id"]})
    for r in rooms:
        t = TYPES.get(r["room_type"])
        if not t: notes.append(f"{r['id']} ({r['room_type']}) is not a room type the model knows"); continue
        if r["room_type"] == "dining":
            notes.append(f"{r['id']} is represented with a living-area shape; the model has no separate dining-room type")
        for k in range(r.get("count") or 1):
            wanted.append({**r, "id": r["id"] if k == 0 else f"{r['id']}#{k+1}", "type": fp.ROOMS.index(t)})
    if (req.get("floors") or 1) > 1: notes.append("only one floor is generated")
    if req.get("setbacks"): notes.append("setbacks and galleries are not handled")
    wanted.sort(key=lambda r: r["type"])
    return wanted, notes

def links_of(req, wanted):
    """Pairs that need a door or an open side: (from index, to index, kind)."""
    idx = {r["id"]: i for i, r in enumerate(wanted)}; links = {}
    for c in req.get("constraints", []):
        a, b = idx.get(c["room_a"]), idx.get(c.get("room_b"))
        if a is None or b is None: continue
        if c["relation"] == "open_to": links[a] = (b, "open")
        elif c["relation"] == "connected_to": links[a] = (b, "door")
    for i, r in enumerate(wanted):
        j = idx.get(r.get("attached_to"))
        if j is not None and r["type"] == fp.ROOMS.index("bathroom"): links[i] = (j, "door")
    k, l = idx.get("kitchen_1"), idx.get("living_1")
    if req.get("kitchen_style") == "open" and k is not None and l is not None: links[k] = (l, "open")
    return [[a, b, kind] for a, (b, kind) in links.items()]

def check(req, wanted, links, d):
    """Returns (passed, failed) requirement descriptions for one layout."""
    s = d["scale"]; polys = [Polygon(r) for _, r in d["rooms"]]; idx = {r["id"]: i for i, r in enumerate(wanted)}
    shell = Polygon(d["outline"]); x0, y0, x1, y1 = shell.bounds
    passed, failed = [], []
    def test(ok, text): (passed if ok else failed).append(text)
    def touch(a, b): return polys[a].boundary.intersection(polys[b].buffer(0.1 * s)).length >= 0.9 * s
    for i, r in enumerate(wanted):
        area = polys[i].area / s**2 / FT**2
        if r.get("min_area_sqft"): test(area >= r["min_area_sqft"], f"{r['id']} at least {r['min_area_sqft']:.0f} sq ft")
        if r.get("width_ft") and r.get("length_ft"):
            bx = polys[i].bounds; got = sorted([(bx[2]-bx[0]) / s / FT, (bx[3]-bx[1]) / s / FT])
            need = sorted([r["width_ft"], r["length_ft"]])
            test(all(g >= n - 1 for g, n in zip(got, need)), f"{r['id']} {need[0]:.0f} x {need[1]:.0f} ft")
    pairs = {(a, b) for a, b, _ in links}
    pairs |= {(idx[c["room_a"]], idx[c["room_b"]]) for c in req.get("constraints", [])
              if c["relation"] == "adjacent_to" and c["room_a"] in idx and c.get("room_b") in idx}
    for a, b in {tuple(sorted(p)) for p in pairs}:
        test(touch(a, b), f"{wanted[a]['id']} next to {wanted[b]['id']}")
    for c in req.get("constraints", []):
        way, i = c.get("target_direction"), idx.get(c["room_a"])
        if c["relation"] == "located_at" and way and i is not None:
            p = polys[i].centroid
            if req.get("plot_shape") == "irregular":
                local_directions = {
                    "south": {"east": (0, 1), "west": (0, -1), "north": (1, 1), "south": (1, -1)},
                    "north": {"east": (0, -1), "west": (0, 1), "north": (1, -1), "south": (1, 1)},
                    "east": {"north": (0, 1), "south": (0, -1), "west": (1, 1), "east": (1, -1)},
                    "west": {"north": (0, -1), "south": (0, 1), "east": (1, 1), "west": (1, -1)},
                }
                direction = local_directions.get(req.get("entrance_facing"), {}).get(way)
                if direction:
                    axis, sign = direction
                    coordinate = (p.x, p.y)[axis]
                    midpoint = ((x0 + x1) / 2, (y0 + y1) / 2)[axis]
                    test(
                        coordinate > midpoint if sign > 0 else coordinate < midpoint,
                        f"{c['room_a']} on the {way} side",
                    )
                    continue
            ok = {"east": p.x > (x0+x1)/2, "west": p.x < (x0+x1)/2, "north": p.y < (y0+y1)/2, "south": p.y > (y0+y1)/2}
            test(ok.get(way, False), f"{c['room_a']} on the {way} side")
    for w in warnings(d):
        if "cannot be entered" in w:
            i = int(w.split()[1]) - 1; test(False, f"{wanted[i]['id']} reachable from living")
    return passed, failed

def review(image):
    """Computer vision: a vision-language model looks at the drawing."""
    from transformers import pipeline
    vlm = pipeline("image-text-to-text", model="Qwen/Qwen2.5-VL-3B-Instruct", torch_dtype="auto", device_map="auto")
    ask = ("You are reviewing a floor plan. List up to 5 practical problems you can clearly see "
           "(doors, access, room shape, privacy). Name the room numbers. Do not guess measurements.")
    chat = [{"role": "user", "content": [{"type": "image", "url": image}, {"type": "text", "text": ask}]}]
    return vlm(text=chat, max_new_tokens=300, return_full_text=False)[0]["generated_text"]

def generate_plan(req, out_dir="outputs", model_path=None, n=300):
    """req: your requirements dict. Returns image path, plan path and the requirement report."""
    model_path = model_path or os.getenv("FLOORPLAN_MODEL", DEFAULT_MODEL_PATH)
    wanted, notes = read_request(req)
    e, s = build_plot_environment(req)
    m, dev = load_model(model_path)
    types = [r["type"] for r in wanted]; links = links_of(req, wanted)
    groups = [[i for i, t in enumerate(types) if t == k] for k in sorted(set(types))]
    best = None
    for d, faults in candidates(m, e, types, s, dev):
        # decide which generated bedroom/bathroom plays which requested one
        for combo in itertools.islice(itertools.product(*[list(itertools.permutations(g)) for g in groups]), 200):
            order = [i for g in combo for i in g]
            trial = {**d, "rooms": [d["rooms"][i] for i in order]}
            ok, bad = check(req, wanted, links, trial)
            rank = (-len(faults), len(ok) - len(bad), fp.score(trial["rooms"], e["outline"])["score"])
            if best is None or rank > best[0]: best = (rank, trial, ok, bad, faults)
    if not best: raise ValueError("No usable layout was generated. Try again.")
    _, d, ok, bad, faults = best
    d["links"] = {str(i): j for i, j, kind in links if kind == "door"}        # format render.py reads
    d["open"] = [[i, "open"] for i, j, kind in links if kind == "open" and wanted[j]["type"] == 0]
    d["names"] = {str(i): r["id"] for i, r in enumerate(wanted)}
    os.makedirs(out_dir, exist_ok=True)
    plan = os.path.join(out_dir, "plan.json")
    json.dump(d, open(plan, "w"))
    report = {"status": "needs_review" if faults else "passed", "problems": faults,
              "met": ok, "not_met": bad, "ignored": notes}
    json.dump(report, open(os.path.join(out_dir, "report.json"), "w"), indent=2)
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "render.py"), plan], check=True)
    return {"image": os.path.join(out_dir, "plan_arch.png"), "plan": plan, **report}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("request"); p.add_argument("--n", type=int, default=300)
    p.add_argument(
        "--model", default=os.getenv("FLOORPLAN_MODEL", DEFAULT_MODEL_PATH)
    )
    p.add_argument("--review", action="store_true")
    a = p.parse_args()
    result = generate_plan(json.load(open(a.request)), ".", a.model, a.n)
    print(json.dumps(result, indent=2))
    if a.review: print(review(result["image"]))

if __name__ == "__main__":
    main()