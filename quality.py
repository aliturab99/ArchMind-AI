"""Hard quality gate: only layouts that pass these checks count as good.
python quality.py --bedroom 3 --bathroom 2 --width 12 --depth 14     (shows why layouts fail)
"""
import argparse, collections, time
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
import floorplan as fp
from clean import clean

# type: (min m², max m², max share of plot, min width m). Edit these to suit your market.
RULES = {"living": (12, 60, 0.45, 2.7), "kitchen": (5, 16, 0.14, 1.8), "bedroom": (9, 25, 0.20, 2.7),
         "bathroom": (2.8, 8, 0.07, 1.4), "balcony": (2.5, 10, 0.08, 1.0), "storage": (2, 8, 0.07, 1.0)}

def problems(d):
    s = d["scale"]; rooms = [(fp.ROOMS[t], Polygon(r).buffer(0)) for t, r in d["rooms"]]
    total = Polygon(d["outline"]).area / s**2
    def joined(p, names):   # shares at least 1 m of wall with one of these room types
        return any(n in names and q is not p and p.boundary.intersection(q.buffer(0.1 * s)).length >= s for n, q in rooms)
    bad = []
    for name, p in rooms:
        lo, hi, share, width = RULES.get(name, (0, 1e9, 1, 0))
        area = p.area / s**2
        x0, y0, x1, y1 = p.bounds
        short, long = sorted([(x1 - x0) / s, (y1 - y0) / s])
        if area < lo: bad.append(f"{name} too small")
        if area > max(hi, share * total): bad.append(f"{name} too big")
        if short < width - 0.1: bad.append(f"{name} too narrow")
        if name != "living":
            if long / max(short, 0.1) > (3.5 if name == "balcony" else 2.5): bad.append(f"{name} too stretched")
            if p.area / ((x1 - x0) * (y1 - y0)) < 0.75: bad.append(f"{name} has an awkward shape")
        need = {"bedroom": ["living"], "kitchen": ["living"], "bathroom": ["living", "bedroom"],
                "balcony": ["living", "bedroom"], "storage": ["living", "kitchen"]}.get(name)
        if need and any(n == "living" for n, _ in rooms) and not joined(p, need): bad.append(f"{name} has no access")
    unused = 1 - unary_union([p for _, p in rooms]).area / s**2 / total
    if unused > 0.05: bad.append("empty space")
    return bad

def _rooms(d):
    return [Polygon(r).buffer(0) for _, r in d["rooms"]]

def _apply(d, living, take, grow=None):
    """New layout: `living` gets area `take` (or room `grow` does), every other room loses it."""
    target = living if grow is None else grow
    rooms = []
    for i, ((t, _), p) in enumerate(zip(d["rooms"], _rooms(d))):
        g = p.union(take) if i == target else p.difference(take)
        g = max(getattr(g, "geoms", [g]), key=lambda x: x.area)
        if g.geom_type != "Polygon" or g.is_empty or g.interiors: return None
        rooms.append([t, [[round(x, 2), round(y, 2)] for x, y in g.simplify(0.01).exterior.coords][:-1]])
    return {**d, "rooms": rooms}

def _fixes(d, bad):
    """Possible repairs, each a changed copy of the layout."""
    s = d["scale"]; polys = _rooms(d); shell = Polygon(d["outline"])
    living = next((i for i, (t, _) in enumerate(d["rooms"]) if fp.ROOMS[t] == "living"), None)
    if living is None: return
    total = shell.area / s**2
    for i, ((t, _), p) in enumerate(zip(d["rooms"], polys)):
        name = fp.ROOMS[t]; x0, y0, x1, y1 = p.bounds
        if f"{name} has no access" in bad:               # 1.1 m passage from the room to the living room
            w = 1.1 * s
            for f in (0, 0.5, 1):
                ax, ay = x0 + f * max(x1 - x0 - w, 0), y0 + f * max(y1 - y0 - w, 0)
                for side in ("left", "right", "up", "down"):
                    for n in range(1, 25):
                        L = n * 0.25 * s
                        strip = {"left": box(x0 - L, ay, x0, ay + w), "right": box(x1, ay, x1 + L, ay + w),
                                 "up": box(ax, y0 - L, ax + w, y0), "down": box(ax, y1, ax + w, y1 + L)}[side]
                        if not shell.buffer(1).contains(strip): break
                        if strip.intersection(polys[living]).area > 0.05 * s * s:
                            yield _apply(d, living, strip.difference(p)); break
        if f"{name} too big" in bad and name in ("bathroom", "balcony"):   # hand the excess to the living room
            lo, hi, share, _ = RULES[name]
            keep = min(max(hi, share * total) * 0.95 / (p.area / s**2), 1)
            cx, cy = x0 + keep * (x1 - x0), y0 + keep * (y1 - y0)
            dx, dy = x1 - keep * (x1 - x0), y1 - keep * (y1 - y0)
            for cut in (box(cx, y0, x1, y1), box(x0, y0, dx, y1), box(x0, cy, x1, y1), box(x0, y0, x1, dy)):
                if cut.distance(polys[living]) < 0.1 * s: yield _apply(d, living, cut.intersection(p))
    if "empty space" in bad:
        free = shell.difference(unary_union(polys))
        for hole in getattr(free, "geoms", [free]):
            if hole.area / s**2 < 0.5: continue
            for i, p in enumerate(polys):
                if p.distance(hole) < 1: yield _apply(d, living, hole, grow=i)

def repair(d, rounds=6):
    """Keep applying the repair that removes the most problems."""
    bad = problems(d)
    for _ in range(rounds):
        if not bad: break
        options = [(problems(x), x) for x in _fixes(d, bad) if x]
        if not options: break
        new_bad, new = min(options, key=lambda o: len(o[0]))
        if len(new_bad) >= len(bad): break
        d, bad = new, new_bad
    return d, bad

def candidates(model, e, types, s, dev, seconds=120, enough=8, temperature=0.65):
    """Yields (cleaned layout, problems) until `enough` pass or time runs out."""
    start, passed = time.time(), 0
    while passed < enough and time.time() - start < seconds:
        for rooms in fp.generate(model, e, types, 4, temperature, dev):
            try: d = clean({"outline": e["outline"], "door": e["door"], "scale": s, "rooms": rooms})
            except ValueError: continue
            d, bad = repair(d)
            passed += not bad
            yield d, bad

if __name__ == "__main__":
    from planner import load_model
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=float, default=12); p.add_argument("--depth", type=float, default=14)
    for n in ("living", "kitchen", "bedroom", "bathroom", "balcony"): p.add_argument(f"--{n}", type=int, default=1)
    p.add_argument("--model", default="/floorplan/best.pt"); p.add_argument("--seconds", type=int, default=120)
    a = p.parse_args()
    m, dev = load_model(a.model); s = 255 / max(a.width, a.depth); w, h = round(a.width * s), round(a.depth * s)
    e = {"id": 0, "door": (round(0.3 * w), h), "outline": [(0, 0), (w, 0), (w, h), (0, h)], "rooms": []}
    types = [i for i, n in enumerate(fp.ROOMS) for _ in range(getattr(a, n, 0))]
    why, total, good = collections.Counter(), 0, 0
    for _, bad in candidates(m, e, types, s, dev, a.seconds, enough=10**6):
        total += 1; good += not bad; why.update(set(bad))
    print(f"{good} of {total} passed"); print(*why.most_common(8), sep="\n")
