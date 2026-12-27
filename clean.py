"""Repair layout geometry: straight aligned walls, no slivers, slits, overlaps or wall gaps."""
import json, sys
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

def parts(g):
    if g.is_empty: return []
    if hasattr(g, "geoms"): return [p for q in g.geoms for p in parts(q)]
    return [g] if g.geom_type == "Polygon" else []

def snap_map(values, anchors, tol):
    """Merge coordinates closer than tol into one wall line (outline lines win)."""
    lines = sorted(set(anchors))
    for v in sorted(set(values)):
        if all(abs(v - l) > tol for l in lines): lines.append(v)
    return lambda v: min(lines, key=lambda l: abs(l - v))

def clean(d, tol=0.3):
    s = d["scale"]; t = tol * s
    pts = [p for _, r in d["rooms"] for p in r]
    fx, fy = (snap_map([p[k] for p in pts], [p[k] for p in d["outline"]], t) for k in (0, 1))
    shell = Polygon(d["outline"]).buffer(0)
    rooms = [Polygon([(fx(x), fy(y)) for x, y in r]).buffer(0) for _, r in d["rooms"]]

    xs = sorted({fx(p[0]) for p in pts} | {p[0] for p in d["outline"]})
    ys = sorted({fy(p[1]) for p in pts} | {p[1] for p in d["outline"]})
    cells = []
    for a, c in zip(xs, xs[1:]):
        for b, e in zip(ys, ys[1:]):
            clipped = box(a, b, c, e).intersection(shell)
            cells.extend(p for p in parts(clipped) if p.area > 1e-8)
    order = sorted(range(len(rooms)), key=lambda i: rooms[i].area)          # small rooms win overlaps
    owner = []
    for cell in cells:
        overlaps = [room.intersection(cell).area for room in rooms]
        owner.append(max(order, key=overlaps.__getitem__)
                     if overlaps and max(overlaps) > 1e-8 else None)

    changed = True
    while changed:                                                         # fill narrow gaps
        changed = False
        for k, c in enumerate(cells):
            x0, y0, x1, y1 = c.bounds
            if owner[k] is not None or min(x1 - x0, y1 - y0) > 0.6 * s: continue
            share = {}
            for j, o in enumerate(cells):
                if owner[j] is not None:
                    share[owner[j]] = share.get(owner[j], 0) + c.boundary.intersection(o.boundary).length
            if share and max(share.values()) > 0:
                owner[k] = max(share, key=share.get); changed = True

    out, used = [], Polygon()
    for i in order:
        g = unary_union([c for c, o in zip(cells, owner) if o == i]).difference(used)
        r = 0.3 * s                                                        # drop arms under 0.6 m wide
        g = g.buffer(-r, join_style=2).buffer(r, join_style=2).intersection(g)
        best = max(parts(g), key=lambda p: p.area, default=None)
        if best is None: raise ValueError(f"room {i + 1} is too thin to repair: generate a new plan")
        best = Polygon(best.exterior).simplify(0.01)
        used = used.union(best)
        out.append((i, [[round(x, 2), round(y, 2)] for x, y in best.exterior.coords][:-1]))
    return {**d, "rooms": [[d["rooms"][i][0], r] for i, r in sorted(out)]}

def warnings(d):
    """Problems that cleaning cannot solve: regenerate or edit these plans."""
    s = d["scale"]; rooms = [(t, Polygon(r).buffer(0)) for t, r in d["rooms"]]
    living = unary_union([p for t, p in rooms if t == 0])
    msg = [f"room {i} cannot be entered from the living room" for i, (t, p) in enumerate(rooms, 1)
           if t in (1, 2) and p.boundary.intersection(living.buffer(0.1 * s)).length < 1.0 * s]
    free = Polygon(d["outline"]).difference(unary_union([p for _, p in rooms])).area / s**2
    if free > 3: msg.append(f"{free:.1f} m² is unused")
    return msg

if __name__ == "__main__":
    d = clean(json.load(open(sys.argv[1])))
    json.dump(d, open(sys.argv[1].replace(".json", "_clean.json"), "w"))
    print(warnings(d) or "OK")
