"""Turn a layout JSON into an architectural drawing (walls, doors, windows, furniture).
python render.py design_1.json        ->  design_1_arch.png   (geometry is never changed)
"""
import json, math, sys, matplotlib
from io import BytesIO
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, PathPatch
from matplotlib.path import Path
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, linemerge
from clean import clean, warnings

NAMES = ["living", "kitchen", "bedroom", "bathroom", "balcony", "storage", "stair", "garden", "parking", "pool"]
T = 0.1   # half wall thickness, metres

def lines(g):
    if g.is_empty: return []
    return [x for p in getattr(g, "geoms", [g]) for x in (lines(p) if hasattr(p, "geoms") else [p]) if x.geom_type == "LineString"]

def straight(boundary, near):
    """Longest straight piece of `boundary` that runs along `near`."""
    best = None
    pts = list(boundary.coords)
    for a, b in zip(pts, pts[1:]):
        for s in lines(LineString([a, b]).intersection(near)):
            if best is None or s.length > best.length: best = s
    return best

def part(seg, width, pos):
    """Sub-segment of given width, pos 0..1 along seg."""
    a = pos * max(seg.length - width, 0)
    return seg.interpolate(a), seg.interpolate(a + width)

def fill(ax, g, **kw):
    for p in getattr(g, "geoms", [g]):
        if p.geom_type != "Polygon": continue
        v, c = [], []
        for ring in [p.exterior, *p.interiors]:
            xy = list(ring.coords); v += xy; c += [1] + [2] * (len(xy) - 2) + [79]
        ax.add_patch(PathPatch(Path(v, c), **kw))

def render_plan(plan):
    """Render a plan to PNG bytes without writing files."""
    d = clean(plan); s = d["scale"]
    for w in warnings(d): print("warning:", w)
    m = lambda pts: [(x / s, y / s) for x, y in pts]
    outline = Polygon(m(d["outline"]))
    rooms = [(NAMES[t], Polygon(m(r)).buffer(0)) for t, r in d["rooms"]]
    walls = unary_union([LineString(p.exterior.coords).buffer(T, cap_style=3, join_style=2) for _, p in rooms]
                        + [LineString(outline.exterior.coords).buffer(T * 1.3, cap_style=3, join_style=2)])
    fig, ax = plt.subplots(figsize=(10, 11)); cuts, doors, windows, swings, missing = [], [], [], [], []

    def add_door(a, b, inside, leaf=True):
        cuts.append(LineString([a, b]).buffer(T * 1.8, cap_style=2))
        if not leaf: return
        w = a.distance(b); ux, uy = (b.x - a.x) / w, (b.y - a.y) / w
        nx, ny = -uy, ux
        mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
        positive = Point(mx + nx * 0.4, my + ny * 0.4)
        negative = Point(mx - nx * 0.4, my - ny * 0.4)
        if (
            not inside.buffer(0.05).contains(positive)
            and (
                inside.buffer(0.05).contains(negative)
                or inside.distance(positive) > inside.distance(negative)
            )
        ):
            nx, ny = -nx, -ny
        doors.append((a, b, nx, ny, w))
        swings.append(Polygon([(a.x, a.y), (b.x, b.y), (b.x + nx * w, b.y + ny * w), (a.x + nx * w, a.y + ny * w)]))

    # Use AI-selected room connections when available; otherwise infer them.
    living = [p for n, p in rooms if n == "living"]
    if "connections" in d:
        connected_rooms = set()
        for connection in d["connections"]:
            a, b = connection["room_a"], connection["room_b"]
            name, p = rooms[a]
            _, q = rooms[b]
            seg = straight(p.exterior, q.buffer(0.3))
            if seg is None or seg.length < 0.8:
                missing.append(f"{a + 1}-{b + 1}. {name} connection")
                continue
            kind = connection["kind"]
            width = min(1.5 if kind == "open" else 0.9, seg.length - 0.2)
            inside = rooms[connection.get("swing_into", a)][1]
            add_door(*part(seg, width, 0.5), inside, leaf=kind == "door")
            connected_rooms.update((a, b))
        for i, (name, _) in enumerate(rooms):
            if name != "living" and i not in connected_rooms:
                missing.append(f"{i + 1}. {name}")
    else:
        used_ensuite = set()
        for i, (name, p) in enumerate(rooms):
            if name == "living": continue
            choices = [(None, q) for q in living]
            beds = [(j, q) for j, (n, q) in enumerate(rooms) if n == "bedroom"]
            if name == "bathroom":
                last = i == max(k for k, (n, _) in enumerate(rooms) if n == "bathroom")
                free = [(j, q) for j, q in beds if j not in used_ensuite]
                ensuite = [(j, q) for j, q in free if (straight(p.exterior, q.buffer(0.3)) or LineString()).length >= 1]
                common_exists = sum(n == "bathroom" for n, _ in rooms) > 1
                choices = ensuite + choices if last and common_exists else choices + ensuite
            elif name == "balcony":
                choices += beds
            for j, q in choices:
                seg = straight(p.exterior, q.buffer(0.3))
                if seg is not None and seg.length >= 1.0:
                    add_door(*part(seg, 0.8 if name == "bathroom" else 0.9, 0.12), p)
                    if j is not None: used_ensuite.add(j)
                    break
            else:
                missing.append(f"{i + 1}. {name}")

    # front door and windows on the outer wall
    door = Point(*m([d["door"]])[0])
    seg = min((LineString([a, b]) for a, b in zip(outline.exterior.coords, outline.exterior.coords[1:])), key=door.distance)
    pos = min(max((seg.project(door) - 0.5) / max(seg.length - 1, 0.01), 0), 1)
    add_door(*part(seg, 1.0, pos), outline)
    for name, p in rooms:
        if name == "balcony": continue
        seg = straight(p.exterior, outline.exterior.buffer(0.3))
        if seg is None or seg.length < 1: continue
        a, b = part(seg, min(0.6 if name == "bathroom" else 1.6, seg.length * 0.6), 0.5)
        if a.distance(door) < 1.2 or b.distance(door) < 1.2: continue
        cuts.append(LineString([a, b]).buffer(T * 1.8, cap_style=2)); windows.append((a, b))

    fill(ax, walls.difference(unary_union(cuts)), facecolor="#444", edgecolor="black", lw=0.8)
    for a, b in windows:
        nx, ny = -(b.y - a.y) / a.distance(b), (b.x - a.x) / a.distance(b)
        for k in (-T, 0, T):
            ax.plot([a.x + nx * k, b.x + nx * k], [a.y + ny * k, b.y + ny * k], "k", lw=0.8)
    for a, b, nx, ny, w in doors:
        ex, ey = a.x + nx * w, a.y + ny * w
        ax.plot([a.x, ex], [a.y, ey], "k", lw=1.5)
        g1, g2 = math.degrees(math.atan2(b.y - a.y, b.x - a.x)), math.degrees(math.atan2(ny, nx))
        start = g1 if (g2 - g1) % 360 < 180 else g2
        ax.add_patch(Arc((a.x, a.y), 2 * w, 2 * w, theta1=start, theta2=start + 90, lw=0.8))

    # furniture: width along wall, depth from wall
    ITEMS = {"bedroom": [], "bathroom": [],"kitchen": [], "living": [],"balcony": []}
    taken = list(swings)
    for name, p in rooms:
        inner = p.buffer(-T, join_style=2)
        for w, dp, label in ITEMS.get(name, []):
            if inner.is_empty: break
            x0, y0, x1, y1 = inner.bounds
            spots = []
            for f in (0.5, 0.1, 0.9, 0.3, 0.7):
                cx, cy = x0 + f * (x1 - x0 - w), y0 + f * (y1 - y0 - w)
                spots += [box(cx, y0, cx + w, y0 + dp), box(cx, y1 - dp, cx + w, y1),
                          box(x0, cy, x0 + dp, cy + w), box(x1 - dp, cy, x1, cy + w)]
            for b in spots:
                if inner.buffer(0.01).contains(b) and not any(b.intersection(t).area > 0.01 for t in taken):
                    taken.append(b.buffer(0.15)); fill(ax, b, facecolor="white", edgecolor="#777", lw=1)
                    ax.text(b.centroid.x, b.centroid.y, label, ha="center", va="center", fontsize=6, color="#666"); break

    for i, (name, p) in enumerate(rooms, 1):
        c = p.representative_point()
        ax.text(c.x, c.y, f"{i}. {name.title()}\n{p.area:.1f} m²", ha="center", va="center", fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.autoscale_view(); ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
    image = BytesIO()
    fig.savefig(image, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return image.getvalue(), missing


def main(path):
    d = json.load(open(path))
    image, missing = render_plan(d)
    out = path.rsplit(".", 1)[0] + "_arch.png"
    with open(out, "wb") as output:
        output.write(image)
    print("saved", out)
    if missing: print("no door possible (fix the layout):", ", ".join(missing))

if __name__ == "__main__":
    main(sys.argv[1])