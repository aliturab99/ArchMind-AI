"""Call the floor plan model from Python or an agent. Keep next to floorplan.py."""
import json, os
from functools import lru_cache
import torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
import floorplan as fp
from clean import clean

@lru_cache(maxsize=1)
def load_model(path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = fp.LayoutGPT().to(dev).eval()
    m.load_state_dict(torch.load(path, map_location=dev)["model"])
    return m, dev

def design_floorplan(rooms, width=None, depth=None, outline=None, door_side="bottom",
                     door_position=0.5, keep=4, candidates=32, temperature=0.8,
                     out_dir="outputs", model_path="/floorplan/best.pt"):
    """rooms: {"bedroom": 2, ...}. Sizes in metres. Returns a list of layouts, best first."""
    if outline is None:
        if not (width and depth and width > 0 and depth > 0):
            raise ValueError("give positive width and depth, or outline")
        outline = [(0, 0), (width, 0), (width, depth), (0, depth)]
    if len(outline) < 3: raise ValueError("outline needs at least 3 corners")
    unknown = set(rooms) - set(fp.ROOMS)
    if unknown: raise ValueError(f"unknown rooms {unknown}; choose from {fp.ROOMS}")
    types = [i for i, n in enumerate(fp.ROOMS) for _ in range(int(rooms.get(n, 0)))]
    if not 1 <= len(types) <= 20: raise ValueError("ask for 1 to 20 rooms")
    if door_side not in ("top", "bottom", "left", "right") or not 0 <= door_position <= 1:
        raise ValueError("door_side: top/bottom/left/right, door_position: 0 to 1")

    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    x0, y0, W, H = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
    s = 255 / max(W, H)
    q = lambda x, y: (round((x - x0) * s), round((y - y0) * s))
    door = {"top": (x0 + door_position * W, y0), "bottom": (x0 + door_position * W, y0 + H),
            "left": (x0, y0 + door_position * H), "right": (x0 + W, y0 + door_position * H)}[door_side]
    e = {"id": 0, "door": q(*door), "outline": [q(*p) for p in outline], "rooms": []}

    m, dev = load_model(model_path)
    found = fp.generate(m, e, types, candidates, temperature, dev)
    found = [r for r in found if all(Polygon(p).buffer(0).area / s**2 >= 1 for _, p in r)]
    cleaned = []
    for r in found:                     # straight walls, no slivers or overlaps
        try:
            cleaned.append(clean({"outline": e["outline"], "door": e["door"], "scale": s, "rooms": r})["rooms"])
        except ValueError:              # a room too thin to repair
            pass
    found = cleaned
    found.sort(key=lambda r: fp.score(r, e["outline"])["score"], reverse=True)

    os.makedirs(out_dir, exist_ok=True)
    results, cmap = [], plt.get_cmap("Set3")
    for k, layout in enumerate(found[:keep], 1):
        png, js = os.path.join(out_dir, f"design_{k}.png"), os.path.join(out_dir, f"design_{k}.json")
        fig, ax = plt.subplots(figsize=(8, 8)); info = []
        for i, (t, r) in enumerate(layout, 1):
            poly = Polygon(r).buffer(0); area = poly.area / s**2; c = poly.representative_point()
            ax.fill(*zip(*r), color=cmap(t), edgecolor="black", lw=2)
            ax.text(c.x, c.y, f"{i}. {fp.ROOMS[t]}\n{area:.1f} m²", ha="center", va="center", fontsize=8)
            info.append({"number": i, "type": fp.ROOMS[t], "area_m2": round(area, 1),
                         "polygon_m": [(round(x / s + x0, 2), round(y / s + y0, 2)) for x, y in r]})
        ax.plot(*zip(*(e["outline"] + e["outline"][:1])), "k", lw=3); ax.plot(*e["door"], "rs", ms=10)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
        fig.savefig(png, dpi=150, bbox_inches="tight"); plt.close(fig)
        with open(js, "w") as f:
            json.dump({"outline": e["outline"], "door": e["door"], "scale": s, "rooms": layout}, f)
        metrics = {n: round(float(v), 3) for n, v in fp.score(layout, e["outline"]).items()}
        results.append({"png": png, "json": js, "metrics": metrics, "rooms": info})
    return results
